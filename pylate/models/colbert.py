from __future__ import annotations

import copy
import json
import logging
import math
import os
import string
from pathlib import Path
from typing import Iterable, Literal, Optional

import numpy as np
import torch
import torch.nn.functional as F
from numpy import ndarray
from scipy.cluster import hierarchy
from sentence_transformers import SentenceTransformer
from sentence_transformers.models import Dense as DenseSentenceTransformer
from sentence_transformers.models import Transformer
from sentence_transformers.quantization import quantize_embeddings
from sentence_transformers.util import batch_to_device, load_file_path
from torch import nn
from tqdm.autonotebook import trange
from transformers.utils import cached_file

from ..hf_hub.model_card import PylateModelCardData
from ..scores import (
    SimilarityFunction,
    colbert_scores,
    colbert_similarity_maps_pairwise,
    slot_retrieval_scores,
)
from ..utils import _start_multi_process_pool
from .Dense import Dense

logger = logging.getLogger(__name__)


__version__ = "3.0.0"
__MODEL_HUB_ORGANIZATION__ = "sentence-transformers"


DOCUMENT_ENCODER_STATE_NAME = "document_encoder_state.pt"
DOCUMENT_ENCODER_DIR_NAME = "document_encoder"
CONTACT_HEAD_STATE_NAME = "contact_head_state.pt"
CONTACT_ORACLE_READOUT_STATE_NAME = "contact_oracle_readout_state.pt"
INTERACTION_SCORER_STATE_NAME = "interaction_scorer_state.pt"
SLOT_RETRIEVAL_STATE_NAME = "slot_retrieval_state.pt"
DEFAULT_ENCODER_ARCHITECTURE = "shared_esm"
ENCODER_ARCHITECTURES = {"shared_esm", "dual_esm", "esm_igbert"}
DEFAULT_SCORING_ARCHITECTURE = "colbert"
SCORING_ARCHITECTURES = {
    "colbert",
    "pooled",
    "contact_oracle_pooled",
    "contact_oracle_pma",
    "slot_retrieval",
}
DEFAULT_POOLED_SCORER = "dot"
POOLED_SCORERS = {"dot", "bilinear_lowrank", "bilinear_block_diag"}
DEFAULT_INTERACTION_SCORER = "dot"
INTERACTION_SCORERS = {"dot", "bilinear_lowrank"}


class ContactPMAReadout(nn.Module):
    """Single-step PMA-style attention readout over masked token embeddings."""

    def __init__(
        self,
        embedding_size: int,
        num_seeds: int = 1,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if num_seeds <= 0:
            raise ValueError("pma_num_seeds must be > 0.")
        if num_heads <= 0:
            raise ValueError("pma_num_heads must be > 0.")
        if embedding_size % num_heads != 0:
            raise ValueError(
                "PMA embedding dimension must be divisible by pma_num_heads: "
                f"{embedding_size} vs {num_heads}."
            )
        self.embedding_size = embedding_size
        self.num_seeds = num_seeds
        self.num_heads = num_heads
        self.head_dim = embedding_size // num_heads
        self.seeds = nn.Parameter(torch.empty(num_seeds, embedding_size))
        self.query = nn.Linear(embedding_size, embedding_size)
        self.key_value = nn.Linear(embedding_size, 2 * embedding_size)
        self.output = nn.Linear(embedding_size, embedding_size)
        self.output_norm = nn.LayerNorm(embedding_size)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.seeds, std=0.02)

    def forward(
        self,
        token_embeddings: torch.Tensor,
        contact_mask: torch.Tensor,
    ) -> torch.Tensor:
        if token_embeddings.ndim != 3:
            raise ValueError(
                "ContactPMAReadout expects token embeddings with shape "
                f"(batch, tokens, dim), got {tuple(token_embeddings.shape)}."
            )
        if contact_mask.shape != token_embeddings.shape[:2]:
            raise ValueError(
                "ContactPMAReadout mask must match token dimensions, got "
                f"{tuple(contact_mask.shape)} and {tuple(token_embeddings.shape[:2])}."
            )
        contact_mask = contact_mask.to(device=token_embeddings.device).bool()
        empty_rows = ~contact_mask.any(dim=1)
        if empty_rows.any():
            contact_mask = contact_mask.clone()
            contact_mask[empty_rows] = True

        batch_size = token_embeddings.size(0)
        seeds = self.seeds.unsqueeze(0).expand(batch_size, -1, -1)
        queries = self.query(seeds).view(
            batch_size,
            self.num_seeds,
            self.num_heads,
            self.head_dim,
        )
        keys, values = self.key_value(token_embeddings).chunk(2, dim=-1)
        keys = keys.view(
            batch_size,
            token_embeddings.size(1),
            self.num_heads,
            self.head_dim,
        )
        values = values.view(
            batch_size,
            token_embeddings.size(1),
            self.num_heads,
            self.head_dim,
        )
        attention = torch.einsum("bshd,blhd->bshl", queries, keys)
        attention = attention / math.sqrt(self.head_dim)
        attention = attention.masked_fill(
            ~contact_mask[:, None, None, :],
            torch.finfo(attention.dtype).min,
        )
        weights = attention.softmax(dim=-1)
        pooled = torch.einsum("bshl,blhd->bshd", weights, values)
        pooled = pooled.reshape(batch_size, self.num_seeds, self.embedding_size)
        pooled = pooled.mean(dim=1)
        pooled = self.output_norm(self.output(pooled))
        return F.normalize(pooled, p=2, dim=-1)


class LatentSlotProjector(nn.Module):
    """Pool residue embeddings into a fixed set of latent interface slots."""

    def __init__(
        self,
        input_dim: int,
        slot_dim: int,
        num_slots: int,
    ) -> None:
        super().__init__()
        if slot_dim <= 0:
            raise ValueError("slot_dim must be > 0.")
        if num_slots <= 0:
            raise ValueError("num_slots must be > 0.")
        self.input_dim = input_dim
        self.slot_dim = slot_dim
        self.num_slots = num_slots
        self.residue_projection = nn.Linear(input_dim, slot_dim, bias=False)
        self.slot_queries = nn.Parameter(torch.empty(num_slots, slot_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.residue_projection.weight)
        nn.init.normal_(self.slot_queries, std=0.02)

    def forward(
        self,
        residue_embeddings: torch.Tensor,
        residue_mask: torch.Tensor,
        slot_residue_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residue_embeddings.ndim != 3:
            raise ValueError(
                "LatentSlotProjector expects embeddings with shape "
                f"(batch, residues, dim), got {tuple(residue_embeddings.shape)}."
            )
        if residue_mask.shape != residue_embeddings.shape[:2]:
            raise ValueError(
                "LatentSlotProjector residue_mask must match token dimensions, got "
                f"{tuple(residue_mask.shape)} and {tuple(residue_embeddings.shape[:2])}."
            )
        residue_mask = residue_mask.to(device=residue_embeddings.device).bool()
        if slot_residue_mask is not None:
            if slot_residue_mask.shape != (
                residue_embeddings.shape[0],
                self.num_slots,
                residue_embeddings.shape[1],
            ):
                raise ValueError(
                    "LatentSlotProjector slot_residue_mask must have shape "
                    "(batch, num_slots, residues), got "
                    f"{tuple(slot_residue_mask.shape)} for embeddings "
                    f"{tuple(residue_embeddings.shape)}."
                )
            slot_residue_mask = slot_residue_mask.to(
                device=residue_embeddings.device,
            ).bool()
            slot_residue_mask = torch.logical_and(
                slot_residue_mask,
                residue_mask.unsqueeze(1),
            )
            empty_slot_rows = ~slot_residue_mask.any(dim=-1, keepdim=True)
            slot_residue_mask = torch.where(
                empty_slot_rows,
                residue_mask.unsqueeze(1).expand_as(slot_residue_mask),
                slot_residue_mask,
            )
        projected = self.residue_projection(residue_embeddings)
        empty_rows = ~residue_mask.any(dim=1)
        if empty_rows.any():
            residue_mask = residue_mask.clone()
            residue_mask[empty_rows, 0] = True
            if slot_residue_mask is not None:
                slot_residue_mask = slot_residue_mask.clone()
                slot_residue_mask[empty_rows, :, 0] = True
        effective_mask = (
            residue_mask.unsqueeze(1)
            if slot_residue_mask is None
            else slot_residue_mask
        )
        attention_logits = torch.einsum(
            "bsd,md->bms",
            projected,
            self.slot_queries,
        ) / math.sqrt(self.slot_dim)
        attention_logits = attention_logits.masked_fill(
            ~effective_mask,
            torch.finfo(projected.dtype).min,
        )
        attention = torch.softmax(attention_logits, dim=-1)
        attention = attention * effective_mask.to(dtype=projected.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        slots = torch.einsum("bms,bsd->bmd", attention, projected)
        slots = F.normalize(slots, p=2, dim=-1)
        return slots, attention


class ColBERT(SentenceTransformer):
    """
    Loads or creates a ColBERT model that can be used to map sentences / text to multi-vectors embeddings.

    Parameters
    ----------
    model_name_or_path
        If it is a filepath on disc, it loads the model from that path. If it is not a path, it first tries to download
        a pre-trained SentenceTransformer model. If that fails, tries to construct a model from the Hugging Face Hub
        with that name.
    modules
        A list of torch Modules that should be called sequentially, can be used to create custom SentenceTransformer
        models from scratch.
    device
        Device (like "cuda", "cpu", "mps", "npu") that should be used for computation. If None, checks if a GPU
        can be used.
    prompts
        A dictionary with prompts for the model. The key is the prompt name, the value is the prompt text. The prompt
        text will be prepended before any text to encode. For example:
        `{"query": "query: ", "passage": "passage: "}` or `{"clustering": "Identify the main category based on the
        titles in "}`.
    default_prompt_name
        The name of the prompt that should be used by default. If not set, no prompt will be applied.
    similarity_fn_name
        The name of the similarity function to use. Valid options are "cosine", "dot", "euclidean", and "manhattan".
        If not set, it is automatically set to "cosine" if `similarity` or `similarity_pairwise` are called while
        `model.similarity_fn_name` is still `None`.
    cache_folder
        Path to store models. Can also be set by the SENTENCE_TRANSFORMERS_HOME environment variable.
    trust_remote_code
        Whether or not to allow for custom models defined on the Hub in their own modeling files. This option should
        only be set to True for repositories you trust and in which you have read the code, as it will execute code
        present on the Hub on your local machine.
    revision
        The specific model version to use. It can be a branch name, a tag name, or a commit id, for a stored model on
        Hugging Face.
    local_files_only
        Whether or not to only look at local files (i.e., do not try to download the model).
    token
        Hugging Face authentication token to download private models.
    use_auth_token
        Deprecated argument. Please use `token` instead.
    truncate_dim
        The dimension to truncate sentence embeddings to. `None` does no truncation. Truncation is only applicable
        during inference when :meth:`SentenceTransformer.encode` is called.
    embedding_size
        The output size of the projection layer. Default to 128.
    query_prefix
        Prefix to add to the queries.
    document_prefix
        Prefix to add to the documents.
    add_special_tokens
        Add the prefix to the inputs.
    truncation
        Truncate the inputs to the encoder max lengths or use sliding window encoding.
    query_length
        The length of the query to truncate/pad to with mask tokens. If set, will override the config value. Default to 32.
    document_length
        The max length of the document to truncate. If set, will override the config value. Default to 180.
    do_query_expansion
        Whether to do query expansion. If True, will pad the query to the `query_length` with mask tokens. Default to True.
    attend_to_expansion_tokens
        Whether to attend to the expansion tokens in the attention layers model. If False, the original tokens will
        not only attend to the expansion tokens, only the expansion tokens will attend to the original tokens. Default
        is False (as in the original ColBERT codebase).
    skiplist_words
        A list of words to skip from the documents scoring (note that these tokens are used for encoding and are only skipped during the scoring). Default is the list of string.punctuation.
    model_kwargs : dict, optional
        Additional model configuration parameters to be passed to the Huggingface Transformers model. Particularly
        useful options are:

        - ``torch_dtype``: Override the default `torch.dtype` and load the model under a specific `dtype`. The
            different options are:

                1. ``torch.float16``, ``torch.bfloat16`` or ``torch.float``: load in a specified ``dtype``,
                ignoring the model's ``config.torch_dtype`` if one exists. If not specified - the model will get
                loaded in ``torch.float`` (fp32).

                2. ``"auto"`` - A ``torch_dtype`` entry in the ``config.json`` file of the model will be attempted
                to be used. If this entry isn't found then next check the ``dtype`` of the first weight in the
                checkpoint that's of a floating point type and use that as ``dtype``. This will load the model using
                the ``dtype`` it was saved in at the end of the training. It can't be used as an indicator of how the
                model was trained. Since it could be trained in one of half precision dtypes, but saved in fp32.
        - ``attn_implementation``: The attention implementation to use in the model (if relevant). Can be any of
            `"eager"` (manual implementation of the attention), `"sdpa"` (using `F.scaled_dot_product_attention
            <https://pytorch.org/docs/master/generated/torch.nn.functional.scaled_dot_product_attention.html>`_),
            or `"flash_attention_2"` (using `Dao-AILab/flash-attention
            <https://github.com/Dao-AILab/flash-attention>`_). By default, if available, SDPA will be used for
            torch>=2.1.1. The default is otherwise the manual `"eager"` implementation.

        See the `PreTrainedModel.from_pretrained
        <https://huggingface.co/docs/transformers/en/main_classes/model#transformers.PreTrainedModel.from_pretrained>`_
        documentation for more details.
    tokenizer_kwargs
        Additional tokenizer configuration parameters to be passed to the Huggingface Transformers tokenizer. See the
        `AutoTokenizer.from_pretrained
        <https://huggingface.co/docs/transformers/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained>`_
        documentation for more details.
    config_kwargs
        Additional model configuration parameters to be passed to the Huggingface Transformers config. See the
        `AutoConfig.from_pretrained
        <https://huggingface.co/docs/transformers/en/model_doc/auto#transformers.AutoConfig.from_pretrained>`_
        documentation for more details.
    model_card_data
        A model card data object that contains information about the model. This is used to generate a model card when
        saving the model. If not set, a default model card data object is created.

    Examples
    --------
    >>> from pylate import models

    >>> model = models.ColBERT(
    ...     model_name_or_path="sentence-transformers/all-MiniLM-L6-v2",
    ...     device="cpu",
    ... )

    >>> embeddings = model.encode("Hello, how are you?")
    >>> assert isinstance(embeddings, np.ndarray)

    >>> embeddings = model.encode([
    ...     "Hello, how are you?",
    ...     "How is the weather today?"
    ... ])

    >>> assert len(embeddings) == 2
    >>> assert isinstance(embeddings[0], np.ndarray)
    >>> assert isinstance(embeddings[1], np.ndarray)

    >>> embeddings = model.encode([
    ...     [
    ...         "Hello, how are you?",
    ...         "How is the weather today?"
    ...     ],
    ...     [
    ...         "Hello, how are you?",
    ...         "How is the weather today?"
    ...     ],
    ... ])

    >>> assert len(embeddings) == 2

    >>> model.save_pretrained("test-model")

    >>> model = models.ColBERT("test-model")

    >>> embeddings = model.encode([
    ...     "Hello, how are you?",
    ...     "How is the weather today?"
    ... ])

    >>> assert len(embeddings) == 2
    >>> assert isinstance(embeddings[0], np.ndarray)
    >>> assert isinstance(embeddings[1], np.ndarray)

    """

    def __init__(
        self,
        model_name_or_path: str | None = None,
        modules: Optional[Iterable[nn.Module]] = None,
        device: str | None = None,
        prompts: dict[str, str] | None = None,
        default_prompt_name: str | None = None,
        similarity_fn_name: Optional[str | SimilarityFunction] = None,
        cache_folder: str | None = None,
        trust_remote_code: bool = False,
        revision: str | None = None,
        local_files_only: bool = False,
        token: bool | str | None = None,
        use_auth_token: bool | str | None = None,
        truncate_dim: int | None = None,
        embedding_size: int | None = None,
        bias: bool = False,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        add_special_tokens: bool = True,
        truncation: bool = True,
        query_length: int | None = None,
        document_length: int | None = None,
        do_query_expansion: bool | None = None,
        attend_to_expansion_tokens: bool | None = None,
        skiplist_words: list[str] | None = None,
        encoder_sharing: str | None = None,
        encoder_architecture: str | None = None,
        query_model_name_or_path: str | None = None,
        document_model_name_or_path: str | None = None,
        contact_supervision: bool | None = None,
        scoring_architecture: str | None = None,
        pooled_scorer: str | None = None,
        interaction_scorer: str | None = None,
        interaction_rank: int | None = None,
        pma_num_seeds: int | None = None,
        pma_num_heads: int | None = None,
        bilinear_rank: int | None = None,
        num_query_slots: int | None = None,
        num_document_slots: int | None = None,
        slot_dim: int | None = None,
        slot_compatibility: str | None = None,
        slot_compatibility_rank: int | None = None,
        slot_normalize_projections: bool | None = None,
        model_kwargs: dict | None = None,
        tokenizer_kwargs: dict | None = None,
        config_kwargs: dict | None = None,
        model_card_data: PylateModelCardData | None = None,
    ) -> None:
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.query_length = query_length
        self.document_length = document_length
        self.do_query_expansion = do_query_expansion
        self.attend_to_expansion_tokens = attend_to_expansion_tokens
        self.skiplist_words = skiplist_words
        requested_encoder_sharing = encoder_sharing
        requested_encoder_architecture = encoder_architecture
        requested_query_model_name_or_path = query_model_name_or_path
        requested_document_model_name_or_path = document_model_name_or_path
        requested_contact_supervision = contact_supervision
        requested_scoring_architecture = scoring_architecture
        requested_pooled_scorer = pooled_scorer
        requested_interaction_scorer = interaction_scorer
        requested_interaction_rank = interaction_rank
        requested_pma_num_seeds = pma_num_seeds
        requested_pma_num_heads = pma_num_heads
        requested_bilinear_rank = bilinear_rank
        requested_num_query_slots = num_query_slots
        requested_num_document_slots = num_document_slots
        requested_slot_dim = slot_dim
        requested_slot_compatibility = slot_compatibility
        requested_slot_compatibility_rank = slot_compatibility_rank
        requested_slot_normalize_projections = slot_normalize_projections
        model_card_data = model_card_data or PylateModelCardData()
        if similarity_fn_name is None:
            similarity_fn_name = "MaxSim"

        super(ColBERT, self).__init__(
            model_name_or_path=model_name_or_path,
            modules=modules,
            device=device,
            prompts=prompts,
            default_prompt_name=default_prompt_name,
            similarity_fn_name=similarity_fn_name,
            cache_folder=cache_folder,
            trust_remote_code=trust_remote_code,
            revision=revision,
            local_files_only=local_files_only,
            token=token,
            use_auth_token=use_auth_token,
            truncate_dim=truncate_dim,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
            config_kwargs=config_kwargs,
            model_card_data=model_card_data,
        )
        hidden_size = self[0].get_word_embedding_dimension()

        # Add a linear projection layer to the model in order to project the embeddings to the desired size.
        if len(self) < 2:
            # If the model is a stanford-nlp ColBERT, load the weights of the dense layer
            if (
                self[0].auto_model.config.architectures is not None
                and self[0].auto_model.config.architectures[0] == "HF_ColBERT"
            ):
                self.append(
                    Dense.from_stanford_weights(
                        model_name_or_path,
                        cache_folder,
                        revision,
                        local_files_only,
                        token,
                        use_auth_token,
                    )
                )
                logger.info("Loaded the weights from Stanford NLP model.")
                try:
                    metadata = cached_file(
                        model_name_or_path,
                        filename="artifact.metadata",
                        cache_dir=cache_folder,
                        revision=revision,
                        local_files_only=local_files_only,
                        token=token,
                        use_auth_token=use_auth_token,
                    )
                    with open(metadata, "r") as f:
                        metadata = json.load(f)
                        # If the user do not override the values, read from config file
                        meta_query_token_id = metadata.get("query_token_id", None)
                        if self.query_prefix is None:
                            if meta_query_token_id is not None:
                                self.query_prefix = meta_query_token_id
                            else:
                                self.query_prefix = "[unused0]"
                        meta_doc_token_id = metadata.get("doc_token_id", None)
                        if self.document_prefix is None:
                            if meta_doc_token_id is not None:
                                self.document_prefix = meta_doc_token_id
                            else:
                                self.document_prefix = "[unused1]"

                        meta_query_maxlen = metadata.get("query_maxlen", None)
                        if self.query_length is None and meta_query_maxlen is not None:
                            self.query_length = meta_query_maxlen

                        meta_doc_maxlen = metadata.get("doc_maxlen", None)
                        if self.document_length is None and meta_doc_maxlen is not None:
                            self.document_length = meta_doc_maxlen

                        meta_attend_to_mask_tokens = metadata.get(
                            "attend_to_mask_tokens", None
                        )
                        if (
                            self.attend_to_expansion_tokens is None
                            and meta_attend_to_mask_tokens is not None
                        ):
                            self.attend_to_expansion_tokens = meta_attend_to_mask_tokens

                    logger.info("Loaded the configuration from Stanford NLP model.")
                except EnvironmentError:
                    if self.query_prefix is None:
                        self.query_prefix = "[unused0]"
                    if self.document_prefix is None:
                        self.document_prefix = "[unused1]"
                    # We do not set the query/doc length as they'll be set to the default values afterwards. We do it for prefixes as the default from stanford is different from ours
                    logger.warning(
                        "Could not load the configuration file from Stanford NLP model, using default values."
                    )
            else:
                # Add a linear projection layer to the model in order to project the embeddings to the desired size
                embedding_size = embedding_size or 128

                logger.info(
                    f"The checkpoint does not contain a linear projection layer. Adding one with output dimensions ({hidden_size}, {embedding_size})."
                )
                self.append(
                    Dense(
                        in_features=hidden_size, out_features=embedding_size, bias=bias
                    )
                )
                logger.info("Created a PyLate model from base encoder.")
        # Convert ST dense layers to PyLate dense layers
        for i in range(1, len(self)):
            if not isinstance(self[i], Dense):
                self[i] = Dense.from_sentence_transformers(dense=self[i])
        # If the user defined an output dimension and the last linear dimension is not the same, add a dense layer
        if embedding_size is not None and self[-1].out_features != embedding_size:
            logger.warning(
                f"The checkpoint contains a final projection layer with output dimension ({self[-1].in_features}, {self[-1].out_features}). Adding a dense layer with output dimensions ({self[-1].out_features}, {embedding_size})."
            )
            self.append(
                Dense(
                    in_features=self[-1].out_features,
                    out_features=embedding_size,
                    bias=bias,
                )
            )

        # Ensure all tensors in the model are of the same dtype as the first tensor
        try:
            dtype = next(self.parameters()).dtype
            self.to(dtype)
        except StopIteration:
            pass

        self.to(device)
        self.is_hpu_graph_enabled = False
        # Override the configuration values with the provided arguments, if any. If not set and values have not been read from configs, set to default values.
        self.query_prefix = (
            query_prefix
            if query_prefix is not None
            else self.query_prefix
            if self.query_prefix is not None
            else "[Q] "
        )
        self.document_prefix = (
            document_prefix
            if document_prefix is not None
            else self.document_prefix
            if self.document_prefix is not None
            else "[D] "
        )

        # Try adding the prefixes to the tokenizer. We call resize_token_embeddings twice to ensure the tokens are added only if resize_token_embeddings works. There should be a better way to do this.
        try:
            self._first_module().auto_model.resize_token_embeddings(len(self.tokenizer))
            self.tokenizer.add_tokens([self.query_prefix, self.document_prefix])
            self._first_module().auto_model.resize_token_embeddings(len(self.tokenizer))
        except NotImplementedError:
            logger.warning(
                "The tokenizer does not support resizing the token embeddings, the prefixes token have not been added to vocabulary."
            )

        self.document_prefix_id = self.tokenizer.convert_tokens_to_ids(
            self.document_prefix
        )

        # Set the query prefix ID using the tokenizer.
        self.query_prefix_id = self.tokenizer.convert_tokens_to_ids(self.query_prefix)

        # Set the padding token ID
        # If it is a MLM model, use the MASK token
        if self.tokenizer.mask_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.mask_token_id
        # If it's a LLM, use the EOS token
        elif self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        elif self.tokenizer.pad_token_id is not None:
            logger.warning(
                "Could not find either a MASK token or EOS token to use for padding token in query expansion, using the default padding token."
            )
        else:
            raise NotImplementedError(
                "The model does not have a MASK token or EOS token to be used as the padding token for query expansion and does not have a pad token set."
            )

        self.document_length = (
            document_length
            if document_length is not None
            else self.document_length
            if self.document_length is not None
            else 180
        )

        self.query_length = (
            query_length
            if query_length is not None
            else self.query_length
            if self.query_length is not None
            else 32
        )

        self.skiplist_words = (
            skiplist_words
            if skiplist_words is not None
            else self.skiplist_words
            if self.skiplist_words is not None
            else list(string.punctuation)
        )

        # Convert skiplist words to their corresponding token IDs.
        self.skiplist = [
            self.tokenizer.convert_tokens_to_ids(word) for word in self.skiplist_words
        ]

        self.do_query_expansion = (
            do_query_expansion
            if do_query_expansion is not None
            else self.do_query_expansion
            if self.do_query_expansion is not None
            else True
        )

        self.attend_to_expansion_tokens = (
            attend_to_expansion_tokens
            if attend_to_expansion_tokens is not None
            else self.attend_to_expansion_tokens
            if self.attend_to_expansion_tokens is not None
            else False
        )
        # If we do not do query expansion, we do not attend to the expansion tokens
        if not self.do_query_expansion:
            self.attend_to_expansion_tokens = False

        model_config = getattr(self, "_model_config", {})
        config_encoder_sharing = model_config.get("encoder_sharing")
        config_encoder_architecture = model_config.get("encoder_architecture")
        self.encoder_architecture = (
            requested_encoder_architecture
            or config_encoder_architecture
            or (
                "dual_esm"
                if (requested_encoder_sharing or config_encoder_sharing) == "dual"
                else DEFAULT_ENCODER_ARCHITECTURE
            )
        )
        if self.encoder_architecture not in ENCODER_ARCHITECTURES:
            raise ValueError(
                "encoder_architecture must be one of "
                f"{sorted(ENCODER_ARCHITECTURES)}, got {self.encoder_architecture!r}."
            )
        self.encoder_sharing = (
            "shared" if self.encoder_architecture == "shared_esm" else "dual"
        )
        self.scoring_architecture = (
            requested_scoring_architecture
            or model_config.get("scoring_architecture")
            or DEFAULT_SCORING_ARCHITECTURE
        )
        if self.scoring_architecture not in SCORING_ARCHITECTURES:
            raise ValueError(
                "scoring_architecture must be one of "
                f"{sorted(SCORING_ARCHITECTURES)}, got {self.scoring_architecture!r}."
            )
        self.pooled_scorer = (
            requested_pooled_scorer
            or model_config.get("pooled_scorer")
            or DEFAULT_POOLED_SCORER
        )
        if self.pooled_scorer not in POOLED_SCORERS:
            raise ValueError(
                "pooled_scorer must be one of "
                f"{sorted(POOLED_SCORERS)}, got {self.pooled_scorer!r}."
            )
        if self.pooled_scorer == "bilinear_block_diag":
            raise NotImplementedError(
                "pooled_scorer='bilinear_block_diag' is reserved but not "
                "implemented in this step. Use dot or bilinear_lowrank."
            )
        self.interaction_scorer = (
            requested_interaction_scorer
            or model_config.get("interaction_scorer")
            or DEFAULT_INTERACTION_SCORER
        )
        if self.interaction_scorer not in INTERACTION_SCORERS:
            raise ValueError(
                "interaction_scorer must be one of "
                f"{sorted(INTERACTION_SCORERS)}, got {self.interaction_scorer!r}."
            )
        self.pma_num_seeds = int(
            requested_pma_num_seeds
            if requested_pma_num_seeds is not None
            else model_config.get("pma_num_seeds", 1)
        )
        self.pma_num_heads = int(
            requested_pma_num_heads
            if requested_pma_num_heads is not None
            else model_config.get("pma_num_heads", 4)
        )
        self.bilinear_rank = int(
            requested_bilinear_rank
            if requested_bilinear_rank is not None
            else model_config.get("bilinear_rank", 64)
        )
        self.interaction_rank = int(
            requested_interaction_rank
            if requested_interaction_rank is not None
            else model_config.get("interaction_rank", 64)
        )
        self.num_query_slots = int(
            requested_num_query_slots
            if requested_num_query_slots is not None
            else model_config.get("num_query_slots", 8)
        )
        self.num_document_slots = int(
            requested_num_document_slots
            if requested_num_document_slots is not None
            else model_config.get("num_document_slots", 8)
        )
        self.slot_dim = int(
            requested_slot_dim
            if requested_slot_dim is not None
            else model_config.get("slot_dim", 128)
        )
        self.slot_compatibility = (
            requested_slot_compatibility
            or model_config.get("slot_compatibility")
            or "bilinear_lowrank"
        )
        self.slot_compatibility_rank = int(
            requested_slot_compatibility_rank
            if requested_slot_compatibility_rank is not None
            else model_config.get("slot_compatibility_rank", 64)
        )
        self.slot_normalize_projections = bool(
            requested_slot_normalize_projections
            if requested_slot_normalize_projections is not None
            else model_config.get("slot_normalize_projections", True)
        )
        if self.pma_num_seeds <= 0:
            raise ValueError("pma_num_seeds must be > 0.")
        if self.pma_num_heads <= 0:
            raise ValueError("pma_num_heads must be > 0.")
        if self.bilinear_rank <= 0:
            raise ValueError("bilinear_rank must be > 0.")
        if self.interaction_rank <= 0:
            raise ValueError("interaction_rank must be > 0.")
        if self.num_query_slots <= 0:
            raise ValueError("num_query_slots must be > 0.")
        if self.num_document_slots <= 0:
            raise ValueError("num_document_slots must be > 0.")
        if self.slot_dim <= 0:
            raise ValueError("slot_dim must be > 0.")
        if self.slot_compatibility_rank <= 0:
            raise ValueError("slot_compatibility_rank must be > 0.")
        if self.slot_compatibility != "bilinear_lowrank":
            raise ValueError(
                "slot_compatibility must be 'bilinear_lowrank', got "
                f"{self.slot_compatibility!r}."
            )
        if (
            self.scoring_architecture == "slot_retrieval"
            and self.encoder_architecture != "esm_igbert"
        ):
            raise ValueError(
                "slot_retrieval currently requires encoder_architecture='esm_igbert'."
            )
        self.query_model_name_or_path = (
            requested_query_model_name_or_path
            or model_config.get("query_model_name_or_path")
            or model_name_or_path
        )
        self.document_model_name_or_path = (
            requested_document_model_name_or_path
            or model_config.get("document_model_name_or_path")
            or self.query_model_name_or_path
        )
        if self.encoder_architecture != "shared_esm":
            self._init_document_encoder(
                model_name_or_path=model_name_or_path,
                device=device,
                loaded_from_dual_checkpoint=(
                    config_encoder_sharing == "dual"
                    or config_encoder_architecture in {"dual_esm", "esm_igbert"}
                ),
                cache_folder=cache_folder,
                revision=revision,
                local_files_only=local_files_only,
                token=token,
                use_auth_token=use_auth_token,
                trust_remote_code=trust_remote_code,
                model_kwargs=model_kwargs,
                tokenizer_kwargs=tokenizer_kwargs,
                config_kwargs=config_kwargs,
                embedding_size=self[-1].out_features,
                bias=bias,
            )
        config_contact_supervision = model_config.get("contact_supervision", False)
        self.contact_supervision = (
            requested_contact_supervision
            if requested_contact_supervision is not None
            else bool(config_contact_supervision)
        )
        if self.contact_supervision:
            self._init_contact_heads(
                embedding_size=self[-1].out_features,
                model_name_or_path=model_name_or_path,
                device=device,
            )
        if self.scoring_architecture == "contact_oracle_pma":
            self._init_contact_oracle_readout(
                embedding_size=self[-1].out_features,
                model_name_or_path=model_name_or_path,
                device=device,
            )
        if self.interaction_scorer == "bilinear_lowrank":
            self._init_interaction_scorer(
                query_embedding_size=self[-1].out_features,
                document_embedding_size=self[-1].out_features,
                model_name_or_path=model_name_or_path,
                device=device,
            )
        if self.scoring_architecture == "slot_retrieval":
            self._init_slot_retrieval_modules(
                query_embedding_size=self._module_output_dim(self[-1]),
                document_embedding_size=self._module_output_dim(self._document_last_module())
                if self.document_modules is not None
                else self._module_output_dim(self[-1]),
                model_name_or_path=model_name_or_path,
                device=device,
                loaded_from_slot_checkpoint=(
                    model_config.get("scoring_architecture") == "slot_retrieval"
                ),
            )

    @staticmethod
    def load(input_path) -> "ColBERT":
        return ColBERT(model_name_or_path=input_path)

    def __len__(self) -> int:
        return len(self._modules)

    @property
    def document_modules(self) -> nn.ModuleDict | None:
        return self.__dict__.get("_document_modules")

    @property
    def contact_heads(self) -> nn.ModuleDict | None:
        return self.__dict__.get("_contact_heads")

    @property
    def contact_oracle_readouts(self) -> nn.ModuleDict | None:
        return self.__dict__.get("_contact_oracle_readouts")

    @property
    def pooled_scorer_modules(self) -> nn.ModuleDict | None:
        return self.__dict__.get("_pooled_scorer_modules")

    @property
    def interaction_scorer_modules(self) -> nn.ModuleDict | None:
        return self.__dict__.get("_interaction_scorer_modules")

    @property
    def query_slot_projector(self) -> LatentSlotProjector | None:
        return self.__dict__.get("_query_slot_projector")

    @property
    def document_slot_projector(self) -> LatentSlotProjector | None:
        return self.__dict__.get("_document_slot_projector")

    @property
    def slot_compatibility_modules(self) -> nn.ModuleDict | None:
        return self.__dict__.get("_slot_compatibility_modules")

    def _init_document_encoder(
        self,
        model_name_or_path: str | None,
        device: str | None,
        loaded_from_dual_checkpoint: bool,
        cache_folder: str | None,
        revision: str | None,
        local_files_only: bool,
        token: bool | str | None,
        use_auth_token: bool | str | None,
        trust_remote_code: bool,
        model_kwargs: dict | None,
        tokenizer_kwargs: dict | None,
        config_kwargs: dict | None,
        embedding_size: int,
        bias: bool,
    ) -> None:
        document_encoder_dir = self._document_encoder_dir_path(model_name_or_path)
        has_document_encoder_dir = (
            document_encoder_dir is not None
            and (document_encoder_dir / "modules.json").exists()
        )
        if has_document_encoder_dir:
            document_modules = self._load_document_encoder_modules(
                document_encoder_dir=document_encoder_dir,
                device=device,
            )
        elif self.encoder_architecture == "dual_esm":
            document_modules = nn.ModuleDict(
                [
                    (module_name, copy.deepcopy(module))
                    for module_name, module in self._modules.items()
                ]
            )
        elif self.encoder_architecture == "esm_igbert":
            document_modules = self._build_document_encoder_modules(
                cache_folder=cache_folder,
                revision=revision,
                local_files_only=local_files_only,
                token=token,
                use_auth_token=use_auth_token,
                trust_remote_code=trust_remote_code,
                model_kwargs=model_kwargs,
                tokenizer_kwargs=tokenizer_kwargs,
                config_kwargs=config_kwargs,
                embedding_size=embedding_size,
                bias=bias,
            )
        else:
            raise ValueError(f"Unsupported encoder_architecture={self.encoder_architecture!r}.")
        object.__setattr__(self, "_document_modules", document_modules)

        state_path = self._document_encoder_state_path(model_name_or_path)
        if (
            not has_document_encoder_dir
            and state_path is not None
            and state_path.exists()
        ):
            document_state = torch.load(state_path, map_location="cpu")
            document_modules.load_state_dict(document_state)
        elif (
            not has_document_encoder_dir
            and loaded_from_dual_checkpoint
            and self.encoder_architecture == "dual_esm"
        ):
            raise FileNotFoundError(
                "Dual-encoder ColBERT checkpoint is missing "
                f"{DOCUMENT_ENCODER_STATE_NAME}."
            )
        self._prepare_document_encoder()
        document_modules.to(device if device is not None else self.device)

    def _build_document_encoder_modules(
        self,
        cache_folder: str | None,
        revision: str | None,
        local_files_only: bool,
        token: bool | str | None,
        use_auth_token: bool | str | None,
        trust_remote_code: bool,
        model_kwargs: dict | None,
        tokenizer_kwargs: dict | None,
        config_kwargs: dict | None,
        embedding_size: int,
        bias: bool,
    ) -> nn.ModuleDict:
        document_transformer = self._load_auto_model(
            model_name_or_path=self.document_model_name_or_path,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
            config_kwargs=config_kwargs,
        )[0]
        hidden_size = document_transformer.get_word_embedding_dimension()
        return nn.ModuleDict(
            [
                ("0", document_transformer),
                (
                    "1",
                    Dense(
                        in_features=hidden_size,
                        out_features=embedding_size,
                        bias=bias,
                    ),
                ),
            ]
        )

    @staticmethod
    def _load_document_encoder_modules(
        document_encoder_dir: Path,
        device: str | None,
    ) -> nn.ModuleDict:
        document_model = SentenceTransformer(
            model_name_or_path=str(document_encoder_dir),
            device=device,
        )
        document_modules = nn.ModuleDict()
        for module_name, module in document_model._modules.items():
            if isinstance(module, DenseSentenceTransformer) and not isinstance(module, Dense):
                module = Dense.from_sentence_transformers(dense=module)
            document_modules[module_name] = module
        return document_modules

    def _prepare_document_encoder(self) -> None:
        document_transformer = self._document_first_module()
        tokenizer = document_transformer.tokenizer
        try:
            document_transformer.auto_model.resize_token_embeddings(len(tokenizer))
            tokenizer.add_tokens([self.document_prefix])
            document_transformer.auto_model.resize_token_embeddings(len(tokenizer))
        except NotImplementedError:
            logger.warning(
                "The document tokenizer does not support resizing token embeddings; "
                "the document prefix token has not been added to vocabulary."
            )
        if tokenizer.mask_token_id is not None:
            tokenizer.pad_token_id = tokenizer.mask_token_id
        elif tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        self.document_prefix_id = tokenizer.convert_tokens_to_ids(self.document_prefix)

    @staticmethod
    def _document_encoder_state_path(
        model_name_or_path: str | None,
    ) -> Path | None:
        if model_name_or_path is None:
            return None
        model_path = Path(model_name_or_path)
        if not model_path.exists():
            return None
        config_root = model_path if model_path.is_dir() else model_path.parent
        return config_root / DOCUMENT_ENCODER_STATE_NAME

    @staticmethod
    def _document_encoder_dir_path(
        model_name_or_path: str | None,
    ) -> Path | None:
        if model_name_or_path is None:
            return None
        model_path = Path(model_name_or_path)
        if not model_path.exists():
            return None
        config_root = model_path if model_path.is_dir() else model_path.parent
        return config_root / DOCUMENT_ENCODER_DIR_NAME

    def _document_first_module(self):
        if self.document_modules is None:
            raise RuntimeError("Document encoder is not initialized.")
        return next(iter(self.document_modules.values()))

    def _document_last_module(self):
        if self.document_modules is None:
            raise RuntimeError("Document encoder is not initialized.")
        return next(reversed(self.document_modules.values()))

    @staticmethod
    def _module_output_dim(module) -> int:
        if hasattr(module, "out_features"):
            return int(module.out_features)
        if hasattr(module, "get_word_embedding_dimension"):
            return int(module.get_word_embedding_dimension())
        raise AttributeError(
            f"Cannot infer output dimension from module type {type(module).__name__}."
        )

    @staticmethod
    def _contact_head_state_path(model_name_or_path: str | None) -> Path | None:
        if model_name_or_path is None:
            return None
        model_path = Path(model_name_or_path)
        if not model_path.exists():
            return None
        config_root = model_path if model_path.is_dir() else model_path.parent
        return config_root / CONTACT_HEAD_STATE_NAME

    def _init_contact_heads(
        self,
        embedding_size: int,
        model_name_or_path: str | None,
        device: str | None,
    ) -> None:
        contact_heads = nn.ModuleDict(
            {
                "query": nn.Linear(embedding_size, 1),
                "document": nn.Linear(embedding_size, 1),
            }
        )

        state_path = self._contact_head_state_path(model_name_or_path)
        if state_path is not None and state_path.exists():
            contact_state = torch.load(state_path, map_location="cpu")
            contact_heads["query"].load_state_dict(contact_state["query_contact_head"])
            contact_heads["document"].load_state_dict(
                contact_state["document_contact_head"]
            )
        object.__setattr__(self, "_contact_heads", contact_heads)
        contact_heads.to(device if device is not None else self.device)

    @staticmethod
    def _contact_oracle_readout_state_path(
        model_name_or_path: str | None,
    ) -> Path | None:
        if model_name_or_path is None:
            return None
        model_path = Path(model_name_or_path)
        if not model_path.exists():
            return None
        config_root = model_path if model_path.is_dir() else model_path.parent
        return config_root / CONTACT_ORACLE_READOUT_STATE_NAME

    def _init_contact_oracle_readout(
        self,
        embedding_size: int,
        model_name_or_path: str | None,
        device: str | None,
    ) -> None:
        readouts = nn.ModuleDict(
            {
                "query": ContactPMAReadout(
                    embedding_size=embedding_size,
                    num_seeds=self.pma_num_seeds,
                    num_heads=self.pma_num_heads,
                ),
                "document": ContactPMAReadout(
                    embedding_size=embedding_size,
                    num_seeds=self.pma_num_seeds,
                    num_heads=self.pma_num_heads,
                ),
            }
        )
        scorer_modules = nn.ModuleDict()
        if self.pooled_scorer == "bilinear_lowrank":
            scorer_modules["query"] = nn.Linear(
                embedding_size,
                self.bilinear_rank,
                bias=False,
            )
            scorer_modules["document"] = nn.Linear(
                embedding_size,
                self.bilinear_rank,
                bias=False,
            )

        state_path = self._contact_oracle_readout_state_path(model_name_or_path)
        if state_path is not None and state_path.exists():
            readout_state = torch.load(state_path, map_location="cpu")
            readouts.load_state_dict(readout_state["readouts"])
            if "scorer_modules" in readout_state and len(scorer_modules) > 0:
                scorer_modules.load_state_dict(readout_state["scorer_modules"])

        object.__setattr__(self, "_contact_oracle_readouts", readouts)
        object.__setattr__(self, "_pooled_scorer_modules", scorer_modules)
        target_device = device if device is not None else self.device
        readouts.to(target_device)
        scorer_modules.to(target_device)

    @staticmethod
    def _interaction_scorer_state_path(
        model_name_or_path: str | None,
    ) -> Path | None:
        if model_name_or_path is None:
            return None
        model_path = Path(model_name_or_path)
        if not model_path.exists():
            return None
        config_root = model_path if model_path.is_dir() else model_path.parent
        return config_root / INTERACTION_SCORER_STATE_NAME

    @staticmethod
    def _slot_retrieval_state_path(
        model_name_or_path: str | None,
    ) -> Path | None:
        if model_name_or_path is None:
            return None
        model_path = Path(model_name_or_path)
        if not model_path.exists():
            return None
        config_root = model_path if model_path.is_dir() else model_path.parent
        return config_root / SLOT_RETRIEVAL_STATE_NAME

    def _init_interaction_scorer(
        self,
        query_embedding_size: int,
        document_embedding_size: int,
        model_name_or_path: str | None,
        device: str | None,
    ) -> None:
        scorer_modules = nn.ModuleDict(
            {
                "query": nn.Linear(
                    query_embedding_size,
                    self.interaction_rank,
                    bias=False,
                ),
                "document": nn.Linear(
                    document_embedding_size,
                    self.interaction_rank,
                    bias=False,
                ),
            }
        )
        state_path = self._interaction_scorer_state_path(model_name_or_path)
        if state_path is not None and state_path.exists():
            scorer_modules.load_state_dict(torch.load(state_path, map_location="cpu"))
        object.__setattr__(self, "_interaction_scorer_modules", scorer_modules)
        scorer_modules.to(device if device is not None else self.device)

    def _interaction_projector(self, is_query: bool):
        if self.interaction_scorer == "dot":
            return None
        if self.interaction_scorer_modules is None:
            raise RuntimeError(
                "bilinear_lowrank interaction scorer requires projection modules."
            )
        return self.interaction_scorer_modules["query" if is_query else "document"]

    def _init_slot_retrieval_modules(
        self,
        query_embedding_size: int,
        document_embedding_size: int,
        model_name_or_path: str | None,
        device: str | None,
        loaded_from_slot_checkpoint: bool,
    ) -> None:
        query_slot_projector = LatentSlotProjector(
            input_dim=query_embedding_size,
            slot_dim=self.slot_dim,
            num_slots=self.num_query_slots,
        )
        document_slot_projector = LatentSlotProjector(
            input_dim=document_embedding_size,
            slot_dim=self.slot_dim,
            num_slots=self.num_document_slots,
        )
        compatibility_modules = nn.ModuleDict(
            {
                "query": nn.Linear(
                    self.slot_dim,
                    self.slot_compatibility_rank,
                    bias=False,
                ),
                "document": nn.Linear(
                    self.slot_dim,
                    self.slot_compatibility_rank,
                    bias=False,
                ),
            }
        )
        state_path = self._slot_retrieval_state_path(model_name_or_path)
        if state_path is not None and state_path.exists():
            state = torch.load(state_path, map_location="cpu")
            query_slot_projector.load_state_dict(state["query_slot_projector"])
            document_slot_projector.load_state_dict(state["document_slot_projector"])
            compatibility_modules.load_state_dict(state["compatibility_modules"])
        elif (
            loaded_from_slot_checkpoint
            and state_path is not None
            and state_path.parent.exists()
        ):
            raise FileNotFoundError(
                "slot_retrieval checkpoint is missing "
                f"{SLOT_RETRIEVAL_STATE_NAME}."
            )
        object.__setattr__(self, "_query_slot_projector", query_slot_projector)
        object.__setattr__(self, "_document_slot_projector", document_slot_projector)
        object.__setattr__(self, "_slot_compatibility_modules", compatibility_modules)
        target_device = device if device is not None else self.device
        query_slot_projector.to(target_device)
        document_slot_projector.to(target_device)
        compatibility_modules.to(target_device)

    def _slot_projector(self, is_query: bool) -> LatentSlotProjector:
        projector = self.query_slot_projector if is_query else self.document_slot_projector
        if projector is None:
            raise RuntimeError("slot_retrieval requires initialized slot projectors.")
        return projector

    def _slot_compatibility_projector(self, is_query: bool):
        if self.slot_compatibility_modules is None:
            raise RuntimeError("slot_retrieval requires compatibility projection modules.")
        return self.slot_compatibility_modules["query" if is_query else "document"]

    def _special_token_mask(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        is_query: bool,
    ) -> torch.Tensor:
        if attention_mask is None:
            valid_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            valid_mask = attention_mask.to(device=input_ids.device).bool()
        tokenizer = (
            self.tokenizer
            if is_query or self.encoder_architecture == "shared_esm"
            else self._document_first_module().tokenizer
        )
        special_ids = set(getattr(tokenizer, "all_special_ids", []))
        prefix_id = self.query_prefix_id if is_query else self.document_prefix_id
        invalid_mask = input_ids.eq(prefix_id)
        for token_id in special_ids:
            invalid_mask = torch.logical_or(invalid_mask, input_ids.eq(token_id))
        return torch.logical_and(valid_mask, ~invalid_mask)

    def score_slot_embeddings(
        self,
        query_embeddings: torch.Tensor,
        document_embeddings: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        document_mask: torch.Tensor | None = None,
        query_slot_residue_mask: torch.Tensor | None = None,
        document_slot_residue_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return slot_retrieval_scores(
            queries_embeddings=query_embeddings,
            documents_embeddings=document_embeddings,
            queries_mask=query_mask,
            documents_mask=document_mask,
            query_slot_residue_mask=query_slot_residue_mask,
            document_slot_residue_mask=document_slot_residue_mask,
            query_slot_projector=self._slot_projector(is_query=True),
            document_slot_projector=self._slot_projector(is_query=False),
            query_projector=self._slot_compatibility_projector(is_query=True),
            document_projector=self._slot_compatibility_projector(is_query=False),
            normalize_projected_slots=self.slot_normalize_projections,
        )

    def score_token_embeddings(
        self,
        query_embeddings: torch.Tensor,
        document_embeddings: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        document_mask: torch.Tensor | None = None,
        query_slot_residue_mask: torch.Tensor | None = None,
        document_slot_residue_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.scoring_architecture == "slot_retrieval":
            return self.score_slot_embeddings(
                query_embeddings=query_embeddings,
                document_embeddings=document_embeddings,
                query_mask=query_mask,
                document_mask=document_mask,
                query_slot_residue_mask=query_slot_residue_mask,
                document_slot_residue_mask=document_slot_residue_mask,
            )
        return colbert_scores(
            queries_embeddings=query_embeddings,
            documents_embeddings=document_embeddings,
            queries_mask=query_mask,
            documents_mask=document_mask,
            query_projector=self._interaction_projector(is_query=True),
            document_projector=self._interaction_projector(is_query=False),
        )

    def pairwise_token_interaction_maps(
        self,
        query_embeddings: torch.Tensor,
        document_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        return colbert_similarity_maps_pairwise(
            queries_embeddings=query_embeddings,
            documents_embeddings=document_embeddings,
            query_projector=self._interaction_projector(is_query=True),
            document_projector=self._interaction_projector(is_query=False),
        )

    def readout_contact_embeddings(
        self,
        token_embeddings: torch.Tensor,
        contact_mask: torch.Tensor,
        is_query: bool,
    ) -> torch.Tensor:
        if self.contact_oracle_readouts is None:
            raise RuntimeError(
                "contact_oracle_pma requires initialized PMA readout modules."
            )
        key = "query" if is_query else "document"
        pooled = self.contact_oracle_readouts[key](token_embeddings, contact_mask)
        if self.pooled_scorer == "bilinear_lowrank":
            if self.pooled_scorer_modules is None:
                raise RuntimeError(
                    "bilinear_lowrank scorer requires scorer projection modules."
                )
            pooled = self.pooled_scorer_modules[key](pooled)
        return pooled

    def score_pooled_vectors(
        self,
        query_vectors: torch.Tensor,
        document_vectors: torch.Tensor,
    ) -> torch.Tensor:
        if query_vectors.ndim != 2 or document_vectors.ndim != 2:
            raise ValueError(
                "Pooled vector scoring expects two 2D tensors, got "
                f"{tuple(query_vectors.shape)} and {tuple(document_vectors.shape)}."
            )
        return query_vectors @ document_vectors.T

    def _forward_document_encoder(
        self,
        input: dict[str, torch.Tensor],
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if self.document_modules is None:
            raise RuntimeError("Document encoder is not initialized.")
        output = input
        for module_name, module in self.document_modules.items():
            module_kwargs = kwargs.get(module_name, {})
            output = module(output, **module_kwargs)
        return output

    def forward(
        self,
        input: dict[str, torch.Tensor],
        is_query: bool | None = None,
        contact_readout_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        if self.encoder_sharing != "dual" or is_query is not False:
            output = super().forward(input, **kwargs)
        else:
            output = self._forward_document_encoder(input=input, **kwargs)
        if self.scoring_architecture == "slot_retrieval":
            residue_mask = self._special_token_mask(
                input_ids=output["input_ids"],
                attention_mask=output.get("attention_mask"),
                is_query=is_query is not False,
            )
            output["token_embeddings"] = (
                output["token_embeddings"]
                * residue_mask.unsqueeze(-1).to(dtype=output["token_embeddings"].dtype)
            )
            output["residue_mask"] = residue_mask
            if "slot_residue_mask" in input:
                output["slot_residue_mask"] = input["slot_residue_mask"].to(
                    device=residue_mask.device,
                ).bool()
        if getattr(self, "contact_supervision", False):
            if self.contact_heads is None:
                raise RuntimeError("Contact supervision is enabled without contact heads.")
            contact_head = (
                self.contact_heads["query"]
                if is_query is not False
                else self.contact_heads["document"]
            )
            output["contact_logits"] = contact_head(
                output["token_embeddings"]
            ).squeeze(-1)
        if contact_readout_mask is not None:
            normalized_embeddings = F.normalize(
                output["token_embeddings"],
                p=2,
                dim=-1,
            )
            output["pooled_embedding"] = self.readout_contact_embeddings(
                normalized_embeddings,
                contact_readout_mask,
                is_query=is_query is not False,
            )
        return output

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        remove_duplicate: bool = True,
    ):
        yield from super().named_parameters(
            prefix=prefix,
            recurse=recurse,
            remove_duplicate=remove_duplicate,
        )
        if (
            getattr(self, "encoder_sharing", "shared") != "dual"
            or self.document_modules is None
        ):
            pass
        else:
            document_prefix = f"{prefix}.document_encoder" if prefix else "document_encoder"
            for name, parameter in self.document_modules.named_parameters(
                prefix=document_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter
        if self.contact_heads is not None:
            contact_prefix = f"{prefix}.contact_heads" if prefix else "contact_heads"
            for name, parameter in self.contact_heads.named_parameters(
                prefix=contact_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter
        if self.contact_oracle_readouts is not None:
            readout_prefix = (
                f"{prefix}.contact_oracle_readouts"
                if prefix
                else "contact_oracle_readouts"
            )
            for name, parameter in self.contact_oracle_readouts.named_parameters(
                prefix=readout_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter
        if self.pooled_scorer_modules is not None:
            scorer_prefix = (
                f"{prefix}.pooled_scorer_modules"
                if prefix
                else "pooled_scorer_modules"
            )
            for name, parameter in self.pooled_scorer_modules.named_parameters(
                prefix=scorer_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter
        if self.interaction_scorer_modules is not None:
            scorer_prefix = (
                f"{prefix}.interaction_scorer_modules"
                if prefix
                else "interaction_scorer_modules"
            )
            for name, parameter in self.interaction_scorer_modules.named_parameters(
                prefix=scorer_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter
        if self.query_slot_projector is not None:
            slot_prefix = f"{prefix}.query_slot_projector" if prefix else "query_slot_projector"
            for name, parameter in self.query_slot_projector.named_parameters(
                prefix=slot_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter
        if self.document_slot_projector is not None:
            slot_prefix = (
                f"{prefix}.document_slot_projector"
                if prefix
                else "document_slot_projector"
            )
            for name, parameter in self.document_slot_projector.named_parameters(
                prefix=slot_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter
        if self.slot_compatibility_modules is not None:
            slot_prefix = (
                f"{prefix}.slot_compatibility_modules"
                if prefix
                else "slot_compatibility_modules"
            )
            for name, parameter in self.slot_compatibility_modules.named_parameters(
                prefix=slot_prefix,
                recurse=recurse,
                remove_duplicate=remove_duplicate,
            ):
                yield name, parameter

    def train(self, mode: bool = True):
        super().train(mode)
        if self.document_modules is not None:
            self.document_modules.train(mode)
        if self.contact_heads is not None:
            self.contact_heads.train(mode)
        if self.contact_oracle_readouts is not None:
            self.contact_oracle_readouts.train(mode)
        if self.pooled_scorer_modules is not None:
            self.pooled_scorer_modules.train(mode)
        if self.interaction_scorer_modules is not None:
            self.interaction_scorer_modules.train(mode)
        if self.query_slot_projector is not None:
            self.query_slot_projector.train(mode)
        if self.document_slot_projector is not None:
            self.document_slot_projector.train(mode)
        if self.slot_compatibility_modules is not None:
            self.slot_compatibility_modules.train(mode)
        return self

    def to(self, *args, **kwargs):
        super().to(*args, **kwargs)
        if self.document_modules is not None:
            self.document_modules.to(*args, **kwargs)
        if self.contact_heads is not None:
            self.contact_heads.to(*args, **kwargs)
        if self.contact_oracle_readouts is not None:
            self.contact_oracle_readouts.to(*args, **kwargs)
        if self.pooled_scorer_modules is not None:
            self.pooled_scorer_modules.to(*args, **kwargs)
        if self.interaction_scorer_modules is not None:
            self.interaction_scorer_modules.to(*args, **kwargs)
        if self.query_slot_projector is not None:
            self.query_slot_projector.to(*args, **kwargs)
        if self.document_slot_projector is not None:
            self.document_slot_projector.to(*args, **kwargs)
        if self.slot_compatibility_modules is not None:
            self.slot_compatibility_modules.to(*args, **kwargs)
        return self

    @staticmethod
    def insert_prefix_token(input_ids: torch.Tensor, prefix_id: int) -> torch.Tensor:
        """Inserts a prefix token at the beginning of each sequence in the input tensor."""
        prefix_tensor = torch.full(
            size=(input_ids.size(dim=0), 1),
            fill_value=prefix_id,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )

        return torch.cat(
            tensors=[input_ids[:, :1], prefix_tensor, input_ids[:, 1:]], dim=1
        )

    def encode(
        self,
        sentences: str | list[str],
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 32,
        show_progress_bar: bool = None,
        precision: Literal["float32", "int8", "uint8", "binary", "ubinary"] = "float32",
        convert_to_numpy: bool = True,
        convert_to_tensor: bool = False,
        padding: bool = False,
        device: str = None,
        normalize_embeddings: bool = True,
        is_query: bool = True,
        pool_factor: int = 1,
        protected_tokens: int = 1,
    ) -> list[torch.Tensor] | ndarray | torch.Tensor:
        """
        Computes sentence embeddings.

        Parameters
        ----------
        sentences
            The sentences to embed.
        prompt_name
            The name of the prompt to use for encoding. Must be a key in the `prompts` dictionary, which is either set in
            the constructor or loaded from the model configuration. For example, if `prompt_name` is "query" and the
            `prompts` is {"query": "query: ", ...}, then the sentence "What is the capital of France?" will be encoded as
            "query: What is the capital of France?" because the sentence is appended to the prompt. If `prompt` is also
            set, this argument is ignored. Defaults to None.
        prompt
            The prompt to use for encoding. For example, if the prompt is "query: ", then the sentence "What is the capital
            of France?" will be encoded as "query: What is the capital of France?" because the sentence is appended to the
            prompt. If `prompt` is set, `prompt_name` is ignored. Defaults to None.
        batch_size
            The batch size used for the computation. Defaults to 32.
        show_progress_bar
            Whether to output a progress bar when encoding sentences. Defaults to None.
        precision
            The precision to use for the embeddings. Can be "float32", "int8", "uint8", "binary", or "ubinary". All
            non-float32 precisions are quantized embeddings. Quantized embeddings are smaller in size and faster to compute,
            but may have lower accuracy. They are useful for reducing the size of the embeddings of a corpus for semantic
            search, among other tasks. Defaults to "float32".
        convert_to_numpy
            Whether the output should be a list of numpy vectors. If False, it is a list of PyTorch tensors. Defaults to True.
        convert_to_tensor
            Whether the output should be one large tensor. Overwrites `convert_to_numpy`. Defaults to False.
        padding
            Padding strategy to use. If True, pads all sequences to the maximum length in the batch. If False, no padding is
            applied. Defaults to False.
        device
            Which :class:`torch.device` to use for the computation. Defaults to None.
        normalize_embeddings
            Whether to normalize returned vectors to have length 1. In that case, the faster dot-product (util.dot_score)
            instead of cosine similarity can be used. Defaults to False.
        is_query
            Whether the input sentences are queries. If True, the query prefix is added to the input sentences and the
            sequence is padded; otherwise, the document prefix is added and the sequence is not padded. Defaults to True.
        pool_factor
            The factor by which to pool the document embeddings, resulting in 1/pool_factor of the original tokens. If set
            to 1, no pooling is done; if set to 2, 50% of the tokens are kept; if set to 3, 33%, and so on. Defaults to 1.
        protected_tokens
            The number of tokens at the beginning of the sequence that should not be pooled. Defaults to 1 (CLS token).

        """
        if isinstance(sentences, list):
            # If we have a list of list of sentences, we encode each list separately.
            if isinstance(sentences[0], list):
                embeddings = []

                for batch in sentences:
                    batch_embeddings = self.encode(
                        sentences=batch,
                        prompt_name=prompt_name,
                        prompt=prompt,
                        batch_size=batch_size,
                        show_progress_bar=show_progress_bar,
                        precision=precision,
                        convert_to_numpy=convert_to_numpy,
                        convert_to_tensor=convert_to_tensor,
                        padding=padding,
                        device=device,
                        normalize_embeddings=normalize_embeddings,
                        is_query=is_query,
                        pool_factor=pool_factor,
                        protected_tokens=protected_tokens,
                    )

                    batch_embeddings = (
                        torch.stack(batch_embeddings)
                        if convert_to_tensor
                        else batch_embeddings
                    )

                    embeddings.append(batch_embeddings)

                return embeddings

        if self.device.type == "hpu" and not self.is_hpu_graph_enabled:
            import habana_frameworks.torch as ht

            ht.hpu.wrap_in_hpu_graph(self, disable_tensor_cache=True)
            self.is_hpu_graph_enabled = True

        self.eval()
        if show_progress_bar is None:
            show_progress_bar = (
                logger.getEffectiveLevel() == logging.INFO
                or logger.getEffectiveLevel() == logging.DEBUG
            )

        # Convert to tensor takes precedence over convert to numpy
        if not convert_to_numpy:
            convert_to_tensor = True
        convert_to_numpy = not convert_to_tensor

        # TODO: We cannot convert to tensor/numpy for token embeddings as they are not the same size
        # if output_value != "sentence_embedding":
        # convert_to_tensor = False
        # convert_to_numpy = False

        input_was_string = False
        if isinstance(sentences, str) or not hasattr(sentences, "__len__"):
            sentences = [sentences]
            input_was_string = True

        if prompt is not None and prompt_name is not None:
            logger.warning(
                "Provide either a `prompt` or a `prompt_name`, not both. "
                "Ignoring the `prompt_name` in favor of the provided `prompt`."
            )

        elif prompt is None:
            if prompt_name is not None:
                prompt = self.prompts.get(prompt_name)
                if prompt is None:
                    raise ValueError(
                        f"Prompt name '{prompt_name}' not found in the configured prompts dictionary. "
                        f"Available keys are: {list(self.prompts.keys())!r}."
                    )
            else:
                prompt = self.prompts.get(self.default_prompt_name)

        extra_features = {}
        if prompt is not None:
            sentences = [prompt + sentence for sentence in sentences]

            # Some models require removing the prompt before pooling (e.g. Instructor, Grit).
            # Tracking the prompt length allow us to remove the prompt during pooling.
            tokenized_prompt = self.tokenize([prompt])
            if "input_ids" in tokenized_prompt:
                extra_features["prompt_length"] = (
                    tokenized_prompt["input_ids"].shape[-1] - 1
                )

        if device is None:
            device = self.device

        self.to(device)

        all_embeddings = []
        length_sorted_idx = np.argsort([-self._text_length(sen) for sen in sentences])
        sentences_sorted = [sentences[int(idx)] for idx in length_sorted_idx]

        for start_index in trange(
            0,
            len(sentences),
            batch_size,
            desc=f"Encoding queries (bs={batch_size})"
            if is_query
            else f"Encoding documents (bs={batch_size})",
            disable=not show_progress_bar,
        ):
            sentences_batch = sentences_sorted[start_index : start_index + batch_size]
            features = self.tokenize(texts=sentences_batch, is_query=is_query)

            if self.device.type == "hpu":
                if "input_ids" in features:
                    curr_tokenize_len = features["input_ids"].shape

                    additional_pad_len = (
                        2 ** math.ceil(math.log2(curr_tokenize_len[1]))
                        - curr_tokenize_len[1]
                    )

                    features["input_ids"] = torch.cat(
                        tensors=(
                            features["input_ids"],
                            torch.ones(
                                size=(curr_tokenize_len[0], additional_pad_len),
                                dtype=torch.int8,
                            ),
                        ),
                        dim=-1,
                    )

                    features["attention_mask"] = torch.cat(
                        tensors=(
                            features["attention_mask"],
                            torch.zeros(
                                size=(curr_tokenize_len[0], additional_pad_len),
                                dtype=torch.int8,
                            ),
                        ),
                        dim=-1,
                    )

                    if "token_type_ids" in features:
                        features["token_type_ids"] = torch.cat(
                            tensors=(
                                features["token_type_ids"],
                                torch.zeros(
                                    size=(curr_tokenize_len[0], additional_pad_len),
                                    dtype=torch.int8,
                                ),
                            ),
                            dim=-1,
                        )

            features = batch_to_device(batch=features, target_device=device)
            features.update(extra_features)

            with torch.no_grad():
                # TODO: add the truncate/sliding window logic here
                out_features = self.forward(input=features, is_query=is_query)
                if self.device.type == "hpu":
                    out_features = copy.deepcopy(out_features)

                if not is_query:
                    # Compute the mask for the skiplist (punctuation symbols)
                    skiplist_mask = self.skiplist_mask(
                        input_ids=features["input_ids"], skiplist=self.skiplist
                    )
                    masks = torch.logical_and(
                        input=skiplist_mask, other=out_features["attention_mask"]
                    )
                else:
                    if self.do_query_expansion:
                        # We keep all tokens in the query (no skiplist) and we do not want to prune expansion tokens in queries even if we do not attend to them in attention layers
                        masks = torch.ones_like(
                            input=out_features["input_ids"], dtype=torch.bool
                        )
                    else:
                        # We only keep the original tokens and prune padding tokens
                        masks = out_features["attention_mask"].bool()

                embeddings = []
                for (
                    token_embedding,
                    mask,
                ) in zip(out_features["token_embeddings"], masks):
                    token_embedding = (
                        torch.nn.functional.normalize(
                            input=token_embedding[mask], p=2, dim=1
                        )
                        if normalize_embeddings
                        else token_embedding[mask]
                    )
                    embeddings.append(token_embedding)

                # Pool factor must be greater than 1: keeping 1 over pool_factor tokens embeddings.
                if pool_factor > 1 and not is_query:
                    embeddings = self.pool_embeddings_hierarchical(
                        documents_embeddings=embeddings,
                        pool_factor=pool_factor,
                        protected_tokens=protected_tokens,
                    )

                # fixes for #522 and #487 to avoid oom problems on gpu with large datasets
                if convert_to_numpy:
                    embeddings = [embedding.cpu() for embedding in embeddings]

                all_embeddings.extend(embeddings)

        # Pad the embeddings to the same length. Documents can have different lengths while queries are already padded (when using query expansion, else requires padding as well).
        if padding:
            all_embeddings = torch.nn.utils.rnn.pad_sequence(
                sequences=all_embeddings, batch_first=True, padding_value=0
            )

            # Create a list of tensors.
            all_embeddings = torch.split(
                tensor=all_embeddings, split_size_or_sections=1, dim=0
            )

        all_embeddings = [all_embeddings[idx] for idx in np.argsort(length_sorted_idx)]

        if precision and precision != "float32":
            all_embeddings = quantize_embeddings(
                embeddings=all_embeddings, precision=precision
            )

        # Return a list of arrays instead of single contiguous array since documents can have different lengths.
        if convert_to_tensor:
            if not len(all_embeddings):
                return torch.tensor()

            if isinstance(all_embeddings, np.ndarray):
                all_embeddings = [
                    torch.from_numpy(ndarray=embedding) for embedding in all_embeddings
                ]

        elif convert_to_numpy:
            bloat = all_embeddings[0].dtype == torch.bfloat16
            all_embeddings = [
                embedding.float().numpy() if bloat else embedding.numpy()
                for embedding in all_embeddings
            ]

        return all_embeddings[0] if input_was_string else all_embeddings

    def pool_embeddings_hierarchical(
        self,
        documents_embeddings: list[torch.Tensor],
        pool_factor: int = 1,
        protected_tokens: int = 1,
    ) -> list[torch.Tensor]:
        """
        Pools the embeddings hierarchically by clustering and averaging them.

        Parameters
        ----------
        documents_embeddings
            A list of embeddings for each document.
        pool_factor
            Factor to determine the number of clusters. Defaults to 1.
        protected_tokens
            Number of tokens to protect from pooling at the start of each document. Defaults to 1.

        Returns
        -------
            A list of pooled embeddings for each document.
        """
        pooled_embeddings = []

        for document_embeddings in documents_embeddings:
            # Stay on CPU since scipy clustering requires CPU anyway
            document_embeddings_cpu = document_embeddings.cpu()

            # Separate protected tokens from the rest
            protected = document_embeddings_cpu[:protected_tokens]
            to_pool = document_embeddings_cpu[protected_tokens:]

            num_embeddings = len(to_pool)
            num_clusters = max(num_embeddings // pool_factor, 1)

            # Skip pooling if it wouldn't reduce anything
            if num_clusters >= num_embeddings:
                pooled_embeddings.append(document_embeddings_cpu)
                continue

            # Compute cosine similarity and convert to condensed distance matrix
            cos_sim = torch.mm(to_pool, to_pool.t()).numpy()
            dist_full = 1 - cos_sim
            # Extract upper triangle as condensed form for scipy linkage
            condensed = dist_full[np.triu_indices(num_embeddings, k=1)]

            # Hierarchical clustering
            linkage_matrix = hierarchy.linkage(condensed, method="ward")
            labels = hierarchy.fcluster(
                linkage_matrix, t=num_clusters, criterion="maxclust"
            )

            # Vectorized cluster mean via scatter_add_
            labels_tensor = torch.from_numpy(labels.astype(np.int64)) - 1  # 0-indexed
            dim = to_pool.shape[1]
            cluster_sums = torch.zeros(num_clusters, dim, dtype=to_pool.dtype)
            cluster_counts = torch.zeros(num_clusters, dtype=torch.long)

            expanded_labels = labels_tensor.unsqueeze(1).expand_as(to_pool)
            cluster_sums.scatter_add_(0, expanded_labels, to_pool)
            cluster_counts.scatter_add_(
                0, labels_tensor, torch.ones(num_embeddings, dtype=torch.long)
            )

            # fcluster may return fewer clusters than num_clusters requested,
            # leaving some rows in cluster_sums at zero. Filter those out.
            mask = cluster_counts > 0
            pooled = cluster_sums[mask] / cluster_counts[mask].unsqueeze(1)

            pooled_embeddings.append(torch.cat([protected, pooled], dim=0))

        return pooled_embeddings

    @property
    def similarity_fn_name(self) -> Literal["MaxSim"]:
        """Return the name of the similarity function used by :meth:`SentenceTransformer.similarity` and :meth:`SentenceTransformer.similarity_pairwise`.

        Returns:
            Optional[str]: The name of the similarity function. Can be None if not set, in which case it will
                default to "cosine" when first called.
        Examples
        --------
        >>> model = ColBERT("bert-base-uncased")
        >>> model.similarity_fn_name
            'MaxSim'
        """
        if self._similarity_fn_name is None:
            self.similarity_fn_name = SimilarityFunction.MAXSIM
        return self._similarity_fn_name

    @similarity_fn_name.setter
    def similarity_fn_name(self, value: Literal["MaxSim"] | SimilarityFunction) -> None:
        if isinstance(value, SimilarityFunction):
            value = value.value
        self._similarity_fn_name = value

        if value is not None:
            self._similarity = SimilarityFunction.to_similarity_fn(value)
            self._similarity_pairwise = SimilarityFunction.to_similarity_pairwise_fn(
                value
            )

    @staticmethod
    def skiplist_mask(input_ids: torch.Tensor, skiplist: list[int]) -> torch.Tensor:
        """Create a mask for the set of input_ids that are in the skiplist."""
        skiplist = torch.tensor(
            data=skiplist, dtype=torch.long, device=input_ids.device
        )

        # Create a tensor of ones with the same shape as input_ids.
        mask = torch.ones_like(input=input_ids, dtype=torch.bool)

        # Update the mask for each token in the skiplist.
        for token_id in skiplist:
            mask = torch.where(
                condition=input_ids == token_id,
                input=torch.tensor(data=0, dtype=torch.bool, device=input_ids.device),
                other=mask,
            )

        return mask

    def start_multi_process_pool(self, target_devices: list[str] = None) -> dict:
        """Starts a multi-process pool to process the encoding with several independent processes.
        This method is recommended if you want to encode on multiple GPUs or CPUs. It is advised
        to start only one process per GPU. This method works together with encode_multi_process
        and stop_multi_process_pool.

        Parameters
        ----------
        target_devices
            PyTorch target devices, e.g. ["cuda:0", "cuda:1", ...], ["npu:0", "npu:1", ...], or ["cpu", "cpu", "cpu", "cpu"].
            If target_devices is None and CUDA/NPU is available, then all available CUDA/NPU devices will be used. If target_devices is None and
            CUDA/NPU is not available, then 4 CPU devices will be used.

        Returns
        -------
            A dictionary with the target processes, an input queue, and an output queue.
        """
        return _start_multi_process_pool(model=self, target_devices=target_devices)

    def encode_multi_process(
        self,
        sentences: list[str],
        pool: dict[str, object],
        prompt_name: str | None = None,
        prompt: str | None = None,
        batch_size: int = 32,
        chunk_size: int = None,
        precision: Literal["float32", "int8", "uint8", "binary", "ubinary"] = "float32",
        normalize_embeddings: bool = True,
        padding: bool = False,
        is_query: bool = True,
        pool_factor: int = 1,
        protected_tokens: int = 1,
    ) -> list[np.ndarray]:
        """
        Encodes a list of sentences using multiple processes and GPUs via
        :meth:`SentenceTransformer.encode <sentence_transformers.SentenceTransformer.encode>`.
        The sentences are chunked into smaller packages and sent to individual processes, which encode them on different
        GPUs or CPUs. This method is only suitable for encoding large sets of sentences.

        Parameters
        ----------
        sentences
            List of sentences to encode.
        pool
            A pool of workers started with SentenceTransformer.start_multi_process_pool.
        prompt_name
            The name of the prompt to use for encoding. Must be a key in the `prompts` dictionary,
            which is either set in the constructor or loaded from the model configuration. For example if
            ``prompt_name`` is "query" and the ``prompts`` is {"query": "query: ", ...}, then the sentence "What
            is the capital of France?" will be encoded as "query: What is the capital of France?" because the sentence
            is appended to the prompt. If ``prompt`` is also set, this argument is ignored. Defaults to None.
        prompt
            The prompt to use for encoding. For example, if the prompt is "query: ", then the
            sentence "What is the capital of France?" will be encoded as "query: What is the capital of France?"
            because the sentence is appended to the prompt. If ``prompt`` is set, ``prompt_name`` is ignored. Defaults to None.
        batch_size
            Encode sentences with batch size. (default: 32)
        chunk_size
            Sentences are chunked and sent to the individual processes. If None, it determines a
            sensible size. Defaults to None.
        precision
            The precision to use for the
            embeddings. Can be "float32", "int8", "uint8", "binary", or "ubinary". All non-float32 precisions
            are quantized embeddings. Quantized embeddings are smaller in size and faster to compute, but may
            have lower accuracy. They are useful for reducing the size of the embeddings of a corpus for
            semantic search, among other tasks. Defaults to "float32".
        normalize_embeddings
            Whether to normalize returned vectors to have length 1. In that case,
            the faster dot-product (util.dot_score) instead of cosine similarity can be used. Defaults to True.
        padding
            Padding strategy to use. If True, pads all sequences to the maximum length in the batch.
        is_query
            Whether the input sentences are queries. If True, the query prefix is added to the input sentences
        pool_factor
            The factor by which to pool the document embeddings, resulting in 1/pool_factor of the original tokens.
        protected_tokens
            The number of tokens at the beginning of the sequence that should not be pooled. Defaults to 1 (CLS token).

        Examples
        --------
        >>> from pylate import models

        >>> model = models.ColBERT(
        ...     "sentence-transformers/all-MiniLM-L6-v2",
        ...     device="cpu"
        ... )

        >>> pool = model.start_multi_process_pool()
        >>> embeddings = model.encode_multi_process(
        ...     sentences=["The weather is lovely today.", "It's so sunny outside!", "He drove to the stadium."],
        ...     pool=pool,
        ...     batch_size=1,
        ...     is_query=True,
        ... )
        >>> model.stop_multi_process_pool(pool)

        >>> assert len(embeddings) == 3

        """

        if chunk_size is None:
            chunk_size = min(
                math.ceil(len(sentences) / len(pool["processes"]) / 10), 5000
            )

        logger.debug(
            f"Chunk data into {math.ceil(len(sentences) / chunk_size)} packages of size {chunk_size}"
        )

        input_queue = pool["input"]
        last_chunk_id = 0
        chunk = []

        for sentence in sentences:
            chunk.append(sentence)
            if len(chunk) >= chunk_size:
                input_queue.put(
                    [
                        last_chunk_id,
                        batch_size,
                        chunk,
                        prompt_name,
                        prompt,
                        precision,
                        normalize_embeddings,
                        padding,
                        is_query,
                        pool_factor,
                        protected_tokens,
                    ]
                )
                last_chunk_id += 1
                chunk = []

        if len(chunk) > 0:
            input_queue.put(
                [
                    last_chunk_id,
                    batch_size,
                    chunk,
                    prompt_name,
                    prompt,
                    precision,
                    normalize_embeddings,
                    padding,
                    is_query,
                    pool_factor,
                    protected_tokens,
                ]
            )
            last_chunk_id += 1

        output_queue = pool["output"]
        results_list = sorted(
            [output_queue.get() for _ in range(last_chunk_id)], key=lambda x: x[0]
        )
        return [np.concatenate(result[1]) for result in results_list]

    def tokenize(
        self,
        texts: list[str] | list[dict] | list[tuple[str, str]],
        is_query: bool = True,
        pad: bool = False,
        task: str
        | None = None,  # this is to be compatible with the new collator that supports "task". It isn't used here, only if the model is a router, but I find it cleaner than kwargs
    ) -> dict[str, torch.Tensor]:
        """
        Tokenizes the input texts.

        Args:
            texts (Union[list[str], list[dict], list[tuple[str, str]]]): A list of texts to be tokenized.
            is_query (bool): Flag to indicate if the texts are queries. Defaults to True.
            pad (bool): Flag to indicate if elements should be padded to max length. Defaults to False.

        Returns:
            dict[str, torch.Tensor]: A dictionary of tensors with the tokenized texts, including "input_ids",
                "attention_mask", and optionally "token_type_ids".
        """
        # Set max sequence length based on whether the input is a query or document
        max_length = self.query_length if is_query else self.document_length
        transformer_module = (
            self._first_module()
            if is_query or self.encoder_architecture == "shared_esm"
            else self._document_first_module()
        )
        transformer_module.max_seq_length = (
            max_length - 1
        )  # Subtract 1 for the prefix token

        # Pad queries (if query expansion) and handle padding for documents if specified
        tokenize_args = (
            {"padding": "max_length"}
            if pad or (is_query and self.do_query_expansion)
            else {}
        )

        # Tokenize the texts
        tokenized_outputs = transformer_module.tokenize(texts, **tokenize_args)

        # Determine prefix ID based on input type
        prefix_id = self.query_prefix_id if is_query else self.document_prefix_id

        # Insert prefix token and update attention mask
        tokenized_outputs["input_ids"] = self.insert_prefix_token(
            tokenized_outputs["input_ids"], prefix_id
        )
        tokenized_outputs["attention_mask"] = self.insert_prefix_token(
            tokenized_outputs["attention_mask"], 1
        )

        # Update token type IDs if they exist
        if "token_type_ids" in tokenized_outputs:
            tokenized_outputs["token_type_ids"] = self.insert_prefix_token(
                tokenized_outputs["token_type_ids"], 0
            )

        # Adjust attention mask for expansion tokens if required
        if is_query and self.attend_to_expansion_tokens:
            tokenized_outputs["attention_mask"].fill_(1)

        return tokenized_outputs

    def save(
        self,
        path: str,
        model_name: str | None = None,
        create_model_card: bool = True,
        train_datasets: list[str] | None = None,
        safe_serialization: bool = True,
    ) -> None:
        """
        Saves a model and its configuration files to a directory, so that it can be loaded
        with ``SentenceTransformer(path)`` again.

        Args:
            path (str): Path on disc where the model will be saved.
            model_name (str, optional): Optional model name.
            create_model_card (bool, optional): If True, create a README.md with basic information about this model.
            train_datasets (list[str], optional): Optional list with the names of the datasets used to train the model.
            safe_serialization (bool, optional): If True, save the model using safetensors. If False, save the model
                the traditional (but unsafe) PyTorch way.
        """
        super().save(
            path,
            model_name=model_name,
            create_model_card=create_model_card,
            train_datasets=train_datasets,
            safe_serialization=safe_serialization,
        )

        with open(os.path.join(path, "config_sentence_transformers.json"), "w") as fOut:
            config = self._model_config.copy()
            config["prompts"] = self.prompts
            config["default_prompt_name"] = self.default_prompt_name
            config["similarity_fn_name"] = self.similarity_fn_name
            config["query_prefix"] = self.query_prefix
            config["document_prefix"] = self.document_prefix
            config["query_length"] = self.query_length
            config["document_length"] = self.document_length
            config["attend_to_expansion_tokens"] = self.attend_to_expansion_tokens
            config["skiplist_words"] = self.skiplist_words
            config["do_query_expansion"] = self.do_query_expansion
            config["encoder_sharing"] = self.encoder_sharing
            config["encoder_architecture"] = self.encoder_architecture
            config["scoring_architecture"] = self.scoring_architecture
            config["pooled_scorer"] = self.pooled_scorer
            config["interaction_scorer"] = self.interaction_scorer
            config["interaction_rank"] = self.interaction_rank
            config["pma_num_seeds"] = self.pma_num_seeds
            config["pma_num_heads"] = self.pma_num_heads
            config["bilinear_rank"] = self.bilinear_rank
            config["num_query_slots"] = self.num_query_slots
            config["num_document_slots"] = self.num_document_slots
            config["slot_dim"] = self.slot_dim
            config["slot_compatibility"] = self.slot_compatibility
            config["slot_compatibility_rank"] = self.slot_compatibility_rank
            config["slot_normalize_projections"] = self.slot_normalize_projections
            config["slot_document_mask_mode"] = getattr(
                self,
                "slot_document_mask_mode",
                "none",
            )
            formatter_config = getattr(self, "phase1_formatter_config", None)
            if formatter_config is not None:
                config["formatter"] = formatter_config
                config.update(formatter_config)
            config["query_model_name_or_path"] = self.query_model_name_or_path
            config["document_model_name_or_path"] = self.document_model_name_or_path
            config["contact_supervision"] = getattr(
                self,
                "contact_supervision",
                False,
            )
            json.dump(config, fOut, indent=2)

        if self.encoder_architecture != "shared_esm":
            if self.document_modules is None:
                raise RuntimeError("Cannot save dual ColBERT without document encoder.")
            document_model = SentenceTransformer(
                modules=[module for module in self.document_modules.values()]
            )
            document_model.save(
                os.path.join(path, DOCUMENT_ENCODER_DIR_NAME),
                create_model_card=False,
                safe_serialization=safe_serialization,
            )
            torch.save(
                self.document_modules.state_dict(),
                os.path.join(path, DOCUMENT_ENCODER_STATE_NAME),
            )
        if getattr(self, "contact_supervision", False):
            if self.contact_heads is None:
                raise RuntimeError("Cannot save contact-supervised ColBERT without contact heads.")
            torch.save(
                {
                    "query_contact_head": self.contact_heads["query"].state_dict(),
                    "document_contact_head": self.contact_heads["document"].state_dict(),
                },
                os.path.join(path, CONTACT_HEAD_STATE_NAME),
            )
        if self.scoring_architecture == "contact_oracle_pma":
            if self.contact_oracle_readouts is None:
                raise RuntimeError(
                    "Cannot save contact_oracle_pma ColBERT without PMA readouts."
                )
            torch.save(
                {
                    "readouts": self.contact_oracle_readouts.state_dict(),
                    "scorer_modules": (
                        self.pooled_scorer_modules.state_dict()
                        if self.pooled_scorer_modules is not None
                        else {}
                    ),
                },
                os.path.join(path, CONTACT_ORACLE_READOUT_STATE_NAME),
            )
        if self.interaction_scorer == "bilinear_lowrank":
            if self.interaction_scorer_modules is None:
                raise RuntimeError(
                    "Cannot save bilinear_lowrank interaction scorer without modules."
                )
            torch.save(
                self.interaction_scorer_modules.state_dict(),
                os.path.join(path, INTERACTION_SCORER_STATE_NAME),
            )
        if self.scoring_architecture == "slot_retrieval":
            if (
                self.query_slot_projector is None
                or self.document_slot_projector is None
                or self.slot_compatibility_modules is None
            ):
                raise RuntimeError(
                    "Cannot save slot_retrieval ColBERT without slot modules."
                )
            torch.save(
                {
                    "query_slot_projector": self.query_slot_projector.state_dict(),
                    "document_slot_projector": self.document_slot_projector.state_dict(),
                    "compatibility_modules": self.slot_compatibility_modules.state_dict(),
                },
                os.path.join(path, SLOT_RETRIEVAL_STATE_NAME),
            )

    def _load_auto_model(
        self,
        model_name_or_path: str,
        token: bool | str | None,
        cache_folder: str | None,
        revision: str | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        model_kwargs: dict | None = None,
        tokenizer_kwargs: dict | None = None,
        config_kwargs: dict | None = None,
        has_modules: bool = False,
    ) -> list[nn.Module]:
        """Create a Transformer model from a model name or path. This module is distinct
        from SentenceTransformer as it do not set the pooling layer.

        Parameters
        ----------
        model_name_or_path
            The name or path of the pre-trained model.
        token
            The token to use for the model.
        cache_folder
            The folder to cache the model.
        revision
            The revision of the model. Defaults to None.
        trust_remote_code
            Whether to trust remote code. Defaults to False.
        local_files_only
            Whether to use only local files. Defaults to False.
        model_kwargs
            Additional keyword arguments for the model. Defaults to None.
        tokenizer_kwargs
            Additional keyword arguments for the tokenizer. Defaults to None.
        config_kwargs
            Additional keyword arguments for the config. Defaults to None.
        has_modules
            Whether the model has modules.json. Defaults to False.

        """
        # Due to a change in ST, load_sbert is now only call by default for PyLate models directly (because the class name match the config name). However, ST models needs to be called with load_sbert to load the modules, so if the model has modules, we load it with load_sbert even if the class name is not ColBERT (it is a ST model)
        if has_modules:
            model, module_kwargs = self._load_sbert_model(
                model_name_or_path=model_name_or_path,
                token=token,
                cache_folder=cache_folder,
                revision=revision,
                trust_remote_code=trust_remote_code,
                local_files_only=local_files_only,
                model_kwargs=model_kwargs,
                tokenizer_kwargs=tokenizer_kwargs,
                config_kwargs=config_kwargs,
            )
            return model

        logger.warning(
            f"No sentence-transformers model found with name {model_name_or_path}."
        )

        shared_kwargs = {
            "token": token,
            "trust_remote_code": trust_remote_code,
            "revision": revision,
            "local_files_only": local_files_only,
        }

        model_kwargs = (
            shared_kwargs if model_kwargs is None else {**shared_kwargs, **model_kwargs}
        )

        tokenizer_kwargs = (
            shared_kwargs
            if tokenizer_kwargs is None
            else {**shared_kwargs, **tokenizer_kwargs}
        )

        config_kwargs = (
            shared_kwargs
            if config_kwargs is None
            else {**shared_kwargs, **config_kwargs}
        )

        transformer_model = Transformer(
            model_name_or_path=model_name_or_path,
            cache_dir=cache_folder,
            model_args=model_kwargs,
            tokenizer_args=tokenizer_kwargs,
            config_args=config_kwargs,
        )

        self.model_card_data.set_base_model(
            model_id=model_name_or_path, revision=revision
        )

        return [transformer_model]

    def _load_sbert_model(
        self,
        model_name_or_path: str,
        token: bool | str | None,
        cache_folder: str | None,
        revision: str | None = None,
        trust_remote_code: bool = False,
        local_files_only: bool = False,
        model_kwargs: dict | None = None,
        tokenizer_kwargs: dict | None = None,
        config_kwargs: dict | None = None,
    ) -> list[nn.Module]:
        """Create a Sentence Transformer model from a model name or path."""
        modules, module_kwargs = super()._load_sbert_model(
            model_name_or_path=model_name_or_path,
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            trust_remote_code=trust_remote_code,
            local_files_only=local_files_only,
            model_kwargs=model_kwargs,
            tokenizer_kwargs=tokenizer_kwargs,
            config_kwargs=config_kwargs,
        )

        config_sentence_transformers_json_path = load_file_path(
            model_name_or_path=model_name_or_path,
            filename="config_sentence_transformers.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )

        if config_sentence_transformers_json_path is not None:
            with open(file=config_sentence_transformers_json_path) as fIn:
                self._model_config = json.load(fp=fIn)

            # Loading the query/document prefixes and query_length
            if "query_prefix" in self._model_config:
                self.query_prefix = self._model_config["query_prefix"]
            if "document_prefix" in self._model_config:
                self.document_prefix = self._model_config["document_prefix"]
            if "query_length" in self._model_config:
                self.query_length = self._model_config["query_length"]
            if "document_length" in self._model_config:
                self.document_length = self._model_config["document_length"]
            if "attend_to_expansion_tokens" in self._model_config:
                self.attend_to_expansion_tokens = self._model_config[
                    "attend_to_expansion_tokens"
                ]
            if "skiplist_words" in self._model_config:
                self.skiplist_words = self._model_config["skiplist_words"]
            if "do_query_expansion" in self._model_config:
                self.do_query_expansion = self._model_config["do_query_expansion"]
            if "encoder_architecture" in self._model_config:
                self.encoder_architecture = self._model_config["encoder_architecture"]
            if "encoder_sharing" in self._model_config:
                self.encoder_sharing = self._model_config["encoder_sharing"]
            if "query_model_name_or_path" in self._model_config:
                self.query_model_name_or_path = self._model_config[
                    "query_model_name_or_path"
                ]
            if "document_model_name_or_path" in self._model_config:
                self.document_model_name_or_path = self._model_config[
                    "document_model_name_or_path"
                ]
            if "contact_supervision" in self._model_config:
                self.contact_supervision = self._model_config["contact_supervision"]

        return [
            module
            for module in modules.values()
            if isinstance(module, Transformer)
            or isinstance(module, DenseSentenceTransformer)
        ], module_kwargs

    def _get_model_type(
        self,
        model_name_or_path: str,
        token: bool | str | None,
        cache_folder: str | None,
        revision: str | None = None,
        local_files_only: bool = False,
    ) -> str | None:
        """
        Overwrite the _get_model_type method to return the model type from the config_sentence_transformers.json file and default to "ColBERT". This is because, ST only use load_sbert_model if the model_type is equals to the class name, else it will use load_auto_model.

        Args:
            model_name_or_path (str): The name or path of the pre-trained model.
            token (Optional[Union[bool, str]]): The token to use for the model.
            cache_folder (Optional[str]): The folder to cache the model.
            revision (Optional[str], optional): The revision of the model. Defaults to None.
            local_files_only (bool, optional): Whether to use only local files. Defaults to False.

        Returns:
            Optional[str]: The model type (SentenceTransformer or SparseEncoder) if available, None otherwise.
        """
        config_sentence_transformers_json_path = load_file_path(
            model_name_or_path,
            "config_sentence_transformers.json",
            token=token,
            cache_folder=cache_folder,
            revision=revision,
            local_files_only=local_files_only,
        )

        if config_sentence_transformers_json_path is None:
            return "ColBERT"

        with open(config_sentence_transformers_json_path, encoding="utf8") as fIn:
            config = json.load(fIn)
            return config.get(
                "model_type", "ColBERT"
            )  # Default to "SentenceTransformer" if not specified
