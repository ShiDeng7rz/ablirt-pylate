from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..models import ColBERT
from ..scores import colbert_scores, pooled_scores, slot_retrieval_scores
from ..utils import all_gather, all_gather_with_gradients, get_rank, get_world_size


def extract_skiplist_mask(
    sentence_features: Iterable[dict[str, torch.Tensor]],
    skiplist: list[int],
) -> list[torch.Tensor]:
    """Extracts the attention masks from the sentence features. We apply a skiplist mask to the documents.
    We skip the first sentence feature because it is the query.

    Examples
    --------
    >>> import torch

    >>> sentence_features = [
    ...     {
    ...         "input_ids": torch.tensor([[1, 2, 3, 4]]),
    ...         "attention_mask": torch.tensor([[1, 1, 1, 1]]),
    ...     },
    ...     {
    ...         "input_ids": torch.tensor([[1, 2, 3, 4]]),
    ...         "attention_mask": torch.tensor([[1, 1, 1, 1]]),
    ...     },
    ...     {
    ...         "input_ids": torch.tensor([[1, 2, 3, 4]]),
    ...         "attention_mask": torch.tensor([[1, 1, 1, 1]]),
    ...     },
    ... ]

    >>> extract_skiplist_mask(
    ...     sentence_features=sentence_features,
    ...     skiplist=[1, 2, 3],
    ... )
    [tensor([[True, True, True, True]]), tensor([[False, False, False,  True]]), tensor([[False, False, False,  True]])]

    """
    attention_masks = [
        sentence_feature["attention_mask"] for sentence_feature in sentence_features
    ]

    skiplist_masks = [
        torch.ones_like(sentence_features[0]["input_ids"], dtype=torch.bool)
    ]

    # We skip the first sentence feature because it is the query.
    skiplist_masks.extend(
        [
            ColBERT.skiplist_mask(
                input_ids=sentence_feature["input_ids"], skiplist=skiplist
            )
            for sentence_feature in sentence_features[1:]
        ]
    )

    return [
        torch.logical_and(skiplist_mask, attention_mask)
        for skiplist_mask, attention_mask in zip(skiplist_masks, attention_masks)
    ]


INTEGER_LABEL_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}
HARD_NEGATIVE_LABEL_SENTINEL = -2
CONTACT_IGNORE_INDEX = -100
CONTACT_MAP_LABEL_MODES = {"residue_outer"}
SCORING_ARCHITECTURES = {
    "colbert",
    "pooled",
    "contact_oracle_pooled",
    "contact_oracle_pma",
    "slot_retrieval",
}


def _split_id_based_labels(
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    sentinel_mask = labels == HARD_NEGATIVE_LABEL_SENTINEL
    if not sentinel_mask.any():
        return labels, None
    sentinel_counts = sentinel_mask.sum(dim=1)
    if not torch.equal(sentinel_counts, torch.ones_like(sentinel_counts)):
        raise ValueError(
            "Id-based hard negative labels must include exactly one -2 "
            "sentinel per row."
        )
    sentinel_positions = sentinel_mask.to(torch.long).argmax(dim=1)
    if not torch.equal(
        sentinel_positions,
        torch.full_like(sentinel_positions, int(sentinel_positions[0])),
    ):
        raise ValueError(
            "Id-based hard negative labels must place the -2 sentinel in the "
            "same column for every row."
        )
    sentinel_position = int(sentinel_positions[0])
    if sentinel_position <= 1:
        raise ValueError(
            "Id-based hard negative labels must include at least one candidate "
            "positive id before the -2 sentinel."
        )
    return labels[:, :sentinel_position], labels[:, sentinel_position + 1 :]


def _build_id_based_multi_positive_mask(
    labels: torch.Tensor,
    document_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    labels, _ = _split_id_based_labels(labels)
    if labels.size(1) < 2:
        raise ValueError(
            "Id-based multi-positive labels must include one document id column "
            "and at least one candidate positive id column."
        )
    document_ids = labels[:, 0] if document_ids is None else document_ids
    candidate_ids = labels[:, 1:]
    valid_candidate_ids = candidate_ids >= 0
    return (
        (candidate_ids.unsqueeze(1) == document_ids.view(1, -1, 1))
        & valid_candidate_ids.unsqueeze(1)
    ).any(dim=2)


def _check_equal_local_batch_size(batch_size: int, device: torch.device) -> None:
    if get_world_size() == 1:
        return
    local_batch_size = torch.tensor([batch_size], device=device, dtype=torch.long)
    batch_sizes = torch.cat(all_gather(local_batch_size))
    if not torch.equal(batch_sizes, torch.full_like(batch_sizes, batch_size)):
        raise ValueError(
            "Contrastive gather_across_devices requires the same local batch "
            "size on every rank. Use DDP dataloader_drop_last=True or choose a "
            "batch size that evenly divides each rank shard."
        )


def _zero_parameter_loss(model: nn.Module, reference: torch.Tensor) -> torch.Tensor:
    unwrapped_model = model.module if hasattr(model, "module") else model
    if getattr(unwrapped_model, "encoder_sharing", "shared") != "dual":
        return reference.new_zeros(())

    zero_loss = reference.new_zeros(())
    for parameter in unwrapped_model.parameters():
        if parameter.requires_grad and parameter.numel() > 0:
            zero_loss = zero_loss + parameter.reshape(-1)[0].to(reference.dtype) * 0.0
    return zero_loss


def _contact_or_fallback_mask(
    sentence_feature: dict[str, Tensor],
    fallback_mask: torch.Tensor,
) -> torch.Tensor:
    contact_labels = sentence_feature.get("contact_labels")
    if contact_labels is None:
        raise ValueError(
            "Contact oracle scoring requires contact_labels in each query and "
            "document feature."
        )
    contact_labels = contact_labels.to(device=fallback_mask.device)
    if contact_labels.shape != fallback_mask.shape:
        raise ValueError(
            "Contact oracle labels must match token masks, got "
            f"{tuple(contact_labels.shape)} and {tuple(fallback_mask.shape)}."
        )
    fallback_mask = fallback_mask.bool()
    contact_mask = torch.logical_and(contact_labels == 1, fallback_mask)
    empty_rows = ~contact_mask.any(dim=1)
    if empty_rows.any():
        contact_mask[empty_rows] = fallback_mask[empty_rows]
    return contact_mask


def _sampled_contact_map_loss(
    interaction_maps: torch.Tensor,
    query_contact_labels: torch.Tensor,
    document_contact_labels: torch.Tensor,
    query_mask: torch.Tensor,
    document_mask: torch.Tensor,
    negative_ratio: int,
) -> torch.Tensor | None:
    query_contact_labels = query_contact_labels.to(device=interaction_maps.device)
    document_contact_labels = document_contact_labels.to(device=interaction_maps.device)
    query_valid = torch.logical_and(
        query_contact_labels != CONTACT_IGNORE_INDEX,
        query_mask.to(device=interaction_maps.device).bool(),
    )
    document_valid = torch.logical_and(
        document_contact_labels != CONTACT_IGNORE_INDEX,
        document_mask.to(device=interaction_maps.device).bool(),
    )
    query_contact = torch.logical_and(query_contact_labels == 1, query_valid)
    document_contact = torch.logical_and(document_contact_labels == 1, document_valid)
    contact_losses = []
    for row_index in range(interaction_maps.size(0)):
        valid_pairs = torch.logical_and(
            query_valid[row_index].unsqueeze(1),
            document_valid[row_index].unsqueeze(0),
        )
        positive_pairs = torch.logical_and(
            query_contact[row_index].unsqueeze(1),
            document_contact[row_index].unsqueeze(0),
        )
        positive_pairs = torch.logical_and(positive_pairs, valid_pairs)
        negative_pairs = torch.logical_and(valid_pairs, ~positive_pairs)
        if not positive_pairs.any() or not negative_pairs.any():
            continue
        positive_logits = interaction_maps[row_index][positive_pairs]
        negative_logits = interaction_maps[row_index][negative_pairs]
        if negative_ratio > 0:
            negative_count = min(
                negative_logits.numel(),
                int(positive_logits.numel() * negative_ratio),
            )
            if negative_count <= 0:
                continue
            permutation = torch.randperm(
                negative_logits.numel(),
                device=negative_logits.device,
            )[:negative_count]
            negative_logits = negative_logits[permutation]
        logits = torch.cat([positive_logits, negative_logits])
        targets = torch.cat(
            [
                torch.ones_like(positive_logits),
                torch.zeros_like(negative_logits),
            ]
        )
        contact_losses.append(F.binary_cross_entropy_with_logits(logits, targets))
    if not contact_losses:
        return None
    return torch.stack(contact_losses).mean()


def _slot_attention_coverage_loss(
    slot_attention: torch.Tensor,
    contact_labels: torch.Tensor,
    residue_mask: torch.Tensor,
) -> torch.Tensor | None:
    contact_labels = contact_labels.to(device=slot_attention.device)
    residue_mask = residue_mask.to(device=slot_attention.device).bool()
    if contact_labels.shape != residue_mask.shape:
        raise ValueError(
            "Slot residue labels must match residue mask shape, got "
            f"{tuple(contact_labels.shape)} and {tuple(residue_mask.shape)}."
        )
    valid_labels = torch.logical_and(
        contact_labels != CONTACT_IGNORE_INDEX,
        residue_mask,
    )
    if not valid_labels.any():
        return None
    coverage = 1.0 - torch.prod(
        (1.0 - slot_attention.clamp(min=0.0, max=1.0)).clamp(min=1e-6),
        dim=1,
    )
    targets = contact_labels[valid_labels].to(dtype=coverage.dtype)
    predictions = coverage[valid_labels].clamp(min=1e-6, max=1.0 - 1e-6)
    positive_count = targets.sum()
    negative_count = targets.numel() - positive_count
    if positive_count > 0 and negative_count > 0:
        pos_weight = negative_count / positive_count
        return F.binary_cross_entropy(
            predictions,
            targets,
            weight=torch.where(
                targets > 0,
                pos_weight.expand_as(targets),
                torch.ones_like(targets),
            ),
        )
    return F.binary_cross_entropy(predictions, targets)


def _slot_diversity_loss(slots: torch.Tensor) -> torch.Tensor:
    if slots.size(1) <= 1:
        return slots.new_zeros(())
    normalized = F.normalize(slots, p=2, dim=-1)
    similarity = torch.matmul(normalized, normalized.transpose(1, 2))
    eye = torch.eye(
        slots.size(1),
        device=slots.device,
        dtype=torch.bool,
    ).unsqueeze(0)
    off_diagonal = similarity.masked_select(~eye)
    if off_diagonal.numel() == 0:
        return slots.new_zeros(())
    return off_diagonal.pow(2).mean()


class Contrastive(nn.Module):
    """
    Contrastive loss. Expects as input two texts and a label of either 0 or 1. If the label == 1, then the distance between the
    two embeddings is reduced. If the label == 0, then the distance between the embeddings is increased.

    Parameters
    ----------
    model
        ColBERT model.
    score_metric
        ColBERT scoring function. Defaults to colbert_scores.
    size_average
        Average by the size of the mini-batch.
    gather_across_devices
        Whether to gather the embeddings across devices to have more in batch negatives. We recommend making sure the sampling across GPUs use the same dataset in case of multi-dataset training to make sure the negatives are plausible.
    gather_loss_scale
        How to scale the loss when gathering across devices. Defaults to "world_size" to preserve the existing behavior.

    Examples
    --------
    >>> from pylate import models, losses

    >>> model = models.ColBERT(
    ...     model_name_or_path="sentence-transformers/all-MiniLM-L6-v2", device="cpu"
    ... )

    >>> loss = losses.Contrastive(model=model)

    >>> anchor = model.tokenize([
    ...     "fruits are healthy.",
    ... ], is_query=True)

    >>> positive = model.tokenize([
    ...     "fruits are good for health.",
    ... ], is_query=False)

    >>> negative = model.tokenize([
    ...     "fruits are bad for health.",
    ... ], is_query=False)

    >>> sentence_features = [anchor, positive, negative]

    >>> loss = loss(sentence_features=sentence_features)
    >>> assert isinstance(loss.item(), float)

    """

    def __init__(
        self,
        model: ColBERT,
        score_metric=colbert_scores,
        size_average: bool = True,
        gather_across_devices: bool = False,
        gather_loss_scale: str = "world_size",
        temperature: float = 1.0,
        hard_negative_loss_weight: float = 0.0,
        contact_loss_weight: float = 0.0,
        contact_map_loss_weight: float = 0.0,
        contact_map_negative_ratio: int = 5,
        contact_map_label_mode: str = "residue_outer",
        slot_epitope_loss_weight: float = 0.0,
        slot_paratope_loss_weight: float = 0.0,
        slot_diversity_loss_weight: float = 0.0,
        bidirectional_loss_weight: float = 0.0,
        scoring_architecture: str = "colbert",
    ) -> None:
        super(Contrastive, self).__init__()
        if gather_loss_scale not in {"world_size", "none"}:
            raise ValueError(
                "gather_loss_scale must be one of {'world_size', 'none'}, "
                f"got {gather_loss_scale!r}."
            )
        if hard_negative_loss_weight < 0:
            raise ValueError("hard_negative_loss_weight must be >= 0.")
        if contact_loss_weight < 0:
            raise ValueError("contact_loss_weight must be >= 0.")
        if contact_map_loss_weight < 0:
            raise ValueError("contact_map_loss_weight must be >= 0.")
        if slot_epitope_loss_weight < 0:
            raise ValueError("slot_epitope_loss_weight must be >= 0.")
        if slot_paratope_loss_weight < 0:
            raise ValueError("slot_paratope_loss_weight must be >= 0.")
        if slot_diversity_loss_weight < 0:
            raise ValueError("slot_diversity_loss_weight must be >= 0.")
        if bidirectional_loss_weight < 0:
            raise ValueError("bidirectional_loss_weight must be >= 0.")
        if bidirectional_loss_weight > 0.0 and gather_across_devices:
            raise ValueError(
                "bidirectional_loss_weight > 0 is not supported with "
                "gather_across_devices=True in this step."
            )
        if contact_map_negative_ratio < 0:
            raise ValueError("contact_map_negative_ratio must be >= 0.")
        if contact_map_label_mode not in CONTACT_MAP_LABEL_MODES:
            raise ValueError(
                "contact_map_label_mode must be one of "
                f"{sorted(CONTACT_MAP_LABEL_MODES)}, got {contact_map_label_mode!r}."
            )
        if scoring_architecture not in SCORING_ARCHITECTURES:
            raise ValueError(
                "scoring_architecture must be one of "
                f"{sorted(SCORING_ARCHITECTURES)}, got {scoring_architecture!r}."
            )
        if (
            scoring_architecture in {"pooled", "contact_oracle_pooled", "contact_oracle_pma"}
            and score_metric is colbert_scores
        ):
            score_metric = pooled_scores
        if scoring_architecture == "slot_retrieval" and score_metric is colbert_scores:
            score_metric = slot_retrieval_scores
        self.score_metric = score_metric
        self.model = model
        self.size_average = size_average
        self.gather_across_devices = gather_across_devices
        self.gather_loss_scale = gather_loss_scale
        self.temperature = temperature
        self.hard_negative_loss_weight = hard_negative_loss_weight
        self.contact_loss_weight = contact_loss_weight
        self.contact_map_loss_weight = contact_map_loss_weight
        self.contact_map_negative_ratio = contact_map_negative_ratio
        self.contact_map_label_mode = contact_map_label_mode
        self.slot_epitope_loss_weight = slot_epitope_loss_weight
        self.slot_paratope_loss_weight = slot_paratope_loss_weight
        self.slot_diversity_loss_weight = slot_diversity_loss_weight
        self.bidirectional_loss_weight = bidirectional_loss_weight
        self.scoring_architecture = scoring_architecture

    def _contrastive_loss_from_scores(
        self,
        scores: torch.Tensor,
        diagonal_labels: torch.Tensor,
        target_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if target_mask is None:
            return F.cross_entropy(
                input=scores,
                target=diagonal_labels,
                reduction="mean" if self.size_average else "sum",
            )
        if target_mask.shape != scores.shape:
            raise ValueError(
                "Multi-positive contrastive labels must have shape "
                f"{tuple(scores.shape)}, got {tuple(target_mask.shape)}."
            )
        if not target_mask.any(dim=1).all():
            raise ValueError(
                "Each row in multi-positive contrastive labels must contain "
                "at least one positive."
            )
        log_probs = F.log_softmax(scores, dim=1)
        positive_log_probs = log_probs.masked_fill(
            ~target_mask,
            torch.finfo(log_probs.dtype).min,
        ).logsumexp(dim=1)
        return (
            -positive_log_probs.mean()
            if self.size_average
            else -positive_log_probs.sum()
        )

    def forward(
        self,
        sentence_features: Iterable[dict[str, Tensor]],
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the Constrastive loss.

        Parameters
        ----------
        sentence_features
            List of tokenized sentences. The first sentence is the anchor and the rest are the positive and negative examples.
        labels
            The labels for the contrastive loss. Not used in this implementation, but kept for compatibility with Trainer.

        """
        # handle the model being wrapped in (D)DP and so require to access module first
        unwrapped_model = self.model.module if hasattr(self.model, "module") else self.model
        skiplist = unwrapped_model.skiplist
        do_query_expansion = unwrapped_model.do_query_expansion
        masks = extract_skiplist_mask(
            sentence_features=sentence_features, skiplist=skiplist
        )
        contact_oracle_scoring = self.scoring_architecture in {
            "contact_oracle_pooled",
            "contact_oracle_pma",
        }
        if contact_oracle_scoring:
            if len(sentence_features) != 2:
                raise ValueError(
                    f"{self.scoring_architecture} currently supports exactly one query "
                    "and one positive document group."
                )
            masks = [
                _contact_or_fallback_mask(sentence_feature, mask)
                for sentence_feature, mask in zip(sentence_features, masks)
            ]
        if self.scoring_architecture == "contact_oracle_pma" and self.gather_across_devices:
            raise ValueError(
                "contact_oracle_pma does not support gather_across_devices in this step."
            )
        if self.scoring_architecture == "slot_retrieval" and self.gather_across_devices:
            raise ValueError(
                "slot_retrieval does not support gather_across_devices in this step."
            )

        model_outputs = []
        for feature_index, sentence_feature in enumerate(sentence_features):
            forward_kwargs = {"is_query": feature_index == 0}
            if self.scoring_architecture == "contact_oracle_pma":
                forward_kwargs["contact_readout_mask"] = masks[feature_index]
            model_outputs.append(self.model(sentence_feature, **forward_kwargs))

        embeddings = [
            torch.nn.functional.normalize(
                model_output["token_embeddings"],
                p=2,
                dim=-1,
            )
            for model_output in model_outputs
        ]
        batch_size = embeddings[0].size(0)
        target_mask = None
        multi_positive_labels = None
        hard_negative_label_ids = None
        if labels is not None and labels.ndim == 2:
            labels = labels.to(device=embeddings[0].device)
            if labels.dtype == torch.bool:
                if self.gather_across_devices:
                    raise ValueError(
                        "2D bool multi-positive labels are not supported with "
                        "gather_across_devices=True. Use id-based integer labels."
                    )
                target_mask = labels
            elif labels.dtype in INTEGER_LABEL_DTYPES:
                multi_positive_labels, hard_negative_label_ids = _split_id_based_labels(
                    labels
                )
                if hard_negative_label_ids is not None and self.gather_across_devices:
                    raise ValueError(
                        "Hard negative labels are not supported with "
                        "gather_across_devices=True in this step."
                    )
                if hard_negative_label_ids is None and len(embeddings) != 2:
                    raise ValueError(
                        "Id-based multi-positive labels without hard negatives "
                        "support exactly one document group."
                    )
                if not self.gather_across_devices:
                    target_mask = _build_id_based_multi_positive_mask(
                        labels=multi_positive_labels
                    )
            else:
                raise ValueError(
                    "Multi-positive contrastive labels must be a 2D bool or "
                    f"integer tensor, got {labels.dtype}."
                )

        # create corresponding labels
        diagonal_labels = torch.arange(0, batch_size, device=embeddings[0].device)
        # Possibly gather the embeddings across devices to have more in-batch negatives.
        if self.gather_across_devices:
            _check_equal_local_batch_size(
                batch_size=batch_size,
                device=embeddings[0].device,
            )
            # Note that we only gather the documents embeddings and not the queries embeddings (embeddings[0]), but are keeping gradients. This is to lower the memory usage, see https://github.com/mlfoundations/open_clip/issues/616
            embeddings = [
                embeddings[0],
                *[
                    torch.cat(all_gather_with_gradients(embedding))
                    for embedding in embeddings[1:]
                ],
            ]
            # Masks [0] is the anchor mask so we do not need to gather it (even though we are not using it for now anyways)
            # Also, we do gather without gradients for the masks as we do not backpropagate through them
            masks = [
                masks[0],
                *[torch.cat(all_gather(mask)) for mask in masks[1:]],
            ]
            rank = get_rank()
            # Adjust the labels to match the gathered embeddings positions
            diagonal_labels = diagonal_labels + rank * batch_size
            if multi_positive_labels is not None:
                document_ids = torch.cat(
                    all_gather(multi_positive_labels[:, 0].contiguous())
                )
                target_mask = _build_id_based_multi_positive_mask(
                    labels=multi_positive_labels,
                    document_ids=document_ids,
                )
        # Note: the queries mask is not used, if added, take care that the expansion tokens are not masked from scoring (because they might be masked during encoding).
        # We might not need to compute the mask for queries but I let the logic there for now
        contrastive_embeddings = embeddings[1:]
        contrastive_masks = masks[1:]
        if hard_negative_label_ids is not None:
            if self.scoring_architecture == "contact_oracle_pma":
                raise ValueError(
                    "contact_oracle_pma does not support hard negative training "
                    "in this step."
                )
            if len(embeddings) < 3:
                raise ValueError(
                    "Hard negative labels require at least one hard negative "
                    "document group."
                )
            expected_hard_negative_groups = hard_negative_label_ids.size(1)
            actual_hard_negative_groups = len(embeddings) - 2
            if expected_hard_negative_groups != actual_hard_negative_groups:
                raise ValueError(
                    "Hard negative label columns must match hard negative "
                    f"document groups: expected {expected_hard_negative_groups}, "
                    f"got {actual_hard_negative_groups}."
                )
            contrastive_embeddings = embeddings[1:2]
            contrastive_masks = masks[1:2]

        if self.scoring_architecture == "contact_oracle_pma":
            query_vectors = model_outputs[0].get("pooled_embedding")
            if query_vectors is None:
                raise RuntimeError("contact_oracle_pma forward did not return pooled_embedding.")
            scores = torch.cat(
                [
                    unwrapped_model.score_pooled_vectors(
                        query_vectors,
                        document_output["pooled_embedding"],
                    )
                    for document_output in model_outputs[1:]
                ],
                dim=1,
            )
        else:
            def score_token_embeddings(
                query_embeddings,
                document_embeddings,
                query_mask,
                document_mask,
                query_slot_residue_mask=None,
                document_slot_residue_mask=None,
            ):
                if self.scoring_architecture in {"colbert", "slot_retrieval"}:
                    return unwrapped_model.score_token_embeddings(
                        query_embeddings=query_embeddings,
                        document_embeddings=document_embeddings,
                        query_mask=query_mask,
                        document_mask=document_mask,
                        query_slot_residue_mask=query_slot_residue_mask,
                        document_slot_residue_mask=document_slot_residue_mask,
                    )
                return self.score_metric(
                    query_embeddings,
                    document_embeddings,
                    queries_mask=query_mask,
                    documents_mask=document_mask,
                )

            scores = torch.cat(
                [
                    score_token_embeddings(
                        query_embeddings=embeddings[0],
                        document_embeddings=group_embeddings,
                        query_mask=masks[0] if not do_query_expansion else None,
                        document_mask=documents_masks,
                        query_slot_residue_mask=model_outputs[0].get(
                            "slot_residue_mask",
                        ),
                        document_slot_residue_mask=model_outputs[group_index + 1].get(
                            "slot_residue_mask",
                        ),
                    )
                    for group_index, (group_embeddings, documents_masks) in enumerate(
                        zip(
                            contrastive_embeddings,
                            contrastive_masks,
                        )
                    )
                ],
                dim=1,
            )

        scores = scores / self.temperature
        loss = self._contrastive_loss_from_scores(
            scores=scores,
            diagonal_labels=diagonal_labels,
            target_mask=target_mask,
        )
        if self.bidirectional_loss_weight > 0.0:
            reverse_scores = scores.transpose(0, 1)
            reverse_target_mask = (
                target_mask.transpose(0, 1) if target_mask is not None else None
            )
            reverse_loss = self._contrastive_loss_from_scores(
                scores=reverse_scores,
                diagonal_labels=diagonal_labels,
                target_mask=reverse_target_mask,
            )
            loss = loss + self.bidirectional_loss_weight * reverse_loss

        if (
            hard_negative_label_ids is not None
            and self.hard_negative_loss_weight > 0.0
        ):
            valid_pair_losses = []
            positive_scores = scores.diagonal()
            slot_document_mask_mode = getattr(
                unwrapped_model,
                "slot_document_mask_mode",
                "none",
            )
            if (
                self.scoring_architecture == "slot_retrieval"
                and slot_document_mask_mode != "none"
                and model_outputs[1].get("slot_residue_mask") is None
            ):
                raise ValueError(
                    "slot_retrieval hard negative training requires the positive "
                    "document group to carry slot_residue_mask when "
                    f"slot_document_mask_mode={slot_document_mask_mode!r}."
                )
            for hard_negative_index, (hard_embeddings, hard_mask) in enumerate(
                zip(embeddings[2:], masks[2:])
            ):
                valid_hard_negatives = hard_negative_label_ids[:, hard_negative_index] >= 0
                if not valid_hard_negatives.any():
                    continue
                hard_negative_slot_residue_mask = None
                if self.scoring_architecture == "slot_retrieval":
                    hard_negative_slot_residue_mask = model_outputs[
                        hard_negative_index + 2
                    ].get("slot_residue_mask")
                    if (
                        slot_document_mask_mode != "none"
                        and hard_negative_slot_residue_mask is None
                    ):
                        raise ValueError(
                            "slot_retrieval hard negative scoring requires each "
                            "hard negative document group to carry its own "
                            "slot_residue_mask when "
                            f"slot_document_mask_mode={slot_document_mask_mode!r}. "
                            f"Missing mask for hard_negative_{hard_negative_index}."
                        )
                hard_negative_scores = score_token_embeddings(
                    query_embeddings=embeddings[0],
                    document_embeddings=hard_embeddings,
                    query_mask=masks[0] if not do_query_expansion else None,
                    document_mask=hard_mask,
                    query_slot_residue_mask=(
                        model_outputs[0].get("slot_residue_mask")
                        if self.scoring_architecture == "slot_retrieval"
                        else None
                    ),
                    document_slot_residue_mask=hard_negative_slot_residue_mask,
                ).diagonal()
                hard_negative_scores = hard_negative_scores / self.temperature
                pair_losses = F.softplus(
                    -(positive_scores - hard_negative_scores)
                )
                valid_pair_losses.append(pair_losses[valid_hard_negatives])

            if valid_pair_losses:
                hard_negative_loss = torch.cat(valid_pair_losses).mean()
                loss = loss + self.hard_negative_loss_weight * hard_negative_loss

        slot_auxiliary_requested = (
            self.slot_epitope_loss_weight > 0.0
            or self.slot_paratope_loss_weight > 0.0
            or self.slot_diversity_loss_weight > 0.0
        )
        if slot_auxiliary_requested:
            if self.scoring_architecture != "slot_retrieval":
                raise ValueError(
                    "Slot auxiliary losses require scoring_architecture='slot_retrieval'."
                )
            if len(embeddings) < 2:
                raise ValueError(
                    "Slot auxiliary losses require at least one query and one "
                    "positive document group."
                )
            query_residue_mask = model_outputs[0].get("residue_mask")
            document_residue_mask = model_outputs[1].get("residue_mask")
            if query_residue_mask is None or document_residue_mask is None:
                raise RuntimeError(
                    "slot_retrieval forward did not return residue masks."
                )
            query_slots, query_attention = unwrapped_model.query_slot_projector(
                embeddings[0],
                query_residue_mask,
                slot_residue_mask=model_outputs[0].get("slot_residue_mask"),
            )
            document_slots, document_attention = unwrapped_model.document_slot_projector(
                embeddings[1],
                document_residue_mask,
                slot_residue_mask=model_outputs[1].get("slot_residue_mask"),
            )
            if self.slot_epitope_loss_weight > 0.0:
                query_contact_labels = sentence_features[0].get("contact_labels")
                if query_contact_labels is not None:
                    epitope_loss = _slot_attention_coverage_loss(
                        slot_attention=query_attention,
                        contact_labels=query_contact_labels,
                        residue_mask=query_residue_mask,
                    )
                    if epitope_loss is not None:
                        loss = loss + self.slot_epitope_loss_weight * epitope_loss
            if self.slot_paratope_loss_weight > 0.0:
                document_contact_labels = sentence_features[1].get("contact_labels")
                if document_contact_labels is not None:
                    paratope_loss = _slot_attention_coverage_loss(
                        slot_attention=document_attention,
                        contact_labels=document_contact_labels,
                        residue_mask=document_residue_mask,
                    )
                    if paratope_loss is not None:
                        loss = loss + self.slot_paratope_loss_weight * paratope_loss
            if self.slot_diversity_loss_weight > 0.0:
                diversity_loss = _slot_diversity_loss(query_slots)
                diversity_loss = diversity_loss + _slot_diversity_loss(document_slots)
                loss = loss + self.slot_diversity_loss_weight * diversity_loss

        if self.contact_map_loss_weight > 0.0:
            if self.scoring_architecture != "colbert":
                raise ValueError(
                    "Contact-map auxiliary loss is only supported with "
                    "scoring_architecture='colbert'."
                )
            if self.gather_across_devices:
                raise ValueError(
                    "Contact-map auxiliary loss does not support "
                    "gather_across_devices in this step."
                )
            if hard_negative_label_ids is not None:
                raise ValueError(
                    "Contact-map auxiliary loss does not support hard negatives "
                    "in this step."
                )
            if len(embeddings) != 2:
                raise ValueError(
                    "Contact-map auxiliary loss supports exactly one query and "
                    "one positive document group."
                )
            query_contact_labels = sentence_features[0].get("contact_labels")
            document_contact_labels = sentence_features[1].get("contact_labels")
            if (
                query_contact_labels is not None
                and document_contact_labels is not None
            ):
                if query_contact_labels.shape != masks[0].shape:
                    raise ValueError(
                        "Query contact labels must match query token mask shape, "
                        f"got {tuple(query_contact_labels.shape)} and "
                        f"{tuple(masks[0].shape)}."
                    )
                if document_contact_labels.shape != masks[1].shape:
                    raise ValueError(
                        "Document contact labels must match document token mask shape, "
                        f"got {tuple(document_contact_labels.shape)} and "
                        f"{tuple(masks[1].shape)}."
                    )
                interaction_maps = unwrapped_model.pairwise_token_interaction_maps(
                    embeddings[0],
                    embeddings[1],
                )
                contact_map_loss = _sampled_contact_map_loss(
                    interaction_maps=interaction_maps,
                    query_contact_labels=query_contact_labels,
                    document_contact_labels=document_contact_labels,
                    query_mask=masks[0],
                    document_mask=masks[1],
                    negative_ratio=self.contact_map_negative_ratio,
                )
                if contact_map_loss is not None:
                    loss = loss + self.contact_map_loss_weight * contact_map_loss

        if self.contact_loss_weight > 0.0:
            contact_losses = []
            for model_output, sentence_feature in zip(
                model_outputs[:2],
                sentence_features[:2],
            ):
                contact_labels = model_output.get(
                    "contact_labels",
                    sentence_feature.get("contact_labels"),
                )
                if contact_labels is None:
                    continue
                if "contact_logits" not in model_output:
                    raise ValueError(
                        "Contact labels were provided, but the ColBERT model did "
                        "not return contact_logits. Enable contact_supervision."
                    )
                contact_logits = model_output["contact_logits"]
                contact_labels = contact_labels.to(device=contact_logits.device)
                if contact_logits.shape != contact_labels.shape:
                    raise ValueError(
                        "Contact logits and labels must have the same shape, got "
                        f"{tuple(contact_logits.shape)} and "
                        f"{tuple(contact_labels.shape)}."
                    )
                valid_labels = contact_labels != CONTACT_IGNORE_INDEX
                if not valid_labels.any():
                    continue
                valid_targets = contact_labels[valid_labels].to(
                    dtype=contact_logits.dtype
                )
                valid_logits = contact_logits[valid_labels]
                positive_count = valid_targets.sum()
                negative_count = valid_targets.numel() - positive_count
                if positive_count > 0 and negative_count > 0:
                    pos_weight = negative_count / positive_count
                    contact_losses.append(
                        F.binary_cross_entropy_with_logits(
                            valid_logits,
                            valid_targets,
                            pos_weight=pos_weight,
                        )
                    )
                else:
                    contact_losses.append(
                        F.binary_cross_entropy_with_logits(
                            valid_logits,
                            valid_targets,
                        )
                    )
            if contact_losses:
                loss = loss + self.contact_loss_weight * torch.stack(contact_losses).mean()

        # Preserve the historical gathered-loss scaling unless explicitly disabled.
        if (
            self.gather_across_devices
            and self.gather_loss_scale == "world_size"
        ):
            loss *= get_world_size()
        loss = loss + _zero_parameter_loss(self.model, loss)
        return loss
