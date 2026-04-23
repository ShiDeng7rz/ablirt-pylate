from __future__ import annotations

import argparse
import json
import logging
import math
import re
from pathlib import Path
from typing import Any

from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    SequenceFormatter,
    SequenceFormatterConfig,
    TableManager,
)

logger = logging.getLogger(__name__)
DEFAULT_METRICS_K = [1, 5, 10]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Phase I antibody retrieval-only ColBERT baseline.",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        required=True,
        help="Trained local model directory or a base checkpoint name to evaluate.",
    )
    parser.add_argument(
        "--query-model-name-or-path",
        type=str,
        default=None,
        help="Optional query/antigen tower checkpoint override.",
    )
    parser.add_argument(
        "--document-model-name-or-path",
        type=str,
        default=None,
        help="Optional document/antibody tower checkpoint override.",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=None,
        help="Strict deduplicated benchmark directory. Falls back to run config or default benchmark.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Which split to evaluate.",
    )
    parser.add_argument(
        "--corpus-scope",
        type=str,
        default="split",
        choices=["split", "global"],
        help="Document gallery scope for evaluation.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device. Defaults to auto.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only load checkpoints from local disk.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow Hugging Face remote code when loading the encoder.",
    )
    parser.add_argument(
        "--token-mode",
        type=str,
        default=None,
        choices=["plain", "space"],
        help="Sequence formatting mode. Falls back to the saved run config when omitted.",
    )
    parser.add_argument(
        "--antigen-token-mode",
        type=str,
        default=None,
        choices=["plain", "space"],
        help="Optional antigen-specific formatting mode. Falls back to run config.",
    )
    parser.add_argument(
        "--antibody-token-mode",
        type=str,
        default=None,
        choices=["plain", "space"],
        help="Optional antibody-specific formatting mode. Falls back to run config.",
    )
    parser.add_argument(
        "--antigen-prefix",
        type=str,
        default=None,
        help="Optional antigen prefix. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--heavy-prefix",
        type=str,
        default=None,
        help="Optional heavy-chain prefix. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--light-prefix",
        type=str,
        default=None,
        help="Optional light-chain prefix. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--chain-separator",
        type=str,
        default=None,
        help="Separator inserted between heavy and light chains. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--query-prefix",
        type=str,
        default=None,
        help="ColBERT query prefix. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--document-prefix",
        type=str,
        default=None,
        help="ColBERT document prefix. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--query-length",
        type=int,
        default=None,
        help="Query token length. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--document-length",
        type=int,
        default=None,
        help="Document token length. Falls back to run config when omitted.",
    )
    parser.add_argument(
        "--do-query-expansion",
        action="store_true",
        help="Enable ColBERT query expansion. When omitted, falls back to the saved run config.",
    )
    parser.add_argument(
        "--encoder-sharing",
        type=str,
        default=None,
        choices=["shared", "dual"],
        help="Whether the checkpoint uses shared or dual encoders. Falls back to run config/checkpoint config when omitted.",
    )
    parser.add_argument(
        "--encoder-architecture",
        type=str,
        default=None,
        choices=["shared_esm", "dual_esm", "esm_igbert"],
        help="Encoder tower architecture. Falls back to run/checkpoint config.",
    )
    parser.add_argument(
        "--scoring-architecture",
        type=str,
        default=None,
        choices=[
            "colbert",
            "pooled",
            "contact_oracle_pooled",
            "contact_oracle_pma",
            "slot_retrieval",
        ],
        help=(
            "Retrieval scoring head. Falls back to run/checkpoint config; old "
            "runs default to colbert."
        ),
    )
    parser.add_argument(
        "--pooled-scorer",
        type=str,
        default=None,
        choices=["dot", "bilinear_lowrank", "bilinear_block_diag"],
        help="Dense-vector scorer. Falls back to run/checkpoint config.",
    )
    parser.add_argument(
        "--interaction-scorer",
        type=str,
        default=None,
        choices=["dot", "bilinear_lowrank"],
        help="ColBERT token interaction scorer. Falls back to run/checkpoint config.",
    )
    parser.add_argument(
        "--interaction-rank",
        type=int,
        default=None,
        help="Low-rank dimension for bilinear_lowrank interaction scorer.",
    )
    parser.add_argument(
        "--num-query-slots",
        type=int,
        default=None,
        help="Query slot count for slot_retrieval. Falls back to config.",
    )
    parser.add_argument(
        "--num-document-slots",
        type=int,
        default=None,
        help="Document slot count for slot_retrieval. Falls back to config.",
    )
    parser.add_argument(
        "--slot-dim",
        type=int,
        default=None,
        help="Slot embedding dimension for slot_retrieval. Falls back to config.",
    )
    parser.add_argument(
        "--slot-compatibility",
        type=str,
        default=None,
        choices=["bilinear_lowrank"],
        help="Compatibility scorer for slot_retrieval. Falls back to config.",
    )
    parser.add_argument(
        "--slot-compatibility-rank",
        type=int,
        default=None,
        help="Low-rank compatibility size for slot_retrieval. Falls back to config.",
    )
    parser.add_argument(
        "--slot-normalize-projections",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Normalize low-rank projected slots before slot_retrieval dot "
            "compatibility. Falls back to config; old checkpoints default to enabled."
        ),
    )
    parser.add_argument(
        "--slot-document-mask-mode",
        type=str,
        default=None,
        choices=["none", "cdr"],
        help="Document-side slot mask mode for slot_retrieval. Falls back to config.",
    )
    parser.add_argument(
        "--pma-num-seeds",
        type=int,
        default=None,
        help="PMA seed count for contact_oracle_pma. Falls back to config.",
    )
    parser.add_argument(
        "--pma-num-heads",
        type=int,
        default=None,
        help="PMA attention heads for contact_oracle_pma. Falls back to config.",
    )
    parser.add_argument(
        "--contact-context-mode",
        type=str,
        default=None,
        choices=["contact_only", "contact_or_context"],
        help="Contact readout mask mode. Falls back to config.",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=32,
        help="Batch size for query encoding.",
    )
    parser.add_argument(
        "--document-batch-size",
        type=int,
        default=16,
        help="Batch size for document encoding.",
    )
    parser.add_argument(
        "--score-document-chunk-size",
        type=int,
        default=32,
        help="How many document embeddings to score at once per query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="How many ranked documents to keep per query.",
    )
    parser.add_argument(
        "--metrics-k",
        type=str,
        default=None,
        help="Comma-separated cutoffs for retrieval metrics, e.g. 1,5,10,50. Defaults to 1,5,10.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for metrics and predictions. Defaults to a subdirectory under the local model or outputs/phase1_eval.",
    )
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Save ranked predictions to JSONL.",
    )
    return parser.parse_args()


def parse_metrics_k(metrics_k: str | None) -> list[int]:
    if metrics_k is None:
        return DEFAULT_METRICS_K
    try:
        values = [int(part.strip()) for part in metrics_k.split(",") if part.strip()]
    except ValueError as error:
        raise SystemExit("--metrics-k must be a comma-separated list of positive integers.") from error
    values = sorted(set(values))
    if not values or values[0] <= 0:
        raise SystemExit("--metrics-k must contain at least one positive integer.")
    return values


def load_run_config(model_path: Path | None) -> dict[str, Any]:
    if model_path is None:
        return {}
    config_root = model_path if model_path.is_dir() else model_path.parent
    config_path = None
    for candidate_root in [config_root, *config_root.parents]:
        candidate_path = candidate_root / "phase1_retrieval_config.json"
        if candidate_path.exists():
            config_path = candidate_path
            break
    if config_path is None:
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_checkpoint_model_config(model_path: Path | None) -> dict[str, Any]:
    if model_path is None:
        return {}
    config_root = model_path if model_path.is_dir() else model_path.parent
    config_path = config_root / "config_sentence_transformers.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_config_value(
    cli_value: Any,
    *config_dicts: dict[str, Any],
    key: str,
    default: Any,
) -> Any:
    if cli_value is not None:
        return cli_value
    for config_dict in config_dicts:
        if key in config_dict:
            return config_dict[key]
    return default


def build_formatter_from_args(
    args: argparse.Namespace,
    run_config: dict[str, Any],
    checkpoint_config: dict[str, Any] | None = None,
) -> SequenceFormatter:
    formatter_config = run_config.get("formatter", {})
    checkpoint_config = checkpoint_config or {}
    checkpoint_formatter_config = checkpoint_config.get("formatter", checkpoint_config)
    return SequenceFormatter(
        SequenceFormatterConfig(
            token_mode=get_config_value(
                args.token_mode,
                formatter_config,
                checkpoint_formatter_config,
                key="token_mode",
                default="plain",
            ),
            antigen_token_mode=get_config_value(
                args.antigen_token_mode,
                formatter_config,
                checkpoint_formatter_config,
                key="antigen_token_mode",
                default=None,
            ),
            antibody_token_mode=get_config_value(
                args.antibody_token_mode,
                formatter_config,
                checkpoint_formatter_config,
                key="antibody_token_mode",
                default=None,
            ),
            antigen_prefix=get_config_value(
                args.antigen_prefix,
                formatter_config,
                checkpoint_formatter_config,
                key="antigen_prefix",
                default="",
            ),
            heavy_prefix=get_config_value(
                args.heavy_prefix,
                formatter_config,
                checkpoint_formatter_config,
                key="heavy_prefix",
                default="",
            ),
            light_prefix=get_config_value(
                args.light_prefix,
                formatter_config,
                checkpoint_formatter_config,
                key="light_prefix",
                default="",
            ),
            chain_separator=get_config_value(
                args.chain_separator,
                formatter_config,
                checkpoint_formatter_config,
                key="chain_separator",
                default=" ",
            ),
        )
    )


def resolve_model_options(
    args: argparse.Namespace,
    run_config: dict[str, Any],
    checkpoint_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model_config = run_config.get("model", {})
    checkpoint_config = checkpoint_config or {}
    encoder_architecture = get_config_value(
        getattr(args, "encoder_architecture", None),
        model_config,
        checkpoint_config,
        key="encoder_architecture",
        default=None,
    )
    encoder_sharing = get_config_value(
        getattr(args, "encoder_sharing", None),
        model_config,
        checkpoint_config,
        key="encoder_sharing",
        default=None,
    )
    if encoder_architecture is None:
        encoder_architecture = "dual_esm" if encoder_sharing == "dual" else None
    do_query_expansion = (
        True
        if args.do_query_expansion
        else get_config_value(
            None,
            model_config,
            checkpoint_config,
            key="do_query_expansion",
            default=False,
        )
    )
    return {
        "query_model_name_or_path": get_config_value(
            getattr(args, "query_model_name_or_path", None),
            model_config,
            checkpoint_config,
            key="query_model_name_or_path",
            default=None,
        ),
        "document_model_name_or_path": get_config_value(
            getattr(args, "document_model_name_or_path", None),
            model_config,
            checkpoint_config,
            key="document_model_name_or_path",
            default=None,
        ),
        "query_prefix": get_config_value(
            args.query_prefix,
            model_config,
            checkpoint_config,
            key="query_prefix",
            default="[Q] ",
        ),
        "document_prefix": get_config_value(
            args.document_prefix,
            model_config,
            checkpoint_config,
            key="document_prefix",
            default="[D] ",
        ),
        "query_length": get_config_value(
            args.query_length,
            model_config,
            checkpoint_config,
            key="query_length",
            default=512,
        ),
        "document_length": get_config_value(
            args.document_length,
            model_config,
            checkpoint_config,
            key="document_length",
            default=512,
        ),
        "do_query_expansion": do_query_expansion,
        "encoder_sharing": encoder_sharing,
        "encoder_architecture": encoder_architecture,
        "scoring_architecture": get_config_value(
            getattr(args, "scoring_architecture", None),
            model_config,
            checkpoint_config,
            key="scoring_architecture",
            default="colbert",
        ),
        "pooled_scorer": get_config_value(
            getattr(args, "pooled_scorer", None),
            model_config,
            checkpoint_config,
            key="pooled_scorer",
            default="dot",
        ),
        "interaction_scorer": get_config_value(
            getattr(args, "interaction_scorer", None),
            model_config,
            checkpoint_config,
            key="interaction_scorer",
            default="dot",
        ),
        "interaction_rank": get_config_value(
            getattr(args, "interaction_rank", None),
            model_config,
            checkpoint_config,
            key="interaction_rank",
            default=64,
        ),
        "num_query_slots": get_config_value(
            getattr(args, "num_query_slots", None),
            model_config,
            checkpoint_config,
            key="num_query_slots",
            default=8,
        ),
        "num_document_slots": get_config_value(
            getattr(args, "num_document_slots", None),
            model_config,
            checkpoint_config,
            key="num_document_slots",
            default=8,
        ),
        "slot_dim": get_config_value(
            getattr(args, "slot_dim", None),
            model_config,
            checkpoint_config,
            key="slot_dim",
            default=128,
        ),
        "slot_compatibility": get_config_value(
            getattr(args, "slot_compatibility", None),
            model_config,
            checkpoint_config,
            key="slot_compatibility",
            default="bilinear_lowrank",
        ),
        "slot_compatibility_rank": get_config_value(
            getattr(args, "slot_compatibility_rank", None),
            model_config,
            checkpoint_config,
            key="slot_compatibility_rank",
            default=64,
        ),
        "slot_normalize_projections": get_config_value(
            getattr(args, "slot_normalize_projections", None),
            model_config,
            checkpoint_config,
            key="slot_normalize_projections",
            default=True,
        ),
        "slot_document_mask_mode": get_config_value(
            getattr(args, "slot_document_mask_mode", None),
            model_config,
            checkpoint_config,
            key="slot_document_mask_mode",
            default="none",
        ),
        "pma_num_seeds": get_config_value(
            getattr(args, "pma_num_seeds", None),
            model_config,
            checkpoint_config,
            key="pma_num_seeds",
            default=1,
        ),
        "pma_num_heads": get_config_value(
            getattr(args, "pma_num_heads", None),
            model_config,
            checkpoint_config,
            key="pma_num_heads",
            default=4,
        ),
        "contact_context_mode": get_config_value(
            getattr(args, "contact_context_mode", None),
            model_config,
            checkpoint_config,
            key="contact_context_mode",
            default="contact_only",
        ),
    }


def sanitize_path_component(text: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", text).strip("._")
    return sanitized or "model"


def resolve_model_source(model_name_or_path: str) -> tuple[str, Path | None]:
    candidate = Path(model_name_or_path).expanduser()
    if candidate.exists():
        resolved = candidate.resolve()
        return str(resolved), resolved
    return model_name_or_path, None


def resolve_benchmark_dir(
    cli_benchmark_dir: Path | None,
    run_config: dict[str, Any],
) -> Path:
    if cli_benchmark_dir is not None:
        return cli_benchmark_dir.resolve()
    config_benchmark_dir = run_config.get("benchmark_dir")
    if config_benchmark_dir:
        return Path(config_benchmark_dir).expanduser().resolve()
    return DEFAULT_BENCHMARK_DIR.resolve()


def resolve_output_dir(
    cli_output_dir: Path | None,
    local_model_path: Path | None,
    model_name_or_path: str,
    split: str,
) -> Path:
    if cli_output_dir is not None:
        return cli_output_dir.resolve()
    if local_model_path is not None:
        config_root = local_model_path if local_model_path.is_dir() else local_model_path.parent
        return (config_root / f"eval_{split}").resolve()
    return (
        Path("outputs")
        / "phase1_eval"
        / f"{sanitize_path_component(model_name_or_path)}_{split}"
    ).resolve()


def to_tensor(embedding: Any, torch_module, device: str | None):
    if isinstance(embedding, torch_module.Tensor):
        return embedding.detach().to(device=device, dtype=torch_module.float32)
    return torch_module.tensor(embedding, dtype=torch_module.float32, device=device)


def pad_embeddings(embeddings: list[Any], torch_module, device: str | None):
    tensor_embeddings = [to_tensor(embedding, torch_module, device) for embedding in embeddings]
    lengths = [embedding.shape[0] for embedding in tensor_embeddings]
    padded = torch_module.nn.utils.rnn.pad_sequence(
        tensor_embeddings,
        batch_first=True,
        padding_value=0.0,
    )
    mask = torch_module.zeros(
        (len(tensor_embeddings), padded.shape[1]),
        dtype=torch_module.bool,
        device=padded.device,
    )
    for row_index, length in enumerate(lengths):
        mask[row_index, :length] = True
    return padded, mask


def pad_slot_masks(
    slot_masks: list[Any],
    target_length: int,
    torch_module,
    device: str | None,
):
    tensor_masks = [
        mask.detach().to(device=device, dtype=torch_module.bool)
        if isinstance(mask, torch_module.Tensor)
        else torch_module.tensor(mask, dtype=torch_module.bool, device=device)
        for mask in slot_masks
    ]
    if not tensor_masks:
        return None
    num_slots = tensor_masks[0].shape[0]
    padded = torch_module.zeros(
        (len(tensor_masks), num_slots, target_length),
        dtype=torch_module.bool,
        device=tensor_masks[0].device,
    )
    for row_index, mask in enumerate(tensor_masks):
        length = min(mask.shape[-1], target_length)
        padded[row_index, :, :length] = mask[:, :length]
    return padded


def _move_batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def _get_special_ids(model: Any, is_query: bool) -> set[int]:
    if is_query or getattr(model, "encoder_architecture", "shared_esm") == "shared_esm":
        tokenizer = model.tokenizer
    else:
        tokenizer = model._document_first_module().tokenizer
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    if tokenizer.unk_token_id is not None:
        special_ids.discard(int(tokenizer.unk_token_id))
    prefix_id = model.query_prefix_id if is_query else model.document_prefix_id
    if prefix_id is not None:
        special_ids.add(int(prefix_id))
    if tokenizer.pad_token_id is not None:
        special_ids.add(int(tokenizer.pad_token_id))
    return special_ids


def _parse_contact_label_string(label_string: str) -> list[int]:
    if not label_string:
        return []
    invalid_values = set(label_string) - {"0", "1"}
    if invalid_values:
        raise ValueError(
            "Contact labels must be binary strings, got invalid values "
            f"{sorted(invalid_values)}."
        )
    return [1 if value == "1" else 0 for value in label_string]


def _residue_token_positions(
    input_ids: Any,
    attention_mask: Any,
    special_ids: set[int],
) -> list[int]:
    return [
        index
        for index, (token_id, is_attended) in enumerate(
            zip(input_ids.tolist(), attention_mask.tolist())
        )
        if is_attended and int(token_id) not in special_ids
    ]


def _build_contact_pooling_mask(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: list[str] | list[tuple[str, str]],
    is_query: bool,
    torch_module: Any,
) -> Any:
    special_ids = _get_special_ids(model=model, is_query=is_query)
    mask = torch_module.zeros_like(attention_mask, dtype=torch_module.bool)
    for row_index, label_payload in enumerate(labels):
        positions = _residue_token_positions(
            input_ids=input_ids[row_index],
            attention_mask=attention_mask[row_index],
            special_ids=special_ids,
        )
        if is_query:
            label_values = _parse_contact_label_string(label_payload)
        else:
            heavy_labels, light_labels = label_payload
            heavy_values = _parse_contact_label_string(heavy_labels)
            light_values = _parse_contact_label_string(light_labels)
            total_residue_labels = len(heavy_values) + len(light_values)
            gap = max(len(positions) - total_residue_labels, 0)
            label_values = heavy_values + [0] * gap + light_values

        has_contact = False
        for position, label_value in zip(positions, label_values[: len(positions)]):
            if label_value == 1:
                mask[row_index, position] = True
                has_contact = True
        if not has_contact:
            mask[row_index, positions] = True
    return mask


def _parse_position_span(position_text: str) -> tuple[int, int] | None:
    if not position_text:
        return None
    values = [int(value) for value in re.findall(r"\d+", position_text)]
    if len(values) < 2:
        return None
    start, end = values[0], values[1]
    if end <= start:
        return None
    return start, end


def _mark_span(length: int, span: tuple[int, int] | None) -> list[int]:
    mask = [0] * max(length, 0)
    if span is None:
        return mask
    start = max(0, min(span[0], length))
    end = max(start, min(span[1], length))
    for index in range(start, end):
        mask[index] = 1
    return mask


def _build_document_slot_residue_mask(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    antibody_rows: list[dict[str, str]],
    num_document_slots: int,
    torch_module: Any,
) -> Any:
    special_ids = _get_special_ids(model=model, is_query=False)
    masks = torch_module.zeros(
        (len(antibody_rows), num_document_slots, input_ids.shape[1]),
        dtype=torch_module.bool,
    )
    cdr_specs = [
        ("CDR_H1_pos", "heavy"),
        ("CDR_H2_pos", "heavy"),
        ("CDR_H3_pos", "heavy"),
        ("CDR_L1_pos", "light"),
        ("CDR_L2_pos", "light"),
        ("CDR_L3_pos", "light"),
    ]
    for row_index, antibody_row in enumerate(antibody_rows):
        heavy_len = len(antibody_row.get("ab_h_seq", ""))
        light_len = len(antibody_row.get("ab_l_seq", ""))
        positions = _residue_token_positions(
            input_ids=input_ids[row_index],
            attention_mask=attention_mask[row_index],
            special_ids=special_ids,
        )
        total_residue_labels = heavy_len + light_len
        gap = max(len(positions) - total_residue_labels, 0)
        for slot_index in range(num_document_slots):
            if slot_index >= len(cdr_specs):
                if positions:
                    masks[row_index, slot_index, positions] = True
                continue
            field_name, chain_name = cdr_specs[slot_index]
            span = _parse_position_span(antibody_row.get(field_name, ""))
            if chain_name == "heavy":
                label_values = (
                    _mark_span(heavy_len, span)
                    + [0] * gap
                    + [0] * light_len
                )
            else:
                label_values = (
                    [0] * heavy_len
                    + [0] * gap
                    + _mark_span(light_len, span)
                )
            for position, label_value in zip(positions, label_values):
                if label_value:
                    masks[row_index, slot_index, position] = True
    return masks


def encode_slot_retrieval(
    model: Any,
    texts: list[str],
    batch_size: int,
    is_query: bool,
    torch_module: Any,
    device: str | None,
    antibody_rows: list[dict[str, str]] | None = None,
    slot_document_mask_mode: str = "none",
    num_document_slots: int = 8,
) -> tuple[list[Any], list[Any] | None]:
    model.eval()
    target_device = device if device is not None else model.device
    embeddings = []
    slot_masks = [] if (not is_query and slot_document_mask_mode == "cdr") else None
    for start in range(0, len(texts), batch_size):
        text_batch = texts[start : start + batch_size]
        features = model.tokenize(text_batch, is_query=is_query)
        if slot_masks is not None:
            if antibody_rows is None:
                raise ValueError("CDR slot masks require antibody rows.")
            mask_batch = _build_document_slot_residue_mask(
                model=model,
                input_ids=features["input_ids"],
                attention_mask=features["attention_mask"],
                antibody_rows=antibody_rows[start : start + batch_size],
                num_document_slots=num_document_slots,
                torch_module=torch_module,
            )
            features["slot_residue_mask"] = mask_batch.to(target_device)
        features = _move_batch_to_device(features, target_device)
        out_features = model.forward(input=features, is_query=is_query)
        token_embeddings = torch_module.nn.functional.normalize(
            out_features["token_embeddings"],
            p=2,
            dim=-1,
        )
        embeddings.extend(row.detach().cpu() for row in token_embeddings)
        if slot_masks is not None:
            slot_masks.extend(
                row.detach().cpu()
                for row in out_features["slot_residue_mask"]
            )
    return embeddings, slot_masks


def encode_contact_oracle_pooled(
    model: Any,
    texts: list[str],
    labels: list[str] | list[tuple[str, str]],
    batch_size: int,
    is_query: bool,
    torch_module: Any,
    device: str | None,
    scoring_architecture: str = "contact_oracle_pooled",
) -> list[Any]:
    model.eval()
    target_device = device if device is not None else model.device
    pooled_embeddings = []
    for start in range(0, len(texts), batch_size):
        text_batch = texts[start : start + batch_size]
        label_batch = labels[start : start + batch_size]
        features = model.tokenize(text_batch, is_query=is_query)
        contact_mask = _build_contact_pooling_mask(
            model=model,
            input_ids=features["input_ids"],
            attention_mask=features["attention_mask"],
            labels=label_batch,
            is_query=is_query,
            torch_module=torch_module,
        ).to(target_device)
        features = _move_batch_to_device(features, target_device)
        forward_kwargs = {"input": features, "is_query": is_query}
        if scoring_architecture == "contact_oracle_pma":
            forward_kwargs["contact_readout_mask"] = contact_mask
        out_features = model.forward(**forward_kwargs)
        token_embeddings = torch_module.nn.functional.normalize(
            out_features["token_embeddings"],
            p=2,
            dim=-1,
        )
        if scoring_architecture == "contact_oracle_pma":
            pooled = out_features.get("pooled_embedding")
            if pooled is None:
                raise RuntimeError(
                    "contact_oracle_pma forward did not return pooled_embedding."
                )
        else:
            weights = contact_mask.to(dtype=token_embeddings.dtype).unsqueeze(-1)
            pooled = (token_embeddings * weights).sum(dim=1)
            counts = weights.sum(dim=1).clamp(min=1.0)
            pooled = torch_module.nn.functional.normalize(pooled / counts, p=2, dim=-1)
        pooled_embeddings.extend(row.detach().cpu() for row in pooled)
    return pooled_embeddings


def rank_corpus_for_query(
    query_embedding: Any,
    document_embeddings: list[Any],
    document_ids: list[str],
    top_k: int,
    score_document_chunk_size: int,
    torch_module,
    score_fn,
    device: str | None,
    document_slot_masks: list[Any] | None = None,
) -> list[dict[str, float]]:
    query_tensor, query_mask = pad_embeddings([query_embedding], torch_module, device)
    scored_documents: list[tuple[str, float]] = []
    for start in range(0, len(document_embeddings), score_document_chunk_size):
        chunk_embeddings = document_embeddings[start : start + score_document_chunk_size]
        chunk_ids = document_ids[start : start + score_document_chunk_size]
        documents_tensor, documents_mask = pad_embeddings(
            chunk_embeddings,
            torch_module,
            device,
        )
        chunk_slot_masks = None
        if document_slot_masks is not None:
            chunk_slot_masks = pad_slot_masks(
                document_slot_masks[start : start + score_document_chunk_size],
                target_length=documents_tensor.shape[1],
                torch_module=torch_module,
                device=device,
            )
        score_kwargs = {
            "queries_embeddings": query_tensor,
            "documents_embeddings": documents_tensor,
            "queries_mask": query_mask,
            "documents_mask": documents_mask,
        }
        if chunk_slot_masks is not None:
            score_kwargs["document_slot_residue_mask"] = chunk_slot_masks
        scores = score_fn(**score_kwargs)[0]
        scored_documents.extend(
            (document_id, float(score))
            for document_id, score in zip(chunk_ids, scores.detach().cpu().tolist())
        )
    scored_documents.sort(key=lambda item: item[1], reverse=True)
    return [
        {"id": document_id, "score": score}
        for document_id, score in scored_documents[:top_k]
    ]


def rank_dense_corpus_for_query(
    model: Any,
    query_embedding: Any,
    document_embeddings: list[Any],
    document_ids: list[str],
    top_k: int,
    score_document_chunk_size: int,
    torch_module,
    device: str | None,
) -> list[dict[str, float]]:
    target_device = device if device is not None else model.device
    query_tensor = to_tensor(query_embedding, torch_module, target_device).unsqueeze(0)
    scored_documents: list[tuple[str, float]] = []
    for start in range(0, len(document_embeddings), score_document_chunk_size):
        chunk_embeddings = document_embeddings[start : start + score_document_chunk_size]
        chunk_ids = document_ids[start : start + score_document_chunk_size]
        documents_tensor = torch_module.stack(
            [
                to_tensor(embedding, torch_module, target_device)
                for embedding in chunk_embeddings
            ],
            dim=0,
        )
        scores = model.score_pooled_vectors(query_tensor, documents_tensor)[0]
        scored_documents.extend(
            (document_id, float(score))
            for document_id, score in zip(chunk_ids, scores.detach().cpu().tolist())
        )
    scored_documents.sort(key=lambda item: item[1], reverse=True)
    return [
        {"id": document_id, "score": score}
        for document_id, score in scored_documents[:top_k]
    ]


def compute_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    ks: list[int] | None = None,
) -> dict[str, float]:
    ks = ks or DEFAULT_METRICS_K
    mrr_ks = sorted(set([max(ks)] + ([10] if 10 in ks else [])))
    metrics: dict[str, float] = {}
    num_queries = len(rankings)
    if num_queries == 0:
        raise ValueError("No rankings were produced for evaluation.")

    recall_totals = {k: 0.0 for k in ks}
    hit_totals = {k: 0.0 for k in ks}
    ndcg_totals = {k: 0.0 for k in ks}
    mrr_totals = {k: 0.0 for k in mrr_ks}

    for query_id, ranked_doc_ids in rankings.items():
        positives = {doc_id for doc_id, relevance in qrels.get(query_id, {}).items() if relevance > 0}
        if not positives:
            continue

        for k in ks:
            top_k_docs = ranked_doc_ids[:k]
            hits = [1 if doc_id in positives else 0 for doc_id in top_k_docs]
            recall_totals[k] += sum(hits) / len(positives)
            hit_totals[k] += 1.0 if any(hits) else 0.0

            dcg = 0.0
            for rank_index, hit in enumerate(hits, start=1):
                if hit:
                    dcg += 1.0 / math.log2(rank_index + 1)
            ideal_hits = min(len(positives), k)
            idcg = sum(1.0 / math.log2(rank_index + 1) for rank_index in range(1, ideal_hits + 1))
            ndcg_totals[k] += dcg / idcg if idcg > 0 else 0.0

        for rank_index, document_id in enumerate(ranked_doc_ids[: max(ks)], start=1):
            if document_id in positives:
                for k in mrr_ks:
                    if rank_index <= k:
                        mrr_totals[k] += 1.0 / rank_index
                break

    for k in ks:
        metrics[f"recall@{k}"] = recall_totals[k] / num_queries
        metrics[f"hits@{k}"] = hit_totals[k] / num_queries
        metrics[f"ndcg@{k}"] = ndcg_totals[k] / num_queries
    for k in mrr_ks:
        metrics[f"mrr@{k}"] = mrr_totals[k] / num_queries
    return metrics


def main() -> None:
    args = parse_args()
    metrics_k = parse_metrics_k(args.metrics_k)
    if args.top_k < max(metrics_k):
        raise SystemExit(
            f"--top-k must be >= {max(metrics_k)} to compute metrics at {metrics_k}."
        )
    if min(args.query_batch_size, args.document_batch_size, args.score_document_chunk_size) <= 0:
        raise SystemExit("Batch sizes and --score-document-chunk-size must all be > 0.")

    model_name_or_path, local_model_path = resolve_model_source(args.model_name_or_path)
    run_config = load_run_config(local_model_path)
    checkpoint_config = load_checkpoint_model_config(local_model_path)
    benchmark_dir = resolve_benchmark_dir(args.benchmark_dir, run_config)

    try:
        import torch

        from pylate import models, scores
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Missing runtime dependency while preparing evaluation. "
            "Please install the project dependencies first. "
            f"Original error: {error}"
        ) from error

    formatter = build_formatter_from_args(args, run_config, checkpoint_config)
    model_options = resolve_model_options(args, run_config, checkpoint_config)
    tables = TableManager(benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)
    contact_oracle_input = model_options["scoring_architecture"] in {
        "contact_oracle_pooled",
        "contact_oracle_pma",
    }
    documents, queries, qrels = builder.build_ir_dataset(
        split=args.split,
        corpus_scope=args.corpus_scope,
    )
    contact_label_maps = (
        builder.build_union_contact_label_maps(split=args.split)
        if contact_oracle_input
        else None
    )

    model = models.ColBERT(
        model_name_or_path=model_name_or_path,
        device=args.device,
        query_prefix=model_options["query_prefix"],
        document_prefix=model_options["document_prefix"],
        query_length=model_options["query_length"],
        document_length=model_options["document_length"],
        do_query_expansion=model_options["do_query_expansion"],
        encoder_sharing=model_options["encoder_sharing"],
        encoder_architecture=model_options["encoder_architecture"],
        scoring_architecture=model_options["scoring_architecture"],
        pooled_scorer=model_options["pooled_scorer"],
        interaction_scorer=model_options["interaction_scorer"],
        interaction_rank=model_options["interaction_rank"],
        num_query_slots=model_options["num_query_slots"],
        num_document_slots=model_options["num_document_slots"],
        slot_dim=model_options["slot_dim"],
        slot_compatibility=model_options["slot_compatibility"],
        slot_compatibility_rank=model_options["slot_compatibility_rank"],
        slot_normalize_projections=model_options["slot_normalize_projections"],
        pma_num_seeds=model_options["pma_num_seeds"],
        pma_num_heads=model_options["pma_num_heads"],
        query_model_name_or_path=model_options["query_model_name_or_path"],
        document_model_name_or_path=model_options["document_model_name_or_path"],
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )

    document_ids = [document["id"] for document in documents]
    document_texts = [document["text"] for document in documents]
    document_antibody_rows = [tables.get_antibody(document_id) for document_id in document_ids]
    query_ids = list(queries.keys())
    query_texts = list(queries.values())
    document_slot_masks = None

    logger.info("Encoding %s documents for split=%s", len(document_texts), args.split)
    with torch.inference_mode():
        if contact_oracle_input:
            document_contact_labels = [
                (
                    contact_label_maps.paratope_h_by_ab_id.get(document_id, ""),
                    contact_label_maps.paratope_l_by_ab_id.get(document_id, ""),
                )
                for document_id in document_ids
            ]
            document_embeddings = encode_contact_oracle_pooled(
                model=model,
                texts=document_texts,
                labels=document_contact_labels,
                batch_size=args.document_batch_size,
                is_query=False,
                torch_module=torch,
                device=args.device,
                scoring_architecture=model_options["scoring_architecture"],
            )
        elif model_options["scoring_architecture"] == "slot_retrieval":
            document_embeddings, document_slot_masks = encode_slot_retrieval(
                model=model,
                texts=document_texts,
                batch_size=args.document_batch_size,
                is_query=False,
                torch_module=torch,
                device=args.device,
                antibody_rows=document_antibody_rows,
                slot_document_mask_mode=model_options["slot_document_mask_mode"],
                num_document_slots=model_options["num_document_slots"],
            )
        else:
            document_embeddings = model.encode(
                sentences=document_texts,
                batch_size=args.document_batch_size,
                is_query=False,
                show_progress_bar=True,
                convert_to_numpy=False,
            )
        logger.info("Encoding %s queries", len(query_texts))
        if contact_oracle_input:
            query_contact_labels = [
                contact_label_maps.epitope_by_ag_id.get(query_id, "")
                for query_id in query_ids
            ]
            query_embeddings = encode_contact_oracle_pooled(
                model=model,
                texts=query_texts,
                labels=query_contact_labels,
                batch_size=args.query_batch_size,
                is_query=True,
                torch_module=torch,
                device=args.device,
                scoring_architecture=model_options["scoring_architecture"],
            )
        elif model_options["scoring_architecture"] == "slot_retrieval":
            query_embeddings, _ = encode_slot_retrieval(
                model=model,
                texts=query_texts,
                batch_size=args.query_batch_size,
                is_query=True,
                torch_module=torch,
                device=args.device,
            )
        else:
            query_embeddings = model.encode(
                sentences=query_texts,
                batch_size=args.query_batch_size,
                is_query=True,
                show_progress_bar=True,
                convert_to_numpy=False,
            )

    predictions: dict[str, list[dict[str, float]]] = {}
    rankings: dict[str, list[str]] = {}

    logger.info("Scoring %s queries against %s documents", len(query_ids), len(document_ids))
    if model_options["scoring_architecture"] in {"pooled", "contact_oracle_pooled"}:
        score_fn = scores.pooled_scores
    else:
        def score_fn(
            queries_embeddings,
            documents_embeddings,
            queries_mask=None,
            documents_mask=None,
            document_slot_residue_mask=None,
        ):
            return model.score_token_embeddings(
                query_embeddings=queries_embeddings,
                document_embeddings=documents_embeddings,
                query_mask=queries_mask,
                document_mask=documents_mask,
                document_slot_residue_mask=document_slot_residue_mask,
            )

    with torch.inference_mode():
        for query_id, query_embedding in zip(query_ids, query_embeddings):
            if model_options["scoring_architecture"] == "contact_oracle_pma":
                ranked = rank_dense_corpus_for_query(
                    model=model,
                    query_embedding=query_embedding,
                    document_embeddings=document_embeddings,
                    document_ids=document_ids,
                    top_k=args.top_k,
                    score_document_chunk_size=args.score_document_chunk_size,
                    torch_module=torch,
                    device=args.device,
                )
            else:
                ranked = rank_corpus_for_query(
                    query_embedding=query_embedding,
                    document_embeddings=document_embeddings,
                    document_ids=document_ids,
                    top_k=args.top_k,
                    score_document_chunk_size=args.score_document_chunk_size,
                    torch_module=torch,
                    score_fn=score_fn,
                    device=args.device,
                    document_slot_masks=document_slot_masks,
                )
            predictions[query_id] = ranked
            rankings[query_id] = [item["id"] for item in ranked]

    metrics = compute_metrics(rankings=rankings, qrels=qrels, ks=metrics_k)

    output_dir = resolve_output_dir(
        cli_output_dir=args.output_dir,
        local_model_path=local_model_path,
        model_name_or_path=model_name_or_path,
        split=args.split,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=True)

    if args.save_predictions:
        predictions_path = output_dir / "predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as handle:
            for query_id in query_ids:
                payload = {
                    "query_id": query_id,
                    "query": queries[query_id],
                    "results": predictions[query_id],
                }
                handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
    else:
        predictions_path = None

    print("Finished Phase I retrieval evaluation.")
    print(f"  model: {model_name_or_path}")
    print(f"  benchmark dir: {benchmark_dir}")
    print(f"  split: {args.split}")
    print(f"  corpus scope: {args.corpus_scope}")
    print(f"  scoring architecture: {model_options['scoring_architecture']}")
    print(f"  interaction scorer: {model_options['interaction_scorer']}")
    if model_options["scoring_architecture"] == "contact_oracle_pma":
        print(f"  pooled scorer: {model_options['pooled_scorer']}")
    print(f"  metrics path: {metrics_path}")
    for key in sorted(metrics):
        print(f"  {key}: {metrics[key]:.6f}")
    if predictions_path is not None:
        print(f"  predictions path: {predictions_path}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    main()
