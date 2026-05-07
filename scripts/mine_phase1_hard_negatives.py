from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from evaluate_phase1_retrieval import (
    build_formatter_from_args,
    encode_contact_oracle_pooled,
    encode_slot_retrieval,
    load_checkpoint_model_config,
    load_run_config,
    pad_embeddings,
    rank_corpus_for_query,
    resolve_benchmark_dir,
    resolve_model_options,
    resolve_model_source,
)
from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    TableManager,
)


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mine homology-aware hard negatives for Phase I retrieval.",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        required=True,
        help="Trained local model directory or a base checkpoint name to mine with.",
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
        default="train",
        choices=["train", "val", "test"],
        help="Which split to mine.",
    )
    parser.add_argument(
        "--corpus-scope",
        type=str,
        default="split",
        choices=["split", "global"],
        help="Document gallery scope for mining.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="How many ranked documents to inspect per query before filtering.",
    )
    parser.add_argument(
        "--max-hard-negatives-per-query",
        type=int,
        default=20,
        help="Maximum safe hard negative ids to emit per query.",
    )
    parser.add_argument(
        "--gray-zone-cluster-level",
        type=str,
        default="H123",
        choices=["H123", "H3_or_H123"],
        help="Antibody homology level used to mark unlabeled candidates as gray zone.",
    )
    parser.add_argument(
        "--query-batch-size",
        type=int,
        default=32,
        help="Batch size for query encoding and scoring.",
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
        help="How many document embeddings to score at once per query batch.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="JSONL path for mined negatives. Summary is written next to it as *.summary.json.",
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
    return parser.parse_args()


def summary_path_for(output_path: Path) -> Path:
    if output_path.suffix:
        return output_path.with_suffix(f"{output_path.suffix}.summary.json")
    return output_path.with_name(f"{output_path.name}.summary.json")


def get_cluster_value(antibody_row: dict[str, str], key: str) -> str:
    return antibody_row.get(key, "").strip()


def normalize_sequence_value(value: str) -> str:
    return value.replace(" ", "").strip().upper()


def normalize_pdb_id(value: str) -> str:
    normalized = value.strip().upper()
    if normalized in {"", "-", "NA", "N/A", "NONE", "NULL"}:
        return ""
    return normalized


def get_sequence_key(antibody_row: dict[str, str]) -> tuple[str, str] | None:
    heavy = normalize_sequence_value(antibody_row.get("ab_h_seq", ""))
    light = normalize_sequence_value(antibody_row.get("ab_l_seq", ""))
    if not heavy and not light:
        return None
    return heavy, light


def get_pdb_id(antibody_row: dict[str, str]) -> str:
    return normalize_pdb_id(antibody_row.get("pdb_id", ""))


def get_positive_clusters(
    tables: TableManager,
    positive_ids: set[str],
    cluster_key: str,
) -> set[str]:
    clusters: set[str] = set()
    for positive_id in positive_ids:
        cluster_value = get_cluster_value(tables.get_antibody(positive_id), cluster_key)
        if cluster_value:
            clusters.add(cluster_value)
    return clusters


def get_positive_sequence_keys(
    tables: TableManager,
    positive_ids: set[str],
) -> set[tuple[str, str]]:
    sequence_keys: set[tuple[str, str]] = set()
    for positive_id in positive_ids:
        sequence_key = get_sequence_key(tables.get_antibody(positive_id))
        if sequence_key is not None:
            sequence_keys.add(sequence_key)
    return sequence_keys


def get_positive_pdb_ids(
    tables: TableManager,
    positive_ids: set[str],
) -> set[str]:
    pdb_ids: set[str] = set()
    for positive_id in positive_ids:
        pdb_id = get_pdb_id(tables.get_antibody(positive_id))
        if pdb_id:
            pdb_ids.add(pdb_id)
    return pdb_ids


def classify_unlabeled_candidate(
    antibody_row: dict[str, str],
    positive_sequence_keys: set[tuple[str, str]],
    positive_pdb_ids: set[str],
    positive_clusters_h3: set[str],
    positive_clusters_h123: set[str],
    gray_zone_cluster_level: str,
) -> str:
    sequence_key = get_sequence_key(antibody_row)
    if sequence_key is not None and sequence_key in positive_sequence_keys:
        return "gray_same_sequence"

    pdb_id = get_pdb_id(antibody_row)
    if pdb_id and pdb_id in positive_pdb_ids:
        return "gray_same_pdb"

    cluster_h123 = get_cluster_value(antibody_row, "ab_cluster_H123")
    if cluster_h123 and cluster_h123 in positive_clusters_h123:
        return "gray_h123"

    if gray_zone_cluster_level == "H3_or_H123":
        cluster_h3 = get_cluster_value(antibody_row, "ab_cluster_H3")
        if cluster_h3 and cluster_h3 in positive_clusters_h3:
            return "gray_h3"

    return "safe"


def rank_queries_against_corpus(
    query_embeddings: list[Any],
    query_ids: list[str],
    document_embeddings: list[Any],
    document_ids: list[str],
    top_k: int,
    query_batch_size: int,
    score_document_chunk_size: int,
    torch_module,
    score_fn,
    device: str | None,
) -> dict[str, list[dict[str, float]]]:
    rankings: dict[str, list[dict[str, float]]] = {}
    effective_top_k = min(top_k, len(document_ids))
    total_query_batches = (len(query_embeddings) + query_batch_size - 1) // query_batch_size

    for batch_index, query_start in enumerate(
        range(0, len(query_embeddings), query_batch_size),
        start=1,
    ):
        query_end = query_start + query_batch_size
        query_batch_embeddings = query_embeddings[query_start:query_end]
        query_batch_ids = query_ids[query_start:query_end]
        query_tensor, query_mask = pad_embeddings(query_batch_embeddings, torch_module, device)
        score_chunks = []

        for document_start in range(0, len(document_embeddings), score_document_chunk_size):
            document_end = document_start + score_document_chunk_size
            document_chunk_embeddings = document_embeddings[document_start:document_end]
            document_tensor, document_mask = pad_embeddings(
                document_chunk_embeddings,
                torch_module,
                device,
            )
            scores = score_fn(
                queries_embeddings=query_tensor,
                documents_embeddings=document_tensor,
                queries_mask=query_mask,
                documents_mask=document_mask,
            )
            score_chunks.append(scores.detach().cpu())

        score_matrix = torch_module.cat(score_chunks, dim=1)
        top_scores, top_indices = torch_module.topk(
            score_matrix,
            k=effective_top_k,
            dim=1,
            largest=True,
            sorted=True,
        )

        for row_index, query_id in enumerate(query_batch_ids):
            rankings[query_id] = [
                {
                    "id": document_ids[int(document_index)],
                    "score": float(score),
                }
                for document_index, score in zip(
                    top_indices[row_index].tolist(),
                    top_scores[row_index].tolist(),
                )
            ]
        if batch_index == 1 or batch_index == total_query_batches or batch_index % 25 == 0:
            logger.info(
                "Scored query batch %s/%s",
                batch_index,
                total_query_batches,
            )

    return rankings


def rank_dense_queries_against_corpus(
    model: Any,
    query_embeddings: list[Any],
    query_ids: list[str],
    document_embeddings: list[Any],
    document_ids: list[str],
    top_k: int,
    query_batch_size: int,
    score_document_chunk_size: int,
    torch_module,
    device: str | None,
) -> dict[str, list[dict[str, float]]]:
    rankings: dict[str, list[dict[str, float]]] = {}
    effective_top_k = min(top_k, len(document_ids))
    target_device = device if device is not None else model.device
    total_query_batches = (len(query_embeddings) + query_batch_size - 1) // query_batch_size

    for batch_index, query_start in enumerate(
        range(0, len(query_embeddings), query_batch_size),
        start=1,
    ):
        query_end = query_start + query_batch_size
        query_batch_ids = query_ids[query_start:query_end]
        query_tensor = torch_module.stack(
            [
                embedding.detach().to(device=target_device, dtype=torch_module.float32)
                for embedding in query_embeddings[query_start:query_end]
            ],
            dim=0,
        )
        score_chunks = []

        for document_start in range(0, len(document_embeddings), score_document_chunk_size):
            document_end = document_start + score_document_chunk_size
            document_tensor = torch_module.stack(
                [
                    embedding.detach().to(device=target_device, dtype=torch_module.float32)
                    for embedding in document_embeddings[document_start:document_end]
                ],
                dim=0,
            )
            scores = model.score_pooled_vectors(query_tensor, document_tensor)
            score_chunks.append(scores.detach().cpu())

        score_matrix = torch_module.cat(score_chunks, dim=1)
        top_scores, top_indices = torch_module.topk(
            score_matrix,
            k=effective_top_k,
            dim=1,
            largest=True,
            sorted=True,
        )
        for row_index, query_id in enumerate(query_batch_ids):
            rankings[query_id] = [
                {
                    "id": document_ids[int(document_index)],
                    "score": float(score),
                }
                for document_index, score in zip(
                    top_indices[row_index].tolist(),
                    top_scores[row_index].tolist(),
                )
            ]
        if batch_index == 1 or batch_index == total_query_batches or batch_index % 25 == 0:
            logger.info(
                "Scored query batch %s/%s",
                batch_index,
                total_query_batches,
            )

    return rankings


def build_query_mining_row(
    query_id: str,
    ranked_documents: list[dict[str, float]],
    qrels: dict[str, dict[str, int]],
    tables: TableManager,
    gray_zone_cluster_level: str,
    max_hard_negatives_per_query: int,
) -> dict[str, Any]:
    positive_ids = {
        document_id
        for document_id, relevance in qrels.get(query_id, {}).items()
        if relevance > 0
    }
    positive_sequence_keys = get_positive_sequence_keys(
        tables=tables,
        positive_ids=positive_ids,
    )
    positive_pdb_ids = get_positive_pdb_ids(
        tables=tables,
        positive_ids=positive_ids,
    )
    positive_clusters_h3 = get_positive_clusters(
        tables=tables,
        positive_ids=positive_ids,
        cluster_key="ab_cluster_H3",
    )
    positive_clusters_h123 = get_positive_clusters(
        tables=tables,
        positive_ids=positive_ids,
        cluster_key="ab_cluster_H123",
    )

    ranked_unlabeled_top_k: list[dict[str, Any]] = []
    safe_hard_negative_ids: list[str] = []
    gray_zone_ids: list[str] = []
    gray_same_sequence_ids: list[str] = []
    gray_same_pdb_ids: list[str] = []
    gray_h123_ids: list[str] = []
    gray_h3_ids: list[str] = []
    num_true_positives_in_top_k = 0
    num_safe_in_top_k = 0

    for rank_index, ranked_document in enumerate(ranked_documents, start=1):
        document_id = ranked_document["id"]
        if document_id in positive_ids:
            num_true_positives_in_top_k += 1
            continue

        antibody_row = tables.get_antibody(document_id)
        homology_label = classify_unlabeled_candidate(
            antibody_row=antibody_row,
            positive_sequence_keys=positive_sequence_keys,
            positive_pdb_ids=positive_pdb_ids,
            positive_clusters_h3=positive_clusters_h3,
            positive_clusters_h123=positive_clusters_h123,
            gray_zone_cluster_level=gray_zone_cluster_level,
        )
        if homology_label == "safe":
            num_safe_in_top_k += 1
            if len(safe_hard_negative_ids) < max_hard_negatives_per_query:
                safe_hard_negative_ids.append(document_id)
        else:
            gray_zone_ids.append(document_id)
            if homology_label == "gray_same_sequence":
                gray_same_sequence_ids.append(document_id)
            elif homology_label == "gray_same_pdb":
                gray_same_pdb_ids.append(document_id)
            elif homology_label == "gray_h123":
                gray_h123_ids.append(document_id)
            elif homology_label == "gray_h3":
                gray_h3_ids.append(document_id)

        ranked_unlabeled_top_k.append(
            {
                "document_id": document_id,
                "score": ranked_document["score"],
                "rank": rank_index,
                "homology_label": homology_label,
                "pdb_id": get_pdb_id(antibody_row),
                "ab_cluster_H3": get_cluster_value(antibody_row, "ab_cluster_H3"),
                "ab_cluster_H123": get_cluster_value(antibody_row, "ab_cluster_H123"),
            }
        )

    return {
        "query_id": query_id,
        "positive_ids": sorted(positive_ids),
        "positive_pdb_ids": sorted(positive_pdb_ids),
        "positive_clusters_H3": sorted(positive_clusters_h3),
        "positive_clusters_H123": sorted(positive_clusters_h123),
        "safe_hard_negative_ids": safe_hard_negative_ids,
        "gray_zone_ids": gray_zone_ids,
        "gray_same_sequence_ids": gray_same_sequence_ids,
        "gray_same_pdb_ids": gray_same_pdb_ids,
        "gray_h123_ids": gray_h123_ids,
        "gray_h3_ids": gray_h3_ids,
        "ranked_unlabeled_top_k": ranked_unlabeled_top_k,
        "num_true_positives_in_top_k": num_true_positives_in_top_k,
        "num_safe_hard_negatives": len(safe_hard_negative_ids),
        "num_gray_zone_in_top_k": len(gray_zone_ids),
        "num_gray_same_sequence_in_top_k": len(gray_same_sequence_ids),
        "num_gray_same_pdb_in_top_k": len(gray_same_pdb_ids),
        "num_gray_h123_in_top_k": len(gray_h123_ids),
        "num_gray_h3_in_top_k": len(gray_h3_ids),
        "num_safe_in_top_k": num_safe_in_top_k,
    }


def build_summary(
    rows: list[dict[str, Any]],
    args: argparse.Namespace,
    model_name_or_path: str,
    benchmark_dir: Path,
) -> dict[str, Any]:
    num_queries = len(rows)
    if num_queries == 0:
        raise ValueError("No mining rows were produced.")

    total_safe_in_top_k = sum(row["num_safe_in_top_k"] for row in rows)
    total_selected_safe = sum(len(row["safe_hard_negative_ids"]) for row in rows)
    total_gray_zone = sum(row["num_gray_zone_in_top_k"] for row in rows)
    total_gray_same_sequence = sum(row["num_gray_same_sequence_in_top_k"] for row in rows)
    total_gray_same_pdb = sum(row["num_gray_same_pdb_in_top_k"] for row in rows)
    total_gray_h123 = sum(row["num_gray_h123_in_top_k"] for row in rows)
    total_gray_h3 = sum(row["num_gray_h3_in_top_k"] for row in rows)
    total_true_positives = sum(row["num_true_positives_in_top_k"] for row in rows)
    queries_without_safe_hard_negatives = sum(
        1 for row in rows if not row["safe_hard_negative_ids"]
    )

    return {
        "model_name_or_path": model_name_or_path,
        "benchmark_dir": str(benchmark_dir),
        "split": args.split,
        "corpus_scope": args.corpus_scope,
        "num_queries": num_queries,
        "top_k": args.top_k,
        "max_hard_negatives_per_query": args.max_hard_negatives_per_query,
        "gray_zone_cluster_level": args.gray_zone_cluster_level,
        "avg_safe_per_query": total_safe_in_top_k / num_queries,
        "avg_selected_safe_hard_negatives_per_query": total_selected_safe / num_queries,
        "avg_gray_per_query": total_gray_zone / num_queries,
        "avg_gray_same_sequence_per_query": total_gray_same_sequence / num_queries,
        "avg_gray_same_pdb_per_query": total_gray_same_pdb / num_queries,
        "avg_gray_h123_per_query": total_gray_h123 / num_queries,
        "avg_gray_h3_per_query": total_gray_h3 / num_queries,
        "avg_true_positive_in_top_k": total_true_positives / num_queries,
        "queries_without_safe_hard_negatives": queries_without_safe_hard_negatives,
        "queries_with_no_safe_negatives": queries_without_safe_hard_negatives,
        "total_safe_negatives": total_safe_in_top_k,
        "total_selected_safe_hard_negatives": total_selected_safe,
        "total_gray_zone": total_gray_zone,
        "total_gray_same_sequence": total_gray_same_sequence,
        "total_gray_same_pdb": total_gray_same_pdb,
        "total_gray_h123": total_gray_h123,
        "total_gray_h3": total_gray_h3,
        "total_true_positives_in_top_k": total_true_positives,
    }


def main() -> None:
    args = parse_args()
    if min(
        args.query_batch_size,
        args.document_batch_size,
        args.score_document_chunk_size,
        args.top_k,
        args.max_hard_negatives_per_query,
    ) <= 0:
        raise SystemExit(
            "Batch sizes, --top-k, --score-document-chunk-size, and "
            "--max-hard-negatives-per-query must all be > 0."
        )

    model_name_or_path, local_model_path = resolve_model_source(args.model_name_or_path)
    run_config = load_run_config(local_model_path)
    checkpoint_config = load_checkpoint_model_config(local_model_path)
    benchmark_dir = resolve_benchmark_dir(args.benchmark_dir, run_config)

    try:
        import torch

        from pylate import models, scores
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Missing runtime dependency while preparing hard negative mining. "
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
    scoring_device = args.device if args.device is not None else str(model.device)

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

        logger.info(
            "Scoring %s queries against %s documents",
            len(query_ids),
            len(document_ids),
        )
        if model_options["scoring_architecture"] == "contact_oracle_pma":
            rankings = rank_dense_queries_against_corpus(
                model=model,
                query_embeddings=query_embeddings,
                query_ids=query_ids,
                document_embeddings=document_embeddings,
                document_ids=document_ids,
                top_k=args.top_k,
                query_batch_size=args.query_batch_size,
                score_document_chunk_size=args.score_document_chunk_size,
                torch_module=torch,
                device=args.device,
            )
        else:
            if model_options["scoring_architecture"] in {"pooled", "contact_oracle_pooled"}:
                rankings = rank_queries_against_corpus(
                    query_embeddings=query_embeddings,
                    query_ids=query_ids,
                    document_embeddings=document_embeddings,
                    document_ids=document_ids,
                    top_k=args.top_k,
                    query_batch_size=args.query_batch_size,
                    score_document_chunk_size=args.score_document_chunk_size,
                    torch_module=torch,
                    score_fn=scores.pooled_scores,
                    device=args.device,
                )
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

                rankings = {
                    query_id: rank_corpus_for_query(
                        query_embedding=query_embedding,
                        document_embeddings=document_embeddings,
                        document_ids=document_ids,
                        top_k=args.top_k,
                        score_document_chunk_size=args.score_document_chunk_size,
                        torch_module=torch,
                        score_fn=score_fn,
                        device=scoring_device,
                        document_slot_masks=document_slot_masks,
                    )
                    for query_id, query_embedding in zip(query_ids, query_embeddings)
                }

    rows = [
        build_query_mining_row(
            query_id=query_id,
            ranked_documents=rankings[query_id],
            qrels=qrels,
            tables=tables,
            gray_zone_cluster_level=args.gray_zone_cluster_level,
            max_hard_negatives_per_query=args.max_hard_negatives_per_query,
        )
        for query_id in query_ids
    ]
    summary = build_summary(
        rows=rows,
        args=args,
        model_name_or_path=model_name_or_path,
        benchmark_dir=benchmark_dir,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary_path = summary_path_for(args.output_path)
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print("Finished Phase I hard negative mining.")
    print(f"  model: {model_name_or_path}")
    print(f"  benchmark dir: {benchmark_dir}")
    print(f"  split: {args.split}")
    print(f"  corpus scope: {args.corpus_scope}")
    print(f"  output path: {args.output_path}")
    print(f"  summary path: {summary_path}")
    for key in [
        "num_queries",
        "top_k",
        "gray_zone_cluster_level",
        "avg_safe_per_query",
        "avg_selected_safe_hard_negatives_per_query",
        "avg_gray_per_query",
        "avg_gray_same_sequence_per_query",
        "avg_gray_same_pdb_per_query",
        "avg_gray_h123_per_query",
        "avg_gray_h3_per_query",
        "avg_true_positive_in_top_k",
        "queries_without_safe_hard_negatives",
        "total_safe_negatives",
        "total_gray_zone",
        "total_gray_same_sequence",
        "total_gray_same_pdb",
        "total_gray_h123",
        "total_gray_h3",
        "total_true_positives_in_top_k",
    ]:
        print(f"  {key}: {summary[key]}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    main()
