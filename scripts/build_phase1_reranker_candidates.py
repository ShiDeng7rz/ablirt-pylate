from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from phase1_retrieval_data import DEFAULT_BENCHMARK_DIR, RetrievalDatasetBuilder, TableManager
from evaluate_phase1_retrieval import (
    build_formatter_from_args,
    compute_metrics,
    encode_contact_oracle_pooled,
    encode_slot_retrieval,
    load_checkpoint_model_config,
    load_run_config,
    parse_metrics_k,
    rank_corpus_for_query,
    rank_dense_corpus_for_query,
    resolve_benchmark_dir,
    resolve_model_options,
    resolve_model_source,
)


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build Phase I topK candidate predictions for FiLM reranker training "
            "or evaluation. Unlike evaluate_phase1_retrieval.py, this tool "
            "supports split=train."
        ),
    )
    parser.add_argument("--model-name-or-path", type=str, required=True)
    parser.add_argument("--query-model-name-or-path", type=str, default=None)
    parser.add_argument("--document-model-name-or-path", type=str, default=None)
    parser.add_argument("--benchmark-dir", type=Path, default=None)
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--corpus-scope",
        type=str,
        default="split",
        choices=["split", "global"],
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--token-mode", type=str, default=None, choices=["plain", "space"])
    parser.add_argument("--antigen-token-mode", type=str, default=None, choices=["plain", "space"])
    parser.add_argument("--antibody-token-mode", type=str, default=None, choices=["plain", "space"])
    parser.add_argument("--antigen-prefix", type=str, default=None)
    parser.add_argument("--heavy-prefix", type=str, default=None)
    parser.add_argument("--light-prefix", type=str, default=None)
    parser.add_argument("--chain-separator", type=str, default=None)
    parser.add_argument("--query-prefix", type=str, default=None)
    parser.add_argument("--document-prefix", type=str, default=None)
    parser.add_argument("--query-length", type=int, default=None)
    parser.add_argument("--document-length", type=int, default=None)
    parser.add_argument("--do-query-expansion", action="store_true")
    parser.add_argument(
        "--encoder-sharing",
        type=str,
        default=None,
        choices=["shared", "dual"],
    )
    parser.add_argument(
        "--encoder-architecture",
        type=str,
        default=None,
        choices=["shared_esm", "dual_esm", "esm_igbert"],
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
    )
    parser.add_argument(
        "--pooled-scorer",
        type=str,
        default=None,
        choices=["dot", "bilinear_lowrank", "bilinear_block_diag"],
    )
    parser.add_argument(
        "--interaction-scorer",
        type=str,
        default=None,
        choices=["dot", "bilinear_lowrank"],
    )
    parser.add_argument("--interaction-rank", type=int, default=None)
    parser.add_argument("--num-query-slots", type=int, default=None)
    parser.add_argument("--num-document-slots", type=int, default=None)
    parser.add_argument("--slot-dim", type=int, default=None)
    parser.add_argument(
        "--slot-compatibility",
        type=str,
        default=None,
        choices=["bilinear_lowrank"],
    )
    parser.add_argument("--slot-compatibility-rank", type=int, default=None)
    parser.add_argument(
        "--slot-normalize-projections",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--slot-document-mask-mode",
        type=str,
        default=None,
        choices=["none", "cdr"],
    )
    parser.add_argument("--pma-num-seeds", type=int, default=None)
    parser.add_argument("--pma-num-heads", type=int, default=None)
    parser.add_argument(
        "--contact-context-mode",
        type=str,
        default=None,
        choices=["contact_only", "contact_or_context"],
    )
    parser.add_argument("--query-batch-size", type=int, default=32)
    parser.add_argument("--document-batch-size", type=int, default=16)
    parser.add_argument("--score-document-chunk-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--metrics-k", type=str, default="1,5,10,50,100")
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _move_batch_to_device(batch: dict[str, Any], device: Any) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in batch.items()
    }


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    metrics_k = parse_metrics_k(args.metrics_k)
    if args.top_k < max(metrics_k):
        raise SystemExit("--top-k must be >= max --metrics-k.")
    if min(args.query_batch_size, args.document_batch_size, args.score_document_chunk_size) <= 0:
        raise SystemExit("Batch sizes and --score-document-chunk-size must all be > 0.")
    if args.max_queries is not None and args.max_queries <= 0:
        raise SystemExit("--max-queries must be > 0 when provided.")

    model_name_or_path, local_model_path = resolve_model_source(args.model_name_or_path)
    run_config = load_run_config(local_model_path)
    checkpoint_config = load_checkpoint_model_config(local_model_path)
    benchmark_dir = resolve_benchmark_dir(args.benchmark_dir, run_config)

    try:
        import torch

        from pylate import models, scores
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Missing runtime dependency while preparing candidate generation. "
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
    if args.max_queries is not None:
        selected_query_ids = sorted(queries)[: args.max_queries]
        queries = {query_id: queries[query_id] for query_id in selected_query_ids}
        qrels = {query_id: qrels[query_id] for query_id in selected_query_ids}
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

        logger.info("Encoding %s queries for split=%s", len(query_texts), args.split)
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

    predictions: dict[str, list[dict[str, float]]] = {}
    rankings: dict[str, list[str]] = {}
    logger.info("Scoring %s queries against %s documents", len(query_ids), len(document_ids))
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    predictions_path = args.output_dir / "predictions.jsonl"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=True)
    with predictions_path.open("w", encoding="utf-8") as handle:
        for query_id in query_ids:
            payload = {
                "query_id": query_id,
                "query": queries[query_id],
                "results": predictions[query_id],
            }
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")

    print("Finished Phase I reranker candidate generation.")
    print(f"  model: {model_name_or_path}")
    print(f"  benchmark dir: {benchmark_dir}")
    print(f"  split: {args.split}")
    print(f"  corpus scope: {args.corpus_scope}")
    print(f"  scoring architecture: {model_options['scoring_architecture']}")
    print(f"  metrics path: {metrics_path}")
    print(f"  predictions path: {predictions_path}")
    for key in sorted(metrics):
        print(f"  {key}: {metrics[key]:.6f}")


if __name__ == "__main__":
    main()
