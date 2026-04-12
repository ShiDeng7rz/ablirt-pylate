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


def load_run_config(model_path: Path | None) -> dict[str, Any]:
    if model_path is None:
        return {}
    config_root = model_path if model_path.is_dir() else model_path.parent
    config_path = config_root / "phase1_retrieval_config.json"
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def get_config_value(
    cli_value: Any,
    config_dict: dict[str, Any],
    key: str,
    default: Any,
) -> Any:
    if cli_value is not None:
        return cli_value
    if key in config_dict:
        return config_dict[key]
    return default


def build_formatter_from_args(
    args: argparse.Namespace,
    run_config: dict[str, Any],
) -> SequenceFormatter:
    formatter_config = run_config.get("formatter", {})
    return SequenceFormatter(
        SequenceFormatterConfig(
            token_mode=get_config_value(args.token_mode, formatter_config, "token_mode", "plain"),
            antigen_prefix=get_config_value(args.antigen_prefix, formatter_config, "antigen_prefix", ""),
            heavy_prefix=get_config_value(args.heavy_prefix, formatter_config, "heavy_prefix", ""),
            light_prefix=get_config_value(args.light_prefix, formatter_config, "light_prefix", ""),
            chain_separator=get_config_value(
                args.chain_separator,
                formatter_config,
                "chain_separator",
                " ",
            ),
        )
    )


def resolve_model_options(
    args: argparse.Namespace,
    run_config: dict[str, Any],
) -> dict[str, Any]:
    model_config = run_config.get("model", {})
    do_query_expansion = (
        True if args.do_query_expansion else model_config.get("do_query_expansion", False)
    )
    return {
        "query_prefix": get_config_value(
            args.query_prefix,
            model_config,
            "query_prefix",
            "[Q] ",
        ),
        "document_prefix": get_config_value(
            args.document_prefix,
            model_config,
            "document_prefix",
            "[D] ",
        ),
        "query_length": get_config_value(args.query_length, model_config, "query_length", 512),
        "document_length": get_config_value(
            args.document_length,
            model_config,
            "document_length",
            512,
        ),
        "do_query_expansion": do_query_expansion,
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


def rank_corpus_for_query(
    query_embedding: Any,
    document_embeddings: list[Any],
    document_ids: list[str],
    top_k: int,
    score_document_chunk_size: int,
    torch_module,
    score_fn,
    device: str | None,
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
        scores = score_fn(
            queries_embeddings=query_tensor,
            documents_embeddings=documents_tensor,
            queries_mask=query_mask,
            documents_mask=documents_mask,
        )[0]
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
    metrics: dict[str, float] = {}
    num_queries = len(rankings)
    if num_queries == 0:
        raise ValueError("No rankings were produced for evaluation.")

    recall_totals = {k: 0.0 for k in ks}
    hit_totals = {k: 0.0 for k in ks}
    ndcg_totals = {k: 0.0 for k in ks}
    mrr_total = 0.0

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
                mrr_total += 1.0 / rank_index
                break

    for k in ks:
        metrics[f"recall@{k}"] = recall_totals[k] / num_queries
        metrics[f"hits@{k}"] = hit_totals[k] / num_queries
        metrics[f"ndcg@{k}"] = ndcg_totals[k] / num_queries
    metrics[f"mrr@{max(ks)}"] = mrr_total / num_queries
    return metrics


def main() -> None:
    args = parse_args()
    if args.top_k < max(DEFAULT_METRICS_K):
        raise SystemExit(
            f"--top-k must be >= {max(DEFAULT_METRICS_K)} to compute the default metrics {DEFAULT_METRICS_K}."
        )
    if min(args.query_batch_size, args.document_batch_size, args.score_document_chunk_size) <= 0:
        raise SystemExit("Batch sizes and --score-document-chunk-size must all be > 0.")

    model_name_or_path, local_model_path = resolve_model_source(args.model_name_or_path)
    run_config = load_run_config(local_model_path)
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

    formatter = build_formatter_from_args(args, run_config)
    model_options = resolve_model_options(args, run_config)
    tables = TableManager(benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)
    documents, queries, qrels = builder.build_ir_dataset(
        split=args.split,
        corpus_scope=args.corpus_scope,
    )

    model = models.ColBERT(
        model_name_or_path=model_name_or_path,
        device=args.device,
        query_prefix=model_options["query_prefix"],
        document_prefix=model_options["document_prefix"],
        query_length=model_options["query_length"],
        document_length=model_options["document_length"],
        do_query_expansion=model_options["do_query_expansion"],
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )

    document_ids = [document["id"] for document in documents]
    document_texts = [document["text"] for document in documents]
    query_ids = list(queries.keys())
    query_texts = list(queries.values())

    logger.info("Encoding %s documents for split=%s", len(document_texts), args.split)
    with torch.inference_mode():
        document_embeddings = model.encode(
            sentences=document_texts,
            batch_size=args.document_batch_size,
            is_query=False,
            show_progress_bar=True,
            convert_to_numpy=False,
        )
        logger.info("Encoding %s queries", len(query_texts))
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
    with torch.inference_mode():
        for query_id, query_embedding in zip(query_ids, query_embeddings):
            ranked = rank_corpus_for_query(
                query_embedding=query_embedding,
                document_embeddings=document_embeddings,
                document_ids=document_ids,
                top_k=args.top_k,
                score_document_chunk_size=args.score_document_chunk_size,
                torch_module=torch,
                score_fn=scores.colbert_scores,
                device=args.device,
            )
            predictions[query_id] = ranked
            rankings[query_id] = [item["id"] for item in ranked]

    metrics = compute_metrics(rankings=rankings, qrels=qrels)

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
