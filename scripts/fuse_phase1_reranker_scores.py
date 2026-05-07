from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from phase1_retrieval_data import DEFAULT_BENCHMARK_DIR, RetrievalDatasetBuilder, TableManager
from evaluate_phase1_film_reranker import compute_metrics, parse_metrics_k


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Offline score fusion for Phase I FiLM reranker predictions. "
            "Reads predictions.jsonl from evaluate_phase1_film_reranker.py and "
            "ranks candidates by stage1_score + alpha * reranker_score after "
            "optional per-query normalization."
        ),
    )
    parser.add_argument("--reranker-predictions-path", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--corpus-scope", type=str, default="split", choices=["split", "global"])
    parser.add_argument("--candidate-top-k", type=int, default=100)
    parser.add_argument("--metrics-k", type=str, default="1,5,10,50,100")
    parser.add_argument(
        "--fusion-alphas",
        type=str,
        default="0,0.01,0.02,0.05,0.1,0.2,0.5,1.0",
        help="Comma-separated alpha values for final=stage1+alpha*reranker.",
    )
    parser.add_argument(
        "--normalization",
        type=str,
        default="per_query_zscore",
        choices=["none", "per_query_zscore", "per_query_minmax"],
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-best-predictions", action="store_true")
    return parser.parse_args()


def parse_alphas(text: str) -> list[float]:
    try:
        values = [float(part.strip()) for part in text.split(",") if part.strip()]
    except ValueError as error:
        raise SystemExit("--fusion-alphas must be comma-separated floats.") from error
    if not values:
        raise SystemExit("--fusion-alphas must contain at least one value.")
    return values


def load_reranker_predictions(path: Path, top_k: int) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = row.get("query_id")
            results = row.get("results")
            if not query_id or not isinstance(results, list):
                raise ValueError(f"Invalid predictions row at {path}:{line_number}.")
            trimmed = results[:top_k]
            for item in trimmed:
                if "stage1_score" not in item or "score" not in item:
                    raise ValueError(
                        "Fusion requires reranker predictions with both "
                        f"'stage1_score' and 'score'; missing in query {query_id}."
                    )
            predictions[query_id] = trimmed
    return predictions


def normalize(values: list[float], mode: str) -> list[float]:
    if mode == "none":
        return values
    if not values:
        return []
    if mode == "per_query_zscore":
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        std = math.sqrt(variance)
        if std < 1e-12:
            return [0.0 for _ in values]
        return [(value - mean) / std for value in values]
    if mode == "per_query_minmax":
        low = min(values)
        high = max(values)
        width = high - low
        if abs(width) < 1e-12:
            return [0.0 for _ in values]
        return [(value - low) / width for value in values]
    raise ValueError(f"Unknown normalization mode: {mode}")


def rank_by_stage1(predictions: dict[str, list[dict[str, Any]]]) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    for query_id, results in predictions.items():
        ranked = sorted(
            results,
            key=lambda item: (
                int(item.get("stage1_rank", 10**9)),
                -float(item.get("stage1_score", 0.0)),
            ),
        )
        rankings[query_id] = [item["id"] for item in ranked if item.get("id")]
    return rankings


def fuse_rankings(
    predictions: dict[str, list[dict[str, Any]]],
    alpha: float,
    normalization: str,
) -> tuple[dict[str, list[str]], dict[str, list[dict[str, Any]]]]:
    rankings: dict[str, list[str]] = {}
    fused_predictions: dict[str, list[dict[str, Any]]] = {}
    for query_id, results in predictions.items():
        stage1_scores = [float(item["stage1_score"]) for item in results]
        reranker_scores = [float(item["score"]) for item in results]
        stage1_norm = normalize(stage1_scores, normalization)
        reranker_norm = normalize(reranker_scores, normalization)
        fused = []
        for item, stage1_value, reranker_value in zip(
            results,
            stage1_norm,
            reranker_norm,
        ):
            final_score = stage1_value + alpha * reranker_value
            fused.append(
                {
                    **item,
                    "final_score": final_score,
                    "normalized_stage1_score": stage1_value,
                    "normalized_reranker_score": reranker_value,
                    "fusion_alpha": alpha,
                }
            )
        fused.sort(key=lambda item: item["final_score"], reverse=True)
        fused_predictions[query_id] = fused
        rankings[query_id] = [item["id"] for item in fused if item.get("id")]
    return rankings, fused_predictions


def write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(path: Path, predictions: dict[str, list[dict[str, Any]]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for query_id in sorted(predictions):
            handle.write(
                json.dumps(
                    {"query_id": query_id, "results": predictions[query_id]},
                    ensure_ascii=True,
                )
                + "\n"
            )


def main() -> None:
    args = parse_args()
    metrics_k = parse_metrics_k(args.metrics_k)
    if args.candidate_top_k < max(metrics_k):
        raise SystemExit("--candidate-top-k must be >= max --metrics-k.")
    alphas = parse_alphas(args.fusion_alphas)
    predictions = load_reranker_predictions(
        args.reranker_predictions_path,
        top_k=args.candidate_top_k,
    )
    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables)
    _, _, qrels = builder.build_ir_dataset(
        split=args.split,
        corpus_scope=args.corpus_scope,
    )
    qrels = {query_id: qrels[query_id] for query_id in predictions if query_id in qrels}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage1_rankings = rank_by_stage1(predictions)
    stage1_metrics = compute_metrics(
        rankings={query_id: stage1_rankings[query_id] for query_id in qrels},
        qrels=qrels,
        ks=metrics_k,
    )
    rows: list[dict[str, Any]] = []
    all_metrics: dict[str, Any] = {
        "normalization": args.normalization,
        "candidate_top_k": args.candidate_top_k,
        "stage1": stage1_metrics,
        "fusion": [],
    }
    best_alpha = None
    best_metrics = None
    best_predictions = None
    best_key = ("mrr@10" if 10 in metrics_k else f"mrr@{max(metrics_k)}")

    for alpha in alphas:
        rankings, fused_predictions = fuse_rankings(
            predictions=predictions,
            alpha=alpha,
            normalization=args.normalization,
        )
        metrics = compute_metrics(
            rankings={query_id: rankings[query_id] for query_id in qrels},
            qrels=qrels,
            ks=metrics_k,
        )
        metric_row = {"alpha": alpha, **metrics}
        rows.append(metric_row)
        all_metrics["fusion"].append(metric_row)
        if best_metrics is None or metrics.get(best_key, float("-inf")) > best_metrics.get(
            best_key,
            float("-inf"),
        ):
            best_alpha = alpha
            best_metrics = metrics
            best_predictions = fused_predictions

    all_metrics["best_alpha_by"] = best_key
    all_metrics["best_alpha"] = best_alpha
    all_metrics["best_metrics"] = best_metrics
    with (args.output_dir / "fusion_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(all_metrics, handle, indent=2, ensure_ascii=True)
    write_metrics_csv(args.output_dir / "fusion_metrics.csv", rows)
    if args.save_best_predictions and best_predictions is not None:
        write_predictions(args.output_dir / "best_alpha_predictions.jsonl", best_predictions)

    print("Finished Phase I reranker score fusion.")
    print(f"  predictions: {args.reranker_predictions_path}")
    print(f"  split: {args.split}")
    print(f"  candidate top-k: {args.candidate_top_k}")
    print(f"  normalization: {args.normalization}")
    print(f"  stage1 {best_key}: {stage1_metrics.get(best_key, float('nan')):.6f}")
    print(f"  best alpha by {best_key}: {best_alpha}")
    if best_metrics is not None:
        for key in sorted(best_metrics):
            print(f"  best {key}: {best_metrics[key]:.6f}")
    print(f"  metrics path: {args.output_dir / 'fusion_metrics.json'}")


if __name__ == "__main__":
    main()
