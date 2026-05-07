from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from phase1_retrieval_data import DEFAULT_BENCHMARK_DIR, TableManager


DEFAULT_KS = [1, 5, 10, 50, 100]
RANK_MODES = ["strict", "same_sequence", "h123_cluster", "h3_cluster"]


QUERY_RANK_FIELDS = [
    "query_id",
    "ag_cluster",
    "ag_seq_len",
    "resolution",
    "num_strict_positives",
    "strict_positive_ids",
    "saved_top_k",
    "top1_id",
    "top1_score",
    "top1_pdb_id",
    "top1_ab_cluster_H123",
    "best_strict_rank",
    "best_same_sequence_rank",
    "best_h123_cluster_rank",
    "best_h3_cluster_rank",
    "best_strict_id",
    "best_same_sequence_id",
    "best_h123_cluster_id",
    "best_h3_cluster_id",
    "strict_hit_at_10",
    "same_sequence_hit_at_10",
    "h123_cluster_hit_at_10",
    "h3_cluster_hit_at_10",
    "epitope_positive_count",
    "epitope_density",
    "top10_ids",
]


HUBNESS_FIELDS = [
    "ab_id",
    "count",
    "fraction_of_queries",
    "pdb_id",
    "ab_type",
    "ab_h_len",
    "ab_l_len",
    "same_sequence_corpus_size",
    "h123_cluster",
    "h123_cluster_corpus_size",
    "h3_cluster",
    "h3_cluster_corpus_size",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze Phase I retrieval predictions with strict and relaxed "
            "antibody-equivalence metrics."
        )
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Benchmark directory containing antigen.tsv, antibody.tsv, positive_pairs.tsv, and split.tsv.",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        required=True,
        help="Path to evaluate_phase1_retrieval.py predictions.jsonl.",
    )
    parser.add_argument(
        "--split",
        type=str,
        required=True,
        help="Benchmark split represented by the predictions file, e.g. val or test.",
    )
    parser.add_argument(
        "--ks",
        type=str,
        default=",".join(str(k) for k in DEFAULT_KS),
        help="Comma-separated cutoffs to report. Metrics above saved top-k are lower bounds.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <predictions parent>/prediction_analysis.",
    )
    parser.add_argument(
        "--max-failure-examples",
        type=int,
        default=200,
        help="Maximum strict top-10 miss rows to write to failure_examples.tsv.",
    )
    parser.add_argument(
        "--max-hub-docs",
        type=int,
        default=100,
        help="Maximum docs to write in each hubness table.",
    )
    return parser.parse_args()


def parse_ks(text: str) -> list[int]:
    try:
        ks = sorted({int(part.strip()) for part in text.split(",") if part.strip()})
    except ValueError as error:
        raise SystemExit("--ks must be a comma-separated list of positive integers.") from error
    if not ks or ks[0] <= 0:
        raise SystemExit("--ks must contain at least one positive integer.")
    return ks


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from error
    return rows


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=True)
        handle.write("\n")


def stringify_tsv_value(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.6f}"
    if isinstance(value, (list, tuple, set)):
        return "|".join(str(item) for item in value)
    return str(value)


def write_tsv(
    path: Path,
    fieldnames: list[str],
    rows: Iterable[dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    field: stringify_tsv_value(row.get(field, ""))
                    for field in fieldnames
                }
            )


def clean_sequence(sequence: str) -> str:
    return "".join(sequence.split()).upper()


def antibody_sequence_key(row: dict[str, str]) -> tuple[str, str]:
    return clean_sequence(row.get("ab_h_seq", "")), clean_sequence(row.get("ab_l_seq", ""))


def build_antibody_indexes(
    tables: TableManager,
) -> tuple[
    dict[tuple[str, str], set[str]],
    dict[str, set[str]],
    dict[str, set[str]],
]:
    by_sequence: dict[tuple[str, str], set[str]] = defaultdict(set)
    by_h123: dict[str, set[str]] = defaultdict(set)
    by_h3: dict[str, set[str]] = defaultdict(set)
    for row in tables.antibody_rows:
        ab_id = row["ab_id"]
        by_sequence[antibody_sequence_key(row)].add(ab_id)
        h123_cluster = row.get("ab_cluster_H123", "")
        if h123_cluster:
            by_h123[h123_cluster].add(ab_id)
        h3_cluster = row.get("ab_cluster_H3", "")
        if h3_cluster:
            by_h3[h3_cluster].add(ab_id)
    return by_sequence, by_h123, by_h3


def build_cover_maps_for_query(
    tables: TableManager,
    positive_ids: list[str],
    by_sequence: dict[tuple[str, str], set[str]],
    by_h123: dict[str, set[str]],
    by_h3: dict[str, set[str]],
) -> dict[str, dict[str, set[str]]]:
    cover_maps: dict[str, dict[str, set[str]]] = {
        mode: defaultdict(set) for mode in RANK_MODES
    }
    for positive_id in positive_ids:
        positive_row = tables.get_antibody(positive_id)
        cover_maps["strict"][positive_id].add(positive_id)

        sequence_key = antibody_sequence_key(positive_row)
        for candidate_id in by_sequence.get(sequence_key, set()):
            cover_maps["same_sequence"][candidate_id].add(positive_id)

        h123_cluster = positive_row.get("ab_cluster_H123", "")
        if h123_cluster:
            for candidate_id in by_h123.get(h123_cluster, set()):
                cover_maps["h123_cluster"][candidate_id].add(positive_id)

        h3_cluster = positive_row.get("ab_cluster_H3", "")
        if h3_cluster:
            for candidate_id in by_h3.get(h3_cluster, set()):
                cover_maps["h3_cluster"][candidate_id].add(positive_id)

    return cover_maps


def compute_mode_metrics(
    prediction_rows: list[dict[str, object]],
    cover_maps_by_query: dict[str, dict[str, dict[str, set[str]]]],
    positives_by_query: dict[str, list[str]],
    ks: list[int],
) -> dict[str, dict[str, float]]:
    metrics_by_mode: dict[str, dict[str, float]] = {}
    num_queries = len(prediction_rows)
    if num_queries == 0:
        raise ValueError("No predictions found.")

    for mode in RANK_MODES:
        recall_totals = {k: 0.0 for k in ks}
        hit_totals = {k: 0.0 for k in ks}
        ndcg_totals = {k: 0.0 for k in ks}
        mrr_totals = {k: 0.0 for k in ks}

        for prediction in prediction_rows:
            query_id = str(prediction["query_id"])
            ranked_ids = [
                str(item["id"])
                for item in (prediction.get("results", []) or [])
            ]
            positive_count = len(positives_by_query.get(query_id, []))
            if positive_count == 0:
                continue
            cover_map = cover_maps_by_query[query_id][mode]

            for k in ks:
                covered: set[str] = set()
                dcg = 0.0
                reciprocal_rank = 0.0
                for rank_index, doc_id in enumerate(ranked_ids[:k], start=1):
                    newly_covered = cover_map.get(doc_id, set()) - covered
                    if newly_covered:
                        if reciprocal_rank == 0.0:
                            reciprocal_rank = 1.0 / rank_index
                        dcg += len(newly_covered) / math.log2(rank_index + 1)
                        covered.update(newly_covered)
                recall_totals[k] += len(covered) / positive_count
                hit_totals[k] += 1.0 if covered else 0.0
                ideal_hits = min(positive_count, k)
                idcg = sum(
                    1.0 / math.log2(rank_index + 1)
                    for rank_index in range(1, ideal_hits + 1)
                )
                ndcg_totals[k] += dcg / idcg if idcg > 0 else 0.0
                mrr_totals[k] += reciprocal_rank

        metrics_by_mode[mode] = {}
        for k in ks:
            metrics_by_mode[mode][f"recall@{k}"] = recall_totals[k] / num_queries
            metrics_by_mode[mode][f"hits@{k}"] = hit_totals[k] / num_queries
            metrics_by_mode[mode][f"ndcg@{k}"] = ndcg_totals[k] / num_queries
            metrics_by_mode[mode][f"mrr@{k}"] = mrr_totals[k] / num_queries
    return metrics_by_mode


def find_best_rank(
    ranked_ids: list[str],
    ranked_scores: dict[str, float],
    cover_map: dict[str, set[str]],
) -> tuple[int | None, str, float | None]:
    for rank_index, doc_id in enumerate(ranked_ids, start=1):
        if cover_map.get(doc_id):
            return rank_index, doc_id, ranked_scores.get(doc_id)
    return None, "", None


def epitope_stats(pair_row: dict[str, str] | None) -> tuple[int, float | None]:
    if pair_row is None:
        return 0, None
    labels = pair_row.get("epitope_labels", "")
    if not labels:
        return 0, None
    positive_count = labels.count("1")
    return positive_count, positive_count / len(labels) if labels else None


def build_query_rank_rows(
    tables: TableManager,
    prediction_rows: list[dict[str, object]],
    split: str,
    cover_maps_by_query: dict[str, dict[str, dict[str, set[str]]]],
    positives_by_query: dict[str, list[str]],
) -> list[dict[str, object]]:
    first_pair_by_query: dict[str, dict[str, str]] = {}
    for pair_row in tables.get_split_pairs(split):
        first_pair_by_query.setdefault(pair_row["ag_id"], pair_row)

    query_rows: list[dict[str, object]] = []
    for prediction in prediction_rows:
        query_id = str(prediction["query_id"])
        results = prediction.get("results", []) or []
        ranked_ids = [str(item["id"]) for item in results]
        ranked_scores = {str(item["id"]): float(item["score"]) for item in results}

        antigen_row = tables.get_antigen(query_id)
        positive_ids = positives_by_query.get(query_id, [])
        best_by_mode = {
            mode: find_best_rank(
                ranked_ids=ranked_ids,
                ranked_scores=ranked_scores,
                cover_map=cover_maps_by_query[query_id][mode],
            )
            for mode in RANK_MODES
        }
        top1_id = ranked_ids[0] if ranked_ids else ""
        top1_row = tables.antibody_by_id.get(top1_id, {})
        top1_score = ranked_scores.get(top1_id) if top1_id else None
        epitope_positive_count, epitope_density = epitope_stats(
            first_pair_by_query.get(query_id)
        )

        query_rows.append(
            {
                "query_id": query_id,
                "ag_cluster": antigen_row.get("ag_cluster", ""),
                "ag_seq_len": len(antigen_row.get("ag_seq", "")),
                "resolution": antigen_row.get("resolution", ""),
                "num_strict_positives": len(positive_ids),
                "strict_positive_ids": positive_ids,
                "saved_top_k": len(ranked_ids),
                "top1_id": top1_id,
                "top1_score": top1_score,
                "top1_pdb_id": top1_row.get("pdb_id", ""),
                "top1_ab_cluster_H123": top1_row.get("ab_cluster_H123", ""),
                "best_strict_rank": best_by_mode["strict"][0],
                "best_same_sequence_rank": best_by_mode["same_sequence"][0],
                "best_h123_cluster_rank": best_by_mode["h123_cluster"][0],
                "best_h3_cluster_rank": best_by_mode["h3_cluster"][0],
                "best_strict_id": best_by_mode["strict"][1],
                "best_same_sequence_id": best_by_mode["same_sequence"][1],
                "best_h123_cluster_id": best_by_mode["h123_cluster"][1],
                "best_h3_cluster_id": best_by_mode["h3_cluster"][1],
                "strict_hit_at_10": int(
                    best_by_mode["strict"][0] is not None
                    and best_by_mode["strict"][0] <= 10
                ),
                "same_sequence_hit_at_10": int(
                    best_by_mode["same_sequence"][0] is not None
                    and best_by_mode["same_sequence"][0] <= 10
                ),
                "h123_cluster_hit_at_10": int(
                    best_by_mode["h123_cluster"][0] is not None
                    and best_by_mode["h123_cluster"][0] <= 10
                ),
                "h3_cluster_hit_at_10": int(
                    best_by_mode["h3_cluster"][0] is not None
                    and best_by_mode["h3_cluster"][0] <= 10
                ),
                "epitope_positive_count": epitope_positive_count,
                "epitope_density": epitope_density,
                "top10_ids": ranked_ids[:10],
            }
        )
    return query_rows


def rank_bucket(rank: int | None) -> str:
    if rank is None:
        return "missing_in_saved_topk"
    if rank == 1:
        return "1"
    if rank <= 5:
        return "2-5"
    if rank <= 10:
        return "6-10"
    if rank <= 50:
        return "11-50"
    if rank <= 100:
        return "51-100"
    return ">100"


def build_rank_distributions(query_rows: list[dict[str, object]]) -> dict[str, dict[str, int]]:
    distributions: dict[str, dict[str, int]] = {}
    for mode in RANK_MODES:
        field = f"best_{mode}_rank"
        counter = Counter(rank_bucket(row.get(field)) for row in query_rows)
        distributions[mode] = dict(sorted(counter.items()))
    return distributions


def build_hubness_rows(
    tables: TableManager,
    counter: Counter[str],
    total_queries: int,
    max_rows: int,
    by_sequence: dict[tuple[str, str], set[str]],
    by_h123: dict[str, set[str]],
    by_h3: dict[str, set[str]],
) -> list[dict[str, object]]:
    rows = []
    for ab_id, count in counter.most_common(max_rows):
        antibody_row = tables.antibody_by_id.get(ab_id, {})
        sequence_key = antibody_sequence_key(antibody_row) if antibody_row else ("", "")
        h123_cluster = antibody_row.get("ab_cluster_H123", "")
        h3_cluster = antibody_row.get("ab_cluster_H3", "")
        rows.append(
            {
                "ab_id": ab_id,
                "count": count,
                "fraction_of_queries": count / total_queries if total_queries else 0.0,
                "pdb_id": antibody_row.get("pdb_id", ""),
                "ab_type": antibody_row.get("ab_type", ""),
                "ab_h_len": len(antibody_row.get("ab_h_seq", "")),
                "ab_l_len": len(antibody_row.get("ab_l_seq", "")),
                "same_sequence_corpus_size": len(by_sequence.get(sequence_key, set())),
                "h123_cluster": h123_cluster,
                "h123_cluster_corpus_size": len(by_h123.get(h123_cluster, set()))
                if h123_cluster
                else 0,
                "h3_cluster": h3_cluster,
                "h3_cluster_corpus_size": len(by_h3.get(h3_cluster, set()))
                if h3_cluster
                else 0,
            }
        )
    return rows


def build_metric_rows(metrics_by_mode: dict[str, dict[str, float]]) -> list[dict[str, object]]:
    rows = []
    for mode in RANK_MODES:
        for metric_name, value in sorted(metrics_by_mode[mode].items()):
            rows.append({"mode": mode, "metric": metric_name, "value": value})
    return rows


def resolve_output_dir(predictions_path: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir.resolve()
    return (predictions_path.resolve().parent / "prediction_analysis").resolve()


def main() -> None:
    args = parse_args()
    ks = parse_ks(args.ks)
    if args.max_failure_examples < 0:
        raise SystemExit("--max-failure-examples must be >= 0.")
    if args.max_hub_docs <= 0:
        raise SystemExit("--max-hub-docs must be > 0.")

    benchmark_dir = args.benchmark_dir.resolve()
    predictions_path = args.predictions.resolve()
    output_dir = resolve_output_dir(predictions_path, args.output_dir)

    tables = TableManager(benchmark_dir)
    prediction_rows = read_jsonl(predictions_path)
    by_sequence, by_h123, by_h3 = build_antibody_indexes(tables)

    positives_by_query = {
        query_id: tables.get_positive_ab_ids(args.split, query_id)
        for query_id in sorted({str(row["query_id"]) for row in prediction_rows})
    }
    cover_maps_by_query = {
        query_id: build_cover_maps_for_query(
            tables=tables,
            positive_ids=positive_ids,
            by_sequence=by_sequence,
            by_h123=by_h123,
            by_h3=by_h3,
        )
        for query_id, positive_ids in positives_by_query.items()
    }

    metrics_by_mode = compute_mode_metrics(
        prediction_rows=prediction_rows,
        cover_maps_by_query=cover_maps_by_query,
        positives_by_query=positives_by_query,
        ks=ks,
    )
    query_rows = build_query_rank_rows(
        tables=tables,
        prediction_rows=prediction_rows,
        split=args.split,
        cover_maps_by_query=cover_maps_by_query,
        positives_by_query=positives_by_query,
    )
    rank_distributions = build_rank_distributions(query_rows)

    top1_counter: Counter[str] = Counter()
    top10_counter: Counter[str] = Counter()
    saved_top_k = 0
    for prediction in prediction_rows:
        ranked_ids = [
            str(item["id"])
            for item in (prediction.get("results", []) or [])
        ]
        saved_top_k = max(saved_top_k, len(ranked_ids))
        if ranked_ids:
            top1_counter[ranked_ids[0]] += 1
            top10_counter.update(ranked_ids[:10])

    hubness_top1_rows = build_hubness_rows(
        tables=tables,
        counter=top1_counter,
        total_queries=len(prediction_rows),
        max_rows=args.max_hub_docs,
        by_sequence=by_sequence,
        by_h123=by_h123,
        by_h3=by_h3,
    )
    hubness_top10_rows = build_hubness_rows(
        tables=tables,
        counter=top10_counter,
        total_queries=len(prediction_rows),
        max_rows=args.max_hub_docs,
        by_sequence=by_sequence,
        by_h123=by_h123,
        by_h3=by_h3,
    )

    failure_rows = [
        row for row in query_rows if str(row.get("strict_hit_at_10", "0")) != "1"
    ]
    failure_rows = sorted(
        failure_rows,
        key=lambda row: (
            row.get("best_h123_cluster_rank") is None,
            row.get("best_same_sequence_rank") is None,
            row.get("best_strict_rank") is None,
            int(row.get("ag_seq_len", 0)),
        ),
    )

    warnings = []
    if saved_top_k < max(ks):
        warnings.append(
            "Some requested ks exceed the saved prediction depth. "
            f"saved_top_k={saved_top_k}, max_k={max(ks)}; those metrics are lower bounds. "
            "Re-run evaluation with --top-k >= max_k for exact values."
        )

    summary = {
        "benchmark_dir": str(benchmark_dir),
        "predictions": str(predictions_path),
        "split": args.split,
        "queries": len(prediction_rows),
        "saved_top_k": saved_top_k,
        "ks": ks,
        "metrics": metrics_by_mode,
        "rank_distributions": rank_distributions,
        "top1_hubness_max_count": hubness_top1_rows[0]["count"] if hubness_top1_rows else 0,
        "top10_hubness_max_count": hubness_top10_rows[0]["count"] if hubness_top10_rows else 0,
        "warnings": warnings,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", summary)
    write_tsv(output_dir / "metrics.tsv", ["mode", "metric", "value"], build_metric_rows(metrics_by_mode))
    write_tsv(output_dir / "query_ranks.tsv", QUERY_RANK_FIELDS, query_rows)
    write_tsv(
        output_dir / "failure_examples.tsv",
        QUERY_RANK_FIELDS,
        failure_rows[: args.max_failure_examples],
    )
    write_tsv(output_dir / "hubness_top1.tsv", HUBNESS_FIELDS, hubness_top1_rows)
    write_tsv(output_dir / "hubness_top10.tsv", HUBNESS_FIELDS, hubness_top10_rows)

    print("Finished Phase I prediction analysis.")
    print(f"  benchmark dir: {benchmark_dir}")
    print(f"  predictions: {predictions_path}")
    print(f"  split: {args.split}")
    print(f"  saved top-k: {saved_top_k}")
    print(f"  output dir: {output_dir}")
    for mode in RANK_MODES:
        metrics = metrics_by_mode[mode]
        recall_items = [
            f"recall@{k}={metrics[f'recall@{k}']:.6f}"
            for k in ks
            if f"recall@{k}" in metrics
        ]
        print(f"  {mode}: " + ", ".join(recall_items))
    if warnings:
        for warning in warnings:
            print(f"  warning: {warning}")


if __name__ == "__main__":
    main()
