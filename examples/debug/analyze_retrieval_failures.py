from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase1_retrieval_data import DEFAULT_BENCHMARK_DIR, TableManager


DEFAULT_PREFIX_LENGTH = 512
LENGTH_BUCKETS = [256, 512, 768]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze Phase I retrieval predictions to diagnose whether failures look more like "
            "antigen truncation, insufficient hard negatives, or weak encoder representations."
        )
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Strict deduplicated benchmark directory.",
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
        choices=["val", "test"],
        help="Benchmark split represented by the predictions file.",
    )
    parser.add_argument(
        "--prefix-length",
        type=int,
        default=DEFAULT_PREFIX_LENGTH,
        help="Prefix length used to estimate antigen truncation coverage.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to a sibling folder next to predictions.jsonl.",
    )
    parser.add_argument(
        "--max-query-rows",
        type=int,
        default=200,
        help="How many query rows to keep in the human-readable failure sample table.",
    )
    return parser.parse_args()


QUERY_ANALYSIS_FIELDS = [
    "query_id",
    "ag_seq_len",
    "ag_length_bucket",
    "num_positives",
    "saved_top_k",
    "hit_at_1",
    "hit_at_5",
    "hit_at_10",
    "best_positive_rank_in_saved_topk",
    "best_positive_id_in_saved_topk",
    "best_positive_score_in_saved_topk",
    "top1_id",
    "top1_score",
    "top1_is_positive",
    "top1_wrong_id",
    "top1_wrong_score",
    "top1_wrong_same_h123_as_any_positive",
    "top1_wrong_same_h3_as_any_positive",
    "same_h123_wrong_count_top10",
    "same_h3_wrong_count_top10",
    "epitope_positive_count",
    "epitope_prefix_positive_count",
    "epitope_prefix_coverage",
    "epitope_prefix_bucket",
    "failure_hint",
]


SUMMARY_FIELDS = [
    "group_type",
    "group_name",
    "queries",
    "hit_at_1",
    "hit_at_5",
    "hit_at_10",
    "mean_best_positive_rank_in_saved_topk",
    "same_h123_top1_wrong_rate",
    "same_h3_top1_wrong_rate",
    "mean_epitope_prefix_coverage",
]


def read_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)
        handle.write("\n")


def format_float(value: float | None, digits: int = 6) -> str:
    if value is None or math.isnan(value):
        return ""
    return f"{value:.{digits}f}"


def antigen_length_bucket(length: int) -> str:
    if length <= LENGTH_BUCKETS[0]:
        return f"<= {LENGTH_BUCKETS[0]}"
    if length <= LENGTH_BUCKETS[1]:
        return f"{LENGTH_BUCKETS[0] + 1}-{LENGTH_BUCKETS[1]}"
    if length <= LENGTH_BUCKETS[2]:
        return f"{LENGTH_BUCKETS[1] + 1}-{LENGTH_BUCKETS[2]}"
    return f"> {LENGTH_BUCKETS[2]}"


def epitope_prefix_stats(epitope_labels: str, prefix_length: int) -> tuple[int, int, float | None, str]:
    if not epitope_labels:
        return 0, 0, None, "na"
    positive_positions = [index for index, flag in enumerate(epitope_labels, start=1) if flag == "1"]
    if not positive_positions:
        return 0, 0, None, "na"
    prefix_positive_count = sum(1 for position in positive_positions if position <= prefix_length)
    total_positive_count = len(positive_positions)
    coverage = prefix_positive_count / total_positive_count
    if coverage >= 0.95:
        bucket = ">=0.95"
    elif coverage >= 0.8:
        bucket = "0.80-0.95"
    elif coverage >= 0.5:
        bucket = "0.50-0.80"
    else:
        bucket = "<0.50"
    return total_positive_count, prefix_positive_count, coverage, bucket


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def classify_failure_hint(row: dict[str, object]) -> str:
    hit_at_10 = row["hit_at_10"] == "1"
    if hit_at_10:
        return "resolved_in_top10"

    epitope_bucket = row["epitope_prefix_bucket"]
    same_h123 = row["top1_wrong_same_h123_as_any_positive"] == "1"
    same_h3 = row["top1_wrong_same_h3_as_any_positive"] == "1"
    if epitope_bucket in {"<0.50", "0.50-0.80"}:
        return "likely_antigen_truncation"
    if same_h123 or same_h3:
        return "likely_hard_negative_issue"
    return "likely_backbone_or_objective_limit"


def build_query_analysis(
    tables: TableManager,
    prediction_rows: list[dict[str, object]],
    split: str,
    prefix_length: int,
) -> list[dict[str, object]]:
    analysis_rows: list[dict[str, object]] = []
    query_pair_rows: dict[str, dict[str, str]] = {}
    for split_pair in tables.get_split_pairs(split):
        query_pair_rows.setdefault(split_pair["ag_id"], tables.get_pair(split_pair["pair_id"]))

    for prediction in prediction_rows:
        query_id = str(prediction["query_id"])
        results = prediction.get("results", []) or []
        ranked_ids = [str(item["id"]) for item in results]
        ranked_scores = {str(item["id"]): float(item["score"]) for item in results}

        antigen = tables.get_antigen(query_id)
        positive_ids = tables.get_positive_ab_ids(split, query_id)
        positive_id_set = set(positive_ids)
        positive_abs = [tables.get_antibody(ab_id) for ab_id in positive_ids]
        positive_h123_clusters = {row.get("ab_cluster_H123", "") for row in positive_abs if row.get("ab_cluster_H123", "")}
        positive_h3_clusters = {row.get("ab_cluster_H3", "") for row in positive_abs if row.get("ab_cluster_H3", "")}

        best_positive_rank = None
        best_positive_id = ""
        best_positive_score = None
        for rank_index, doc_id in enumerate(ranked_ids, start=1):
            if doc_id in positive_id_set:
                best_positive_rank = rank_index
                best_positive_id = doc_id
                best_positive_score = ranked_scores.get(doc_id)
                break

        top1_id = ranked_ids[0] if ranked_ids else ""
        top1_score = ranked_scores.get(top1_id) if top1_id else None
        top1_is_positive = top1_id in positive_id_set if top1_id else False
        top1_wrong_id = "" if top1_is_positive else top1_id
        top1_wrong_score = None if top1_is_positive else top1_score

        top10_wrong_ids = [doc_id for doc_id in ranked_ids[:10] if doc_id not in positive_id_set]
        top1_wrong_same_h123 = False
        top1_wrong_same_h3 = False
        same_h123_wrong_count_top10 = 0
        same_h3_wrong_count_top10 = 0
        for index, wrong_id in enumerate(top10_wrong_ids):
            wrong_ab = tables.get_antibody(wrong_id)
            same_h123 = bool(positive_h123_clusters) and wrong_ab.get("ab_cluster_H123", "") in positive_h123_clusters
            same_h3 = bool(positive_h3_clusters) and wrong_ab.get("ab_cluster_H3", "") in positive_h3_clusters
            if same_h123:
                same_h123_wrong_count_top10 += 1
            if same_h3:
                same_h3_wrong_count_top10 += 1
            if index == 0:
                top1_wrong_same_h123 = same_h123
                top1_wrong_same_h3 = same_h3

        pair_row = query_pair_rows.get(query_id, {})
        epitope_labels = pair_row.get("epitope_labels", "")
        epitope_total, epitope_prefix_count, epitope_prefix_coverage, epitope_prefix_bucket = epitope_prefix_stats(
            epitope_labels=epitope_labels,
            prefix_length=prefix_length,
        )

        row = {
            "query_id": query_id,
            "ag_seq_len": str(len(antigen.get("ag_seq", ""))),
            "ag_length_bucket": antigen_length_bucket(len(antigen.get("ag_seq", ""))),
            "num_positives": str(len(positive_ids)),
            "saved_top_k": str(len(ranked_ids)),
            "hit_at_1": "1" if best_positive_rank == 1 else "0",
            "hit_at_5": "1" if best_positive_rank is not None and best_positive_rank <= 5 else "0",
            "hit_at_10": "1" if best_positive_rank is not None and best_positive_rank <= 10 else "0",
            "best_positive_rank_in_saved_topk": "" if best_positive_rank is None else str(best_positive_rank),
            "best_positive_id_in_saved_topk": best_positive_id,
            "best_positive_score_in_saved_topk": format_float(best_positive_score),
            "top1_id": top1_id,
            "top1_score": format_float(top1_score),
            "top1_is_positive": "1" if top1_is_positive else "0",
            "top1_wrong_id": top1_wrong_id,
            "top1_wrong_score": format_float(top1_wrong_score),
            "top1_wrong_same_h123_as_any_positive": "1" if top1_wrong_same_h123 else "0",
            "top1_wrong_same_h3_as_any_positive": "1" if top1_wrong_same_h3 else "0",
            "same_h123_wrong_count_top10": str(same_h123_wrong_count_top10),
            "same_h3_wrong_count_top10": str(same_h3_wrong_count_top10),
            "epitope_positive_count": str(epitope_total),
            "epitope_prefix_positive_count": str(epitope_prefix_count),
            "epitope_prefix_coverage": format_float(epitope_prefix_coverage),
            "epitope_prefix_bucket": epitope_prefix_bucket,
        }
        row["failure_hint"] = classify_failure_hint(row)
        analysis_rows.append(row)

    return analysis_rows


def aggregate_summary(rows: list[dict[str, object]], group_key: str, group_type: str) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[str(row[group_key])].append(row)

    summary_rows: list[dict[str, object]] = []
    for key in sorted(grouped):
        group_rows = grouped[key]
        best_ranks = [
            float(row["best_positive_rank_in_saved_topk"])
            for row in group_rows
            if row["best_positive_rank_in_saved_topk"]
        ]
        prefix_coverages = [
            float(row["epitope_prefix_coverage"])
            for row in group_rows
            if row["epitope_prefix_coverage"]
        ]
        summary_rows.append(
            {
                "group_type": group_type,
                "group_name": key,
                "queries": str(len(group_rows)),
                "hit_at_1": format_float(sum(row["hit_at_1"] == "1" for row in group_rows) / len(group_rows)),
                "hit_at_5": format_float(sum(row["hit_at_5"] == "1" for row in group_rows) / len(group_rows)),
                "hit_at_10": format_float(sum(row["hit_at_10"] == "1" for row in group_rows) / len(group_rows)),
                "mean_best_positive_rank_in_saved_topk": format_float(mean(best_ranks)),
                "same_h123_top1_wrong_rate": format_float(
                    sum(row["top1_wrong_same_h123_as_any_positive"] == "1" for row in group_rows) / len(group_rows)
                ),
                "same_h3_top1_wrong_rate": format_float(
                    sum(row["top1_wrong_same_h3_as_any_positive"] == "1" for row in group_rows) / len(group_rows)
                ),
                "mean_epitope_prefix_coverage": format_float(mean(prefix_coverages)),
            }
        )
    return summary_rows


def build_overall_summary(rows: list[dict[str, object]], split: str, prefix_length: int) -> dict[str, object]:
    failure_counter = Counter(str(row["failure_hint"]) for row in rows)
    length_counter = Counter(str(row["ag_length_bucket"]) for row in rows)
    prefix_counter = Counter(str(row["epitope_prefix_bucket"]) for row in rows)
    return {
        "split": split,
        "queries": len(rows),
        "prefix_length": prefix_length,
        "hit_at_1": sum(row["hit_at_1"] == "1" for row in rows) / len(rows),
        "hit_at_5": sum(row["hit_at_5"] == "1" for row in rows) / len(rows),
        "hit_at_10": sum(row["hit_at_10"] == "1" for row in rows) / len(rows),
        "same_h123_top1_wrong_rate": sum(
            row["top1_wrong_same_h123_as_any_positive"] == "1" for row in rows
        ) / len(rows),
        "same_h3_top1_wrong_rate": sum(
            row["top1_wrong_same_h3_as_any_positive"] == "1" for row in rows
        ) / len(rows),
        "failure_hint_counts": dict(sorted(failure_counter.items())),
        "ag_length_bucket_counts": dict(sorted(length_counter.items())),
        "epitope_prefix_bucket_counts": dict(sorted(prefix_counter.items())),
    }


def sort_failure_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    def sort_key(row: dict[str, object]) -> tuple[int, float, int]:
        hit_at_10 = row["hit_at_10"] == "1"
        coverage = float(row["epitope_prefix_coverage"]) if row["epitope_prefix_coverage"] else -1.0
        rank = int(row["best_positive_rank_in_saved_topk"]) if row["best_positive_rank_in_saved_topk"] else 10**9
        return (1 if hit_at_10 else 0, -coverage, rank)

    return sorted(rows, key=sort_key)


def resolve_output_dir(predictions_path: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir.resolve()
    return (predictions_path.resolve().parent / "failure_analysis").resolve()


def main() -> None:
    args = parse_args()
    benchmark_dir = args.benchmark_dir.resolve()
    predictions_path = args.predictions.resolve()
    output_dir = resolve_output_dir(predictions_path, args.output_dir)

    tables = TableManager(benchmark_dir)
    prediction_rows = read_jsonl(predictions_path)
    analysis_rows = build_query_analysis(
        tables=tables,
        prediction_rows=prediction_rows,
        split=args.split,
        prefix_length=args.prefix_length,
    )

    overall_summary = build_overall_summary(
        rows=analysis_rows,
        split=args.split,
        prefix_length=args.prefix_length,
    )
    length_summary = aggregate_summary(analysis_rows, group_key="ag_length_bucket", group_type="ag_length_bucket")
    prefix_summary = aggregate_summary(analysis_rows, group_key="epitope_prefix_bucket", group_type="epitope_prefix_bucket")
    hint_summary = aggregate_summary(analysis_rows, group_key="failure_hint", group_type="failure_hint")

    sorted_rows = sort_failure_rows(analysis_rows)
    write_json(output_dir / "overall_summary.json", overall_summary)
    write_tsv(output_dir / "query_analysis.tsv", QUERY_ANALYSIS_FIELDS, analysis_rows)
    write_tsv(output_dir / "query_failure_samples.tsv", QUERY_ANALYSIS_FIELDS, sorted_rows[: args.max_query_rows])
    write_tsv(output_dir / "summary_by_ag_length.tsv", SUMMARY_FIELDS, length_summary)
    write_tsv(output_dir / "summary_by_epitope_prefix.tsv", SUMMARY_FIELDS, prefix_summary)
    write_tsv(output_dir / "summary_by_failure_hint.tsv", SUMMARY_FIELDS, hint_summary)

    print("Finished retrieval failure analysis.")
    print(f"  benchmark dir: {benchmark_dir}")
    print(f"  predictions: {predictions_path}")
    print(f"  split: {args.split}")
    print(f"  output dir: {output_dir}")
    print(f"  queries analyzed: {len(analysis_rows)}")
    print(f"  hit@1: {overall_summary['hit_at_1']:.6f}")
    print(f"  hit@5: {overall_summary['hit_at_5']:.6f}")
    print(f"  hit@10: {overall_summary['hit_at_10']:.6f}")
    print(
        "  same_h123_top1_wrong_rate: "
        f"{overall_summary['same_h123_top1_wrong_rate']:.6f}"
    )
    print(
        "  same_h3_top1_wrong_rate: "
        f"{overall_summary['same_h3_top1_wrong_rate']:.6f}"
    )
    print(
        "  failure hint counts: "
        + json.dumps(overall_summary['failure_hint_counts'], ensure_ascii=False)
    )


if __name__ == "__main__":
    main()

