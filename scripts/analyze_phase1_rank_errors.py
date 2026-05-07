from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    SequenceFormatter,
    TableManager,
)


RANK_BUCKETS = ["1-10", "11-50", "51-100", ">100"]
ERROR_TYPES = [
    "positive",
    "same_sequence",
    "same_pdb",
    "same_H123",
    "same_H3",
    "same_CDR_H123",
    "same_CDR_H3",
    "unrelated",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze Phase I retrieval prediction ranks and top-k false positives."
        ),
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Benchmark directory containing antibody.tsv and positive_pairs.tsv.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Benchmark split used to create the predictions.",
    )
    parser.add_argument(
        "--corpus-scope",
        type=str,
        default="split",
        choices=["split", "global"],
        help="Corpus scope used to create the predictions.",
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help=(
            "Run name and predictions path as NAME=PATH. Can be repeated. "
            "PATH must point to predictions.jsonl from evaluate_phase1_retrieval.py "
            "--save-predictions."
        ),
    )
    parser.add_argument(
        "--base-run",
        type=str,
        default=None,
        help="Optional run name used as the baseline for movement analysis.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory for summary.json and CSV diagnostics.",
    )
    parser.add_argument(
        "--top-error-k",
        type=int,
        default=10,
        help="Analyze false positives in the first K ranked documents.",
    )
    return parser.parse_args()


def parse_run_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    seen_names: set[str] = set()
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"--run must be NAME=PATH, got {spec!r}.")
        name, raw_path = spec.split("=", 1)
        name = name.strip()
        path = Path(raw_path).expanduser()
        if not name:
            raise SystemExit(f"--run has an empty NAME: {spec!r}.")
        if name in seen_names:
            raise SystemExit(f"Duplicate run name: {name}.")
        if not path.exists():
            raise SystemExit(f"Predictions file does not exist for {name}: {path}.")
        parsed.append((name, path))
        seen_names.add(name)
    return parsed


def normalize_sequence(sequence: str | None) -> str:
    return (sequence or "").replace(" ", "").strip().upper()


def normalize_optional_id(value: str | None) -> str:
    normalized = (value or "").strip().upper()
    if normalized in {"", "NA", "N/A", "NONE", "NULL", "NAN"}:
        return ""
    return normalized


def load_predictions(path: Path) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = row.get("query_id")
            results = row.get("results")
            if not query_id or not isinstance(results, list):
                raise ValueError(
                    f"Invalid predictions row at {path}:{line_number}."
                )
            predictions[query_id] = results
    return predictions


def antibody_signature(row: dict[str, str]) -> tuple[str, str]:
    return (
        normalize_sequence(row.get("ab_h_seq")),
        normalize_sequence(row.get("ab_l_seq")),
    )


def build_positive_features(
    tables: TableManager,
    qrels: dict[str, dict[str, int]],
) -> dict[str, dict[str, set[str]]]:
    features_by_query: dict[str, dict[str, set[str]]] = {}
    for query_id, positives in qrels.items():
        features = {
            "ids": set(),
            "sequences": set(),
            "pdb_ids": set(),
            "h123_clusters": set(),
            "h3_clusters": set(),
            "cdr_h123": set(),
            "cdr_h3": set(),
        }
        for ab_id in positives:
            row = tables.get_antibody(ab_id)
            features["ids"].add(ab_id)
            features["sequences"].add("|".join(antibody_signature(row)))
            pdb_id = normalize_optional_id(row.get("pdb_id"))
            if pdb_id:
                features["pdb_ids"].add(pdb_id)
            h123 = normalize_optional_id(row.get("ab_cluster_H123"))
            if h123:
                features["h123_clusters"].add(h123)
            h3 = normalize_optional_id(row.get("ab_cluster_H3"))
            if h3:
                features["h3_clusters"].add(h3)
            cdr_h123 = normalize_sequence(row.get("CDR_H123"))
            if cdr_h123:
                features["cdr_h123"].add(cdr_h123)
            cdr_h3 = normalize_sequence(row.get("CDR_H3"))
            if cdr_h3:
                features["cdr_h3"].add(cdr_h3)
        features_by_query[query_id] = features
    return features_by_query


def classify_antibody(
    tables: TableManager,
    query_positive_features: dict[str, set[str]],
    ab_id: str,
) -> dict[str, Any]:
    if ab_id in query_positive_features["ids"]:
        return {
            "primary_error_type": "positive",
            "is_positive": True,
            "same_sequence": False,
            "same_pdb": False,
            "same_H123": False,
            "same_H3": False,
            "same_CDR_H123": False,
            "same_CDR_H3": False,
        }

    row = tables.get_antibody(ab_id)
    sequence_key = "|".join(antibody_signature(row))
    pdb_id = normalize_optional_id(row.get("pdb_id"))
    h123 = normalize_optional_id(row.get("ab_cluster_H123"))
    h3 = normalize_optional_id(row.get("ab_cluster_H3"))
    cdr_h123 = normalize_sequence(row.get("CDR_H123"))
    cdr_h3 = normalize_sequence(row.get("CDR_H3"))
    flags = {
        "same_sequence": sequence_key in query_positive_features["sequences"],
        "same_pdb": bool(pdb_id and pdb_id in query_positive_features["pdb_ids"]),
        "same_H123": bool(h123 and h123 in query_positive_features["h123_clusters"]),
        "same_H3": bool(h3 and h3 in query_positive_features["h3_clusters"]),
        "same_CDR_H123": bool(cdr_h123 and cdr_h123 in query_positive_features["cdr_h123"]),
        "same_CDR_H3": bool(cdr_h3 and cdr_h3 in query_positive_features["cdr_h3"]),
    }
    primary = "unrelated"
    for candidate in ERROR_TYPES[1:-1]:
        if flags[candidate]:
            primary = candidate
            break
    return {
        "primary_error_type": primary,
        "is_positive": False,
        **flags,
    }


def rank_bucket(rank: int | None, top_k: int) -> str:
    if rank is None or rank > top_k:
        return f">{top_k}"
    if rank <= 10:
        return "1-10"
    if rank <= 50:
        return "11-50"
    if rank <= 100:
        return "51-100"
    return f">{top_k}"


def analyze_run(
    *,
    run_name: str,
    predictions: dict[str, list[dict[str, Any]]],
    qrels: dict[str, dict[str, int]],
    tables: TableManager,
    positive_features: dict[str, dict[str, set[str]]],
    top_error_k: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    query_rows: list[dict[str, Any]] = []
    false_positive_rows: list[dict[str, Any]] = []
    bucket_counts: Counter[str] = Counter()
    hit_counts: Counter[int] = Counter()
    mrr10_total = 0.0
    top_fp_type_counts: Counter[str] = Counter()
    top_fp_flag_counts: Counter[str] = Counter()
    top1_type_counts: Counter[str] = Counter()
    cutoffs = [1, 5, 10, 50, 100]

    for query_id in sorted(qrels):
        ranked = predictions.get(query_id, [])
        positives = set(qrels[query_id])
        best_rank = None
        best_positive_id = ""
        best_positive_score = ""
        top1_id = ranked[0].get("id", "") if ranked else ""
        top1_score = ranked[0].get("score", "") if ranked else ""
        top1_type = ""
        if top1_id:
            top1_type = classify_antibody(
                tables=tables,
                query_positive_features=positive_features[query_id],
                ab_id=top1_id,
            )["primary_error_type"]
            top1_type_counts[top1_type] += 1

        for index, item in enumerate(ranked, start=1):
            ab_id = item.get("id", "")
            if ab_id in positives:
                best_rank = index
                best_positive_id = ab_id
                best_positive_score = item.get("score", "")
                break

        for cutoff in cutoffs:
            if best_rank is not None and best_rank <= cutoff:
                hit_counts[cutoff] += 1
        if best_rank is not None and best_rank <= 10:
            mrr10_total += 1.0 / best_rank

        bucket = rank_bucket(best_rank, top_k=100)
        bucket_counts[bucket] += 1
        query_rows.append(
            {
                "run": run_name,
                "query_id": query_id,
                "num_positives": len(positives),
                "best_positive_rank": best_rank or "",
                "best_positive_id": best_positive_id,
                "best_positive_score": best_positive_score,
                "rank_bucket": bucket,
                "top1_id": top1_id,
                "top1_score": top1_score,
                "top1_type": top1_type,
                "positive_ids": "|".join(sorted(positives)),
            }
        )

        for index, item in enumerate(ranked[:top_error_k], start=1):
            ab_id = item.get("id", "")
            if not ab_id or ab_id in positives:
                continue
            classification = classify_antibody(
                tables=tables,
                query_positive_features=positive_features[query_id],
                ab_id=ab_id,
            )
            primary = classification["primary_error_type"]
            top_fp_type_counts[primary] += 1
            for flag_name in ERROR_TYPES[1:-1]:
                if classification[flag_name]:
                    top_fp_flag_counts[flag_name] += 1
            false_positive_rows.append(
                {
                    "run": run_name,
                    "query_id": query_id,
                    "rank": index,
                    "ab_id": ab_id,
                    "score": item.get("score", ""),
                    "primary_error_type": primary,
                    "same_sequence": int(classification["same_sequence"]),
                    "same_pdb": int(classification["same_pdb"]),
                    "same_H123": int(classification["same_H123"]),
                    "same_H3": int(classification["same_H3"]),
                    "same_CDR_H123": int(classification["same_CDR_H123"]),
                    "same_CDR_H3": int(classification["same_CDR_H3"]),
                    "positive_ids": "|".join(sorted(positives)),
                }
            )

    num_queries = len(qrels)
    summary = {
        "run": run_name,
        "num_queries": num_queries,
        "rank_bucket_counts": {bucket: bucket_counts.get(bucket, 0) for bucket in RANK_BUCKETS},
        "rank_bucket_rates": {
            bucket: bucket_counts.get(bucket, 0) / num_queries for bucket in RANK_BUCKETS
        },
        "hits": {f"hits@{k}": hit_counts[k] / num_queries for k in cutoffs},
        "mrr@10": mrr10_total / num_queries,
        f"top{top_error_k}_false_positive_primary_type_counts": dict(
            sorted(top_fp_type_counts.items())
        ),
        f"top{top_error_k}_false_positive_flag_counts": dict(
            sorted(top_fp_flag_counts.items())
        ),
        "top1_type_counts": dict(sorted(top1_type_counts.items())),
    }
    return summary, query_rows, false_positive_rows


def build_movement_rows(
    *,
    base_name: str,
    base_rows: list[dict[str, Any]],
    other_name: str,
    other_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    base_by_query = {row["query_id"]: row for row in base_rows}
    movement_rows: list[dict[str, Any]] = []
    transition_counts: Counter[str] = Counter()
    improved_top10 = 0
    lost_top10 = 0
    gained_top10 = 0

    for row in other_rows:
        query_id = row["query_id"]
        base = base_by_query[query_id]
        base_bucket = base["rank_bucket"]
        other_bucket = row["rank_bucket"]
        transition_counts[f"{base_bucket}->{other_bucket}"] += 1
        base_rank = int(base["best_positive_rank"]) if base["best_positive_rank"] else 101
        other_rank = int(row["best_positive_rank"]) if row["best_positive_rank"] else 101
        if other_rank < base_rank:
            improved_top10 += int(other_rank <= 10)
        if base_rank <= 10 < other_rank:
            lost_top10 += 1
        if other_rank <= 10 < base_rank:
            gained_top10 += 1
        movement_rows.append(
            {
                "base_run": base_name,
                "run": other_name,
                "query_id": query_id,
                "base_rank": base["best_positive_rank"],
                "run_rank": row["best_positive_rank"],
                "rank_delta": (
                    ""
                    if not base["best_positive_rank"] or not row["best_positive_rank"]
                    else int(row["best_positive_rank"]) - int(base["best_positive_rank"])
                ),
                "base_bucket": base_bucket,
                "run_bucket": other_bucket,
                "base_top1_type": base["top1_type"],
                "run_top1_type": row["top1_type"],
                "base_top1_id": base["top1_id"],
                "run_top1_id": row["top1_id"],
            }
        )

    summary = {
        "base_run": base_name,
        "run": other_name,
        "transition_counts": dict(sorted(transition_counts.items())),
        "gained_top10_queries": gained_top10,
        "lost_top10_queries": lost_top10,
        "improved_into_top10_queries": improved_top10,
    }
    return summary, movement_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if args.top_error_k <= 0:
        raise SystemExit("--top-error-k must be > 0.")

    run_specs = parse_run_specs(args.run)
    run_names = [name for name, _ in run_specs]
    if args.base_run is not None and args.base_run not in run_names:
        raise SystemExit(
            f"--base-run {args.base_run!r} is not among run names: {run_names}."
        )

    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=SequenceFormatter())
    _, _, qrels = builder.build_ir_dataset(
        split=args.split,
        corpus_scope=args.corpus_scope,
    )
    positive_features = build_positive_features(tables=tables, qrels=qrels)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    all_query_rows: list[dict[str, Any]] = []
    all_false_positive_rows: list[dict[str, Any]] = []
    query_rows_by_run: dict[str, list[dict[str, Any]]] = {}

    for run_name, predictions_path in run_specs:
        predictions = load_predictions(predictions_path)
        summary, query_rows, false_positive_rows = analyze_run(
            run_name=run_name,
            predictions=predictions,
            qrels=qrels,
            tables=tables,
            positive_features=positive_features,
            top_error_k=args.top_error_k,
        )
        summary["predictions_path"] = str(predictions_path)
        summaries.append(summary)
        query_rows_by_run[run_name] = query_rows
        all_query_rows.extend(query_rows)
        all_false_positive_rows.extend(false_positive_rows)

    movement_summaries: list[dict[str, Any]] = []
    all_movement_rows: list[dict[str, Any]] = []
    if args.base_run is not None:
        base_rows = query_rows_by_run[args.base_run]
        for run_name in run_names:
            if run_name == args.base_run:
                continue
            movement_summary, movement_rows = build_movement_rows(
                base_name=args.base_run,
                base_rows=base_rows,
                other_name=run_name,
                other_rows=query_rows_by_run[run_name],
            )
            movement_summaries.append(movement_summary)
            all_movement_rows.extend(movement_rows)

    output = {
        "split": args.split,
        "corpus_scope": args.corpus_scope,
        "top_error_k": args.top_error_k,
        "summaries": summaries,
        "movement_summaries": movement_summaries,
    }
    summary_path = args.output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, ensure_ascii=True)
    write_csv(args.output_dir / "query_rank_buckets.csv", all_query_rows)
    write_csv(args.output_dir / "top_false_positives.csv", all_false_positive_rows)
    write_csv(args.output_dir / "run_movement.csv", all_movement_rows)

    print(f"Wrote summary: {summary_path}")
    for summary in summaries:
        hits = summary["hits"]
        buckets = summary["rank_bucket_counts"]
        print(
            f"{summary['run']}: "
            f"hits@10={hits['hits@10']:.6f} "
            f"mrr@10={summary['mrr@10']:.6f} "
            f"buckets={buckets}"
        )


if __name__ == "__main__":
    main()
