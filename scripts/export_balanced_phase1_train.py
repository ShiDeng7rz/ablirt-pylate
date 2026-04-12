from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from phase1_retrieval_data import DEFAULT_BENCHMARK_DIR, RetrievalDatasetBuilder, TableManager


DEFAULT_OUTPUT = Path(
    "datasets/exports/phase1_antibody_retrieval_balanced/train_pairs_cluster_cap64.tsv"
)
METADATA_FIELDS = [
    "pair_id",
    "ag_cluster",
    "cluster_size_before_cap",
    "cluster_rank_within_cap",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export a cluster-capped balanced Phase I training set.",
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Strict deduplicated benchmark directory.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output TSV path for the balanced training rows.",
    )
    parser.add_argument(
        "--metadata-path",
        type=Path,
        default=None,
        help="Optional sidecar TSV path for kept pair metadata.",
    )
    parser.add_argument(
        "--cap",
        type=int,
        default=64,
        help="Maximum number of exported rows per antigen cluster.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for within-cluster downsampling.",
    )
    parser.add_argument(
        "--sampling",
        type=str,
        default="one_positive_per_query",
        choices=["one_positive_per_query", "all_pairs"],
        help="Base training view before cluster balancing.",
    )
    parser.add_argument(
        "--query-group-by",
        type=str,
        default="query_text",
        choices=["query_text", "ag_id"],
        help="How to build the base training view before cluster balancing.",
    )
    return parser.parse_args()


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables)
    base_rows = builder.build_training_examples(
        split="train",
        sampling=args.sampling,
        query_group_by=args.query_group_by,
        seed=args.seed,
    )

    rows_by_cluster: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in base_rows:
        ag_cluster = tables.split_by_pair_id[row["pair_id"]]["ag_cluster"]
        rows_by_cluster[ag_cluster].append(row)

    balanced_rows: list[dict[str, str]] = []
    metadata_rows: list[dict[str, str]] = []
    cluster_sizes_before = {cluster: len(rows) for cluster, rows in rows_by_cluster.items()}

    for ag_cluster in sorted(rows_by_cluster):
        cluster_rows = list(rows_by_cluster[ag_cluster])
        rng.shuffle(cluster_rows)
        kept_rows = sorted(
            cluster_rows[: args.cap],
            key=lambda row: row["pair_id"],
        )
        balanced_rows.extend(kept_rows)

        for rank, row in enumerate(kept_rows, start=1):
            metadata_rows.append(
                {
                    "pair_id": row["pair_id"],
                    "ag_cluster": ag_cluster,
                    "cluster_size_before_cap": str(cluster_sizes_before[ag_cluster]),
                    "cluster_rank_within_cap": str(rank),
                }
            )

    balanced_rows = sorted(balanced_rows, key=lambda row: row["pair_id"])
    metadata_rows = sorted(metadata_rows, key=lambda row: row["pair_id"])

    write_tsv(args.output_path, list(base_rows[0].keys()), balanced_rows)

    metadata_path = (
        args.metadata_path
        if args.metadata_path is not None
        else args.output_path.with_name(args.output_path.stem + "_metadata.tsv")
    )
    write_tsv(metadata_path, METADATA_FIELDS, metadata_rows)

    balanced_counts = Counter(
        tables.split_by_pair_id[row["pair_id"]]["ag_cluster"] for row in balanced_rows
    )
    top10_share = sum(v for _, v in balanced_counts.most_common(10)) / len(balanced_rows)

    summary = {
        "benchmark_dir": str(args.benchmark_dir),
        "output_path": str(args.output_path),
        "metadata_path": str(metadata_path),
        "cap": args.cap,
        "seed": args.seed,
        "sampling": args.sampling,
        "query_group_by": args.query_group_by,
        "base_rows": len(base_rows),
        "balanced_rows": len(balanced_rows),
        "clusters": len(rows_by_cluster),
        "clusters_over_cap": sum(size > args.cap for size in cluster_sizes_before.values()),
        "top10_cluster_share_after_cap": round(top10_share, 4),
    }
    summary_path = args.output_path.with_name(args.output_path.stem + "_summary.json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)

    print("Exported balanced Phase I training set:")
    print(f"  output path: {args.output_path}")
    print(f"  metadata path: {metadata_path}")
    print(f"  summary path: {summary_path}")
    print(f"  base rows: {len(base_rows)}")
    print(f"  balanced rows: {len(balanced_rows)}")
    print(f"  clusters: {len(rows_by_cluster)}")
    print(f"  clusters over cap: {summary['clusters_over_cap']}")
    print(f"  top10 cluster share after cap: {top10_share:.4f}")


if __name__ == "__main__":
    main()
