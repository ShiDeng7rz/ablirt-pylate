from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path


SPLIT_OUTPUT_FIELDS = [
    "pair_id",
    "ag_id",
    "ab_id",
    "ag_cluster",
    "ab_type",
    "is_structure_supervised",
    "split",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a strict antigen-cluster OOD split.tsv for retrieval training.",
    )
    parser.add_argument(
        "--antigen-table",
        type=Path,
        default=Path("datasets/antigen.tsv"),
        help="Unique antigen entity table.",
    )
    parser.add_argument(
        "--positive-pairs-table",
        type=Path,
        default=Path("datasets/positive_pairs.tsv"),
        help="Positive pair table with pair-specific supervision.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/split.tsv"),
        help="Destination split table.",
    )
    parser.add_argument(
        "--ab-type",
        type=str,
        default="antibody",
        help="Binder type to keep when building the split, e.g. antibody or nanobody.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Target fraction of pairs assigned to train.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.1,
        help="Target fraction of pairs assigned to val.",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.1,
        help="Target fraction of pairs assigned to test.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used to break ties deterministically.",
    )
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SPLIT_OUTPUT_FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def validate_ratios(train_ratio: float, val_ratio: float, test_ratio: float) -> None:
    total = train_ratio + val_ratio + test_ratio
    if min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("All split ratios must be positive.")
    if abs(total - 1.0) > 1e-8:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio} + {val_ratio} + {test_ratio} = {total}."
        )


def build_cluster_index(
    antigen_rows: list[dict[str, str]],
) -> tuple[dict[str, str], int]:
    cluster_by_ag_id = {}
    missing_cluster_rows = 0

    for row in antigen_rows:
        ag_id = row["ag_id"]
        ag_cluster = row.get("ag_cluster", "")
        if not ag_cluster:
            pdb_id = row.get("pdb_id", "")
            ag_cluster = f"__unclustered__{pdb_id or ag_id}"
            missing_cluster_rows += 1
        cluster_by_ag_id[ag_id] = ag_cluster

    return cluster_by_ag_id, missing_cluster_rows


def choose_split(
    splits: list[str],
    current_counts: dict[str, int],
    target_counts: dict[str, int],
) -> str:
    deficits = {
        split: target_counts[split] - current_counts[split] for split in splits
    }
    if any(deficit > 0 for deficit in deficits.values()):
        return max(
            splits,
            key=lambda split: (deficits[split], -current_counts[split], target_counts[split]),
        )
    return min(splits, key=lambda split: current_counts[split])


def assign_clusters_to_splits(
    rows: list[dict[str, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[dict[str, str], dict[str, int]]:
    rows_by_cluster: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        rows_by_cluster[row["ag_cluster"]].append(row)

    cluster_items = list(rows_by_cluster.items())
    rng = random.Random(seed)
    rng.shuffle(cluster_items)
    cluster_items.sort(key=lambda item: len(item[1]), reverse=True)

    total_rows = len(rows)
    splits = ["train", "val", "test"]
    target_counts = {
        "train": round(total_rows * train_ratio),
        "val": round(total_rows * val_ratio),
    }
    target_counts["test"] = total_rows - target_counts["train"] - target_counts["val"]
    current_counts = {split: 0 for split in splits}
    split_by_cluster = {}

    for ag_cluster, cluster_rows in cluster_items:
        split = choose_split(
            splits=splits,
            current_counts=current_counts,
            target_counts=target_counts,
        )
        split_by_cluster[ag_cluster] = split
        current_counts[split] += len(cluster_rows)

    return split_by_cluster, current_counts


def build_split_rows(
    positive_pair_rows: list[dict[str, str]],
    cluster_by_ag_id: dict[str, str],
    ab_type: str,
) -> list[dict[str, str]]:
    filtered_rows = []
    for row in positive_pair_rows:
        if row["ab_type"] != ab_type:
            continue
        ag_id = row["ag_id"]
        if ag_id not in cluster_by_ag_id:
            raise KeyError(f"ag_id {ag_id} from positive_pairs.tsv is missing in antigen.tsv")
        filtered_rows.append(
            {
                "pair_id": row["pair_id"],
                "ag_id": ag_id,
                "ab_id": row["ab_id"],
                "ag_cluster": cluster_by_ag_id[ag_id],
                "ab_type": row["ab_type"],
                "is_structure_supervised": row["is_structure_supervised"],
            }
        )

    if not filtered_rows:
        raise ValueError(f"No rows left after filtering positive_pairs.tsv by ab_type={ab_type!r}.")

    return filtered_rows


def main() -> None:
    args = parse_args()
    validate_ratios(args.train_ratio, args.val_ratio, args.test_ratio)

    antigen_rows = read_tsv(args.antigen_table)
    positive_pair_rows = read_tsv(args.positive_pairs_table)

    cluster_by_ag_id, missing_cluster_rows = build_cluster_index(antigen_rows)
    split_rows = build_split_rows(
        positive_pair_rows=positive_pair_rows,
        cluster_by_ag_id=cluster_by_ag_id,
        ab_type=args.ab_type,
    )
    split_by_cluster, counts_by_split = assign_clusters_to_splits(
        rows=split_rows,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    final_rows = []
    for row in sorted(split_rows, key=lambda item: (item["ag_cluster"], item["pair_id"])):
        final_rows.append(
            {
                **row,
                "split": split_by_cluster[row["ag_cluster"]],
            }
        )

    write_tsv(args.output, final_rows)

    clusters_per_split: dict[str, set[str]] = defaultdict(set)
    supervised_per_split: dict[str, int] = defaultdict(int)
    for row in final_rows:
        split = row["split"]
        clusters_per_split[split].add(row["ag_cluster"])
        supervised_per_split[split] += int(row["is_structure_supervised"])

    overlaps = {
        "train_val": len(clusters_per_split["train"] & clusters_per_split["val"]),
        "train_test": len(clusters_per_split["train"] & clusters_per_split["test"]),
        "val_test": len(clusters_per_split["val"] & clusters_per_split["test"]),
    }

    print("Built ag_cluster OOD split:")
    print(f"  binder filter: ab_type={args.ab_type}")
    print(f"  total pairs: {len(final_rows)}")
    if missing_cluster_rows:
        print(
            f"  fallback clusters used for {missing_cluster_rows} antigens with missing ag_cluster"
        )
    for split in ["train", "val", "test"]:
        print(
            f"  {split}: pairs={counts_by_split[split]}, "
            f"clusters={len(clusters_per_split[split])}, "
            f"structure_supervised={supervised_per_split[split]}"
        )
    print(
        "  cluster overlap checks: "
        f"train/val={overlaps['train_val']}, "
        f"train/test={overlaps['train_test']}, "
        f"val/test={overlaps['val_test']}"
    )
    print(f"  wrote {args.output}")


if __name__ == "__main__":
    main()
