from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


ANTIGEN_OUTPUT_FIELDS = [
    "ag_id",
    "pdb_id",
    "resolution",
    "ag_seq",
    "ag_cluster",
]

ANTIBODY_OUTPUT_FIELDS = [
    "ab_id",
    "pdb_id",
    "ab_type",
    "resolution",
    "ab_h_seq",
    "ab_l_seq",
    "CDR_H1",
    "CDR_H1_pos",
    "ab_cluster_H1",
    "CDR_H2",
    "CDR_H2_pos",
    "ab_cluster_H2",
    "CDR_H3",
    "CDR_H3_pos",
    "ab_cluster_H3",
    "CDR_L1",
    "CDR_L1_pos",
    "CDR_L2",
    "CDR_L2_pos",
    "CDR_L3",
    "CDR_L3_pos",
    "CDR_H123",
    "ab_cluster_H123",
]

POSITIVE_PAIR_OUTPUT_FIELDS = [
    "pair_id",
    "ag_id",
    "ab_id",
    "pair_label",
    "pdb_id",
    "resolution",
    "ab_type",
    "epitope_labels",
    "paratope_h_labels",
    "paratope_l_labels",
    "is_structure_supervised",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build antigen.tsv, antibody.tsv, and positive_pairs.tsv from raw SAbDab exports.",
    )
    parser.add_argument(
        "--antigen-input",
        type=Path,
        default=Path("datasets/sabdab_antigen.tsv"),
        help="Input antigen TSV exported from SAbDab preprocessing.",
    )
    parser.add_argument(
        "--antibody-input",
        type=Path,
        default=Path("datasets/sabdab_antibody.tsv"),
        help="Input antibody TSV exported from SAbDab preprocessing.",
    )
    parser.add_argument(
        "--antigen-output",
        type=Path,
        default=Path("datasets/antigen.tsv"),
        help="Destination for the unique antigen entity table.",
    )
    parser.add_argument(
        "--antibody-output",
        type=Path,
        default=Path("datasets/antibody.tsv"),
        help="Destination for the unique antibody entity table.",
    )
    parser.add_argument(
        "--positive-pairs-output",
        type=Path,
        default=Path("datasets/positive_pairs.tsv"),
        help="Destination for the unique positive pair table.",
    )
    return parser.parse_args()


def normalize_identifier(value: str) -> str:
    value = (value or "").strip()
    if not value:
        return ""
    head, *tail = value.split("_")
    if not tail:
        return head.lower()
    return "_".join([head.lower(), *[part.upper() for part in tail]])


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def merge_binary_labels(
    labels: list[str],
    target_length: int,
) -> tuple[str, int]:
    merged = ["0"] * target_length
    adjusted_count = 0

    for label in labels:
        label = (label or "").strip()
        if not label:
            continue

        if len(label) < target_length:
            label = label + ("0" * (target_length - len(label)))
            adjusted_count += 1
        elif len(label) > target_length:
            label = label[:target_length]
            adjusted_count += 1

        for index, token in enumerate(label):
            if token == "1":
                merged[index] = "1"

    return "".join(merged), adjusted_count


def choose_mode(values: list[str]) -> str:
    filtered = [value for value in values if value]
    if not filtered:
        return ""
    counts = Counter(filtered)
    return max(counts.items(), key=lambda item: (item[1], len(item[0]), item[0]))[0]


def choose_longest(values: list[str]) -> str:
    filtered = [value for value in values if value]
    if not filtered:
        return ""
    return max(filtered, key=lambda value: (len(value), value))


def row_completeness_score(row: dict[str, str]) -> tuple[int, int, int]:
    total_seq_len = len(row.get("ab_h_seq", "")) + len(row.get("ab_l_seq", ""))
    total_label_len = len(row.get("paratope_h_labels", "")) + len(
        row.get("paratope_l_labels", "")
    )
    filled_fields = sum(1 for value in row.values() if value)
    return total_seq_len, total_label_len, filled_fields


def pick_best_antibody_row(rows: list[dict[str, str]]) -> dict[str, str]:
    return max(rows, key=row_completeness_score)


def build_antigen_table(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[normalize_identifier(row["ag_id"])].append(row)

    merged_rows = []
    multi_partner_groups = 0
    adjusted_label_groups = 0

    for ag_id in sorted(groups):
        group_rows = groups[ag_id]
        if len(group_rows) > 1:
            multi_partner_groups += 1

        representative = group_rows[0]
        ag_seq = choose_longest([row["ag_seq"] for row in group_rows])
        _, adjusted_count = merge_binary_labels(
            labels=[row["epitope_labels"] for row in group_rows],
            target_length=len(ag_seq),
        )
        if adjusted_count:
            adjusted_label_groups += 1

        merged_rows.append(
            {
                "ag_id": ag_id,
                "pdb_id": normalize_identifier(representative["pdb_id"]),
                "resolution": choose_mode([row["resolution"] for row in group_rows]),
                "ag_seq": ag_seq,
                "ag_cluster": normalize_identifier(representative["ag_cluster"]),
            }
        )

    stats = {
        "input_rows": len(rows),
        "unique_rows": len(merged_rows),
        "merged_groups": multi_partner_groups,
        "label_length_adjustments": adjusted_label_groups,
    }
    return merged_rows, stats


def build_antibody_table(
    rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[normalize_identifier(row["ab_id"])].append(row)

    merged_rows = []
    case_or_duplicate_groups = 0
    adjusted_h_groups = 0
    adjusted_l_groups = 0

    for ab_id in sorted(groups):
        group_rows = groups[ab_id]
        if len(group_rows) > 1:
            case_or_duplicate_groups += 1

        representative = pick_best_antibody_row(group_rows)
        heavy_seq = choose_longest([row["ab_h_seq"] for row in group_rows])
        light_seq = choose_longest([row["ab_l_seq"] for row in group_rows])

        _, h_adjusted_count = merge_binary_labels(
            labels=[row["paratope_h_labels"] for row in group_rows],
            target_length=len(heavy_seq),
        )
        _, l_adjusted_count = merge_binary_labels(
            labels=[row["paratope_l_labels"] for row in group_rows],
            target_length=len(light_seq),
        )
        if h_adjusted_count:
            adjusted_h_groups += 1
        if l_adjusted_count:
            adjusted_l_groups += 1

        merged_rows.append(
            {
                "ab_id": ab_id,
                "pdb_id": normalize_identifier(representative["pdb_id"]),
                "ab_type": choose_mode([row["ab_type"] for row in group_rows]),
                "resolution": choose_mode([row["resolution"] for row in group_rows]),
                "ab_h_seq": heavy_seq,
                "ab_l_seq": light_seq,
                "CDR_H1": representative["CDR_H1"],
                "CDR_H1_pos": representative["CDR_H1_pos"],
                "ab_cluster_H1": normalize_identifier(representative["ab_cluster_H1"]),
                "CDR_H2": representative["CDR_H2"],
                "CDR_H2_pos": representative["CDR_H2_pos"],
                "ab_cluster_H2": normalize_identifier(representative["ab_cluster_H2"]),
                "CDR_H3": representative["CDR_H3"],
                "CDR_H3_pos": representative["CDR_H3_pos"],
                "ab_cluster_H3": normalize_identifier(representative["ab_cluster_H3"]),
                "CDR_L1": representative["CDR_L1"],
                "CDR_L1_pos": representative["CDR_L1_pos"],
                "CDR_L2": representative["CDR_L2"],
                "CDR_L2_pos": representative["CDR_L2_pos"],
                "CDR_L3": representative["CDR_L3"],
                "CDR_L3_pos": representative["CDR_L3_pos"],
                "CDR_H123": representative["CDR_H123"],
                "ab_cluster_H123": normalize_identifier(
                    representative["ab_cluster_H123"]
                ),
            }
        )

    stats = {
        "input_rows": len(rows),
        "unique_rows": len(merged_rows),
        "merged_groups": case_or_duplicate_groups,
        "heavy_label_length_adjustments": adjusted_h_groups,
        "light_label_length_adjustments": adjusted_l_groups,
    }
    return merged_rows, stats


def build_positive_pairs_table(
    antigen_rows: list[dict[str, str]],
    antibody_rows: list[dict[str, str]],
    antigen_table: list[dict[str, str]],
    antibody_table: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    antigen_seq_lengths = {row["ag_id"]: len(row["ag_seq"]) for row in antigen_table}
    antibody_seq_lengths = {
        row["ab_id"]: (len(row["ab_h_seq"]), len(row["ab_l_seq"]))
        for row in antibody_table
    }

    antigen_by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in antigen_rows:
        pair_key = (
            normalize_identifier(row["ag_id"]),
            normalize_identifier(row["paired_ab_id"]),
        )
        antigen_by_pair[pair_key].append(row)

    antibody_by_pair: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in antibody_rows:
        pair_key = (
            normalize_identifier(row["paired_ag_id"]),
            normalize_identifier(row["ab_id"]),
        )
        antibody_by_pair[pair_key].append(row)

    pair_keys = sorted(set(antigen_by_pair) | set(antibody_by_pair))
    merged_rows = []
    epitope_adjusted = 0
    paratope_h_adjusted = 0
    paratope_l_adjusted = 0

    for ag_id, ab_id in pair_keys:
        ag_group = antigen_by_pair[(ag_id, ab_id)]
        ab_group = antibody_by_pair[(ag_id, ab_id)]
        representative_ag = ag_group[0]

        epitope_labels, epi_adjusted_count = merge_binary_labels(
            labels=[row["epitope_labels"] for row in ag_group],
            target_length=antigen_seq_lengths[ag_id],
        )
        paratope_h_labels, h_adjusted_count = merge_binary_labels(
            labels=[row["paratope_h_labels"] for row in ab_group],
            target_length=antibody_seq_lengths[ab_id][0],
        )
        paratope_l_labels, l_adjusted_count = merge_binary_labels(
            labels=[row["paratope_l_labels"] for row in ab_group],
            target_length=antibody_seq_lengths[ab_id][1],
        )

        if epi_adjusted_count:
            epitope_adjusted += 1
        if h_adjusted_count:
            paratope_h_adjusted += 1
        if l_adjusted_count:
            paratope_l_adjusted += 1

        merged_rows.append(
            {
                "pair_id": f"{ag_id}__{ab_id}",
                "ag_id": ag_id,
                "ab_id": ab_id,
                "pair_label": "1",
                "pdb_id": normalize_identifier(
                    choose_mode(
                        [row["pdb_id"] for row in ag_group]
                        + [row["pdb_id"] for row in ab_group]
                    )
                    or representative_ag["pdb_id"]
                ),
                "resolution": choose_mode(
                    [row["resolution"] for row in ag_group]
                    + [row["resolution"] for row in ab_group]
                ),
                "ab_type": choose_mode([row["ab_type"] for row in ab_group]),
                "epitope_labels": epitope_labels,
                "paratope_h_labels": paratope_h_labels,
                "paratope_l_labels": paratope_l_labels,
                "is_structure_supervised": str(
                    int(bool(epitope_labels) and (bool(paratope_h_labels) or bool(paratope_l_labels)))
                ),
            }
        )

    stats = {
        "input_pairs_from_antigen": len(antigen_rows),
        "input_pairs_from_antibody": len(antibody_rows),
        "unique_pairs": len(merged_rows),
        "epitope_label_length_adjustments": epitope_adjusted,
        "paratope_h_label_length_adjustments": paratope_h_adjusted,
        "paratope_l_label_length_adjustments": paratope_l_adjusted,
    }
    return merged_rows, stats


def main() -> None:
    args = parse_args()

    antigen_rows = read_tsv(args.antigen_input)
    antibody_rows = read_tsv(args.antibody_input)

    unique_antigen_rows, antigen_stats = build_antigen_table(antigen_rows)
    unique_antibody_rows, antibody_stats = build_antibody_table(antibody_rows)
    positive_pair_rows, positive_pair_stats = build_positive_pairs_table(
        antigen_rows=antigen_rows,
        antibody_rows=antibody_rows,
        antigen_table=unique_antigen_rows,
        antibody_table=unique_antibody_rows,
    )

    write_tsv(args.antigen_output, ANTIGEN_OUTPUT_FIELDS, unique_antigen_rows)
    write_tsv(args.antibody_output, ANTIBODY_OUTPUT_FIELDS, unique_antibody_rows)
    write_tsv(args.positive_pairs_output, POSITIVE_PAIR_OUTPUT_FIELDS, positive_pair_rows)

    print("Built unique dataset tables:")
    print(
        f"  antigens: {antigen_stats['input_rows']} -> {antigen_stats['unique_rows']} "
        f"(merged groups: {antigen_stats['merged_groups']}, "
        f"label checks needing adjustment: {antigen_stats['label_length_adjustments']})"
    )
    print(
        f"  antibodies: {antibody_stats['input_rows']} -> {antibody_stats['unique_rows']} "
        f"(merged groups: {antibody_stats['merged_groups']}, "
        f"heavy label checks needing adjustment: {antibody_stats['heavy_label_length_adjustments']}, "
        f"light label checks needing adjustment: {antibody_stats['light_label_length_adjustments']})"
    )
    print(
        f"  positive pairs: {positive_pair_stats['input_pairs_from_antigen']} / "
        f"{positive_pair_stats['input_pairs_from_antibody']} -> "
        f"{positive_pair_stats['unique_pairs']} "
        f"(epitope adjustments: {positive_pair_stats['epitope_label_length_adjustments']}, "
        f"paratope_h adjustments: {positive_pair_stats['paratope_h_label_length_adjustments']}, "
        f"paratope_l adjustments: {positive_pair_stats['paratope_l_label_length_adjustments']})"
    )
    print(f"  wrote {args.antigen_output}")
    print(f"  wrote {args.antibody_output}")
    print(f"  wrote {args.positive_pairs_output}")


if __name__ == "__main__":
    main()
