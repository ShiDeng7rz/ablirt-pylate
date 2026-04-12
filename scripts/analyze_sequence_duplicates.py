from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path


SUMMARY_FIELDS = [
    'group_id',
    'ag_seq_hash',
    'ab_seq_hash',
    'ab_type',
    'group_size',
    'anchor_pair_id',
    'ag_seq_length',
    'ab_h_seq_length',
    'ab_l_seq_length',
    'pair_ids',
    'pdb_ids',
    'ag_ids',
    'ab_ids',
    'min_epitope_jaccard_to_anchor',
    'min_paratope_h_jaccard_to_anchor',
    'min_paratope_l_jaccard_to_anchor',
    'max_epitope_hamming_to_anchor',
    'max_paratope_h_hamming_to_anchor',
    'max_paratope_l_hamming_to_anchor',
    'duplicate_member_count',
    'distinct_member_count',
    'ambiguous_member_count',
    'decision',
    'decision_reason',
]

MEMBER_FIELDS = [
    'group_id',
    'decision',
    'pair_id',
    'pdb_id',
    'ag_id',
    'ab_id',
    'anchor_pair_id',
    'relation_to_anchor',
    'epi_jaccard_to_anchor',
    'para_h_jaccard_to_anchor',
    'para_l_jaccard_to_anchor',
    'epi_hamming_to_anchor',
    'para_h_hamming_to_anchor',
    'para_l_hamming_to_anchor',
    'epi_ones',
    'para_h_ones',
    'para_l_ones',
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Analyze duplicate sequence-level antigen-antibody pairs with an anchor-based rule.',
    )
    parser.add_argument(
        '--antigen-table',
        type=Path,
        default=Path('datasets/antigen.tsv'),
        help='Unique antigen entity table.',
    )
    parser.add_argument(
        '--antibody-table',
        type=Path,
        default=Path('datasets/antibody.tsv'),
        help='Unique antibody entity table.',
    )
    parser.add_argument(
        '--positive-pairs-table',
        type=Path,
        default=Path('datasets/positive_pairs.tsv'),
        help='Positive pair table with pair-specific supervision.',
    )
    parser.add_argument(
        '--summary-output',
        type=Path,
        default=Path('datasets/sequence_duplicate_group_summary.tsv'),
        help='Output TSV with one row per duplicate sequence group.',
    )
    parser.add_argument(
        '--members-output',
        type=Path,
        default=Path('datasets/sequence_duplicate_group_members.tsv'),
        help='Output TSV with one row per member inside a duplicate sequence group.',
    )
    parser.add_argument(
        '--ab-type',
        type=str,
        default='all',
        help='Optional binder type filter. Use all, antibody, or nanobody.',
    )
    parser.add_argument(
        '--epitope-duplicate-threshold',
        type=float,
        default=0.85,
        help='Minimum epitope Jaccard needed to call a member duplicate_to_anchor.',
    )
    parser.add_argument(
        '--epitope-distinct-threshold',
        type=float,
        default=0.6,
        help='If epitope Jaccard to anchor falls below this, call the member distinct_to_anchor.',
    )
    parser.add_argument(
        '--paratope-duplicate-threshold',
        type=float,
        default=0.6,
        help='Minimum heavy/light paratope Jaccard needed to call a member duplicate_to_anchor.',
    )
    return parser.parse_args()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter='\t')
        writer.writeheader()
        writer.writerows(rows)


def short_hash(text: str) -> str:
    return hashlib.sha1(text.encode('utf-8')).hexdigest()[:12]


def bit_positions(bits: str) -> set[int]:
    return {index for index, token in enumerate(bits) if token == '1'}


def compare_bits(bits_a: str, bits_b: str) -> dict[str, float | int]:
    set_a = bit_positions(bits_a)
    set_b = bit_positions(bits_b)
    union = len(set_a | set_b)
    intersection = len(set_a & set_b)
    hamming = sum(token_a != token_b for token_a, token_b in zip(bits_a, bits_b))
    jaccard = intersection / union if union else 1.0
    return {
        'jaccard': jaccard,
        'hamming': hamming,
    }


def format_float(value: float) -> str:
    return f'{value:.4f}'


def group_key_for_pair(
    pair_row: dict[str, str],
    antigen_by_id: dict[str, dict[str, str]],
    antibody_by_id: dict[str, dict[str, str]],
) -> tuple[str, str, str, str]:
    antigen = antigen_by_id[pair_row['ag_id']]
    antibody = antibody_by_id[pair_row['ab_id']]
    return (
        antigen['ag_seq'],
        pair_row['ab_type'],
        antibody['ab_h_seq'],
        antibody['ab_l_seq'],
    )


def is_duplicate_to_anchor(
    epi_jaccard: float,
    para_h_jaccard: float,
    para_l_jaccard: float,
    epitope_duplicate_threshold: float,
    paratope_duplicate_threshold: float,
) -> bool:
    return (
        epi_jaccard >= epitope_duplicate_threshold
        and para_h_jaccard >= paratope_duplicate_threshold
        and para_l_jaccard >= paratope_duplicate_threshold
    )


def classify_member_to_anchor(
    epi_jaccard: float,
    para_h_jaccard: float,
    para_l_jaccard: float,
    epitope_duplicate_threshold: float,
    epitope_distinct_threshold: float,
    paratope_duplicate_threshold: float,
) -> str:
    if epi_jaccard < epitope_distinct_threshold:
        return 'distinct_to_anchor'
    if is_duplicate_to_anchor(
        epi_jaccard=epi_jaccard,
        para_h_jaccard=para_h_jaccard,
        para_l_jaccard=para_l_jaccard,
        epitope_duplicate_threshold=epitope_duplicate_threshold,
        paratope_duplicate_threshold=paratope_duplicate_threshold,
    ):
        return 'duplicate_to_anchor'
    return 'ambiguous_to_anchor'


def choose_anchor(
    rows: list[dict[str, str]],
    epitope_duplicate_threshold: float,
    epitope_distinct_threshold: float,
    paratope_duplicate_threshold: float,
) -> dict[str, str]:
    candidates = []
    for candidate in rows:
        duplicate_count = 0
        distinct_count = 0
        weighted_similarity = 0.0
        epitope_similarity_sum = 0.0
        for other in rows:
            if other['pair_id'] == candidate['pair_id']:
                continue
            epi = compare_bits(candidate['epitope_labels'], other['epitope_labels'])['jaccard']
            para_h = compare_bits(candidate['paratope_h_labels'], other['paratope_h_labels'])['jaccard']
            para_l = compare_bits(candidate['paratope_l_labels'], other['paratope_l_labels'])['jaccard']
            relation = classify_member_to_anchor(
                epi_jaccard=epi,
                para_h_jaccard=para_h,
                para_l_jaccard=para_l,
                epitope_duplicate_threshold=epitope_duplicate_threshold,
                epitope_distinct_threshold=epitope_distinct_threshold,
                paratope_duplicate_threshold=paratope_duplicate_threshold,
            )
            if relation == 'duplicate_to_anchor':
                duplicate_count += 1
            elif relation == 'distinct_to_anchor':
                distinct_count += 1
            weighted_similarity += (2.0 * epi) + para_h + para_l
            epitope_similarity_sum += epi
        candidates.append(
            (
                duplicate_count,
                -distinct_count,
                weighted_similarity,
                epitope_similarity_sum,
                candidate['pair_id'],
                candidate,
            )
        )

    candidates.sort(key=lambda item: (-item[0], item[1], -item[2], -item[3], item[4]))
    return candidates[0][5]


def summarize_group_decision(distinct_count: int, ambiguous_count: int) -> tuple[str, str]:
    if distinct_count == 0 and ambiguous_count == 0:
        return 'all_duplicate_to_anchor', 'all non-anchor members are duplicate_to_anchor.'
    if distinct_count > 0 and ambiguous_count == 0:
        return 'has_distinct_members', f'{distinct_count} member(s) are distinct_to_anchor.'
    if distinct_count == 0 and ambiguous_count > 0:
        return 'has_ambiguous_members', f'{ambiguous_count} member(s) are ambiguous_to_anchor.'
    return (
        'has_distinct_and_ambiguous_members',
        f'{distinct_count} member(s) are distinct_to_anchor and {ambiguous_count} member(s) are ambiguous_to_anchor.',
    )


def main() -> None:
    args = parse_args()
    if args.epitope_distinct_threshold > args.epitope_duplicate_threshold:
        raise ValueError('--epitope-distinct-threshold must be <= --epitope-duplicate-threshold.')

    antigen_rows = read_tsv(args.antigen_table)
    antibody_rows = read_tsv(args.antibody_table)
    positive_pair_rows = read_tsv(args.positive_pairs_table)

    antigen_by_id = {row['ag_id']: row for row in antigen_rows}
    antibody_by_id = {row['ab_id']: row for row in antibody_rows}

    filtered_pairs = []
    for row in positive_pair_rows:
        if args.ab_type != 'all' and row['ab_type'] != args.ab_type:
            continue
        filtered_pairs.append(row)

    grouped_pairs: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in filtered_pairs:
        grouped_pairs[group_key_for_pair(row, antigen_by_id, antibody_by_id)].append(row)

    duplicate_groups = [rows for rows in grouped_pairs.values() if len(rows) > 1]
    duplicate_groups.sort(key=lambda rows: (len(rows), min(row['pair_id'] for row in rows)), reverse=True)

    summary_rows = []
    member_rows = []
    group_decision_counts = Counter()
    member_relation_counts = Counter()

    for index, rows in enumerate(duplicate_groups, start=1):
        rows = sorted(rows, key=lambda row: row['pair_id'])
        anchor = choose_anchor(
            rows=rows,
            epitope_duplicate_threshold=args.epitope_duplicate_threshold,
            epitope_distinct_threshold=args.epitope_distinct_threshold,
            paratope_duplicate_threshold=args.paratope_duplicate_threshold,
        )
        antigen = antigen_by_id[anchor['ag_id']]
        antibody = antibody_by_id[anchor['ab_id']]
        group_id = f'dupgrp_{index:05d}'

        min_epi_jaccard = 1.0
        min_para_h_jaccard = 1.0
        min_para_l_jaccard = 1.0
        max_epi_hamming = 0
        max_para_h_hamming = 0
        max_para_l_hamming = 0
        duplicate_member_count = 0
        distinct_member_count = 0
        ambiguous_member_count = 0

        for row in rows:
            epi = compare_bits(row['epitope_labels'], anchor['epitope_labels'])
            para_h = compare_bits(row['paratope_h_labels'], anchor['paratope_h_labels'])
            para_l = compare_bits(row['paratope_l_labels'], anchor['paratope_l_labels'])

            min_epi_jaccard = min(min_epi_jaccard, epi['jaccard'])
            min_para_h_jaccard = min(min_para_h_jaccard, para_h['jaccard'])
            min_para_l_jaccard = min(min_para_l_jaccard, para_l['jaccard'])
            max_epi_hamming = max(max_epi_hamming, epi['hamming'])
            max_para_h_hamming = max(max_para_h_hamming, para_h['hamming'])
            max_para_l_hamming = max(max_para_l_hamming, para_l['hamming'])

            if row['pair_id'] == anchor['pair_id']:
                relation = 'anchor'
            else:
                relation = classify_member_to_anchor(
                    epi_jaccard=epi['jaccard'],
                    para_h_jaccard=para_h['jaccard'],
                    para_l_jaccard=para_l['jaccard'],
                    epitope_duplicate_threshold=args.epitope_duplicate_threshold,
                    epitope_distinct_threshold=args.epitope_distinct_threshold,
                    paratope_duplicate_threshold=args.paratope_duplicate_threshold,
                )
                if relation == 'duplicate_to_anchor':
                    duplicate_member_count += 1
                elif relation == 'distinct_to_anchor':
                    distinct_member_count += 1
                else:
                    ambiguous_member_count += 1

            member_relation_counts[relation] += 1
            member_rows.append(
                {
                    'group_id': group_id,
                    'decision': relation,
                    'pair_id': row['pair_id'],
                    'pdb_id': row['pdb_id'],
                    'ag_id': row['ag_id'],
                    'ab_id': row['ab_id'],
                    'anchor_pair_id': anchor['pair_id'],
                    'relation_to_anchor': relation,
                    'epi_jaccard_to_anchor': format_float(epi['jaccard']),
                    'para_h_jaccard_to_anchor': format_float(para_h['jaccard']),
                    'para_l_jaccard_to_anchor': format_float(para_l['jaccard']),
                    'epi_hamming_to_anchor': str(epi['hamming']),
                    'para_h_hamming_to_anchor': str(para_h['hamming']),
                    'para_l_hamming_to_anchor': str(para_l['hamming']),
                    'epi_ones': str(row['epitope_labels'].count('1')),
                    'para_h_ones': str(row['paratope_h_labels'].count('1')),
                    'para_l_ones': str(row['paratope_l_labels'].count('1')),
                }
            )

        group_decision, group_reason = summarize_group_decision(
            distinct_count=distinct_member_count,
            ambiguous_count=ambiguous_member_count,
        )
        group_decision_counts[group_decision] += 1

        summary_rows.append(
            {
                'group_id': group_id,
                'ag_seq_hash': short_hash(antigen['ag_seq']),
                'ab_seq_hash': short_hash(f"{anchor['ab_type']}|{antibody['ab_h_seq']}|{antibody['ab_l_seq']}"),
                'ab_type': anchor['ab_type'],
                'group_size': str(len(rows)),
                'anchor_pair_id': anchor['pair_id'],
                'ag_seq_length': str(len(antigen['ag_seq'])),
                'ab_h_seq_length': str(len(antibody['ab_h_seq'])),
                'ab_l_seq_length': str(len(antibody['ab_l_seq'])),
                'pair_ids': '|'.join(row['pair_id'] for row in rows),
                'pdb_ids': '|'.join(sorted({row['pdb_id'] for row in rows})),
                'ag_ids': '|'.join(sorted({row['ag_id'] for row in rows})),
                'ab_ids': '|'.join(sorted({row['ab_id'] for row in rows})),
                'min_epitope_jaccard_to_anchor': format_float(min_epi_jaccard),
                'min_paratope_h_jaccard_to_anchor': format_float(min_para_h_jaccard),
                'min_paratope_l_jaccard_to_anchor': format_float(min_para_l_jaccard),
                'max_epitope_hamming_to_anchor': str(max_epi_hamming),
                'max_paratope_h_hamming_to_anchor': str(max_para_h_hamming),
                'max_paratope_l_hamming_to_anchor': str(max_para_l_hamming),
                'duplicate_member_count': str(duplicate_member_count),
                'distinct_member_count': str(distinct_member_count),
                'ambiguous_member_count': str(ambiguous_member_count),
                'decision': group_decision,
                'decision_reason': group_reason,
            }
        )

    write_tsv(args.summary_output, SUMMARY_FIELDS, summary_rows)
    write_tsv(args.members_output, MEMBER_FIELDS, member_rows)

    print('Analyzed sequence-level duplicate groups with anchor-based classification:')
    print(f'  binder filter: ab_type={args.ab_type}')
    print(f'  pairs in scope: {len(filtered_pairs)}')
    print(f'  duplicate sequence groups: {len(summary_rows)}')
    print(
        '  thresholds: '
        f"epi_distinct={args.epitope_distinct_threshold}, "
        f"epi_duplicate={args.epitope_duplicate_threshold}, "
        f"paratope_duplicate={args.paratope_duplicate_threshold}"
    )
    print(f'  output summary: {args.summary_output}')
    print(f'  output members: {args.members_output}')
    for decision in [
        'all_duplicate_to_anchor',
        'has_distinct_members',
        'has_ambiguous_members',
        'has_distinct_and_ambiguous_members',
    ]:
        print(f"  {decision}: groups={group_decision_counts[decision]}")
    for relation in ['anchor', 'duplicate_to_anchor', 'distinct_to_anchor', 'ambiguous_to_anchor']:
        print(f"  {relation}: members={member_relation_counts[relation]}")


if __name__ == '__main__':
    main()
