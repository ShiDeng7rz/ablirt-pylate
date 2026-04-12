from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


STATUS_FIELDS = [
    'pair_id',
    'split',
    'ag_id',
    'ab_id',
    'ab_type',
    'relation_to_anchor',
    'anchor_pair_id',
    'keep',
]

BENCHMARK_METADATA = {
    'benchmark_name': 'phase1_antibody_dedup_strict',
    'antigen_clustering': {
        'tool': 'MMseqs2',
        'cluster_column': 'ag_cluster',
        'min_seq_id': 0.8,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export a strict deduplicated benchmark from the anchor-based duplicate analysis.',
    )
    parser.add_argument(
        '--antigen-table',
        type=Path,
        default=Path('datasets/antigen.tsv'),
        help='Input antigen entity table.',
    )
    parser.add_argument(
        '--antibody-table',
        type=Path,
        default=Path('datasets/antibody.tsv'),
        help='Input antibody entity table.',
    )
    parser.add_argument(
        '--positive-pairs-table',
        type=Path,
        default=Path('datasets/positive_pairs.tsv'),
        help='Input positive pair table.',
    )
    parser.add_argument(
        '--split-table',
        type=Path,
        default=Path('datasets/split.tsv'),
        help='Input benchmark split table.',
    )
    parser.add_argument(
        '--member-analysis-table',
        type=Path,
        default=Path('datasets/sequence_duplicate_group_members.tsv'),
        help='Input anchor-based duplicate member analysis table.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('datasets/benchmark_phase1_antibody_dedup_strict'),
        help='Output directory for the strict deduplicated benchmark.',
    )
    parser.add_argument(
        '--ab-type',
        type=str,
        default='antibody',
        help='Binder type to export. Defaults to the Phase I antibody benchmark.',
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



def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=True, indent=2)
        handle.write('\n')



def main() -> None:
    args = parse_args()

    antigen_rows = read_tsv(args.antigen_table)
    antibody_rows = read_tsv(args.antibody_table)
    positive_pair_rows = read_tsv(args.positive_pairs_table)
    split_rows = read_tsv(args.split_table)
    member_rows = read_tsv(args.member_analysis_table)

    antigen_by_id = {row['ag_id']: row for row in antigen_rows}
    antibody_by_id = {row['ab_id']: row for row in antibody_rows}
    positive_pair_by_id = {row['pair_id']: row for row in positive_pair_rows}
    member_by_pair_id = {row['pair_id']: row for row in member_rows}

    scope_split_rows = [row for row in split_rows if row['ab_type'] == args.ab_type]
    if not scope_split_rows:
        raise ValueError(f'No rows found in split table for ab_type={args.ab_type!r}.')

    keep_relations = {'anchor', 'distinct_to_anchor', 'singleton'}
    scope_status_rows = []
    status_by_pair_id = {}
    kept_pair_ids = set()

    for row in scope_split_rows:
        pair_id = row['pair_id']
        member = member_by_pair_id.get(pair_id)
        if member is None:
            relation = 'singleton'
            anchor_pair_id = pair_id
        else:
            relation = member['relation_to_anchor']
            anchor_pair_id = member['anchor_pair_id']

        keep = relation in keep_relations
        if keep:
            kept_pair_ids.add(pair_id)

        status_row = {
            'pair_id': pair_id,
            'split': row['split'],
            'ag_id': row['ag_id'],
            'ab_id': row['ab_id'],
            'ab_type': row['ab_type'],
            'relation_to_anchor': relation,
            'anchor_pair_id': anchor_pair_id,
            'keep': '1' if keep else '0',
        }
        scope_status_rows.append(status_row)
        status_by_pair_id[pair_id] = status_row

    kept_positive_pairs = []
    kept_split_rows = []
    kept_ag_ids = set()
    kept_ab_ids = set()
    filtered_missing_ag_seq_pair_ids = set()

    for row in scope_split_rows:
        if row['pair_id'] not in kept_pair_ids:
            continue
        positive_row = positive_pair_by_id.get(row['pair_id'])
        if positive_row is None:
            raise KeyError(f"pair_id {row['pair_id']} exists in split.tsv but not in positive_pairs.tsv")
        antigen_row = antigen_by_id.get(positive_row['ag_id'])
        if antigen_row is None:
            raise KeyError(f"ag_id {positive_row['ag_id']} exists in positive_pairs.tsv but not in antigen.tsv")
        if not antigen_row['ag_seq']:
            filtered_missing_ag_seq_pair_ids.add(row['pair_id'])
            status_by_pair_id[row['pair_id']]['keep'] = '0'
            continue

        kept_split_rows.append(row)
        kept_positive_pairs.append(positive_row)
        kept_ag_ids.add(positive_row['ag_id'])
        kept_ab_ids.add(positive_row['ab_id'])

    kept_antigen_rows = [row for row in antigen_rows if row['ag_id'] in kept_ag_ids]
    kept_antibody_rows = [row for row in antibody_rows if row['ab_id'] in kept_ab_ids]

    missing_ag_ids = kept_ag_ids - {row['ag_id'] for row in kept_antigen_rows}
    missing_ab_ids = kept_ab_ids - {row['ab_id'] for row in kept_antibody_rows}
    if missing_ag_ids:
        raise KeyError(f'Missing antigen rows for kept ag_ids: {sorted(missing_ag_ids)[:10]}')
    if missing_ab_ids:
        raise KeyError(f'Missing antibody rows for kept ab_ids: {sorted(missing_ab_ids)[:10]}')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(
        args.output_dir / 'antigen.tsv',
        list(antigen_rows[0].keys()),
        kept_antigen_rows,
    )
    write_tsv(
        args.output_dir / 'antibody.tsv',
        list(antibody_rows[0].keys()),
        kept_antibody_rows,
    )
    write_tsv(
        args.output_dir / 'positive_pairs.tsv',
        list(positive_pair_rows[0].keys()),
        kept_positive_pairs,
    )
    write_tsv(
        args.output_dir / 'split.tsv',
        list(split_rows[0].keys()),
        kept_split_rows,
    )
    write_tsv(
        args.output_dir / 'pair_status.tsv',
        STATUS_FIELDS,
        scope_status_rows,
    )
    write_json(
        args.output_dir / 'benchmark_metadata.json',
        {
            **BENCHMARK_METADATA,
            'binder_filter': args.ab_type,
            'source_tables': {
                'antigen_table': str(args.antigen_table),
                'antibody_table': str(args.antibody_table),
                'positive_pairs_table': str(args.positive_pairs_table),
                'split_table': str(args.split_table),
                'member_analysis_table': str(args.member_analysis_table),
            },
        },
    )

    relation_counts = Counter(row['relation_to_anchor'] for row in scope_status_rows)
    kept_split_counts = Counter(row['split'] for row in kept_split_rows)

    print('Exported strict deduplicated benchmark:')
    print(f'  binder filter: ab_type={args.ab_type}')
    print(f'  output dir: {args.output_dir}')
    print(f'  original pairs in scope: {len(scope_split_rows)}')
    print(f'  kept pairs: {len(kept_positive_pairs)}')
    print(f'  kept antigens: {len(kept_antigen_rows)}')
    print(f'  kept antibodies: {len(kept_antibody_rows)}')
    print(f'  filtered pairs with missing antigen sequence: {len(filtered_missing_ag_seq_pair_ids)}')
    print(
        '  antigen clustering metadata: '
        f"MMseqs2 ag_cluster with min_seq_id={BENCHMARK_METADATA['antigen_clustering']['min_seq_id']}"
    )
    print(
        '  relation counts in scope: '
        + ', '.join(f'{key}={relation_counts[key]}' for key in sorted(relation_counts))
    )
    print(
        '  kept split counts: '
        + ', '.join(f'{key}={kept_split_counts[key]}' for key in ['train', 'val', 'test'])
    )


if __name__ == '__main__':
    main()
