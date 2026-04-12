from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    SequenceFormatter,
    SequenceFormatterConfig,
    TableManager,
    read_tsv,
)


TABLE_FILES = [
    "antigen.tsv",
    "antibody.tsv",
    "positive_pairs.tsv",
    "split.tsv",
    "pair_status.tsv",
]
METADATA_FILE = "benchmark_metadata.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect the Phase I benchmark tables and the derived training / IR data "
            "that the retrieval scripts actually load."
        )
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Strict deduplicated benchmark directory.",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=3,
        help="How many sample rows/examples to print per section.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=100,
        help="Maximum width for each printed field value before truncation.",
    )
    parser.add_argument(
        "--train-sampling",
        type=str,
        default="one_positive_per_query",
        choices=["one_positive_per_query", "all_pairs"],
        help="How to build training examples for preview.",
    )
    parser.add_argument(
        "--train-query-group-by",
        type=str,
        default="query_text",
        choices=["query_text", "ag_id"],
        help="How to group training positives before sampling for preview.",
    )
    parser.add_argument(
        "--corpus-scope",
        type=str,
        default="split",
        choices=["split", "global"],
        help="Corpus scope used when previewing the IR dataset.",
    )
    parser.add_argument(
        "--token-mode",
        type=str,
        default="plain",
        choices=["plain", "space"],
        help="Sequence formatter token mode used in preview.",
    )
    parser.add_argument(
        "--antigen-prefix",
        type=str,
        default="",
        help="Optional antigen prefix used in preview.",
    )
    parser.add_argument(
        "--heavy-prefix",
        type=str,
        default="",
        help="Optional heavy-chain prefix used in preview.",
    )
    parser.add_argument(
        "--light-prefix",
        type=str,
        default="",
        help="Optional light-chain prefix used in preview.",
    )
    parser.add_argument(
        "--chain-separator",
        type=str,
        default=" ",
        help="Separator inserted between heavy and light chains in preview.",
    )
    return parser.parse_args()


def resolve_benchmark_dir(benchmark_dir: Path) -> Path:
    if benchmark_dir.is_absolute():
        return benchmark_dir.resolve()
    return (PROJECT_ROOT / benchmark_dir).resolve()


def print_section(title: str) -> None:
    print()
    print(f"=== {title} ===")


def truncate_value(value: object, max_width: int) -> str:
    if value is None:
        return ""
    text = str(value)
    if len(text) <= max_width:
        return text
    return f"{text[: max_width - 3]}..."


def preview_row(row: dict[str, object], max_width: int) -> dict[str, str]:
    return {key: truncate_value(value, max_width) for key, value in row.items()}


def print_preview_rows(
    rows: Iterable[dict[str, object]],
    max_width: int,
    limit: int,
) -> None:
    for index, row in enumerate(rows, start=1):
        if index > limit:
            break
        print(f"[{index}] {json.dumps(preview_row(row, max_width), ensure_ascii=False)}")


def load_table_info(benchmark_dir: Path, name: str) -> tuple[list[dict[str, str]], list[str]]:
    path = benchmark_dir / name
    rows = read_tsv(path)
    fieldnames = list(rows[0].keys()) if rows else []
    return rows, fieldnames


def load_optional_metadata(benchmark_dir: Path) -> dict[str, object] | None:
    metadata_path = benchmark_dir / METADATA_FILE
    if not metadata_path.exists():
        return None
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sequence_lengths_from_pair(tables: TableManager, pair_row: dict[str, str]) -> dict[str, int]:
    antigen = tables.get_antigen(pair_row["ag_id"])
    antibody = tables.get_antibody(pair_row["ab_id"])
    return {
        "ag_seq_len": len(antigen.get("ag_seq", "")),
        "ab_h_seq_len": len(antibody.get("ab_h_seq", "")),
        "ab_l_seq_len": len(antibody.get("ab_l_seq", "")),
        "epitope_len": len(pair_row.get("epitope_labels", "")),
        "paratope_h_len": len(pair_row.get("paratope_h_labels", "")),
        "paratope_l_len": len(pair_row.get("paratope_l_labels", "")),
    }


def main() -> None:
    args = parse_args()
    benchmark_dir = resolve_benchmark_dir(args.benchmark_dir)

    formatter = SequenceFormatter(
        SequenceFormatterConfig(
            token_mode=args.token_mode,
            antigen_prefix=args.antigen_prefix,
            heavy_prefix=args.heavy_prefix,
            light_prefix=args.light_prefix,
            chain_separator=args.chain_separator,
        )
    )
    tables = TableManager(benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)

    print_section("Benchmark Summary")
    summary = tables.summarize()
    metadata = load_optional_metadata(benchmark_dir)
    if metadata is not None:
        summary["benchmark_metadata"] = metadata
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("formatter:")
    print(
        json.dumps(
            {
                "token_mode": args.token_mode,
                "antigen_prefix": args.antigen_prefix,
                "heavy_prefix": args.heavy_prefix,
                "light_prefix": args.light_prefix,
                "chain_separator": args.chain_separator,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    print_section("Table Schemas")
    for table_name in TABLE_FILES:
        table_path = benchmark_dir / table_name
        if not table_path.exists():
            print(f"{table_name}: MISSING")
            continue
        rows, fieldnames = load_table_info(benchmark_dir, table_name)
        print(f"{table_name}: rows={len(rows)}, columns={len(fieldnames)}")
        print(f"  fields: {fieldnames}")
    metadata_path = benchmark_dir / METADATA_FILE
    if metadata_path.exists():
        print(f"{METADATA_FILE}: present")

    print_section("Table Samples")
    if metadata is not None:
        print(f"{METADATA_FILE}:")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
    for table_name in TABLE_FILES:
        table_path = benchmark_dir / table_name
        if not table_path.exists():
            continue
        rows, _ = load_table_info(benchmark_dir, table_name)
        print(f"{table_name} sample rows:")
        print_preview_rows(rows, max_width=args.max_width, limit=args.num_examples)

    print_section("Split Pair Samples")
    for split in tables.available_splits:
        split_pairs = tables.get_split_pairs(split)
        print(f"split={split}: pairs={len(split_pairs)}")
        for pair_row in split_pairs[: args.num_examples]:
            pair_preview = preview_row(pair_row, args.max_width)
            pair_preview.update(
                {
                    key: str(value)
                    for key, value in sequence_lengths_from_pair(tables, pair_row).items()
                }
            )
            print(json.dumps(pair_preview, ensure_ascii=False))

    print_section("Formatted Text Samples")
    for split in tables.available_splits:
        split_pairs = tables.get_split_pairs(split)
        if not split_pairs:
            continue
        print(f"split={split}:")
        for pair_row in split_pairs[: args.num_examples]:
            example = {
                "pair_id": pair_row["pair_id"],
                "query_id": pair_row["ag_id"],
                "positive_id": pair_row["ab_id"],
                "query": truncate_value(builder.get_query_text(pair_row["ag_id"]), args.max_width),
                "positive": truncate_value(builder.get_document_text(pair_row["ab_id"]), args.max_width),
            }
            print(json.dumps(example, ensure_ascii=False))

    print_section("Training Example Preview")
    train_examples = builder.build_training_examples(
        split="train",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=0,
    )
    print(
        json.dumps(
            {
                "sampling": args.train_sampling,
                "query_group_by": args.train_query_group_by,
                "rows": len(train_examples),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print_preview_rows(train_examples, max_width=args.max_width, limit=args.num_examples)

    print_section("IR Dataset Preview")
    for split in ["val", "test"]:
        documents, queries, qrels = builder.build_ir_dataset(
            split=split,
            corpus_scope=args.corpus_scope,
        )
        print(
            json.dumps(
                {
                    "split": split,
                    "corpus_scope": args.corpus_scope,
                    "documents": len(documents),
                    "queries": len(queries),
                    "qrels": sum(len(doc_ids) for doc_ids in qrels.values()),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        print("documents:")
        print_preview_rows(documents, max_width=args.max_width, limit=args.num_examples)
        print("queries:")
        query_rows = [
            {"id": query_id, "text": query_text}
            for query_id, query_text in list(queries.items())[: args.num_examples]
        ]
        print_preview_rows(query_rows, max_width=args.max_width, limit=args.num_examples)
        print("qrels:")
        qrel_rows = []
        for query_id, doc_ids in list(qrels.items())[: args.num_examples]:
            qrel_rows.append(
                {
                    "query_id": query_id,
                    "positive_ids": "|".join(sorted(doc_ids.keys())),
                    "num_positives": len(doc_ids),
                }
            )
        print_preview_rows(qrel_rows, max_width=args.max_width, limit=args.num_examples)


if __name__ == "__main__":
    main()
