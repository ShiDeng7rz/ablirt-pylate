from __future__ import annotations

import argparse
import json
from pathlib import Path

from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    SequenceFormatter,
    SequenceFormatterConfig,
    TableManager,
    RetrievalDatasetBuilder,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export the Phase I antibody retrieval benchmark into train TSV files "
            "and BEIR-style evaluation folders."
        )
    )
    parser.add_argument(
        "--benchmark-dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Strict deduplicated benchmark directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/exports/phase1_antibody_retrieval"),
        help="Output directory for exported training and evaluation files.",
    )
    parser.add_argument(
        "--train-sampling",
        type=str,
        default="one_positive_per_query",
        choices=["one_positive_per_query", "all_pairs"],
        help="How to export training rows.",
    )
    parser.add_argument(
        "--train-query-group-by",
        type=str,
        default="query_text",
        choices=["query_text", "ag_id"],
        help="How to group positives before sampling training rows.",
    )
    parser.add_argument(
        "--train-seed",
        type=int,
        default=0,
        help="Random seed used when sampling one positive per query group.",
    )
    parser.add_argument(
        "--eval-corpus-scope",
        type=str,
        default="split",
        choices=["split", "global"],
        help="Document gallery scope for validation and test export.",
    )
    parser.add_argument(
        "--token-mode",
        type=str,
        default="plain",
        choices=["plain", "space"],
        help="Sequence tokenization mode.",
    )
    parser.add_argument(
        "--antigen-prefix",
        type=str,
        default="",
        help="Optional prefix prepended to antigen sequences.",
    )
    parser.add_argument(
        "--heavy-prefix",
        type=str,
        default="",
        help="Optional prefix prepended to heavy-chain sequences.",
    )
    parser.add_argument(
        "--light-prefix",
        type=str,
        default="",
        help="Optional prefix prepended to light-chain sequences.",
    )
    parser.add_argument(
        "--chain-separator",
        type=str,
        default=" ",
        help="Separator inserted between heavy and light chains.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    formatter = SequenceFormatter(
        SequenceFormatterConfig(
            token_mode=args.token_mode,
            antigen_prefix=args.antigen_prefix,
            heavy_prefix=args.heavy_prefix,
            light_prefix=args.light_prefix,
            chain_separator=args.chain_separator,
        )
    )
    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_rows = builder.write_training_examples(
        output_path=args.output_dir / "train" / "train_pairs.tsv",
        split="train",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=args.train_seed,
    )
    val_summary = builder.write_beir_split(
        output_dir=args.output_dir / "val",
        split="val",
        corpus_scope=args.eval_corpus_scope,
    )
    test_summary = builder.write_beir_split(
        output_dir=args.output_dir / "test",
        split="test",
        corpus_scope=args.eval_corpus_scope,
    )

    metadata = {
        "benchmark_dir": str(args.benchmark_dir),
        "output_dir": str(args.output_dir),
        "table_summary": tables.summarize(),
        "formatter": {
            "token_mode": args.token_mode,
            "antigen_prefix": args.antigen_prefix,
            "heavy_prefix": args.heavy_prefix,
            "light_prefix": args.light_prefix,
            "chain_separator": args.chain_separator,
        },
        "train_export": {
            "rows": len(train_rows),
            "sampling": args.train_sampling,
            "query_group_by": args.train_query_group_by,
            "seed": args.train_seed,
            "output_path": str(args.output_dir / "train" / "train_pairs.tsv"),
        },
        "val_export": val_summary,
        "test_export": test_summary,
    }

    metadata_path = args.output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=True)

    print("Exported Phase I retrieval data:")
    print(f"  benchmark dir: {args.benchmark_dir}")
    print(f"  output dir: {args.output_dir}")
    print(f"  train rows: {len(train_rows)}")
    print(
        "  validation: "
        f"queries={val_summary['queries']}, documents={val_summary['documents']}, "
        f"qrels={val_summary['relevance_pairs']}"
    )
    print(
        "  test: "
        f"queries={test_summary['queries']}, documents={test_summary['documents']}, "
        f"qrels={test_summary['relevance_pairs']}"
    )
    print(f"  metadata: {metadata_path}")


if __name__ == "__main__":
    main()
