from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path

from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    SequenceFormatter,
    SequenceFormatterConfig,
    TableManager,
    write_tsv,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Phase I antibody retrieval-only ColBERT baseline.",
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
        required=True,
        help="Directory where checkpoints and exported data will be saved.",
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="facebook/esm2_t30_150M_UR50D",
        help="Base encoder checkpoint for the ColBERT model. Defaults to ESM-2 150M; use facebook/esm2_t12_35M_UR50D for faster smoke tests.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run name. Defaults to output directory name.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device passed to the model. Defaults to auto.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Only load checkpoints from local disk.",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow Hugging Face remote code when loading the encoder.",
    )
    parser.add_argument(
        "--token-mode",
        type=str,
        default="plain",
        choices=["plain", "space"],
        help="How to format amino-acid sequences before tokenization.",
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
    parser.add_argument(
        "--query-prefix",
        type=str,
        default="[Q] ",
        help="ColBERT query prefix token/string.",
    )
    parser.add_argument(
        "--document-prefix",
        type=str,
        default="[D] ",
        help="ColBERT document prefix token/string.",
    )
    parser.add_argument(
        "--query-length",
        type=int,
        default=512,
        help="Maximum antigen token length used by the encoder.",
    )
    parser.add_argument(
        "--document-length",
        type=int,
        default=512,
        help="Maximum antibody token length used by the encoder.",
    )
    parser.add_argument(
        "--do-query-expansion",
        action="store_true",
        help="Enable ColBERT query expansion tokens.",
    )
    parser.add_argument(
        "--train-sampling",
        type=str,
        default="one_positive_per_query",
        choices=["one_positive_per_query", "all_pairs"],
        help="How to construct retrieval training rows.",
    )
    parser.add_argument(
        "--train-query-group-by",
        type=str,
        default="query_text",
        choices=["query_text", "ag_id"],
        help="How to group train positives before sampling.",
    )
    parser.add_argument(
        "--cluster-balance",
        type=str,
        default="none",
        choices=["none", "cap-dynamic"],
        help="Optional train-time cluster balancing strategy.",
    )
    parser.add_argument(
        "--cluster-cap",
        type=int,
        default=64,
        help="Maximum number of samples per ag_cluster in one epoch when cluster balancing is enabled.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for data sampling and trainer setup.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=float,
        default=1.0,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=8,
        help="Per-device training batch size.",
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=8,
        help="Per-device eval batch size.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-6,
        help="Learning rate.",
    )
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.0,
        help="Warmup ratio.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Contrastive loss temperature.",
    )
    parser.add_argument(
        "--logging-steps",
        type=int,
        default=10,
        help="Logging interval in optimizer steps.",
    )
    parser.add_argument(
        "--save-strategy",
        type=str,
        default="epoch",
        choices=["no", "steps", "epoch"],
        help="Checkpoint saving strategy.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=500,
        help="Checkpoint interval when save-strategy=steps.",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=2,
        help="Maximum number of checkpoints to keep.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable fp16 training.",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 training.",
    )
    parser.add_argument(
        "--dataloader-num-workers",
        type=int,
        default=0,
        help="Number of worker processes for the dataloader.",
    )
    return parser.parse_args()


def build_formatter(args: argparse.Namespace) -> SequenceFormatter:
    return SequenceFormatter(
        SequenceFormatterConfig(
            token_mode=args.token_mode,
            antigen_prefix=args.antigen_prefix,
            heavy_prefix=args.heavy_prefix,
            light_prefix=args.light_prefix,
            chain_separator=args.chain_separator,
        )
    )


def select_training_columns(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    selected_rows = []
    for row in rows:
        selected_rows.append(
            {
                "pair_id": row["pair_id"],
                "query_id": row["query_id"],
                "positive_id": row["positive_id"],
                "query": row["query"],
                "positive": row["positive"],
            }
        )
    return selected_rows


def build_train_cluster_labels(
    tables: TableManager,
    train_rows: list[dict[str, str]],
) -> list[str]:
    return [tables.split_by_pair_id[row["pair_id"]]["ag_cluster"] for row in train_rows]


def compute_cluster_balance_summary(
    cluster_labels: list[str],
    cluster_balance: str,
    cluster_cap: int,
) -> dict[str, object]:
    counts = Counter(cluster_labels)
    summary = {
        "cluster_balance": cluster_balance,
        "cluster_cap": cluster_cap,
        "clusters": len(counts),
        "max_cluster_size": max(counts.values()) if counts else 0,
        "clusters_over_cap": 0,
        "effective_rows_per_epoch": len(cluster_labels),
    }
    if cluster_balance == "cap-dynamic":
        summary["clusters_over_cap"] = sum(size > cluster_cap for size in counts.values())
        summary["effective_rows_per_epoch"] = sum(
            min(size, cluster_cap) for size in counts.values()
        )
    return summary


def build_balanced_epoch_preview_rows(
    train_rows: list[dict[str, str]],
    cluster_labels: list[str],
    cluster_cap: int,
    seed: int,
) -> list[dict[str, str]]:
    rows_by_cluster: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row, cluster_label in zip(train_rows, cluster_labels):
        rows_by_cluster[cluster_label].append(row)

    rng = random.Random(seed)
    preview_rows: list[dict[str, str]] = []
    for cluster_label in sorted(rows_by_cluster):
        cluster_rows = list(rows_by_cluster[cluster_label])
        rng.shuffle(cluster_rows)
        preview_rows.extend(cluster_rows[:cluster_cap])
    return sorted(preview_rows, key=lambda row: row["pair_id"])


def save_run_config(
    args: argparse.Namespace,
    output_dir: Path,
    train_rows: list[dict[str, str]],
    tables: TableManager,
    cluster_balance_summary: dict[str, object],
) -> Path:
    config = {
        "benchmark_dir": str(args.benchmark_dir.resolve()),
        "model_name_or_path": args.model_name_or_path,
        "run_name": args.run_name,
        "formatter": {
            "token_mode": args.token_mode,
            "antigen_prefix": args.antigen_prefix,
            "heavy_prefix": args.heavy_prefix,
            "light_prefix": args.light_prefix,
            "chain_separator": args.chain_separator,
        },
        "model": {
            "query_prefix": args.query_prefix,
            "document_prefix": args.document_prefix,
            "query_length": args.query_length,
            "document_length": args.document_length,
            "do_query_expansion": args.do_query_expansion,
        },
        "train_data": {
            "sampling": args.train_sampling,
            "query_group_by": args.train_query_group_by,
            "seed": args.seed,
            "rows": len(train_rows),
            **cluster_balance_summary,
        },
        "splits": tables.summarize()["splits"],
    }
    config_path = output_dir / "phase1_retrieval_config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=True)
    return config_path


def main() -> None:
    args = parse_args()
    if args.cluster_balance == "cap-dynamic" and args.cluster_cap <= 0:
        raise SystemExit("--cluster-cap must be > 0 when cluster balancing is enabled.")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    args.run_name = args.run_name or output_dir.name

    try:
        import torch
        from datasets import Dataset
        from sentence_transformers import (
            SentenceTransformerTrainer,
            SentenceTransformerTrainingArguments,
        )

        from pylate import losses, models, utils
    except ModuleNotFoundError as error:
        raise SystemExit(
            "Missing runtime dependency while preparing training. "
            "Please install the project dependencies first. "
            f"Original error: {error}"
        ) from error

    class ClusterBalancedSampler(torch.utils.data.Sampler[int]):
        def __init__(
            self,
            cluster_labels: list[str],
            cluster_cap: int,
            seed: int,
        ) -> None:
            self.cluster_cap = cluster_cap
            self.seed = seed
            self.epoch = 0
            self.indices_by_cluster: dict[str, list[int]] = defaultdict(list)
            for index, cluster_label in enumerate(cluster_labels):
                self.indices_by_cluster[cluster_label].append(index)
            self.cluster_names = sorted(self.indices_by_cluster)
            self.num_samples = sum(
                min(len(indices), self.cluster_cap)
                for indices in self.indices_by_cluster.values()
            )

        def __iter__(self):
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            sampled_indices: list[int] = []

            for cluster_name in self.cluster_names:
                cluster_indices = self.indices_by_cluster[cluster_name]
                if len(cluster_indices) <= self.cluster_cap:
                    sampled_indices.extend(cluster_indices)
                    continue
                permutation = torch.randperm(
                    len(cluster_indices),
                    generator=generator,
                )[: self.cluster_cap]
                sampled_indices.extend(cluster_indices[idx] for idx in permutation.tolist())

            if sampled_indices:
                shuffle_order = torch.randperm(
                    len(sampled_indices),
                    generator=generator,
                ).tolist()
                sampled_indices = [sampled_indices[idx] for idx in shuffle_order]
            return iter(sampled_indices)

        def __len__(self) -> int:
            return self.num_samples

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

    class Phase1SentenceTransformerTrainer(SentenceTransformerTrainer):
        def __init__(self, *trainer_args, cluster_balanced_sampler=None, **trainer_kwargs):
            self.cluster_balanced_sampler = cluster_balanced_sampler
            super().__init__(*trainer_args, **trainer_kwargs)

        def _get_train_sampler(self):
            if self.cluster_balanced_sampler is not None:
                return self.cluster_balanced_sampler
            return super()._get_train_sampler()

    formatter = build_formatter(args)
    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)

    train_rows = builder.build_training_examples(
        split="train",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=args.seed,
    )
    train_cluster_labels = build_train_cluster_labels(tables=tables, train_rows=train_rows)
    cluster_balance_summary = compute_cluster_balance_summary(
        cluster_labels=train_cluster_labels,
        cluster_balance=args.cluster_balance,
        cluster_cap=args.cluster_cap,
    )

    train_features = select_training_columns(train_rows)
    train_dataset = Dataset.from_list(train_features)

    val_rows = builder.build_training_examples(
        split="val",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=args.seed,
    )
    eval_features = select_training_columns(val_rows)
    eval_dataset = Dataset.from_list(eval_features)

    data_export_dir = output_dir / "data"
    builder.write_training_examples(
        output_path=data_export_dir / "train" / "train_pairs.tsv",
        split="train",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=args.seed,
    )
    if args.cluster_balance == "cap-dynamic":
        balanced_preview_rows = build_balanced_epoch_preview_rows(
            train_rows=train_rows,
            cluster_labels=train_cluster_labels,
            cluster_cap=args.cluster_cap,
            seed=args.seed,
        )
        write_tsv(
            data_export_dir / "train" / "train_pairs_cluster_balanced_epoch0.tsv",
            list(train_rows[0].keys()),
            balanced_preview_rows,
        )
    builder.write_training_examples(
        output_path=data_export_dir / "val" / "val_pairs.tsv",
        split="val",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=args.seed,
    )
    builder.write_beir_split(
        output_dir=data_export_dir / "val_ir",
        split="val",
        corpus_scope="split",
    )
    builder.write_beir_split(
        output_dir=data_export_dir / "test_ir",
        split="test",
        corpus_scope="split",
    )

    config_path = save_run_config(
        args=args,
        output_dir=output_dir,
        train_rows=train_rows,
        tables=tables,
        cluster_balance_summary=cluster_balance_summary,
    )

    logger.info("Training rows in base view: %s", len(train_rows))
    logger.info(
        "Cluster balance summary: %s",
        json.dumps(cluster_balance_summary, ensure_ascii=True),
    )
    logger.info("Validation rows: %s", len(val_rows))
    logger.info("Run config: %s", config_path)

    model = models.ColBERT(
        model_name_or_path=args.model_name_or_path,
        device=args.device,
        query_prefix=args.query_prefix,
        document_prefix=args.document_prefix,
        query_length=args.query_length,
        document_length=args.document_length,
        do_query_expansion=args.do_query_expansion,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )

    train_loss = losses.Contrastive(
        model=model,
        temperature=args.temperature,
    )

    training_args = SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        run_name=args.run_name,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_ratio=args.warmup_ratio,
        fp16=args.fp16,
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.dataloader_num_workers,
        remove_unused_columns=False,
        seed=args.seed,
    )

    cluster_balanced_sampler = None
    if args.cluster_balance == "cap-dynamic":
        cluster_balanced_sampler = ClusterBalancedSampler(
            cluster_labels=train_cluster_labels,
            cluster_cap=args.cluster_cap,
            seed=args.seed,
        )

    trainer = Phase1SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=train_loss,
        data_collator=utils.ColBERTCollator(model.tokenize),
        cluster_balanced_sampler=cluster_balanced_sampler,
    )

    trainer.train()
    trainer.save_model()

    print("Finished Phase I retrieval training.")
    print(f"  output dir: {output_dir}")
    print(f"  config: {config_path}")
    print(f"  train rows (base view): {len(train_rows)}")
    print(
        "  effective rows per epoch: "
        f"{cluster_balance_summary['effective_rows_per_epoch']}"
    )
    print(f"  val rows: {len(val_rows)}")
    print(f"  exported eval data: {data_export_dir}")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    main()


