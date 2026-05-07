from __future__ import annotations

import argparse
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    SequenceFormatter,
    SequenceFormatterConfig,
    TableManager,
)


logger = logging.getLogger(__name__)


def load_runtime_dependencies() -> None:
    global torch, DataLoader
    global Phase1FiLMAttentionReranker, build_document_slot_residue_mask

    import torch
    from torch.utils.data import DataLoader

    from pylate.models.film_reranker import (
        Phase1FiLMAttentionReranker,
        build_document_slot_residue_mask,
    )


@dataclass(frozen=True)
class PairExample:
    query_id: str
    document_id: str
    query_text: str
    document_text: str
    stage1_rank: int
    stage1_score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a Phase I FiLM + attention topK reranker.",
    )
    parser.add_argument("--reranker-checkpoint", type=Path, required=True)
    parser.add_argument("--init-retrieval-checkpoint", type=str, default=None)
    parser.add_argument("--candidate-predictions-path", type=Path, required=True)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--corpus-scope", type=str, default="split", choices=["split", "global"])
    parser.add_argument("--candidate-top-k", type=int, default=100)
    parser.add_argument("--metrics-k", type=str, default="1,5,10,50,100")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--document-mask-mode", type=str, default=None, choices=["cdr", "none"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--save-predictions", action="store_true")
    return parser.parse_args()


def parse_metrics_k(metrics_k: str) -> list[int]:
    values = sorted({int(part.strip()) for part in metrics_k.split(",") if part.strip()})
    if not values or min(values) <= 0:
        raise SystemExit("--metrics-k must contain positive integers.")
    return values


def load_run_config(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path)
    roots = [path if path.is_dir() else path.parent, *((path if path.is_dir() else path.parent).parents)]
    for root in roots:
        config_path = root / "phase1_retrieval_config.json"
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as handle:
                return json.load(handle)
    return {}


def build_formatter(run_config: dict[str, Any]) -> SequenceFormatter:
    formatter_config = run_config.get("formatter", {})
    return SequenceFormatter(
        SequenceFormatterConfig(
            token_mode=formatter_config.get("token_mode", "plain"),
            antigen_token_mode=formatter_config.get("antigen_token_mode"),
            antibody_token_mode=formatter_config.get("antibody_token_mode"),
            antigen_prefix=formatter_config.get("antigen_prefix", ""),
            heavy_prefix=formatter_config.get("heavy_prefix", ""),
            light_prefix=formatter_config.get("light_prefix", ""),
            chain_separator=formatter_config.get("chain_separator", " "),
        )
    )


def load_candidate_predictions(path: Path, top_k: int) -> dict[str, list[dict[str, Any]]]:
    predictions: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = row.get("query_id")
            results = row.get("results")
            if not query_id or not isinstance(results, list):
                raise ValueError(f"Invalid predictions row at {path}:{line_number}.")
            predictions[query_id] = results[:top_k]
    return predictions


def compute_metrics(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    ks: list[int],
) -> dict[str, float]:
    metrics: dict[str, float] = {}
    num_queries = len(rankings)
    recall_totals = {k: 0.0 for k in ks}
    hit_totals = {k: 0.0 for k in ks}
    ndcg_totals = {k: 0.0 for k in ks}
    mrr_totals = {k: 0.0 for k in ks}
    for query_id, ranked_doc_ids in rankings.items():
        positives = set(qrels.get(query_id, {}))
        if not positives:
            continue
        for k in ks:
            top_k_docs = ranked_doc_ids[:k]
            hits = [1 if doc_id in positives else 0 for doc_id in top_k_docs]
            hit_count = sum(hits)
            recall_totals[k] += hit_count / len(positives)
            hit_totals[k] += 1.0 if hit_count > 0 else 0.0
            ideal_hits = min(len(positives), k)
            dcg = 0.0
            for rank_index, hit in enumerate(hits, start=1):
                if hit:
                    dcg += 1.0 / math.log2(rank_index + 1)
            idcg = sum(
                1.0 / math.log2(rank_index + 1)
                for rank_index in range(1, ideal_hits + 1)
            )
            ndcg_totals[k] += dcg / idcg if idcg > 0 else 0.0
        for rank_index, document_id in enumerate(ranked_doc_ids[: max(ks)], start=1):
            if document_id in positives:
                for k in ks:
                    if rank_index <= k:
                        mrr_totals[k] += 1.0 / rank_index
                break
    for k in ks:
        metrics[f"recall@{k}"] = recall_totals[k] / num_queries
        metrics[f"hits@{k}"] = hit_totals[k] / num_queries
        metrics[f"ndcg@{k}"] = ndcg_totals[k] / num_queries
        metrics[f"mrr@{k}"] = mrr_totals[k] / num_queries
    return metrics


class PairDataset:
    def __init__(self, pairs: list[PairExample]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> PairExample:
        return self.pairs[index]


class PairCollator:
    def __init__(
        self,
        model: Phase1FiLMAttentionReranker,
        tables: TableManager,
        document_mask_mode: str,
        num_document_slots: int,
    ) -> None:
        self.model = model
        self.tables = tables
        self.document_mask_mode = document_mask_mode
        self.num_document_slots = num_document_slots

    def __call__(self, examples: list[PairExample]) -> dict[str, Any]:
        query_features = self.model.tokenize(
            [example.query_text for example in examples],
            is_query=True,
        )
        document_features = self.model.tokenize(
            [example.document_text for example in examples],
            is_query=False,
        )
        document_ids = [example.document_id for example in examples]
        slot_mask = None
        if self.document_mask_mode == "cdr":
            slot_mask = build_document_slot_residue_mask(
                model=self.model.retrieval_model,
                input_ids=document_features["input_ids"],
                attention_mask=document_features["attention_mask"],
                antibody_rows=[self.tables.get_antibody(ab_id) for ab_id in document_ids],
                num_document_slots=self.num_document_slots,
            )
        return {
            "query_features": query_features,
            "document_features": document_features,
            "document_slot_mask": slot_mask,
            "pairs": examples,
        }


def build_pair_examples(
    builder: RetrievalDatasetBuilder,
    candidate_predictions: dict[str, list[dict[str, Any]]],
    qrels: dict[str, dict[str, int]],
) -> list[PairExample]:
    examples = []
    for query_id in sorted(qrels):
        query_text = builder.get_query_text(query_id)
        for rank, item in enumerate(candidate_predictions.get(query_id, []), start=1):
            document_id = item.get("id", "")
            if not document_id:
                continue
            examples.append(
                PairExample(
                    query_id=query_id,
                    document_id=document_id,
                    query_text=query_text,
                    document_text=builder.get_document_text(document_id),
                    stage1_rank=rank,
                    stage1_score=float(item.get("score", 0.0)),
                )
            )
    return examples


def main() -> None:
    args = parse_args()
    load_runtime_dependencies()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    metrics_k = parse_metrics_k(args.metrics_k)
    if args.candidate_top_k < max(metrics_k):
        raise SystemExit("--candidate-top-k must be >= max --metrics-k.")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be > 0.")

    model = Phase1FiLMAttentionReranker.from_pretrained(
        args.reranker_checkpoint,
        device=args.device,
        init_retrieval_checkpoint=args.init_retrieval_checkpoint,
        local_files_only=args.local_files_only,
    )
    model.eval()
    run_config = load_run_config(model.config["init_retrieval_checkpoint"])
    formatter = build_formatter(run_config)
    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)
    _, _, qrels = builder.build_ir_dataset(
        split=args.split,
        corpus_scope=args.corpus_scope,
    )
    candidate_predictions = load_candidate_predictions(
        args.candidate_predictions_path,
        top_k=args.candidate_top_k,
    )
    if args.max_queries is not None:
        if args.max_queries <= 0:
            raise SystemExit("--max-queries must be > 0 when provided.")
        selected_query_ids = sorted(qrels)[: args.max_queries]
        qrels = {query_id: qrels[query_id] for query_id in selected_query_ids}
        candidate_predictions = {
            query_id: candidate_predictions.get(query_id, [])
            for query_id in selected_query_ids
        }
    pair_examples = build_pair_examples(
        builder=builder,
        candidate_predictions=candidate_predictions,
        qrels=qrels,
    )
    document_mask_mode = (
        args.document_mask_mode
        if args.document_mask_mode is not None
        else model.config.get("document_mask_mode", "cdr")
    )
    collator = PairCollator(
        model=model,
        tables=tables,
        document_mask_mode=document_mask_mode,
        num_document_slots=int(model.config["num_document_slots"]),
    )
    dataloader = DataLoader(
        PairDataset(pair_examples),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=0,
    )
    reranked_by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with torch.inference_mode():
        for batch in dataloader:
            slot_mask = batch["document_slot_mask"]
            if slot_mask is not None:
                slot_mask = slot_mask.to(model.device)
            output = model(
                query_features=batch["query_features"],
                document_features=batch["document_features"],
                document_slot_residue_mask=slot_mask,
            )
            for pair, score in zip(batch["pairs"], output["scores"].detach().cpu().tolist()):
                reranked_by_query[pair.query_id].append(
                    {
                        "id": pair.document_id,
                        "score": float(score),
                        "stage1_rank": pair.stage1_rank,
                        "stage1_score": pair.stage1_score,
                    }
                )

    rankings: dict[str, list[str]] = {}
    predictions: dict[str, list[dict[str, Any]]] = {}
    stage1_rankings: dict[str, list[str]] = {}
    for query_id in sorted(qrels):
        reranked = sorted(
            reranked_by_query.get(query_id, []),
            key=lambda item: item["score"],
            reverse=True,
        )
        predictions[query_id] = reranked
        rankings[query_id] = [item["id"] for item in reranked]
        stage1_rankings[query_id] = [
            item.get("id", "")
            for item in candidate_predictions.get(query_id, [])[: args.candidate_top_k]
            if item.get("id")
        ]
    metrics = compute_metrics(rankings=rankings, qrels=qrels, ks=metrics_k)
    ceiling = compute_metrics(rankings=stage1_rankings, qrels=qrels, ks=[args.candidate_top_k])
    metrics[f"stage1_candidate_recall@{args.candidate_top_k}"] = ceiling[
        f"recall@{args.candidate_top_k}"
    ]
    metrics[f"stage1_candidate_hits@{args.candidate_top_k}"] = ceiling[
        f"hits@{args.candidate_top_k}"
    ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=True)
    predictions_path = None
    if args.save_predictions:
        predictions_path = args.output_dir / "predictions.jsonl"
        with predictions_path.open("w", encoding="utf-8") as handle:
            for query_id in sorted(qrels):
                handle.write(
                    json.dumps(
                        {"query_id": query_id, "results": predictions[query_id]},
                        ensure_ascii=True,
                    )
                    + "\n"
                )

    print("Finished Phase I FiLM reranker evaluation.")
    print(f"  reranker: {args.reranker_checkpoint}")
    print(f"  candidate predictions: {args.candidate_predictions_path}")
    print(f"  benchmark dir: {args.benchmark_dir}")
    print(f"  split: {args.split}")
    print(f"  candidate top-k: {args.candidate_top_k}")
    print(f"  metrics path: {metrics_path}")
    if predictions_path is not None:
        print(f"  predictions path: {predictions_path}")
    for key in sorted(metrics):
        print(f"  {key}: {metrics[key]:.6f}")


if __name__ == "__main__":
    main()
