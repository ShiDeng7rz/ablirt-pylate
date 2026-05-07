from __future__ import annotations

import argparse
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    SequenceFormatter,
    SequenceFormatterConfig,
    TableManager,
    load_safe_hard_negative_ids,
)


logger = logging.getLogger(__name__)


def load_runtime_dependencies() -> None:
    global torch, F, DataLoader, tqdm
    global FiLMAttentionRerankerHead, Phase1FiLMAttentionReranker
    global build_contact_label_mask, build_document_slot_residue_mask
    global slot_attention_coverage_loss

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    from pylate.models.film_reranker import (
        FiLMAttentionRerankerHead,
        Phase1FiLMAttentionReranker,
        build_contact_label_mask,
        build_document_slot_residue_mask,
        slot_attention_coverage_loss,
    )


@dataclass(frozen=True)
class RerankerExample:
    query_id: str
    positive_id: str
    negative_id: str
    query_text: str
    positive_text: str
    negative_text: str


@dataclass(frozen=True)
class ListwiseRerankerExample:
    query_id: str
    query_text: str
    candidate_ids: list[str]
    candidate_texts: list[str]
    positive_mask: list[bool]
    stage1_scores: list[float]
    stage1_ranks: list[int]


@dataclass(frozen=True)
class ListwiseBuildStats:
    total_train_queries: int
    usable_queries: int
    skipped_no_positive: int
    skipped_too_few_candidates: int
    average_candidates_per_usable_query: float
    average_positives_per_usable_query: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Phase I FiLM + attention topK reranker.",
    )
    parser.add_argument("--init-retrieval-checkpoint", type=str, required=True)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--candidate-predictions-path", type=Path, default=None)
    parser.add_argument("--hard-negatives-path", type=Path, default=None)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val"])
    parser.add_argument("--loss-type", type=str, default="pairwise", choices=["pairwise", "listwise"])
    parser.add_argument("--candidate-top-k", type=int, default=20)
    parser.add_argument("--listwise-candidate-top-k", type=int, default=None)
    parser.add_argument("--listwise-temperature", type=float, default=1.0)
    parser.add_argument(
        "--listwise-skip-empty-positive",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--negatives-per-query", type=int, default=2)
    parser.add_argument("--negative-selection", type=str, default="first", choices=["first", "random"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-train-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-train-queries", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--reranker-dim", type=int, default=128)
    parser.add_argument("--num-query-slots", type=int, default=8)
    parser.add_argument("--num-document-slots", type=int, default=8)
    parser.add_argument("--slot-dim", type=int, default=128)
    parser.add_argument("--slot-compatibility-rank", type=int, default=64)
    parser.add_argument("--document-mask-mode", type=str, default="cdr", choices=["cdr", "none"])
    parser.add_argument("--freeze-encoders", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--unfreeze-last-n-layers", type=int, default=0)
    parser.add_argument("--epitope-loss-weight", type=float, default=None)
    parser.add_argument("--paratope-loss-weight", type=float, default=None)
    parser.add_argument("--disable-progress", action="store_true")
    parser.add_argument("--smoke-random", action="store_true")
    return parser.parse_args()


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


def normalize_sequence(sequence: str | None) -> str:
    return (sequence or "").replace(" ", "").strip().upper()


def normalize_optional_id(value: str | None) -> str:
    normalized = (value or "").strip().upper()
    if normalized in {"", "NA", "N/A", "NONE", "NULL", "NAN"}:
        return ""
    return normalized


def antibody_signature(row: dict[str, str]) -> tuple[str, str]:
    return normalize_sequence(row.get("ab_h_seq")), normalize_sequence(row.get("ab_l_seq"))


def is_safe_unrelated_negative(
    tables: TableManager,
    positive_ids: set[str],
    candidate_id: str,
) -> bool:
    if candidate_id in positive_ids or candidate_id not in tables.antibody_by_id:
        return False
    candidate = tables.get_antibody(candidate_id)
    candidate_sequence = antibody_signature(candidate)
    candidate_pdb = normalize_optional_id(candidate.get("pdb_id"))
    candidate_h123 = normalize_optional_id(candidate.get("ab_cluster_H123"))
    candidate_h3 = normalize_optional_id(candidate.get("ab_cluster_H3"))
    for positive_id in positive_ids:
        positive = tables.get_antibody(positive_id)
        if candidate_sequence == antibody_signature(positive):
            return False
        positive_pdb = normalize_optional_id(positive.get("pdb_id"))
        if candidate_pdb and positive_pdb and candidate_pdb == positive_pdb:
            return False
        positive_h123 = normalize_optional_id(positive.get("ab_cluster_H123"))
        if candidate_h123 and positive_h123 and candidate_h123 == positive_h123:
            return False
        positive_h3 = normalize_optional_id(positive.get("ab_cluster_H3"))
        if candidate_h3 and positive_h3 and candidate_h3 == positive_h3:
            return False
    return True


def load_candidate_negatives_from_predictions(
    path: Path,
    tables: TableManager,
    qrels: dict[str, dict[str, int]],
    top_k: int,
) -> dict[str, list[str]]:
    negatives: dict[str, list[str]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = row["query_id"]
            positive_ids = set(qrels.get(query_id, {}))
            selected = []
            seen = set()
            for item in row.get("results", [])[:top_k]:
                candidate_id = item.get("id", "")
                if candidate_id in seen:
                    continue
                seen.add(candidate_id)
                if is_safe_unrelated_negative(tables, positive_ids, candidate_id):
                    selected.append(candidate_id)
            negatives[query_id] = selected
    return negatives


def load_listwise_examples_from_predictions(
    path: Path,
    builder: RetrievalDatasetBuilder,
    tables: TableManager,
    qrels: dict[str, dict[str, int]],
    top_k: int,
    max_train_queries: int | None = None,
    skip_empty_positive: bool = True,
) -> tuple[list[ListwiseRerankerExample], ListwiseBuildStats]:
    examples: list[ListwiseRerankerExample] = []
    predictions_by_query: dict[str, list[dict[str, Any]]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = row.get("query_id")
            results = row.get("results")
            if not query_id or not isinstance(results, list):
                raise ValueError(f"Invalid predictions row at {path}:{line_number}.")
            predictions_by_query[query_id] = results

    skipped_no_positive = 0
    skipped_too_few_candidates = 0
    total_candidates = 0
    total_positives = 0
    total_train_queries = 0
    for query_id in sorted(qrels):
        if max_train_queries is not None and len(examples) >= max_train_queries:
            break
        total_train_queries += 1
        positives = set(qrels.get(query_id, {}))
        seen_ids: set[str] = set()
        candidate_ids: list[str] = []
        candidate_texts: list[str] = []
        positive_mask: list[bool] = []
        stage1_scores: list[float] = []
        stage1_ranks: list[int] = []
        for rank, item in enumerate(predictions_by_query.get(query_id, [])[:top_k], start=1):
            candidate_id = item.get("id", "")
            if (
                not candidate_id
                or candidate_id in seen_ids
                or candidate_id not in tables.antibody_by_id
            ):
                continue
            seen_ids.add(candidate_id)
            candidate_ids.append(candidate_id)
            candidate_texts.append(builder.get_document_text(candidate_id))
            positive_mask.append(candidate_id in positives)
            stage1_scores.append(float(item.get("score", 0.0)))
            stage1_ranks.append(int(item.get("stage1_rank", rank)))
        if len(candidate_ids) < 2:
            skipped_too_few_candidates += 1
            continue
        if not any(positive_mask):
            skipped_no_positive += 1
            if skip_empty_positive:
                continue
        examples.append(
            ListwiseRerankerExample(
                query_id=query_id,
                query_text=builder.get_query_text(query_id),
                candidate_ids=candidate_ids,
                candidate_texts=candidate_texts,
                positive_mask=positive_mask,
                stage1_scores=stage1_scores,
                stage1_ranks=stage1_ranks,
            )
        )
        total_candidates += len(candidate_ids)
        total_positives += sum(1 for value in positive_mask if value)

    usable_queries = len(examples)
    stats = ListwiseBuildStats(
        total_train_queries=total_train_queries,
        usable_queries=usable_queries,
        skipped_no_positive=skipped_no_positive,
        skipped_too_few_candidates=skipped_too_few_candidates,
        average_candidates_per_usable_query=(
            total_candidates / usable_queries if usable_queries else 0.0
        ),
        average_positives_per_usable_query=(
            total_positives / usable_queries if usable_queries else 0.0
        ),
    )
    return examples, stats


def filter_hard_negative_ids(
    raw_negatives: dict[str, list[str]],
    tables: TableManager,
    qrels: dict[str, dict[str, int]],
    top_k: int,
) -> dict[str, list[str]]:
    filtered: dict[str, list[str]] = {}
    for query_id, candidate_ids in raw_negatives.items():
        positive_ids = set(qrels.get(query_id, {}))
        selected = []
        for candidate_id in candidate_ids[:top_k]:
            if is_safe_unrelated_negative(tables, positive_ids, candidate_id):
                selected.append(candidate_id)
        filtered[query_id] = selected
    return filtered


class RerankerDataset:
    def __init__(self, examples: list[RerankerExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> RerankerExample:
        return self.examples[index]


class RerankerCollator:
    def __init__(
        self,
        model: Phase1FiLMAttentionReranker,
        tables: TableManager,
        contact_maps: Any,
        document_mask_mode: str,
        num_document_slots: int,
    ) -> None:
        self.model = model
        self.tables = tables
        self.contact_maps = contact_maps
        self.document_mask_mode = document_mask_mode
        self.num_document_slots = num_document_slots

    def _tokenize_documents(
        self,
        texts: list[str],
        antibody_ids: list[str],
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None, torch.Tensor]:
        features = self.model.tokenize(texts, is_query=False)
        antibody_rows = [self.tables.get_antibody(ab_id) for ab_id in antibody_ids]
        slot_mask = None
        if self.document_mask_mode == "cdr":
            slot_mask = build_document_slot_residue_mask(
                model=self.model.retrieval_model,
                input_ids=features["input_ids"],
                attention_mask=features["attention_mask"],
                antibody_rows=antibody_rows,
                num_document_slots=self.num_document_slots,
            )
        labels = [
            (
                self.contact_maps.paratope_h_by_ab_id.get(ab_id, ""),
                self.contact_maps.paratope_l_by_ab_id.get(ab_id, ""),
            )
            for ab_id in antibody_ids
        ]
        contact_mask = build_contact_label_mask(
            model=self.model.retrieval_model,
            input_ids=features["input_ids"],
            attention_mask=features["attention_mask"],
            labels=labels,
            is_query=False,
        )
        return features, slot_mask, contact_mask

    def __call__(self, examples: list[RerankerExample]) -> dict[str, Any]:
        query_ids = [example.query_id for example in examples]
        positive_ids = [example.positive_id for example in examples]
        negative_ids = [example.negative_id for example in examples]
        query_features = self.model.tokenize(
            [example.query_text for example in examples],
            is_query=True,
        )
        query_contact_labels = build_contact_label_mask(
            model=self.model.retrieval_model,
            input_ids=query_features["input_ids"],
            attention_mask=query_features["attention_mask"],
            labels=[
                self.contact_maps.epitope_by_ag_id.get(query_id, "")
                for query_id in query_ids
            ],
            is_query=True,
        )
        positive_features, positive_slot_mask, positive_contact_labels = (
            self._tokenize_documents(
                texts=[example.positive_text for example in examples],
                antibody_ids=positive_ids,
            )
        )
        negative_features, negative_slot_mask, _ = self._tokenize_documents(
            texts=[example.negative_text for example in examples],
            antibody_ids=negative_ids,
        )
        return {
            "query_features": query_features,
            "positive_features": positive_features,
            "negative_features": negative_features,
            "positive_slot_mask": positive_slot_mask,
            "negative_slot_mask": negative_slot_mask,
            "query_contact_labels": query_contact_labels,
            "positive_contact_labels": positive_contact_labels,
        }


class ListwiseRerankerDataset:
    def __init__(self, examples: list[ListwiseRerankerExample]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> ListwiseRerankerExample:
        return self.examples[index]


class ListwiseRerankerCollator:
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

    def __call__(self, examples: list[ListwiseRerankerExample]) -> dict[str, Any]:
        query_texts: list[str] = []
        candidate_texts: list[str] = []
        candidate_ids: list[str] = []
        group_sizes: list[int] = []
        positive_masks: list[torch.Tensor] = []
        query_ids: list[str] = []
        for example in examples:
            group_size = len(example.candidate_ids)
            if group_size <= 0:
                continue
            query_ids.append(example.query_id)
            group_sizes.append(group_size)
            query_texts.extend([example.query_text] * group_size)
            candidate_texts.extend(example.candidate_texts)
            candidate_ids.extend(example.candidate_ids)
            positive_masks.append(torch.tensor(example.positive_mask, dtype=torch.bool))
        if not group_sizes:
            raise ValueError("Listwise batch contains no candidates.")
        query_features = self.model.tokenize(query_texts, is_query=True)
        document_features = self.model.tokenize(candidate_texts, is_query=False)
        slot_mask = None
        if self.document_mask_mode == "cdr":
            slot_mask = build_document_slot_residue_mask(
                model=self.model.retrieval_model,
                input_ids=document_features["input_ids"],
                attention_mask=document_features["attention_mask"],
                antibody_rows=[self.tables.get_antibody(ab_id) for ab_id in candidate_ids],
                num_document_slots=self.num_document_slots,
            )
        return {
            "query_features": query_features,
            "document_features": document_features,
            "document_slot_mask": slot_mask,
            "group_sizes": group_sizes,
            "positive_masks": positive_masks,
            "query_ids": query_ids,
        }


def build_examples(
    builder: RetrievalDatasetBuilder,
    tables: TableManager,
    qrels: dict[str, dict[str, int]],
    negatives_by_query: dict[str, list[str]],
    negatives_per_query: int,
    selection: str,
    seed: int,
) -> list[RerankerExample]:
    examples: list[RerankerExample] = []
    for query_id in sorted(qrels):
        positive_ids = sorted(qrels[query_id])
        candidate_ids = list(negatives_by_query.get(query_id, []))
        if not candidate_ids:
            continue
        if selection == "random" and len(candidate_ids) > negatives_per_query:
            rng = random.Random(f"{seed}:{query_id}")
            candidate_ids = rng.sample(candidate_ids, k=negatives_per_query)
        else:
            candidate_ids = candidate_ids[:negatives_per_query]
        for positive_id in positive_ids:
            for negative_id in candidate_ids:
                if negative_id not in tables.antibody_by_id:
                    continue
                examples.append(
                    RerankerExample(
                        query_id=query_id,
                        positive_id=positive_id,
                        negative_id=negative_id,
                        query_text=builder.get_query_text(query_id),
                        positive_text=builder.get_document_text(positive_id),
                        negative_text=builder.get_document_text(negative_id),
                    )
                )
    return examples


def move_labels_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    updated = dict(batch)
    for key in ["query_contact_labels", "positive_contact_labels"]:
        updated[key] = updated[key].to(device)
    for key in ["positive_slot_mask", "negative_slot_mask"]:
        if updated[key] is not None:
            updated[key] = updated[key].to(device)
    return updated


def compute_batch_loss(
    model: Phase1FiLMAttentionReranker,
    batch: dict[str, Any],
    epitope_loss_weight: float,
    paratope_loss_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    batch = move_labels_to_device(batch, model.device)
    positive = model(
        query_features=batch["query_features"],
        document_features=batch["positive_features"],
        document_slot_residue_mask=batch["positive_slot_mask"],
    )
    negative = model(
        query_features=batch["query_features"],
        document_features=batch["negative_features"],
        document_slot_residue_mask=batch["negative_slot_mask"],
    )
    pairwise_loss = F.softplus(-(positive["scores"] - negative["scores"])).mean()
    loss = pairwise_loss
    metrics = {"pairwise_loss": float(pairwise_loss.detach().cpu())}
    if epitope_loss_weight > 0.0:
        epitope_loss = slot_attention_coverage_loss(
            slot_attention=positive["query_attention"],
            contact_labels=batch["query_contact_labels"],
            residue_mask=positive["query_mask"],
        )
        if epitope_loss is not None:
            loss = loss + epitope_loss_weight * epitope_loss
            metrics["epitope_loss"] = float(epitope_loss.detach().cpu())
    if paratope_loss_weight > 0.0:
        paratope_loss = slot_attention_coverage_loss(
            slot_attention=positive["document_attention"],
            contact_labels=batch["positive_contact_labels"],
            residue_mask=positive["document_mask"],
        )
        if paratope_loss is not None:
            loss = loss + paratope_loss_weight * paratope_loss
            metrics["paratope_loss"] = float(paratope_loss.detach().cpu())
    metrics["loss"] = float(loss.detach().cpu())
    return loss, metrics


def move_listwise_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    updated = dict(batch)
    if updated["document_slot_mask"] is not None:
        updated["document_slot_mask"] = updated["document_slot_mask"].to(device)
    return updated


def compute_listwise_batch_loss(
    model: Phase1FiLMAttentionReranker,
    batch: dict[str, Any],
    temperature: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    if temperature <= 0.0:
        raise ValueError("--listwise-temperature must be > 0.")
    batch = move_listwise_batch_to_device(batch, model.device)
    output = model(
        query_features=batch["query_features"],
        document_features=batch["document_features"],
        document_slot_residue_mask=batch["document_slot_mask"],
    )
    scores = output["scores"]
    if not torch.isfinite(scores).all():
        raise RuntimeError("Listwise reranker produced non-finite scores.")
    losses: list[torch.Tensor] = []
    skipped_empty_positive = 0
    offset = 0
    for group_size, positive_mask in zip(batch["group_sizes"], batch["positive_masks"]):
        group_scores = scores[offset : offset + group_size]
        offset += group_size
        group_positive_mask = positive_mask.to(model.device)
        if group_positive_mask.numel() != group_scores.numel():
            raise RuntimeError("Listwise positive mask shape does not match scores.")
        if not bool(group_positive_mask.any()):
            skipped_empty_positive += 1
            continue
        log_probs = F.log_softmax(group_scores / temperature, dim=0)
        losses.append(-torch.logsumexp(log_probs[group_positive_mask], dim=0))
    if offset != int(scores.shape[0]):
        raise RuntimeError("Listwise score grouping did not consume all scores.")
    if not losses:
        raise ValueError("Listwise batch contains no usable query with a positive candidate.")
    loss = torch.stack(losses).mean()
    if not torch.isfinite(loss):
        raise RuntimeError("Listwise loss became non-finite.")
    return loss, {
        "loss": float(loss.detach().cpu()),
        "listwise_loss": float(loss.detach().cpu()),
        "usable_queries": float(len(losses)),
        "skipped_empty_positive_in_batch": float(skipped_empty_positive),
    }


def run_random_smoke() -> None:
    torch.manual_seed(0)
    head = FiLMAttentionRerankerHead(
        query_input_dim=32,
        document_input_dim=40,
        reranker_dim=24,
        num_query_slots=4,
        num_document_slots=5,
        slot_dim=16,
        slot_compatibility_rank=8,
    )
    query = torch.randn(3, 11, 32)
    document = torch.randn(3, 13, 40)
    query_mask = torch.ones(3, 11, dtype=torch.bool)
    document_mask = torch.ones(3, 13, dtype=torch.bool)
    slot_mask = torch.zeros(3, 5, 13, dtype=torch.bool)
    slot_mask[:, :, 2:9] = True
    output = head(query, document, query_mask, document_mask, slot_mask)
    loss = output["scores"].sum()
    loss.backward()
    if not torch.isfinite(output["scores"]).all():
        raise RuntimeError("Random smoke produced non-finite scores.")
    if head.query_compatibility.weight.grad is None:
        raise RuntimeError("Random smoke did not produce scorer gradients.")
    print("Random FiLM reranker smoke passed.")


def main() -> None:
    args = parse_args()
    load_runtime_dependencies()
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        level=logging.INFO,
    )
    if args.smoke_random:
        run_random_smoke()
        return
    if args.loss_type == "pairwise":
        if args.candidate_predictions_path is None and args.hard_negatives_path is None:
            raise SystemExit(
                "Provide --candidate-predictions-path or --hard-negatives-path."
            )
        if args.candidate_top_k <= 0 or args.negatives_per_query <= 0:
            raise SystemExit("--candidate-top-k and --negatives-per-query must be > 0.")
    else:
        if args.candidate_predictions_path is None:
            raise SystemExit("--loss-type listwise requires --candidate-predictions-path.")
        if args.candidate_top_k <= 0:
            raise SystemExit("--candidate-top-k must be > 0.")
        if args.listwise_candidate_top_k is not None and args.listwise_candidate_top_k <= 0:
            raise SystemExit("--listwise-candidate-top-k must be > 0.")
        if args.listwise_temperature <= 0.0:
            raise SystemExit("--listwise-temperature must be > 0.")
    if args.batch_size <= 0 or args.num_train_epochs <= 0:
        raise SystemExit("--batch-size and --num-train-epochs must be > 0.")
    epitope_loss_weight = (
        args.epitope_loss_weight
        if args.epitope_loss_weight is not None
        else (0.01 if args.loss_type == "pairwise" else 0.0)
    )
    paratope_loss_weight = (
        args.paratope_loss_weight
        if args.paratope_loss_weight is not None
        else (0.01 if args.loss_type == "pairwise" else 0.0)
    )
    if args.loss_type == "listwise" and (
        epitope_loss_weight > 0.0 or paratope_loss_weight > 0.0
    ):
        raise NotImplementedError(
            "Listwise reranker training currently supports auxiliary residue losses "
            "only when both --epitope-loss-weight and --paratope-loss-weight are 0."
        )

    run_config = load_run_config(args.init_retrieval_checkpoint)
    formatter = build_formatter(run_config)
    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)
    _, _, qrels = builder.build_ir_dataset(split=args.split, corpus_scope="split")
    listwise_top_k = args.listwise_candidate_top_k or args.candidate_top_k
    listwise_stats: ListwiseBuildStats | None = None
    if args.loss_type == "pairwise":
        if args.candidate_predictions_path is not None:
            negatives_by_query = load_candidate_negatives_from_predictions(
                path=args.candidate_predictions_path,
                tables=tables,
                qrels=qrels,
                top_k=args.candidate_top_k,
            )
            candidate_source = str(args.candidate_predictions_path)
        else:
            raw_negatives = load_safe_hard_negative_ids(args.hard_negatives_path)
            negatives_by_query = filter_hard_negative_ids(
                raw_negatives=raw_negatives,
                tables=tables,
                qrels=qrels,
                top_k=args.candidate_top_k,
            )
            candidate_source = str(args.hard_negatives_path)

        examples = build_examples(
            builder=builder,
            tables=tables,
            qrels=qrels,
            negatives_by_query=negatives_by_query,
            negatives_per_query=args.negatives_per_query,
            selection=args.negative_selection,
            seed=args.seed,
        )
        if args.max_train_examples is not None:
            examples = examples[: args.max_train_examples]
        if not examples:
            raise SystemExit("No reranker training examples were built.")
        dataset = RerankerDataset(examples)
        train_item_count = len(examples)
        train_item_name = "examples"
    else:
        candidate_source = str(args.candidate_predictions_path)
        examples, listwise_stats = load_listwise_examples_from_predictions(
            path=args.candidate_predictions_path,
            builder=builder,
            tables=tables,
            qrels=qrels,
            top_k=listwise_top_k,
            max_train_queries=args.max_train_queries,
            skip_empty_positive=args.listwise_skip_empty_positive,
        )
        if not examples:
            raise SystemExit(
                "No listwise training queries were built. Increase "
                "--listwise-candidate-top-k or verify candidate predictions contain positives."
            )
        dataset = ListwiseRerankerDataset(examples)
        train_item_count = len(examples)
        train_item_name = "queries"

    model = Phase1FiLMAttentionReranker(
        init_retrieval_checkpoint=args.init_retrieval_checkpoint,
        device=args.device,
        reranker_dim=args.reranker_dim,
        num_query_slots=args.num_query_slots,
        num_document_slots=args.num_document_slots,
        slot_dim=args.slot_dim,
        slot_compatibility_rank=args.slot_compatibility_rank,
        freeze_encoders=args.freeze_encoders,
        unfreeze_last_n_layers=args.unfreeze_last_n_layers,
        local_files_only=args.local_files_only,
    )
    model.train()
    if args.loss_type == "pairwise":
        contact_maps = builder.build_union_contact_label_maps(split=args.split)
        collator = RerankerCollator(
            model=model,
            tables=tables,
            contact_maps=contact_maps,
            document_mask_mode=args.document_mask_mode,
            num_document_slots=args.num_document_slots,
        )
    else:
        collator = ListwiseRerankerCollator(
            model=model,
            tables=tables,
            document_mask_mode=args.document_mask_mode,
            num_document_slots=args.num_document_slots,
        )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,
    )
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    if listwise_stats is not None:
        logger.info(
            "Listwise train queries: total_considered=%s usable=%s "
            "skipped_no_positive=%s skipped_too_few_candidates=%s "
            "avg_candidates=%.3f avg_positives=%.3f",
            listwise_stats.total_train_queries,
            listwise_stats.usable_queries,
            listwise_stats.skipped_no_positive,
            listwise_stats.skipped_too_few_candidates,
            listwise_stats.average_candidates_per_usable_query,
            listwise_stats.average_positives_per_usable_query,
        )
    else:
        logger.info("Reranker training examples: %s", train_item_count)
    logger.info("Trainable parameters: %s", sum(p.numel() for p in trainable_parameters))
    head_gradient_checked = False
    for epoch in range(1, args.num_train_epochs + 1):
        running_loss = 0.0
        step_count = 0
        progress = tqdm(
            dataloader,
            total=len(dataloader),
            desc=f"epoch {epoch}/{args.num_train_epochs}",
            unit="batch",
            dynamic_ncols=True,
            leave=True,
            disable=args.disable_progress,
        )
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            if args.loss_type == "pairwise":
                loss, metrics = compute_batch_loss(
                    model=model,
                    batch=batch,
                    epitope_loss_weight=epitope_loss_weight,
                    paratope_loss_weight=paratope_loss_weight,
                )
            else:
                loss, metrics = compute_listwise_batch_loss(
                    model=model,
                    batch=batch,
                    temperature=args.listwise_temperature,
                )
            loss.backward()
            if not head_gradient_checked:
                has_head_gradient = any(
                    parameter.grad is not None
                    and bool(torch.isfinite(parameter.grad).all())
                    for parameter in model.head.parameters()
                    if parameter.requires_grad
                )
                if not has_head_gradient:
                    raise RuntimeError("FiLM reranker head did not receive finite gradients.")
                head_gradient_checked = True
            optimizer.step()
            running_loss += metrics["loss"]
            step_count += 1
            progress.set_postfix(loss=f"{running_loss / step_count:.4f}")
        logger.info(
            "epoch=%s loss=%.6f",
            epoch,
            running_loss / max(step_count, 1),
        )

    train_config = {
        "init_retrieval_checkpoint": args.init_retrieval_checkpoint,
        "candidate_source": candidate_source,
        "split": args.split,
        "loss_type": args.loss_type,
        "candidate_top_k": args.candidate_top_k,
        "listwise_candidate_top_k": listwise_top_k if args.loss_type == "listwise" else None,
        "listwise_temperature": args.listwise_temperature,
        "listwise_skip_empty_positive": args.listwise_skip_empty_positive,
        "reranker_dim": args.reranker_dim,
        "num_query_slots": args.num_query_slots,
        "num_document_slots": args.num_document_slots,
        "slot_dim": args.slot_dim,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": args.slot_compatibility_rank,
        "freeze_encoders": args.freeze_encoders,
        "unfreeze_last_n_layers": args.unfreeze_last_n_layers,
        "document_mask_mode": args.document_mask_mode,
        "negatives_per_query": args.negatives_per_query,
        "epitope_loss_weight": epitope_loss_weight,
        "paratope_loss_weight": paratope_loss_weight,
        "num_train_epochs": args.num_train_epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "disable_progress": args.disable_progress,
        "train_examples": train_item_count if args.loss_type == "pairwise" else None,
        "train_queries": train_item_count if args.loss_type == "listwise" else None,
        "listwise_stats": asdict(listwise_stats) if listwise_stats is not None else None,
    }
    model.save_pretrained(args.output_dir, extra_config=train_config)
    with (args.output_dir / "phase1_film_reranker_train_config.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(train_config, handle, indent=2, ensure_ascii=True)
    print("Finished Phase I FiLM reranker training.")
    print(f"  output dir: {args.output_dir}")
    print(f"  training {train_item_name}: {train_item_count}")


if __name__ == "__main__":
    main()
