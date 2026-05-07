from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


DEFAULT_BENCHMARK_DIR = Path("datasets/benchmark_phase1_antibody_dedup_strict")
TRAIN_EXAMPLE_FIELDS = [
    "pair_id",
    "split",
    "query_id",
    "positive_id",
    "query_group_id",
    "query_group_kind",
    "query_group_member_ag_ids",
    "num_group_pairs",
    "num_candidate_positives",
    "candidate_positive_ids",
    "ab_type",
    "resolution",
    "is_structure_supervised",
    "query",
    "positive",
]
QREL_FIELDS = ["query-id", "corpus-id", "score"]


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def load_safe_hard_negative_ids(path: str | Path) -> dict[str, list[str]]:
    hard_negative_path = Path(path)
    hard_negative_ids_by_query: dict[str, list[str]] = {}
    with hard_negative_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            query_id = row.get("query_id")
            if not query_id:
                raise ValueError(
                    f"Missing query_id in hard negative JSONL at line {line_number}."
                )
            seen_ids: set[str] = set()
            safe_ids = []
            for ab_id in row.get("safe_hard_negative_ids", []):
                if ab_id and ab_id not in seen_ids:
                    safe_ids.append(ab_id)
                    seen_ids.add(ab_id)
            hard_negative_ids_by_query[query_id] = safe_ids
    return hard_negative_ids_by_query


def _validate_binary_label_string(
    label: str,
    expected_length: int,
    field_name: str,
    pair_id: str,
) -> None:
    if len(label) != expected_length:
        raise ValueError(
            f"{field_name} length mismatch for pair_id={pair_id}: "
            f"expected {expected_length}, got {len(label)}."
        )
    invalid_values = set(label) - {"0", "1"}
    if invalid_values:
        raise ValueError(
            f"{field_name} contains non-binary values for pair_id={pair_id}: "
            f"{sorted(invalid_values)}."
        )


def _or_binary_label_strings(left: str | None, right: str) -> str:
    if left is None:
        return right
    if len(left) != len(right):
        raise ValueError(
            "Cannot union contact labels with different lengths: "
            f"{len(left)} vs {len(right)}."
        )
    return "".join("1" if a == "1" or b == "1" else "0" for a, b in zip(left, right))


@dataclass(frozen=True)
class ContactLabelMaps:
    epitope_by_ag_id: dict[str, str]
    paratope_h_by_ab_id: dict[str, str]
    paratope_l_by_ab_id: dict[str, str]


@dataclass(frozen=True)
class BenchmarkPaths:
    benchmark_dir: Path
    antigen_table: Path
    antibody_table: Path
    positive_pairs_table: Path
    split_table: Path
    pair_status_table: Path | None = None

    @classmethod
    def from_dir(cls, benchmark_dir: str | Path) -> "BenchmarkPaths":
        benchmark_path = Path(benchmark_dir)
        return cls(
            benchmark_dir=benchmark_path,
            antigen_table=benchmark_path / "antigen.tsv",
            antibody_table=benchmark_path / "antibody.tsv",
            positive_pairs_table=benchmark_path / "positive_pairs.tsv",
            split_table=benchmark_path / "split.tsv",
            pair_status_table=benchmark_path / "pair_status.tsv",
        )


@dataclass(frozen=True)
class SequenceFormatterConfig:
    token_mode: str = "plain"
    antigen_token_mode: str | None = None
    antibody_token_mode: str | None = None
    antigen_prefix: str = ""
    heavy_prefix: str = ""
    light_prefix: str = ""
    chain_separator: str = " "
    uppercase: bool = True


class SequenceFormatter:
    def __init__(self, config: SequenceFormatterConfig | None = None) -> None:
        self.config = config if config is not None else SequenceFormatterConfig()
        for name, token_mode in {
            "token_mode": self.config.token_mode,
            "antigen_token_mode": self.config.antigen_token_mode,
            "antibody_token_mode": self.config.antibody_token_mode,
        }.items():
            if token_mode is not None and token_mode not in {"plain", "space"}:
                raise ValueError(
                    f"{name} must be either 'plain' or 'space', "
                    f"got {token_mode!r}."
                )

    def _normalize_sequence(self, sequence: str) -> str:
        normalized = sequence.replace(" ", "").strip()
        if self.config.uppercase:
            normalized = normalized.upper()
        return normalized

    def _tokenize_sequence(self, sequence: str, token_mode: str | None = None) -> str:
        normalized = self._normalize_sequence(sequence)
        if not normalized:
            return ""
        effective_token_mode = token_mode or self.config.token_mode
        if effective_token_mode == "plain":
            return normalized
        return " ".join(normalized)

    @staticmethod
    def _apply_prefix(prefix: str, text: str) -> str:
        if not text:
            return ""
        return f"{prefix}{text}" if prefix else text

    def format_antigen(self, antigen_row: dict[str, str]) -> str:
        antigen_text = self._tokenize_sequence(
            antigen_row.get("ag_seq", ""),
            token_mode=self.config.antigen_token_mode,
        )
        return self._apply_prefix(self.config.antigen_prefix, antigen_text)

    def format_antibody(self, antibody_row: dict[str, str]) -> str:
        heavy_text = self._tokenize_sequence(
            antibody_row.get("ab_h_seq", ""),
            token_mode=self.config.antibody_token_mode,
        )
        light_text = self._tokenize_sequence(
            antibody_row.get("ab_l_seq", ""),
            token_mode=self.config.antibody_token_mode,
        )
        pieces = [
            self._apply_prefix(self.config.heavy_prefix, heavy_text),
            self._apply_prefix(self.config.light_prefix, light_text),
        ]
        return self.config.chain_separator.join(piece for piece in pieces if piece)


class TableManager:
    def __init__(self, benchmark_dir: str | Path = DEFAULT_BENCHMARK_DIR) -> None:
        self.paths = BenchmarkPaths.from_dir(benchmark_dir)

        self.antigen_rows = read_tsv(self.paths.antigen_table)
        self.antibody_rows = read_tsv(self.paths.antibody_table)
        self.positive_pair_rows = read_tsv(self.paths.positive_pairs_table)
        self.split_rows = read_tsv(self.paths.split_table)
        self.pair_status_rows = (
            read_tsv(self.paths.pair_status_table)
            if self.paths.pair_status_table is not None and self.paths.pair_status_table.exists()
            else []
        )

        self.antigen_by_id = {row["ag_id"]: row for row in self.antigen_rows}
        self.antibody_by_id = {row["ab_id"]: row for row in self.antibody_rows}
        self.pair_by_id = {row["pair_id"]: row for row in self.positive_pair_rows}
        self.split_by_pair_id = {row["pair_id"]: row for row in self.split_rows}
        self.pair_status_by_pair_id = {
            row["pair_id"]: row for row in self.pair_status_rows
        }

        self.pairs_by_split: dict[str, list[dict[str, str]]] = defaultdict(list)
        self.positive_ab_ids_by_split_and_ag_id: dict[str, dict[str, list[str]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.antigen_ids_by_split: dict[str, set[str]] = defaultdict(set)
        self.antibody_ids_by_split: dict[str, set[str]] = defaultdict(set)

        for split_row in self.split_rows:
            pair_id = split_row["pair_id"]
            pair_row = self.pair_by_id.get(pair_id)
            if pair_row is None:
                raise KeyError(
                    f"pair_id {pair_id} exists in split.tsv but not in positive_pairs.tsv"
                )
            ag_id = pair_row["ag_id"]
            ab_id = pair_row["ab_id"]
            if ag_id not in self.antigen_by_id:
                raise KeyError(
                    f"ag_id {ag_id} exists in positive_pairs.tsv but not in antigen.tsv"
                )
            if ab_id not in self.antibody_by_id:
                raise KeyError(
                    f"ab_id {ab_id} exists in positive_pairs.tsv but not in antibody.tsv"
                )

            split_name = split_row["split"]
            self.pairs_by_split[split_name].append(pair_row)
            self.positive_ab_ids_by_split_and_ag_id[split_name][ag_id].append(ab_id)
            self.antigen_ids_by_split[split_name].add(ag_id)
            self.antibody_ids_by_split[split_name].add(ab_id)

        for split_name, ag_mapping in self.positive_ab_ids_by_split_and_ag_id.items():
            for ag_id, ab_ids in ag_mapping.items():
                ag_mapping[ag_id] = sorted(set(ab_ids))
            self.pairs_by_split[split_name] = sorted(
                self.pairs_by_split[split_name], key=lambda row: row["pair_id"]
            )

        self.available_splits = sorted(self.pairs_by_split)

    def get_antigen(self, ag_id: str) -> dict[str, str]:
        return self.antigen_by_id[ag_id]

    def get_antibody(self, ab_id: str) -> dict[str, str]:
        return self.antibody_by_id[ab_id]

    def get_pair(self, pair_id: str) -> dict[str, str]:
        return self.pair_by_id[pair_id]

    def get_split_pairs(self, split: str) -> list[dict[str, str]]:
        if split not in self.pairs_by_split:
            raise KeyError(f"Unknown split {split!r}. Available splits: {self.available_splits}")
        return list(self.pairs_by_split[split])

    def get_split_antigen_ids(self, split: str) -> list[str]:
        if split not in self.antigen_ids_by_split:
            raise KeyError(f"Unknown split {split!r}. Available splits: {self.available_splits}")
        return sorted(self.antigen_ids_by_split[split])

    def get_split_antibody_ids(self, split: str) -> list[str]:
        if split not in self.antibody_ids_by_split:
            raise KeyError(f"Unknown split {split!r}. Available splits: {self.available_splits}")
        return sorted(self.antibody_ids_by_split[split])

    def get_positive_ab_ids(self, split: str, ag_id: str) -> list[str]:
        if split not in self.positive_ab_ids_by_split_and_ag_id:
            raise KeyError(f"Unknown split {split!r}. Available splits: {self.available_splits}")
        return list(self.positive_ab_ids_by_split_and_ag_id[split].get(ag_id, []))

    def summarize(self) -> dict[str, object]:
        split_summary = {
            split: {
                "pairs": len(self.pairs_by_split[split]),
                "antigens": len(self.antigen_ids_by_split[split]),
                "antibodies": len(self.antibody_ids_by_split[split]),
            }
            for split in self.available_splits
        }
        return {
            "benchmark_dir": str(self.paths.benchmark_dir),
            "antigens": len(self.antigen_rows),
            "antibodies": len(self.antibody_rows),
            "pairs": len(self.positive_pair_rows),
            "splits": split_summary,
        }


class RetrievalDatasetBuilder:
    def __init__(
        self,
        tables: TableManager,
        formatter: SequenceFormatter | None = None,
    ) -> None:
        self.tables = tables
        self.formatter = formatter if formatter is not None else SequenceFormatter()
        self._query_text_by_ag_id: dict[str, str] = {}
        self._document_text_by_ab_id: dict[str, str] = {}

    def get_query_text(self, ag_id: str) -> str:
        if ag_id not in self._query_text_by_ag_id:
            self._query_text_by_ag_id[ag_id] = self.formatter.format_antigen(
                self.tables.get_antigen(ag_id)
            )
        return self._query_text_by_ag_id[ag_id]

    def get_document_text(self, ab_id: str) -> str:
        if ab_id not in self._document_text_by_ab_id:
            self._document_text_by_ab_id[ab_id] = self.formatter.format_antibody(
                self.tables.get_antibody(ab_id)
            )
        return self._document_text_by_ab_id[ab_id]

    def _build_pair_example(
        self,
        pair_row: dict[str, str],
        split: str,
        query_group_id: str,
        query_group_kind: str,
        query_group_member_ag_ids: list[str],
        candidate_positive_ids: list[str],
        num_group_pairs: int,
    ) -> dict[str, str]:
        return {
            "pair_id": pair_row["pair_id"],
            "split": split,
            "query_id": pair_row["ag_id"],
            "positive_id": pair_row["ab_id"],
            "query_group_id": query_group_id,
            "query_group_kind": query_group_kind,
            "query_group_member_ag_ids": "|".join(query_group_member_ag_ids),
            "num_group_pairs": str(num_group_pairs),
            "num_candidate_positives": str(len(candidate_positive_ids)),
            "candidate_positive_ids": "|".join(candidate_positive_ids),
            "ab_type": pair_row.get("ab_type", ""),
            "resolution": pair_row.get("resolution", ""),
            "is_structure_supervised": pair_row.get(
                "is_structure_supervised", ""
            ),
            "query": self.get_query_text(pair_row["ag_id"]),
            "positive": self.get_document_text(pair_row["ab_id"]),
        }

    def build_training_examples(
        self,
        split: str = "train",
        sampling: str = "one_positive_per_query",
        query_group_by: str = "query_text",
        seed: int = 0,
    ) -> list[dict[str, str]]:
        if sampling not in {"one_positive_per_query", "all_pairs"}:
            raise ValueError(
                "sampling must be 'one_positive_per_query' or 'all_pairs', "
                f"got {sampling!r}."
            )
        if query_group_by not in {"query_text", "ag_id"}:
            raise ValueError(
                "query_group_by must be 'query_text' or 'ag_id', "
                f"got {query_group_by!r}."
            )

        rng = random.Random(seed)
        grouped_pairs: dict[str, list[dict[str, str]]] = defaultdict(list)
        for pair_row in self.tables.get_split_pairs(split):
            if query_group_by == "query_text":
                group_key = self.get_query_text(pair_row["ag_id"])
            else:
                group_key = pair_row["ag_id"]
            grouped_pairs[group_key].append(pair_row)

        training_examples: list[dict[str, str]] = []
        for index, group_key in enumerate(sorted(grouped_pairs), start=1):
            group_pairs = sorted(grouped_pairs[group_key], key=lambda row: row["pair_id"])
            query_group_id = f"{split}_qgrp_{index:05d}"
            query_group_member_ag_ids = sorted({row["ag_id"] for row in group_pairs})
            candidate_positive_ids = sorted({row["ab_id"] for row in group_pairs})

            if sampling == "one_positive_per_query":
                chosen_pair = group_pairs[rng.randrange(len(group_pairs))]
                training_examples.append(
                    self._build_pair_example(
                        pair_row=chosen_pair,
                        split=split,
                        query_group_id=query_group_id,
                        query_group_kind=query_group_by,
                        query_group_member_ag_ids=query_group_member_ag_ids,
                        candidate_positive_ids=candidate_positive_ids,
                        num_group_pairs=len(group_pairs),
                    )
                )
                continue

            for pair_row in group_pairs:
                training_examples.append(
                    self._build_pair_example(
                        pair_row=pair_row,
                        split=split,
                        query_group_id=query_group_id,
                        query_group_kind=query_group_by,
                        query_group_member_ag_ids=query_group_member_ag_ids,
                        candidate_positive_ids=candidate_positive_ids,
                        num_group_pairs=len(group_pairs),
                    )
                )

        return training_examples

    def build_union_contact_label_maps(self, split: str) -> ContactLabelMaps:
        epitope_by_ag_id: dict[str, str] = {}
        paratope_h_by_ab_id: dict[str, str] = {}
        paratope_l_by_ab_id: dict[str, str] = {}

        for pair_row in self.tables.get_split_pairs(split):
            if pair_row.get("is_structure_supervised") != "1":
                continue

            pair_id = pair_row["pair_id"]
            antigen_row = self.tables.get_antigen(pair_row["ag_id"])
            antibody_row = self.tables.get_antibody(pair_row["ab_id"])
            epitope_labels = pair_row.get("epitope_labels", "")
            paratope_h_labels = pair_row.get("paratope_h_labels", "")
            paratope_l_labels = pair_row.get("paratope_l_labels", "")

            _validate_binary_label_string(
                epitope_labels,
                expected_length=len(antigen_row.get("ag_seq", "")),
                field_name="epitope_labels",
                pair_id=pair_id,
            )
            _validate_binary_label_string(
                paratope_h_labels,
                expected_length=len(antibody_row.get("ab_h_seq", "")),
                field_name="paratope_h_labels",
                pair_id=pair_id,
            )
            _validate_binary_label_string(
                paratope_l_labels,
                expected_length=len(antibody_row.get("ab_l_seq", "")),
                field_name="paratope_l_labels",
                pair_id=pair_id,
            )

            ag_id = pair_row["ag_id"]
            ab_id = pair_row["ab_id"]
            epitope_by_ag_id[ag_id] = _or_binary_label_strings(
                epitope_by_ag_id.get(ag_id),
                epitope_labels,
            )
            paratope_h_by_ab_id[ab_id] = _or_binary_label_strings(
                paratope_h_by_ab_id.get(ab_id),
                paratope_h_labels,
            )
            paratope_l_by_ab_id[ab_id] = _or_binary_label_strings(
                paratope_l_by_ab_id.get(ab_id),
                paratope_l_labels,
            )

        return ContactLabelMaps(
            epitope_by_ag_id=epitope_by_ag_id,
            paratope_h_by_ab_id=paratope_h_by_ab_id,
            paratope_l_by_ab_id=paratope_l_by_ab_id,
        )

    def attach_contact_labels(
        self,
        rows: list[dict[str, str]],
        contact_label_maps: ContactLabelMaps,
    ) -> list[dict[str, str]]:
        rows_with_contact_labels = []
        for row in rows:
            updated_row = dict(row)
            updated_row["query_contact_labels"] = (
                contact_label_maps.epitope_by_ag_id.get(row["query_id"], "")
            )
            updated_row["positive_contact_h_labels"] = (
                contact_label_maps.paratope_h_by_ab_id.get(row["positive_id"], "")
            )
            updated_row["positive_contact_l_labels"] = (
                contact_label_maps.paratope_l_by_ab_id.get(row["positive_id"], "")
            )
            rows_with_contact_labels.append(updated_row)
        return rows_with_contact_labels

    def attach_hard_negatives(
        self,
        rows: list[dict[str, str]],
        hard_negative_ids_by_query: dict[str, list[str]],
        hard_negatives_per_query: int,
        selection: str = "first",
        seed: int = 0,
    ) -> list[dict[str, str]]:
        if hard_negatives_per_query <= 0:
            return list(rows)
        if selection not in {"first", "random"}:
            raise ValueError(
                "selection must be 'first' or 'random', "
                f"got {selection!r}."
            )

        rows_with_negatives = []
        for row in rows:
            candidate_ids = list(hard_negative_ids_by_query.get(row["query_id"], []))
            if selection == "random" and len(candidate_ids) > hard_negatives_per_query:
                rng = random.Random(f"{seed}:{row['query_id']}")
                candidate_ids = rng.sample(candidate_ids, k=hard_negatives_per_query)
            else:
                candidate_ids = candidate_ids[:hard_negatives_per_query]

            selected_ids = [
                ab_id for ab_id in candidate_ids if ab_id in self.tables.antibody_by_id
            ]
            updated_row = dict(row)
            updated_row["hard_negative_ids"] = "|".join(selected_ids)
            for index in range(hard_negatives_per_query):
                hard_negative_id = selected_ids[index] if index < len(selected_ids) else ""
                updated_row[f"hard_negative_{index}_id"] = hard_negative_id
                updated_row[f"hard_negative_{index}"] = (
                    self.get_document_text(hard_negative_id)
                    if hard_negative_id
                    else ""
                )
            rows_with_negatives.append(updated_row)

        return rows_with_negatives

    def build_ir_dataset(
        self,
        split: str,
        corpus_scope: str = "split",
    ) -> tuple[list[dict[str, str]], dict[str, str], dict[str, dict[str, int]]]:
        if corpus_scope not in {"split", "global"}:
            raise ValueError(
                "corpus_scope must be 'split' or 'global', "
                f"got {corpus_scope!r}."
            )

        query_ids = self.tables.get_split_antigen_ids(split)
        if corpus_scope == "split":
            document_ids = self.tables.get_split_antibody_ids(split)
        else:
            document_ids = sorted(self.tables.antibody_by_id)

        documents = [
            {"id": ab_id, "title": "", "text": self.get_document_text(ab_id)}
            for ab_id in document_ids
        ]
        queries = {ag_id: self.get_query_text(ag_id) for ag_id in query_ids}
        qrels = {
            ag_id: {ab_id: 1 for ab_id in self.tables.get_positive_ab_ids(split, ag_id)}
            for ag_id in query_ids
        }
        return documents, queries, qrels

    def build_ir_summary(self, split: str, corpus_scope: str = "split") -> dict[str, object]:
        documents, queries, qrels = self.build_ir_dataset(
            split=split, corpus_scope=corpus_scope
        )
        return {
            "split": split,
            "corpus_scope": corpus_scope,
            "documents": len(documents),
            "queries": len(queries),
            "relevance_pairs": sum(len(doc_ids) for doc_ids in qrels.values()),
        }

    def write_training_examples(
        self,
        output_path: str | Path,
        split: str = "train",
        sampling: str = "one_positive_per_query",
        query_group_by: str = "query_text",
        seed: int = 0,
    ) -> list[dict[str, str]]:
        output_file = Path(output_path)
        rows = self.build_training_examples(
            split=split,
            sampling=sampling,
            query_group_by=query_group_by,
            seed=seed,
        )
        write_tsv(output_file, TRAIN_EXAMPLE_FIELDS, rows)
        return rows

    def write_beir_split(
        self,
        output_dir: str | Path,
        split: str,
        corpus_scope: str = "split",
    ) -> dict[str, object]:
        split_dir = Path(output_dir)
        documents, queries, qrels = self.build_ir_dataset(
            split=split,
            corpus_scope=corpus_scope,
        )

        write_jsonl(
            split_dir / "corpus.jsonl",
            (
                {"_id": document["id"], "title": document["title"], "text": document["text"]}
                for document in documents
            ),
        )
        write_jsonl(
            split_dir / "queries.jsonl",
            ({"_id": query_id, "text": query_text} for query_id, query_text in queries.items()),
        )

        qrel_rows = []
        for query_id, doc_ids in qrels.items():
            for doc_id, score in sorted(doc_ids.items()):
                qrel_rows.append(
                    {
                        "query-id": query_id,
                        "corpus-id": doc_id,
                        "score": str(score),
                    }
                )
        write_tsv(split_dir / "qrels" / f"{split}.tsv", QREL_FIELDS, qrel_rows)

        summary = self.build_ir_summary(split=split, corpus_scope=corpus_scope)
        summary["output_dir"] = str(split_dir)
        return summary
