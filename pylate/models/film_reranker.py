from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .colbert import ColBERT, LatentSlotProjector


CONFIG_NAME = "film_reranker_config.json"
STATE_NAME = "film_reranker_head_state.pt"
RETRIEVAL_STATE_NAME = "film_reranker_retrieval_state.pt"
CONTACT_IGNORE_INDEX = -100


def _parse_position_span(position_text: str) -> tuple[int, int] | None:
    if not position_text:
        return None
    values = [int(value) for value in re.findall(r"\d+", position_text)]
    if len(values) < 2:
        return None
    start, end = values[0], values[1]
    if end <= start:
        return None
    return start, end


def _mark_span(length: int, span: tuple[int, int] | None) -> list[int]:
    mask = [0] * max(length, 0)
    if span is None:
        return mask
    start = max(0, min(span[0], length))
    end = max(start, min(span[1], length))
    for index in range(start, end):
        mask[index] = 1
    return mask


def _get_special_ids(model: Any, is_query: bool) -> set[int]:
    if is_query or getattr(model, "encoder_architecture", "shared_esm") == "shared_esm":
        tokenizer = model.tokenizer
    else:
        tokenizer = model._document_first_module().tokenizer
    special_ids = set(getattr(tokenizer, "all_special_ids", []))
    if tokenizer.unk_token_id is not None:
        special_ids.discard(int(tokenizer.unk_token_id))
    prefix_id = model.query_prefix_id if is_query else model.document_prefix_id
    if prefix_id is not None:
        special_ids.add(int(prefix_id))
    if tokenizer.pad_token_id is not None:
        special_ids.add(int(tokenizer.pad_token_id))
    return special_ids


def residue_token_positions(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    special_ids: set[int],
) -> list[int]:
    return [
        index
        for index, (token_id, is_attended) in enumerate(
            zip(input_ids.tolist(), attention_mask.tolist())
        )
        if is_attended and int(token_id) not in special_ids
    ]


def parse_binary_label_string(label_string: str) -> list[int]:
    if not label_string:
        return []
    invalid_values = set(label_string) - {"0", "1"}
    if invalid_values:
        raise ValueError(
            "Contact labels must be binary strings, got invalid values "
            f"{sorted(invalid_values)}."
        )
    return [1 if value == "1" else 0 for value in label_string]


def build_contact_label_mask(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: list[str] | list[tuple[str, str]],
    is_query: bool,
) -> torch.Tensor:
    special_ids = _get_special_ids(model=model, is_query=is_query)
    mask = torch.full_like(attention_mask, CONTACT_IGNORE_INDEX, dtype=torch.long)
    for row_index, label_payload in enumerate(labels):
        positions = residue_token_positions(
            input_ids=input_ids[row_index],
            attention_mask=attention_mask[row_index],
            special_ids=special_ids,
        )
        if is_query:
            label_values = parse_binary_label_string(label_payload)  # type: ignore[arg-type]
        else:
            heavy_labels, light_labels = label_payload  # type: ignore[misc]
            heavy_values = parse_binary_label_string(heavy_labels)
            light_values = parse_binary_label_string(light_labels)
            gap = max(len(positions) - len(heavy_values) - len(light_values), 0)
            label_values = heavy_values + [0] * gap + light_values
        for position, label_value in zip(positions, label_values[: len(positions)]):
            mask[row_index, position] = int(label_value)
    return mask


def build_document_slot_residue_mask(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    antibody_rows: list[dict[str, str]],
    num_document_slots: int,
) -> torch.Tensor:
    special_ids = _get_special_ids(model=model, is_query=False)
    masks = torch.zeros(
        (len(antibody_rows), num_document_slots, input_ids.shape[1]),
        dtype=torch.bool,
    )
    cdr_specs = [
        ("CDR_H1_pos", "heavy"),
        ("CDR_H2_pos", "heavy"),
        ("CDR_H3_pos", "heavy"),
        ("CDR_L1_pos", "light"),
        ("CDR_L2_pos", "light"),
        ("CDR_L3_pos", "light"),
    ]
    for row_index, antibody_row in enumerate(antibody_rows):
        heavy_len = len(antibody_row.get("ab_h_seq", ""))
        light_len = len(antibody_row.get("ab_l_seq", ""))
        positions = residue_token_positions(
            input_ids=input_ids[row_index],
            attention_mask=attention_mask[row_index],
            special_ids=special_ids,
        )
        gap = max(len(positions) - heavy_len - light_len, 0)
        row_cdr_union = torch.zeros(input_ids.shape[1], dtype=torch.bool)
        for slot_index in range(num_document_slots):
            if slot_index >= len(cdr_specs):
                masks[row_index, slot_index] = row_cdr_union
                continue
            field_name, chain_name = cdr_specs[slot_index]
            span = _parse_position_span(antibody_row.get(field_name, ""))
            if chain_name == "heavy":
                label_values = _mark_span(heavy_len, span) + [0] * gap + [0] * light_len
            else:
                label_values = [0] * heavy_len + [0] * gap + _mark_span(light_len, span)
            for position, label_value in zip(positions, label_values):
                if label_value:
                    masks[row_index, slot_index, position] = True
                    row_cdr_union[position] = True
        if not row_cdr_union.any():
            ab_id = antibody_row.get("ab_id", "<unknown>")
            raise ValueError(
                "document_mask_mode='cdr' requires at least one mapped CDR "
                f"residue for antibody {ab_id}."
            )
        empty_slots = ~masks[row_index].any(dim=-1)
        if empty_slots.any():
            masks[row_index, empty_slots] = row_cdr_union
    return masks


def slot_attention_coverage_loss(
    slot_attention: torch.Tensor,
    contact_labels: torch.Tensor,
    residue_mask: torch.Tensor,
) -> torch.Tensor | None:
    contact_labels = contact_labels.to(device=slot_attention.device)
    residue_mask = residue_mask.to(device=slot_attention.device).bool()
    if contact_labels.shape != residue_mask.shape:
        raise ValueError(
            "Slot residue labels must match residue mask shape, got "
            f"{tuple(contact_labels.shape)} and {tuple(residue_mask.shape)}."
        )
    valid_labels = torch.logical_and(contact_labels != CONTACT_IGNORE_INDEX, residue_mask)
    if not valid_labels.any():
        return None
    coverage = 1.0 - torch.prod(
        (1.0 - slot_attention.clamp(min=0.0, max=1.0)).clamp(min=1e-6),
        dim=1,
    )
    targets = contact_labels[valid_labels].to(dtype=coverage.dtype)
    predictions = coverage[valid_labels].clamp(min=1e-6, max=1.0 - 1e-6)
    positive_count = targets.sum()
    negative_count = targets.numel() - positive_count
    if positive_count > 0 and negative_count > 0:
        pos_weight = negative_count / positive_count
        weights = torch.where(
            targets > 0,
            pos_weight.expand_as(targets),
            torch.ones_like(targets),
        )
        return F.binary_cross_entropy(predictions, targets, weight=weights)
    return F.binary_cross_entropy(predictions, targets)


class MaskedAttentionPooler(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.Tanh(),
            nn.Linear(input_dim, 1, bias=False),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if embeddings.ndim != 3:
            raise ValueError(
                "MaskedAttentionPooler expects embeddings with shape "
                f"(batch, tokens, dim), got {tuple(embeddings.shape)}."
            )
        if mask.shape != embeddings.shape[:2]:
            raise ValueError(
                "MaskedAttentionPooler mask must match token dimensions, got "
                f"{tuple(mask.shape)} and {tuple(embeddings.shape[:2])}."
            )
        mask = mask.to(device=embeddings.device).bool()
        empty_rows = ~mask.any(dim=1)
        if empty_rows.any():
            mask = mask.clone()
            mask[empty_rows, 0] = True
        logits = self.attention(embeddings).squeeze(-1)
        logits = logits.masked_fill(~mask, torch.finfo(embeddings.dtype).min)
        weights = torch.softmax(logits, dim=-1)
        weights = weights * mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        pooled = torch.einsum("bl,bld->bd", weights, embeddings)
        return pooled, weights


class FiLMAttentionRerankerHead(nn.Module):
    def __init__(
        self,
        query_input_dim: int,
        document_input_dim: int,
        reranker_dim: int = 128,
        num_query_slots: int = 8,
        num_document_slots: int = 8,
        slot_dim: int = 128,
        slot_compatibility_rank: int = 64,
        normalize_projected_slots: bool = True,
    ) -> None:
        super().__init__()
        if min(
            query_input_dim,
            document_input_dim,
            reranker_dim,
            num_query_slots,
            num_document_slots,
            slot_dim,
            slot_compatibility_rank,
        ) <= 0:
            raise ValueError("All reranker dimensions and slot counts must be > 0.")
        self.query_input_dim = query_input_dim
        self.document_input_dim = document_input_dim
        self.reranker_dim = reranker_dim
        self.num_query_slots = num_query_slots
        self.num_document_slots = num_document_slots
        self.slot_dim = slot_dim
        self.slot_compatibility_rank = slot_compatibility_rank
        self.normalize_projected_slots = normalize_projected_slots
        self.query_projection = nn.Linear(query_input_dim, reranker_dim)
        self.document_projection = nn.Linear(document_input_dim, reranker_dim)
        self.context_pooler = MaskedAttentionPooler(reranker_dim)
        self.film = nn.Sequential(
            nn.Linear(reranker_dim, 2 * reranker_dim),
            nn.GELU(),
            nn.Linear(2 * reranker_dim, 2 * reranker_dim),
        )
        self.document_film_norm = nn.LayerNorm(reranker_dim)
        self.query_slot_projector = LatentSlotProjector(
            input_dim=reranker_dim,
            slot_dim=slot_dim,
            num_slots=num_query_slots,
        )
        self.document_slot_projector = LatentSlotProjector(
            input_dim=reranker_dim,
            slot_dim=slot_dim,
            num_slots=num_document_slots,
        )
        self.query_compatibility = nn.Linear(
            slot_dim,
            slot_compatibility_rank,
            bias=False,
        )
        self.document_compatibility = nn.Linear(
            slot_dim,
            slot_compatibility_rank,
            bias=False,
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        last_film = self.film[-1]
        if isinstance(last_film, nn.Linear):
            nn.init.zeros_(last_film.weight)
            nn.init.zeros_(last_film.bias)

    def forward(
        self,
        query_embeddings: torch.Tensor,
        document_embeddings: torch.Tensor,
        query_mask: torch.Tensor,
        document_mask: torch.Tensor,
        document_slot_residue_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        query_mask = query_mask.to(device=query_embeddings.device).bool()
        document_mask = document_mask.to(device=document_embeddings.device).bool()
        query_projected = self.query_projection(query_embeddings)
        document_projected = self.document_projection(document_embeddings)
        antigen_context, context_attention = self.context_pooler(
            query_projected,
            query_mask,
        )
        gamma, beta = self.film(antigen_context).chunk(2, dim=-1)
        conditioned_document = self.document_film_norm(
            document_projected * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        )
        query_slots, query_attention = self.query_slot_projector(
            query_projected,
            query_mask,
        )
        document_slots, document_attention = self.document_slot_projector(
            conditioned_document,
            document_mask,
            slot_residue_mask=document_slot_residue_mask,
        )
        query_lowrank = self.query_compatibility(query_slots)
        document_lowrank = self.document_compatibility(document_slots)
        if self.normalize_projected_slots:
            query_lowrank = F.normalize(query_lowrank, p=2, dim=-1)
            document_lowrank = F.normalize(document_lowrank, p=2, dim=-1)
        compatibility = torch.einsum("bmr,bnr->bmn", query_lowrank, document_lowrank)
        query_to_document = compatibility.max(dim=2).values.sum(dim=1)
        return {
            "scores": query_to_document,
            "compatibility": compatibility,
            "query_slots": query_slots,
            "document_slots": document_slots,
            "query_attention": query_attention,
            "document_attention": document_attention,
            "context_attention": context_attention,
            "conditioned_document_embeddings": conditioned_document,
        }


class Phase1FiLMAttentionReranker(nn.Module):
    def __init__(
        self,
        init_retrieval_checkpoint: str,
        device: str | None = None,
        reranker_dim: int = 128,
        num_query_slots: int = 8,
        num_document_slots: int = 8,
        slot_dim: int = 128,
        slot_compatibility_rank: int = 64,
        normalize_projected_slots: bool = True,
        freeze_encoders: bool = True,
        unfreeze_last_n_layers: int = 0,
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        if unfreeze_last_n_layers < 0:
            raise ValueError("unfreeze_last_n_layers must be >= 0.")
        self.init_retrieval_checkpoint = init_retrieval_checkpoint
        self.retrieval_model = ColBERT(
            model_name_or_path=init_retrieval_checkpoint,
            device=device,
            local_files_only=local_files_only,
        )
        query_dim = int(getattr(self.retrieval_model[-1], "out_features", 128))
        document_dim = query_dim
        if self.retrieval_model.document_modules is not None:
            document_last = self.retrieval_model._document_last_module()
            document_dim = int(getattr(document_last, "out_features", query_dim))
        self.head = FiLMAttentionRerankerHead(
            query_input_dim=query_dim,
            document_input_dim=document_dim,
            reranker_dim=reranker_dim,
            num_query_slots=num_query_slots,
            num_document_slots=num_document_slots,
            slot_dim=slot_dim,
            slot_compatibility_rank=slot_compatibility_rank,
            normalize_projected_slots=normalize_projected_slots,
        )
        self.config = {
            "init_retrieval_checkpoint": init_retrieval_checkpoint,
            "reranker_dim": reranker_dim,
            "num_query_slots": num_query_slots,
            "num_document_slots": num_document_slots,
            "slot_dim": slot_dim,
            "slot_compatibility": "bilinear_lowrank",
            "slot_compatibility_rank": slot_compatibility_rank,
            "normalize_projected_slots": normalize_projected_slots,
            "freeze_encoders": freeze_encoders,
            "unfreeze_last_n_layers": unfreeze_last_n_layers,
            "query_input_dim": query_dim,
            "document_input_dim": document_dim,
        }
        self.set_encoder_trainability(
            freeze_encoders=freeze_encoders,
            unfreeze_last_n_layers=unfreeze_last_n_layers,
        )
        self.to(self.retrieval_model.device)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def set_encoder_trainability(
        self,
        freeze_encoders: bool,
        unfreeze_last_n_layers: int = 0,
    ) -> None:
        self.config["freeze_encoders"] = freeze_encoders
        self.config["unfreeze_last_n_layers"] = unfreeze_last_n_layers
        if not freeze_encoders:
            for parameter in self.retrieval_model.parameters():
                parameter.requires_grad = True
            return
        for parameter in self.retrieval_model.parameters():
            parameter.requires_grad = False
        if unfreeze_last_n_layers <= 0:
            return
        modules = [self.retrieval_model._first_module()]
        if self.retrieval_model.document_modules is not None:
            modules.append(self.retrieval_model._document_first_module())
        for module in modules:
            auto_model = getattr(module, "auto_model", None)
            encoder = getattr(auto_model, "encoder", None)
            layers = getattr(encoder, "layer", None)
            if layers is None:
                continue
            for layer in list(layers)[-unfreeze_last_n_layers:]:
                for parameter in layer.parameters():
                    parameter.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if (
            mode
            and self.config.get("freeze_encoders", True)
            and int(self.config.get("unfreeze_last_n_layers", 0)) == 0
        ):
            self.retrieval_model.eval()
        return self

    def tokenize(self, texts: list[str], is_query: bool) -> dict[str, torch.Tensor]:
        return self.retrieval_model.tokenize(texts, is_query=is_query)

    def encode_features(
        self,
        features: dict[str, torch.Tensor],
        is_query: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = {
            key: value.to(self.device) if hasattr(value, "to") else value
            for key, value in features.items()
        }
        output = self.retrieval_model.forward(input=features, is_query=is_query)
        token_embeddings = F.normalize(output["token_embeddings"], p=2, dim=-1)
        residue_mask = output.get("residue_mask")
        if residue_mask is None:
            residue_mask = self.retrieval_model._special_token_mask(
                input_ids=output["input_ids"],
                attention_mask=output.get("attention_mask"),
                is_query=is_query,
            )
        return token_embeddings, residue_mask.bool()

    def forward(
        self,
        query_features: dict[str, torch.Tensor],
        document_features: dict[str, torch.Tensor],
        document_slot_residue_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        query_embeddings, query_mask = self.encode_features(query_features, is_query=True)
        document_embeddings, document_mask = self.encode_features(
            document_features,
            is_query=False,
        )
        if document_slot_residue_mask is not None:
            document_slot_residue_mask = document_slot_residue_mask.to(self.device)
        return self.head(
            query_embeddings=query_embeddings,
            document_embeddings=document_embeddings,
            query_mask=query_mask,
            document_mask=document_mask,
            document_slot_residue_mask=document_slot_residue_mask,
        ) | {
            "query_mask": query_mask,
            "document_mask": document_mask,
        }

    def save_pretrained(
        self,
        output_dir: str | Path,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        config = dict(self.config)
        if extra_config:
            config.update(extra_config)
        encoder_trainable = any(
            parameter.requires_grad for parameter in self.retrieval_model.parameters()
        )
        config["has_retrieval_state"] = encoder_trainable
        with (output_path / CONFIG_NAME).open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2, ensure_ascii=True)
        torch.save(self.head.state_dict(), output_path / STATE_NAME)
        if encoder_trainable:
            torch.save(
                self.retrieval_model.state_dict(),
                output_path / RETRIEVAL_STATE_NAME,
            )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        device: str | None = None,
        init_retrieval_checkpoint: str | None = None,
        local_files_only: bool = False,
    ) -> "Phase1FiLMAttentionReranker":
        model_path = Path(model_dir)
        with (model_path / CONFIG_NAME).open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        if init_retrieval_checkpoint is not None:
            config["init_retrieval_checkpoint"] = init_retrieval_checkpoint
        model = cls(
            init_retrieval_checkpoint=config["init_retrieval_checkpoint"],
            device=device,
            reranker_dim=int(config["reranker_dim"]),
            num_query_slots=int(config["num_query_slots"]),
            num_document_slots=int(config["num_document_slots"]),
            slot_dim=int(config["slot_dim"]),
            slot_compatibility_rank=int(config["slot_compatibility_rank"]),
            normalize_projected_slots=bool(config.get("normalize_projected_slots", True)),
            freeze_encoders=bool(config.get("freeze_encoders", True)),
            unfreeze_last_n_layers=int(config.get("unfreeze_last_n_layers", 0)),
            local_files_only=local_files_only,
        )
        state = torch.load(model_path / STATE_NAME, map_location=device or "cpu")
        model.head.load_state_dict(state)
        retrieval_state_path = model_path / RETRIEVAL_STATE_NAME
        if retrieval_state_path.exists():
            retrieval_state = torch.load(
                retrieval_state_path,
                map_location=device or "cpu",
            )
            model.retrieval_model.load_state_dict(retrieval_state, strict=False)
        return model
