from __future__ import annotations

import argparse
import json
import logging
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from phase1_retrieval_data import (
    DEFAULT_BENCHMARK_DIR,
    RetrievalDatasetBuilder,
    SequenceFormatter,
    SequenceFormatterConfig,
    TableManager,
    load_safe_hard_negative_ids,
    write_tsv,
)

logger = logging.getLogger(__name__)


TRAINING_RECIPES: dict[str, dict[str, object]] = {
    "onepos_diagonal_e30": {
        "encoder_architecture": "shared_esm",
        "encoder_sharing": "shared",
        "scoring_architecture": "colbert",
        "train_sampling": "one_positive_per_query",
        "train_query_group_by": "query_text",
        "contrastive_targets": "diagonal",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "shared_multipos_ddp_e120": {
        "encoder_architecture": "shared_esm",
        "encoder_sharing": "shared",
        "scoring_architecture": "colbert",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 120.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "dual_multipos_ddp_e60": {
        "encoder_architecture": "dual_esm",
        "encoder_sharing": "dual",
        "scoring_architecture": "colbert",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 60.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "dual_multipos_ddp_e120": {
        "encoder_architecture": "dual_esm",
        "encoder_sharing": "dual",
        "scoring_architecture": "colbert",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 120.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_multipos_ddp_e60": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "colbert",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 60.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_multipos_ddp_e120": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "colbert",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 120.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_slotlr1e4_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_module_learning_rate": 1e-4,
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "slot_module_learning_rate": 1e-4,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_temp05_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "slot_module_learning_rate": 1e-4,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 0.5,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_temp025_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "slot_module_learning_rate": 1e-4,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 0.25,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_bs16_e60": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "slot_module_learning_rate": 1e-4,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 60.0,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_bidir05_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "slot_module_learning_rate": 1e-4,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "bidirectional_loss_weight": 0.5,
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_bidir1_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "slot_module_learning_rate": 1e-4,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "bidirectional_loss_weight": 1.0,
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_hn4_w01_e15": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "slot_retrieval",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "num_query_slots": 8,
        "num_document_slots": 8,
        "slot_dim": 128,
        "slot_compatibility": "bilinear_lowrank",
        "slot_compatibility_rank": 64,
        "slot_normalize_projections": True,
        "slot_document_mask_mode": "cdr",
        "slot_epitope_loss_weight": 0.01,
        "slot_paratope_loss_weight": 0.01,
        "slot_diversity_loss_weight": 0.001,
        "slot_module_learning_rate": 1e-4,
        "contact_label_mode": "union_by_id",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "hard_negatives_per_query": 4,
        "hard_negative_loss_weight": 0.1,
        "num_train_epochs": 15.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "shared_pooled_multipos_ddp_e120": {
        "encoder_architecture": "shared_esm",
        "encoder_sharing": "shared",
        "scoring_architecture": "pooled",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 120.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_pooled_multipos_ddp_e60": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "pooled",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 60.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "shared_contact_oracle_pooled_multipos_ddp_e120": {
        "encoder_architecture": "shared_esm",
        "encoder_sharing": "shared",
        "scoring_architecture": "contact_oracle_pooled",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 120.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "shared_contact_oracle_pma_dot_multipos_e30": {
        "encoder_architecture": "shared_esm",
        "encoder_sharing": "shared",
        "scoring_architecture": "contact_oracle_pma",
        "pooled_scorer": "dot",
        "pma_num_seeds": 1,
        "pma_num_heads": 4,
        "contact_context_mode": "contact_only",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "shared_contact_oracle_pma_bilinear_multipos_e30": {
        "encoder_architecture": "shared_esm",
        "encoder_sharing": "shared",
        "scoring_architecture": "contact_oracle_pma",
        "pooled_scorer": "bilinear_lowrank",
        "pma_num_seeds": 1,
        "pma_num_heads": 4,
        "contact_context_mode": "contact_only",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_contact_oracle_pooled_multipos_ddp_e60": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "contact_oracle_pooled",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 60.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "shared_maxcompat_multipos_e30": {
        "encoder_architecture": "shared_esm",
        "encoder_sharing": "shared",
        "scoring_architecture": "colbert",
        "interaction_scorer": "bilinear_lowrank",
        "interaction_rank": 64,
        "contact_map_loss_weight": 0.0,
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_maxcompat_multipos_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "colbert",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "interaction_scorer": "bilinear_lowrank",
        "interaction_rank": 64,
        "contact_map_loss_weight": 0.0,
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
    "esm_igbert_maxcompat_contact_w001_multipos_e30": {
        "encoder_architecture": "esm_igbert",
        "encoder_sharing": "dual",
        "scoring_architecture": "colbert",
        "document_model_name_or_path": "Exscientia/IgBert",
        "antibody_token_mode": "space",
        "chain_separator": " [SEP] ",
        "interaction_scorer": "bilinear_lowrank",
        "interaction_rank": 64,
        "contact_map_loss_weight": 0.01,
        "contact_map_negative_ratio": 5,
        "contact_map_label_mode": "residue_outer",
        "train_sampling": "all_pairs",
        "train_query_group_by": "query_text",
        "contrastive_targets": "multi_positive",
        "contrastive_gather_across_devices": False,
        "contrastive_gather_loss_scale": "world_size",
        "num_train_epochs": 30.0,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "gradient_accumulation_steps": 1,
        "learning_rate": 3e-6,
        "temperature": 1.0,
        "warmup_ratio": 0.0,
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "fp16": False,
        "bf16": False,
        "dataloader_num_workers": 0,
    },
}


def collect_explicit_options(argv: list[str]) -> set[str]:
    explicit_options = set()
    for token in argv:
        if token == "--":
            break
        if token.startswith("--"):
            explicit_options.add(token.split("=", 1)[0])
    return explicit_options


def build_dest_to_options(parser: argparse.ArgumentParser) -> dict[str, set[str]]:
    dest_to_options: dict[str, set[str]] = {}
    for action in parser._actions:
        option_strings = {
            option for option in action.option_strings if option.startswith("--")
        }
        if option_strings:
            dest_to_options[action.dest] = option_strings
    return dest_to_options


def apply_training_recipe(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    explicit_options: set[str],
) -> argparse.Namespace:
    if args.recipe == "none":
        return args

    recipe = TRAINING_RECIPES[args.recipe]
    dest_to_options = build_dest_to_options(parser)
    for dest, value in recipe.items():
        if dest_to_options.get(dest, set()).isdisjoint(explicit_options):
            setattr(args, dest, value)
    return args


def apply_encoder_architecture_defaults(
    args: argparse.Namespace,
    explicit_options: set[str],
) -> argparse.Namespace:
    if (
        "--encoder-architecture" not in explicit_options
        and args.encoder_architecture == "shared_esm"
    ):
        args.encoder_architecture = (
            "dual_esm" if args.encoder_sharing == "dual" else "shared_esm"
        )
    args.encoder_sharing = (
        "shared" if args.encoder_architecture == "shared_esm" else "dual"
    )

    if args.query_model_name_or_path is None:
        args.query_model_name_or_path = args.model_name_or_path
    if args.encoder_architecture == "esm_igbert":
        if args.document_model_name_or_path is None:
            args.document_model_name_or_path = "Exscientia/IgBert"
        if "--antibody-token-mode" not in explicit_options:
            args.antibody_token_mode = "space"
        if "--chain-separator" not in explicit_options:
            args.chain_separator = " [SEP] "
    elif args.document_model_name_or_path is None:
        args.document_model_name_or_path = args.query_model_name_or_path
    return args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Phase I antibody retrieval-only ColBERT baseline.",
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default="none",
        choices=["none", *TRAINING_RECIPES],
        help=(
            "Optional preset for common experiments. Explicit CLI arguments "
            "override recipe values."
        ),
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
        "--query-model-name-or-path",
        type=str,
        default=None,
        help="Query/antigen tower checkpoint. Defaults to --model-name-or-path.",
    )
    parser.add_argument(
        "--document-model-name-or-path",
        type=str,
        default=None,
        help="Document/antibody tower checkpoint. Defaults to query tower except for esm_igbert.",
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
        "--antigen-token-mode",
        type=str,
        default=None,
        choices=["plain", "space"],
        help="Optional antigen-specific sequence formatting mode.",
    )
    parser.add_argument(
        "--antibody-token-mode",
        type=str,
        default=None,
        choices=["plain", "space"],
        help="Optional antibody-specific sequence formatting mode.",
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
        "--encoder-sharing",
        type=str,
        default="shared",
        choices=["shared", "dual"],
        help="Whether antigen queries and antibody documents share encoder parameters.",
    )
    parser.add_argument(
        "--encoder-architecture",
        type=str,
        default="shared_esm",
        choices=["shared_esm", "dual_esm", "esm_igbert"],
        help="Encoder tower architecture. Defaults to the current shared ESM baseline.",
    )
    parser.add_argument(
        "--scoring-architecture",
        type=str,
        default="colbert",
        choices=[
            "colbert",
            "pooled",
            "contact_oracle_pooled",
            "contact_oracle_pma",
            "slot_retrieval",
        ],
        help=(
            "Retrieval scoring head. colbert keeps MaxSim late interaction; "
            "pooled uses mean-pooled dense vectors; contact_oracle_pooled "
            "uses full-sequence encodings pooled over true contact residues; "
            "contact_oracle_pma uses a learnable masked attention readout; "
            "slot_retrieval uses latent epitope/paratope slots."
        ),
    )
    parser.add_argument(
        "--pooled-scorer",
        type=str,
        default="dot",
        choices=["dot", "bilinear_lowrank", "bilinear_block_diag"],
        help=(
            "Dense-vector scorer for contact_oracle_pma. "
            "bilinear_block_diag is reserved but not implemented."
        ),
    )
    parser.add_argument(
        "--interaction-scorer",
        type=str,
        default="dot",
        choices=["dot", "bilinear_lowrank"],
        help=(
            "Token-token scorer for ColBERT late interaction. dot keeps the "
            "existing MaxSim behavior; bilinear_lowrank enables learnable MaxCompat."
        ),
    )
    parser.add_argument(
        "--interaction-rank",
        type=int,
        default=64,
        help="Low-rank dimension for --interaction-scorer=bilinear_lowrank.",
    )
    parser.add_argument(
        "--num-query-slots",
        type=int,
        default=8,
        help="Number of latent query-side slots for slot_retrieval.",
    )
    parser.add_argument(
        "--num-document-slots",
        type=int,
        default=8,
        help="Number of latent document-side slots for slot_retrieval.",
    )
    parser.add_argument(
        "--slot-dim",
        type=int,
        default=128,
        help="Shared slot dimension for slot_retrieval.",
    )
    parser.add_argument(
        "--slot-compatibility",
        type=str,
        default="bilinear_lowrank",
        choices=["bilinear_lowrank"],
        help="Compatibility function for slot_retrieval.",
    )
    parser.add_argument(
        "--slot-compatibility-rank",
        type=int,
        default=64,
        help="Low-rank dimension for slot_retrieval compatibility.",
    )
    parser.add_argument(
        "--slot-normalize-projections",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Normalize low-rank projected slots before slot_retrieval dot "
            "compatibility. Enabled by default to reduce document hubness."
        ),
    )
    parser.add_argument(
        "--slot-document-mask-mode",
        type=str,
        default="none",
        choices=["none", "cdr"],
        help=(
            "Optional document-side slot attention mask for slot_retrieval. "
            "cdr maps the first H1/H2/H3/L1/L2/L3 slots to annotated CDR ranges "
            "and leaves extra slots free."
        ),
    )
    parser.add_argument(
        "--pma-num-seeds",
        type=int,
        default=1,
        help="Number of learnable PMA seeds for contact_oracle_pma.",
    )
    parser.add_argument(
        "--pma-num-heads",
        type=int,
        default=4,
        help="Number of attention heads for contact_oracle_pma.",
    )
    parser.add_argument(
        "--contact-context-mode",
        type=str,
        default="contact_only",
        choices=["contact_only", "contact_or_context"],
        help=(
            "Contact readout mask mode. contact_or_context currently falls back "
            "to contact_only when context labels are unavailable."
        ),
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
        "--contrastive-targets",
        type=str,
        default="diagonal",
        choices=["diagonal", "multi_positive"],
        help="How to mark positive documents inside each contrastive batch.",
    )
    parser.add_argument(
        "--contrastive-gather-across-devices",
        action="store_true",
        help="Gather document embeddings across devices for contrastive loss.",
    )
    parser.add_argument(
        "--contrastive-gather-loss-scale",
        type=str,
        default="world_size",
        choices=["world_size", "none"],
        help=(
            "How to scale contrastive loss when gathering across devices. "
            "Defaults to the existing world-size scaling."
        ),
    )
    parser.add_argument(
        "--bidirectional-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Optional weight for the reverse document-to-query contrastive loss. "
            "Defaults to 0.0 to preserve the historical one-way objective."
        ),
    )
    parser.add_argument(
        "--hard-negatives-path",
        type=Path,
        default=None,
        help="Optional offline mined hard negative JSONL path.",
    )
    parser.add_argument(
        "--hard-negatives-per-query",
        type=int,
        default=0,
        help="Maximum filtered safe hard negatives to attach per train row.",
    )
    parser.add_argument(
        "--hard-negative-loss-weight",
        type=float,
        default=0.0,
        help="Weight for the optional pairwise hard negative loss.",
    )
    parser.add_argument(
        "--hard-negative-selection",
        type=str,
        default="first",
        choices=["first", "random"],
        help="How to select hard negatives from the mined JSONL.",
    )
    parser.add_argument(
        "--hard-negative-seed",
        type=int,
        default=None,
        help="Seed for random hard negative selection. Defaults to --seed.",
    )
    parser.add_argument(
        "--contact-label-mode",
        type=str,
        default="off",
        choices=["off", "union_by_id"],
        help="Optional contact supervision label source. Defaults to off.",
    )
    parser.add_argument(
        "--contact-loss-weight",
        type=float,
        default=0.0,
        help="Weight for optional residue-level contact auxiliary loss.",
    )
    parser.add_argument(
        "--slot-epitope-loss-weight",
        type=float,
        default=0.0,
        help="Weight for slot attention epitope coverage BCE.",
    )
    parser.add_argument(
        "--slot-paratope-loss-weight",
        type=float,
        default=0.0,
        help="Weight for slot attention paratope coverage BCE.",
    )
    parser.add_argument(
        "--slot-diversity-loss-weight",
        type=float,
        default=0.0,
        help="Weight for slot cosine off-diagonal diversity regularization.",
    )
    parser.add_argument(
        "--contact-map-loss-weight",
        type=float,
        default=0.0,
        help="Weight for optional token-token contact-map auxiliary loss.",
    )
    parser.add_argument(
        "--contact-map-negative-ratio",
        type=int,
        default=5,
        help="Sampled non-contact pairs per contact pair for contact-map loss.",
    )
    parser.add_argument(
        "--contact-map-label-mode",
        type=str,
        default="residue_outer",
        choices=["residue_outer"],
        help="How to build weak pair labels for contact-map supervision.",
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
        "--slot-module-learning-rate",
        type=float,
        default=None,
        help=(
            "Optional separate learning rate for randomly initialized "
            "slot_retrieval projector and compatibility modules. Defaults to "
            "None, which keeps the existing single learning-rate behavior."
        ),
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
    argv = sys.argv[1:]
    explicit_options = collect_explicit_options(argv)
    args = parser.parse_args()
    args = apply_training_recipe(
        args=args,
        parser=parser,
        explicit_options=explicit_options,
    )
    return apply_encoder_architecture_defaults(
        args=args,
        explicit_options=explicit_options,
    )


def build_formatter(args: argparse.Namespace) -> SequenceFormatter:
    return SequenceFormatter(
        SequenceFormatterConfig(
            token_mode=args.token_mode,
            antigen_token_mode=args.antigen_token_mode,
            antibody_token_mode=args.antibody_token_mode,
            antigen_prefix=args.antigen_prefix,
            heavy_prefix=args.heavy_prefix,
            light_prefix=args.light_prefix,
            chain_separator=args.chain_separator,
        )
    )


def select_training_columns(
    rows: list[dict[str, str]],
    include_candidate_positive_ids: bool = False,
    positive_id_map: dict[str, int] | None = None,
    include_hard_negatives: bool = False,
    hard_negatives_per_query: int = 0,
    include_contact_labels: bool = False,
) -> list[dict[str, str]]:
    if include_candidate_positive_ids and positive_id_map is None:
        raise ValueError(
            "positive_id_map is required when candidate positive ids are included."
        )
    if include_hard_negatives and positive_id_map is None:
        raise ValueError(
            "positive_id_map is required when hard negatives are included."
        )
    selected_rows = []
    for row in rows:
        selected_row = {
            "pair_id": row["pair_id"],
            "query_id": row["query_id"],
            "positive_id": row["positive_id"],
            "query": row["query"],
            "positive": row["positive"],
        }
        if include_candidate_positive_ids:
            candidate_positive_ids = split_candidate_positive_ids(
                row["candidate_positive_ids"]
            )
            if not candidate_positive_ids:
                candidate_positive_ids = [row["positive_id"]]
            selected_row["candidate_positive_ids"] = row["candidate_positive_ids"]
            selected_row["positive_label_id"] = positive_id_map[row["positive_id"]]
            selected_row["candidate_positive_label_ids"] = [
                positive_id_map[positive_id] for positive_id in candidate_positive_ids
            ]
        if include_hard_negatives:
            hard_negative_ids = split_candidate_positive_ids(
                row.get("hard_negative_ids", "")
            )
            selected_row["hard_negative_ids"] = row.get("hard_negative_ids", "")
            selected_row["hard_negative_label_ids"] = [
                positive_id_map[hard_negative_id]
                for hard_negative_id in hard_negative_ids
                if hard_negative_id in positive_id_map
            ]
            for index in range(hard_negatives_per_query):
                selected_row[f"hard_negative_{index}_id"] = row.get(
                    f"hard_negative_{index}_id",
                    "",
                )
                selected_row[f"hard_negative_{index}"] = row.get(
                    f"hard_negative_{index}",
                    "",
                )
        if include_contact_labels:
            selected_row["query_contact_labels"] = row.get("query_contact_labels", "")
            selected_row["positive_contact_h_labels"] = row.get(
                "positive_contact_h_labels",
                "",
            )
            selected_row["positive_contact_l_labels"] = row.get(
                "positive_contact_l_labels",
                "",
            )
        selected_rows.append(selected_row)
    return selected_rows


def split_candidate_positive_ids(candidate_positive_ids: str) -> list[str]:
    return [
        positive_id
        for positive_id in candidate_positive_ids.split("|")
        if positive_id
    ]


def build_positive_id_map(*row_groups: list[dict[str, str]]) -> dict[str, int]:
    positive_ids = set()
    for rows in row_groups:
        for row in rows:
            positive_ids.add(row["positive_id"])
            positive_ids.update(
                split_candidate_positive_ids(row["candidate_positive_ids"])
            )
            positive_ids.update(split_candidate_positive_ids(row.get("hard_negative_ids", "")))
    return {
        positive_id: index
        for index, positive_id in enumerate(sorted(positive_ids))
    }


def use_hard_negative_training(args: argparse.Namespace) -> bool:
    return (
        args.hard_negatives_path is not None
        and args.hard_negatives_per_query > 0
        and args.hard_negative_loss_weight > 0.0
    )


def use_contact_training(args: argparse.Namespace) -> bool:
    return (
        args.contact_label_mode == "union_by_id"
        and args.contact_loss_weight > 0.0
    )


def use_slot_residue_supervision(args: argparse.Namespace) -> bool:
    return (
        args.scoring_architecture == "slot_retrieval"
        and args.contact_label_mode == "union_by_id"
        and (
            args.slot_epitope_loss_weight > 0.0
            or args.slot_paratope_loss_weight > 0.0
        )
    )


def use_contact_map_training(args: argparse.Namespace) -> bool:
    return args.contact_map_loss_weight > 0.0


def use_contact_oracle_input(args: argparse.Namespace) -> bool:
    return args.scoring_architecture in {
        "contact_oracle_pooled",
        "contact_oracle_pma",
    }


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
        "recipe": args.recipe,
        "benchmark_dir": str(args.benchmark_dir.resolve()),
        "model_name_or_path": args.model_name_or_path,
        "query_model_name_or_path": args.query_model_name_or_path,
        "document_model_name_or_path": args.document_model_name_or_path,
        "run_name": args.run_name,
        "formatter": {
            "token_mode": args.token_mode,
            "antigen_token_mode": args.antigen_token_mode,
            "antibody_token_mode": args.antibody_token_mode,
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
            "encoder_sharing": args.encoder_sharing,
            "encoder_architecture": args.encoder_architecture,
            "scoring_architecture": args.scoring_architecture,
            "pooled_scorer": args.pooled_scorer,
            "interaction_scorer": args.interaction_scorer,
            "interaction_rank": args.interaction_rank,
            "num_query_slots": args.num_query_slots,
            "num_document_slots": args.num_document_slots,
            "slot_dim": args.slot_dim,
            "slot_compatibility": args.slot_compatibility,
            "slot_compatibility_rank": args.slot_compatibility_rank,
            "slot_normalize_projections": args.slot_normalize_projections,
            "slot_document_mask_mode": args.slot_document_mask_mode,
            "pma_num_seeds": args.pma_num_seeds,
            "pma_num_heads": args.pma_num_heads,
            "contact_context_mode": args.contact_context_mode,
            "query_model_name_or_path": args.query_model_name_or_path,
            "document_model_name_or_path": args.document_model_name_or_path,
            "contact_supervision": use_contact_training(args),
        },
        "train_data": {
            "sampling": args.train_sampling,
            "query_group_by": args.train_query_group_by,
            "contrastive_targets": args.contrastive_targets,
            "contrastive_gather_across_devices": (
                args.contrastive_gather_across_devices
            ),
            "contrastive_gather_loss_scale": args.contrastive_gather_loss_scale,
            "bidirectional_loss_weight": args.bidirectional_loss_weight,
            "hard_negatives_path": (
                str(args.hard_negatives_path.resolve())
                if args.hard_negatives_path is not None
                else None
            ),
            "hard_negatives_per_query": args.hard_negatives_per_query,
            "hard_negative_selection": args.hard_negative_selection,
            "hard_negative_seed": args.hard_negative_seed,
            "seed": args.seed,
            "rows": len(train_rows),
            **cluster_balance_summary,
        },
        "train_objective": {
            "bidirectional_loss_weight": args.bidirectional_loss_weight,
            "hard_negative_loss_weight": args.hard_negative_loss_weight,
            "contact_label_mode": args.contact_label_mode,
            "contact_loss_weight": args.contact_loss_weight,
            "slot_epitope_loss_weight": args.slot_epitope_loss_weight,
            "slot_paratope_loss_weight": args.slot_paratope_loss_weight,
            "slot_diversity_loss_weight": args.slot_diversity_loss_weight,
            "contact_map_loss_weight": args.contact_map_loss_weight,
            "contact_map_negative_ratio": args.contact_map_negative_ratio,
            "contact_map_label_mode": args.contact_map_label_mode,
        },
        "training": {
            "num_train_epochs": args.num_train_epochs,
            "learning_rate": args.learning_rate,
            "slot_module_learning_rate": args.slot_module_learning_rate,
            "warmup_ratio": args.warmup_ratio,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "temperature": args.temperature,
            "fp16": args.fp16,
            "bf16": args.bf16,
            "save_strategy": args.save_strategy,
            "save_steps": args.save_steps,
            "save_total_limit": args.save_total_limit,
            "dataloader_num_workers": args.dataloader_num_workers,
        },
        "splits": tables.summarize()["splits"],
    }
    config_path = output_dir / "phase1_retrieval_config.json"
    with config_path.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2, ensure_ascii=True)
    return config_path


def main() -> None:
    args = parse_args()
    if args.hard_negative_seed is None:
        args.hard_negative_seed = args.seed
    if args.hard_negatives_per_query < 0:
        raise SystemExit("--hard-negatives-per-query must be >= 0.")
    if args.hard_negative_loss_weight < 0:
        raise SystemExit("--hard-negative-loss-weight must be >= 0.")
    if args.bidirectional_loss_weight < 0:
        raise SystemExit("--bidirectional-loss-weight must be >= 0.")
    if args.bidirectional_loss_weight > 0.0 and args.contrastive_gather_across_devices:
        raise SystemExit(
            "--bidirectional-loss-weight > 0 is not supported with "
            "--contrastive-gather-across-devices in this step."
        )
    if args.contact_loss_weight < 0:
        raise SystemExit("--contact-loss-weight must be >= 0.")
    if (
        args.slot_module_learning_rate is not None
        and args.slot_module_learning_rate <= 0
    ):
        raise SystemExit("--slot-module-learning-rate must be > 0 when set.")
    if args.slot_epitope_loss_weight < 0:
        raise SystemExit("--slot-epitope-loss-weight must be >= 0.")
    if args.slot_paratope_loss_weight < 0:
        raise SystemExit("--slot-paratope-loss-weight must be >= 0.")
    if args.slot_diversity_loss_weight < 0:
        raise SystemExit("--slot-diversity-loss-weight must be >= 0.")
    if args.contact_map_loss_weight < 0:
        raise SystemExit("--contact-map-loss-weight must be >= 0.")
    if args.contact_map_negative_ratio < 0:
        raise SystemExit("--contact-map-negative-ratio must be >= 0.")
    if args.interaction_rank <= 0:
        raise SystemExit("--interaction-rank must be > 0.")
    if args.num_query_slots <= 0:
        raise SystemExit("--num-query-slots must be > 0.")
    if args.num_document_slots <= 0:
        raise SystemExit("--num-document-slots must be > 0.")
    if args.slot_dim <= 0:
        raise SystemExit("--slot-dim must be > 0.")
    if args.slot_compatibility_rank <= 0:
        raise SystemExit("--slot-compatibility-rank must be > 0.")
    if args.pma_num_seeds <= 0:
        raise SystemExit("--pma-num-seeds must be > 0.")
    if args.pma_num_heads <= 0:
        raise SystemExit("--pma-num-heads must be > 0.")
    if args.pooled_scorer == "bilinear_block_diag":
        raise SystemExit(
            "--pooled-scorer=bilinear_block_diag is reserved but not implemented. "
            "Use dot or bilinear_lowrank."
        )
    if args.scoring_architecture != "contact_oracle_pma" and args.pooled_scorer != "dot":
        raise SystemExit(
            "--pooled-scorer other than dot is only supported with "
            "--scoring-architecture=contact_oracle_pma."
        )
    if args.scoring_architecture != "colbert" and args.interaction_scorer != "dot":
        raise SystemExit(
            "--interaction-scorer other than dot is only supported with "
            "--scoring-architecture=colbert."
        )
    if (
        args.scoring_architecture == "slot_retrieval"
        and args.encoder_architecture != "esm_igbert"
    ):
        raise SystemExit(
            "slot_retrieval currently requires --encoder-architecture=esm_igbert."
        )
    if args.scoring_architecture != "slot_retrieval" and args.slot_compatibility != "bilinear_lowrank":
        raise SystemExit(
            "--slot-compatibility is only used with --scoring-architecture=slot_retrieval."
        )
    if args.cluster_balance == "cap-dynamic" and args.cluster_cap <= 0:
        raise SystemExit("--cluster-cap must be > 0 when cluster balancing is enabled.")
    hard_negative_training = use_hard_negative_training(args)
    if (
        args.recipe == "esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_hn4_w01_e15"
        and args.hard_negatives_path is None
    ):
        raise SystemExit(
            "Recipe esm_igbert_slot_retrieval_cdr_resdiv_w001_slotlr1e4_hn4_w01_e15 "
            "requires --hard-negatives-path."
        )
    contact_training = use_contact_training(args)
    slot_residue_supervision = use_slot_residue_supervision(args)
    contact_map_training = use_contact_map_training(args)
    contact_oracle_input = use_contact_oracle_input(args)
    if args.contact_loss_weight > 0.0 and args.contact_label_mode == "off":
        raise SystemExit(
            "--contact-loss-weight > 0 requires --contact-label-mode=union_by_id."
        )
    if (
        args.slot_epitope_loss_weight > 0.0
        or args.slot_paratope_loss_weight > 0.0
    ) and args.contact_label_mode == "off":
        raise SystemExit(
            "Slot residue supervision requires --contact-label-mode=union_by_id."
        )
    if (
        args.slot_epitope_loss_weight > 0.0
        or args.slot_paratope_loss_weight > 0.0
        or args.slot_diversity_loss_weight > 0.0
        or args.slot_document_mask_mode != "none"
    ) and args.scoring_architecture != "slot_retrieval":
        raise SystemExit(
            "Slot auxiliary options require --scoring-architecture=slot_retrieval."
        )
    if (
        args.slot_module_learning_rate is not None
        and args.scoring_architecture != "slot_retrieval"
    ):
        raise SystemExit(
            "--slot-module-learning-rate requires "
            "--scoring-architecture=slot_retrieval."
        )
    if contact_oracle_input and contact_training:
        raise SystemExit(
            f"{args.scoring_architecture} already uses true contact labels for readout; "
            "do not combine it with --contact-loss-weight in this step."
        )
    if contact_training and hard_negative_training:
        raise SystemExit(
            "Contact auxiliary loss and hard negative pairwise loss are not "
            "combined in this first implementation."
        )
    if contact_map_training and args.scoring_architecture != "colbert":
        raise SystemExit(
            "--contact-map-loss-weight > 0 currently requires "
            "--scoring-architecture=colbert."
        )
    if contact_map_training and hard_negative_training:
        raise SystemExit(
            "Contact-map auxiliary loss and hard negative pairwise loss are not "
            "combined in this first implementation."
        )
    if contact_map_training and args.contrastive_gather_across_devices:
        raise SystemExit(
            "Contact-map auxiliary loss does not support "
            "--contrastive-gather-across-devices in this step."
        )
    if contact_oracle_input and contact_map_training:
        raise SystemExit(
            f"{args.scoring_architecture} already uses true contact labels for readout; "
            "do not combine it with --contact-map-loss-weight in this step."
        )
    if contact_oracle_input and hard_negative_training:
        raise SystemExit(
            f"{args.scoring_architecture} does not support hard negative training "
            "in this first implementation."
        )
    if contact_oracle_input and args.contrastive_gather_across_devices:
        raise SystemExit(
            f"{args.scoring_architecture} does not support "
            "--contrastive-gather-across-devices in this step."
        )
    if args.scoring_architecture == "slot_retrieval":
        if args.contrastive_gather_across_devices:
            raise SystemExit(
                "slot_retrieval does not support --contrastive-gather-across-devices."
            )
        if (
            contact_training
            or contact_map_training
            or contact_oracle_input
        ):
            raise SystemExit(
                "slot_retrieval does not support legacy contact auxiliary losses or "
                "contact-oracle scoring paths. Use slot residue supervision instead."
            )
    if hard_negative_training and args.contrastive_targets != "multi_positive":
        raise SystemExit(
            "Hard negative training currently requires "
            "--contrastive-targets=multi_positive."
        )
    if hard_negative_training and args.contrastive_gather_across_devices:
        raise SystemExit(
            "Hard negative training does not support "
            "--contrastive-gather-across-devices in this step."
        )
    if (
        args.contrastive_targets == "multi_positive"
        and args.train_sampling != "all_pairs"
    ):
        logger.warning(
            "--contrastive-targets=multi_positive is most useful with "
            "--train-sampling=all_pairs; continuing with train-sampling=%s.",
            args.train_sampling,
        )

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
        SLOT_MODULE_NAME_MARKERS = (
            "query_slot_projector",
            "document_slot_projector",
            "slot_compatibility_modules",
        )

        def __init__(
            self,
            *trainer_args,
            cluster_balanced_sampler=None,
            slot_module_learning_rate: float | None = None,
            **trainer_kwargs,
        ):
            self.cluster_balanced_sampler = cluster_balanced_sampler
            self.slot_module_learning_rate = slot_module_learning_rate
            super().__init__(*trainer_args, **trainer_kwargs)

        def _get_train_sampler(self):
            if self.cluster_balanced_sampler is not None:
                return self.cluster_balanced_sampler
            return super()._get_train_sampler()

        @classmethod
        def _is_slot_module_parameter(cls, parameter_name: str) -> bool:
            return any(
                marker in parameter_name
                for marker in cls.SLOT_MODULE_NAME_MARKERS
            )

        @staticmethod
        def _uses_weight_decay(parameter_name: str) -> bool:
            lower_name = parameter_name.lower()
            return not (
                parameter_name.endswith(".bias")
                or "layernorm" in lower_name
                or "layer_norm" in lower_name
                or lower_name.endswith("norm.weight")
            )

        def create_optimizer(self):
            if self.slot_module_learning_rate is None:
                return super().create_optimizer()
            if self.optimizer is not None:
                return self.optimizer

            base_decay_params = []
            base_nodecay_params = []
            slot_decay_params = []
            slot_nodecay_params = []
            base_param_count = 0
            slot_param_count = 0

            for name, parameter in self.model.named_parameters():
                if not parameter.requires_grad:
                    continue
                is_slot_parameter = self._is_slot_module_parameter(name)
                uses_weight_decay = self._uses_weight_decay(name)
                if is_slot_parameter:
                    slot_param_count += parameter.numel()
                    if uses_weight_decay:
                        slot_decay_params.append(parameter)
                    else:
                        slot_nodecay_params.append(parameter)
                else:
                    base_param_count += parameter.numel()
                    if uses_weight_decay:
                        base_decay_params.append(parameter)
                    else:
                        base_nodecay_params.append(parameter)

            if not slot_decay_params and not slot_nodecay_params:
                logger.warning(
                    "--slot-module-learning-rate was set, but no slot_retrieval "
                    "parameters were found. Falling back to the default optimizer."
                )
                return super().create_optimizer()

            optimizer_grouped_parameters = []
            if base_decay_params:
                optimizer_grouped_parameters.append(
                    {
                        "params": base_decay_params,
                        "weight_decay": self.args.weight_decay,
                        "lr": self.args.learning_rate,
                    }
                )
            if base_nodecay_params:
                optimizer_grouped_parameters.append(
                    {
                        "params": base_nodecay_params,
                        "weight_decay": 0.0,
                        "lr": self.args.learning_rate,
                    }
                )
            if slot_decay_params:
                optimizer_grouped_parameters.append(
                    {
                        "params": slot_decay_params,
                        "weight_decay": self.args.weight_decay,
                        "lr": self.slot_module_learning_rate,
                    }
                )
            if slot_nodecay_params:
                optimizer_grouped_parameters.append(
                    {
                        "params": slot_nodecay_params,
                        "weight_decay": 0.0,
                        "lr": self.slot_module_learning_rate,
                    }
                )

            logger.info(
                "Using separate slot module learning rate: base_lr=%s "
                "slot_lr=%s base_trainable_params=%s slot_trainable_params=%s",
                self.args.learning_rate,
                self.slot_module_learning_rate,
                base_param_count,
                slot_param_count,
            )
            self.optimizer = torch.optim.AdamW(
                optimizer_grouped_parameters,
                lr=self.args.learning_rate,
                betas=(self.args.adam_beta1, self.args.adam_beta2),
                eps=self.args.adam_epsilon,
            )
            return self.optimizer

    class Phase1TrainingCollator:
        CONTACT_IGNORE_INDEX = -100

        def __init__(
            self,
            model,
            include_multi_positive_labels: bool,
            include_contact_labels: bool,
            antibody_by_id: dict[str, dict[str, str]],
            document_slot_mask_mode: str = "none",
            num_document_slots: int = 8,
        ):
            self.model = model
            self.include_multi_positive_labels = include_multi_positive_labels
            self.include_contact_labels = include_contact_labels
            self.antibody_by_id = antibody_by_id
            self.document_slot_mask_mode = document_slot_mask_mode
            self.num_document_slots = num_document_slots
            self.base_collator = utils.ColBERTCollator(model.tokenize)
            self.valid_label_columns = self.base_collator.valid_label_columns
            self.query_special_ids = self._get_special_ids(is_query=True)
            self.document_special_ids = self._get_special_ids(is_query=False)

        def _get_special_ids(self, is_query: bool) -> set[int]:
            if is_query or self.model.encoder_architecture == "shared_esm":
                tokenizer = self.model.tokenizer
            else:
                tokenizer = self.model._document_first_module().tokenizer
            special_ids = set(getattr(tokenizer, "all_special_ids", []))
            if tokenizer.unk_token_id is not None:
                special_ids.discard(int(tokenizer.unk_token_id))
            prefix_id = (
                self.model.query_prefix_id if is_query else self.model.document_prefix_id
            )
            if prefix_id is not None:
                special_ids.add(int(prefix_id))
            if tokenizer.pad_token_id is not None:
                special_ids.add(int(tokenizer.pad_token_id))
            return special_ids

        @staticmethod
        def _parse_contact_label_string(label_string: str) -> list[int]:
            if not label_string:
                return []
            invalid_values = set(label_string) - {"0", "1"}
            if invalid_values:
                raise ValueError(
                    "Contact labels must be binary strings, got invalid values "
                    f"{sorted(invalid_values)}."
                )
            return [1 if value == "1" else 0 for value in label_string]

        def _residue_token_positions(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            is_query: bool,
        ) -> list[int]:
            special_ids = self.query_special_ids if is_query else self.document_special_ids
            return [
                index
                for index, (token_id, is_attended) in enumerate(
                    zip(input_ids.tolist(), attention_mask.tolist())
                )
                if is_attended and int(token_id) not in special_ids
            ]

        def _build_query_contact_labels(
            self,
            features: list[dict],
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            labels = torch.full_like(
                input_ids,
                fill_value=self.CONTACT_IGNORE_INDEX,
                dtype=torch.long,
            )
            for row_index, row in enumerate(features):
                label_values = self._parse_contact_label_string(
                    row.get("query_contact_labels", "")
                )
                if not label_values:
                    continue
                positions = self._residue_token_positions(
                    input_ids=input_ids[row_index],
                    attention_mask=attention_mask[row_index],
                    is_query=True,
                )
                aligned_values = label_values[: len(positions)]
                if aligned_values:
                    labels[row_index, positions[: len(aligned_values)]] = torch.tensor(
                        aligned_values,
                        dtype=torch.long,
                    )
            return labels

        def _build_document_contact_labels(
            self,
            features: list[dict],
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> torch.Tensor:
            labels = torch.full_like(
                input_ids,
                fill_value=self.CONTACT_IGNORE_INDEX,
                dtype=torch.long,
            )
            for row_index, row in enumerate(features):
                heavy_labels = self._parse_contact_label_string(
                    row.get("positive_contact_h_labels", "")
                )
                light_labels = self._parse_contact_label_string(
                    row.get("positive_contact_l_labels", "")
                )
                if not heavy_labels and not light_labels:
                    continue
                positions = self._residue_token_positions(
                    input_ids=input_ids[row_index],
                    attention_mask=attention_mask[row_index],
                    is_query=False,
                )
                total_residue_labels = len(heavy_labels) + len(light_labels)
                gap = max(len(positions) - total_residue_labels, 0)
                label_values = (
                    heavy_labels
                    + [self.CONTACT_IGNORE_INDEX] * gap
                    + light_labels
                )
                aligned_values = label_values[: len(positions)]
                for position, label_value in zip(positions, aligned_values):
                    if label_value != self.CONTACT_IGNORE_INDEX:
                        labels[row_index, position] = int(label_value)
            return labels

        @staticmethod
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

        @staticmethod
        def _mark_span(length: int, span: tuple[int, int] | None) -> list[int]:
            mask = [0] * max(length, 0)
            if span is None:
                return mask
            start = max(0, min(span[0], length))
            end = max(start, min(span[1], length))
            for index in range(start, end):
                mask[index] = 1
            return mask

        def _build_document_slot_residue_mask(
            self,
            features: list[dict],
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            document_id_field: str = "positive_id",
            allow_missing_documents: bool = False,
        ) -> torch.Tensor | None:
            if self.document_slot_mask_mode == "none":
                return None
            masks = torch.zeros(
                (
                    input_ids.size(0),
                    self.num_document_slots,
                    input_ids.size(1),
                ),
                dtype=torch.bool,
                device=input_ids.device,
            )
            cdr_specs = [
                ("CDR_H1_pos", "heavy"),
                ("CDR_H2_pos", "heavy"),
                ("CDR_H3_pos", "heavy"),
                ("CDR_L1_pos", "light"),
                ("CDR_L2_pos", "light"),
                ("CDR_L3_pos", "light"),
            ]
            for row_index, row in enumerate(features):
                document_id = row.get(document_id_field, "")
                if not document_id:
                    if allow_missing_documents:
                        continue
                    raise ValueError(
                        f"Missing {document_id_field} while building document slot mask."
                    )
                antibody_row = self.antibody_by_id.get(document_id)
                if antibody_row is None:
                    raise ValueError(
                        f"Unknown antibody id {document_id!r} while building "
                        "document slot mask."
                    )
                heavy_len = len(antibody_row.get("ab_h_seq", ""))
                light_len = len(antibody_row.get("ab_l_seq", ""))
                positions = self._residue_token_positions(
                    input_ids=input_ids[row_index],
                    attention_mask=attention_mask[row_index],
                    is_query=False,
                )
                total_residue_labels = heavy_len + light_len
                gap = max(len(positions) - total_residue_labels, 0)
                residue_position_tensor = torch.tensor(
                    positions,
                    dtype=torch.long,
                    device=input_ids.device,
                )
                for slot_index in range(self.num_document_slots):
                    if slot_index >= len(cdr_specs):
                        if positions:
                            masks[row_index, slot_index, residue_position_tensor] = True
                        continue
                    field_name, chain_name = cdr_specs[slot_index]
                    span = self._parse_position_span(antibody_row.get(field_name, ""))
                    if chain_name == "heavy":
                        label_values = (
                            self._mark_span(heavy_len, span)
                            + [0] * gap
                            + [0] * light_len
                        )
                    else:
                        label_values = (
                            [0] * heavy_len
                            + [0] * gap
                            + self._mark_span(light_len, span)
                        )
                    for position, label_value in zip(positions, label_values):
                        if label_value:
                            masks[row_index, slot_index, position] = True
            return masks

        def __call__(self, features: list[dict]) -> dict[str, torch.Tensor]:
            max_hard_negative_count = (
                max(len(row.get("hard_negative_label_ids", [])) for row in features)
                if self.include_multi_positive_labels
                else 0
            )
            label_rows = []
            collator_features = []
            positive_label_ids = (
                [int(row["positive_label_id"]) for row in features]
                if self.include_multi_positive_labels
                else []
            )
            max_candidate_count = (
                max(len(row["candidate_positive_label_ids"]) for row in features)
                if self.include_multi_positive_labels
                else 0
            )
            for row in features:
                if self.include_multi_positive_labels:
                    candidate_label_ids = [
                        int(positive_id)
                        for positive_id in row["candidate_positive_label_ids"]
                    ]
                    if not candidate_label_ids:
                        candidate_label_ids = [int(row["positive_label_id"])]
                    if not any(
                        positive_label_id in candidate_label_ids
                        for positive_label_id in positive_label_ids
                    ):
                        raise ValueError(
                            "Each multi-positive contrastive row must match at least "
                            "one positive document in the current batch."
                        )
                    label_row = [int(row["positive_label_id"]), *candidate_label_ids]
                    label_row.extend(
                        [-1] * (max_candidate_count - len(candidate_label_ids))
                    )
                    hard_negative_label_ids = [
                        int(hard_negative_id)
                        for hard_negative_id in row.get("hard_negative_label_ids", [])
                    ]
                    if max_hard_negative_count > 0:
                        label_row.append(-2)
                        label_row.extend(hard_negative_label_ids)
                        label_row.extend(
                            [-1] * (max_hard_negative_count - len(hard_negative_label_ids))
                        )
                    label_rows.append(label_row)
                collator_feature = {
                    "query": row["query"],
                    "positive": row["positive"],
                }
                for index in range(max_hard_negative_count):
                    collator_feature[f"hard_negative_{index}"] = row.get(
                        f"hard_negative_{index}",
                        "",
                    )
                collator_features.append(collator_feature)

            batch = self.base_collator(collator_features)
            if self.include_multi_positive_labels:
                batch["label"] = torch.tensor(label_rows, dtype=torch.long)
            if self.include_contact_labels:
                batch["query_contact_labels"] = self._build_query_contact_labels(
                    features=features,
                    input_ids=batch["query_input_ids"],
                    attention_mask=batch["query_attention_mask"],
                )
                batch["positive_contact_labels"] = self._build_document_contact_labels(
                    features=features,
                    input_ids=batch["positive_input_ids"],
                    attention_mask=batch["positive_attention_mask"],
                )
            document_slot_residue_mask = self._build_document_slot_residue_mask(
                features=features,
                input_ids=batch["positive_input_ids"],
                attention_mask=batch["positive_attention_mask"],
                document_id_field="positive_id",
            )
            if document_slot_residue_mask is not None:
                batch["positive_slot_residue_mask"] = document_slot_residue_mask
                for index in range(max_hard_negative_count):
                    hard_negative_slot_residue_mask = self._build_document_slot_residue_mask(
                        features=features,
                        input_ids=batch[f"hard_negative_{index}_input_ids"],
                        attention_mask=batch[f"hard_negative_{index}_attention_mask"],
                        document_id_field=f"hard_negative_{index}_id",
                        allow_missing_documents=True,
                    )
                    batch[f"hard_negative_{index}_slot_residue_mask"] = (
                        hard_negative_slot_residue_mask
                    )
            return batch

    formatter = build_formatter(args)
    tables = TableManager(args.benchmark_dir)
    builder = RetrievalDatasetBuilder(tables=tables, formatter=formatter)

    train_rows = builder.build_training_examples(
        split="train",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=args.seed,
    )
    if hard_negative_training:
        hard_negative_ids_by_query = load_safe_hard_negative_ids(args.hard_negatives_path)
        train_rows = builder.attach_hard_negatives(
            rows=train_rows,
            hard_negative_ids_by_query=hard_negative_ids_by_query,
            hard_negatives_per_query=args.hard_negatives_per_query,
            selection=args.hard_negative_selection,
            seed=args.hard_negative_seed,
        )
    if (
        contact_training
        or contact_map_training
        or contact_oracle_input
        or slot_residue_supervision
    ):
        train_contact_labels = builder.build_union_contact_label_maps(split="train")
        train_rows = builder.attach_contact_labels(
            rows=train_rows,
            contact_label_maps=train_contact_labels,
        )
    train_cluster_labels = build_train_cluster_labels(tables=tables, train_rows=train_rows)
    cluster_balance_summary = compute_cluster_balance_summary(
        cluster_labels=train_cluster_labels,
        cluster_balance=args.cluster_balance,
        cluster_cap=args.cluster_cap,
    )

    val_rows = builder.build_training_examples(
        split="val",
        sampling=args.train_sampling,
        query_group_by=args.train_query_group_by,
        seed=args.seed,
    )
    if (
        contact_training
        or contact_map_training
        or contact_oracle_input
        or slot_residue_supervision
    ):
        val_contact_labels = builder.build_union_contact_label_maps(split="val")
        val_rows = builder.attach_contact_labels(
            rows=val_rows,
            contact_label_maps=val_contact_labels,
        )

    use_multi_positive_targets = args.contrastive_targets == "multi_positive"
    positive_id_map = (
        build_positive_id_map(train_rows, val_rows)
        if use_multi_positive_targets
        else None
    )
    train_features = select_training_columns(
        train_rows,
        include_candidate_positive_ids=use_multi_positive_targets,
        positive_id_map=positive_id_map,
        include_hard_negatives=hard_negative_training,
        hard_negatives_per_query=args.hard_negatives_per_query,
        include_contact_labels=(
            contact_training
            or contact_map_training
            or contact_oracle_input
            or slot_residue_supervision
        ),
    )
    train_dataset = Dataset.from_list(train_features)

    eval_features = select_training_columns(
        val_rows,
        include_candidate_positive_ids=use_multi_positive_targets,
        positive_id_map=positive_id_map,
        include_contact_labels=(
            contact_training
            or contact_map_training
            or contact_oracle_input
            or slot_residue_supervision
        ),
    )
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
        model_name_or_path=args.query_model_name_or_path,
        device=args.device,
        query_prefix=args.query_prefix,
        document_prefix=args.document_prefix,
        query_length=args.query_length,
        document_length=args.document_length,
        do_query_expansion=args.do_query_expansion,
        encoder_sharing=args.encoder_sharing,
        encoder_architecture=args.encoder_architecture,
        query_model_name_or_path=args.query_model_name_or_path,
        document_model_name_or_path=args.document_model_name_or_path,
        contact_supervision=contact_training,
        scoring_architecture=args.scoring_architecture,
        pooled_scorer=args.pooled_scorer,
        interaction_scorer=args.interaction_scorer,
        interaction_rank=args.interaction_rank,
        num_query_slots=args.num_query_slots,
        num_document_slots=args.num_document_slots,
        slot_dim=args.slot_dim,
        slot_compatibility=args.slot_compatibility,
        slot_compatibility_rank=args.slot_compatibility_rank,
        slot_normalize_projections=args.slot_normalize_projections,
        pma_num_seeds=args.pma_num_seeds,
        pma_num_heads=args.pma_num_heads,
        local_files_only=args.local_files_only,
        trust_remote_code=args.trust_remote_code,
    )
    model.phase1_formatter_config = {
        "token_mode": args.token_mode,
        "antigen_token_mode": args.antigen_token_mode,
        "antibody_token_mode": args.antibody_token_mode,
        "antigen_prefix": args.antigen_prefix,
        "heavy_prefix": args.heavy_prefix,
        "light_prefix": args.light_prefix,
        "chain_separator": args.chain_separator,
    }
    model.slot_document_mask_mode = args.slot_document_mask_mode

    train_loss = losses.Contrastive(
        model=model,
        temperature=args.temperature,
        gather_across_devices=args.contrastive_gather_across_devices,
        gather_loss_scale=args.contrastive_gather_loss_scale,
        hard_negative_loss_weight=(
            args.hard_negative_loss_weight if hard_negative_training else 0.0
        ),
        contact_loss_weight=(
            args.contact_loss_weight if contact_training else 0.0
        ),
        contact_map_loss_weight=(
            args.contact_map_loss_weight if contact_map_training else 0.0
        ),
        contact_map_negative_ratio=args.contact_map_negative_ratio,
        contact_map_label_mode=args.contact_map_label_mode,
        slot_epitope_loss_weight=(
            args.slot_epitope_loss_weight if slot_residue_supervision else 0.0
        ),
        slot_paratope_loss_weight=(
            args.slot_paratope_loss_weight if slot_residue_supervision else 0.0
        ),
        slot_diversity_loss_weight=args.slot_diversity_loss_weight,
        bidirectional_loss_weight=args.bidirectional_loss_weight,
        scoring_architecture=args.scoring_architecture,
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
        ddp_find_unused_parameters=(
            False if args.encoder_sharing == "dual" else None
        ),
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

    data_collator = (
        Phase1TrainingCollator(
            model=model,
            include_multi_positive_labels=use_multi_positive_targets,
            include_contact_labels=(
                contact_training
                or contact_map_training
                or contact_oracle_input
                or slot_residue_supervision
            ),
            antibody_by_id=tables.antibody_by_id,
            document_slot_mask_mode=args.slot_document_mask_mode,
            num_document_slots=args.num_document_slots,
        )
        if (
            use_multi_positive_targets
            or contact_training
            or contact_map_training
            or contact_oracle_input
            or slot_residue_supervision
            or args.slot_document_mask_mode != "none"
        )
        else utils.ColBERTCollator(model.tokenize)
    )

    trainer = Phase1SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        loss=train_loss,
        data_collator=data_collator,
        cluster_balanced_sampler=cluster_balanced_sampler,
        slot_module_learning_rate=args.slot_module_learning_rate,
    )

    trainer.train()
    if trainer.is_world_process_zero():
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
