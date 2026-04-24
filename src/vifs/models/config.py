"""Pydantic config models for vifs fine-tuning experiments.

A single YAML file fully parameterizes one training run so the final
report's comparison table can be reproduced via::

    python scripts/train.py --config configs/vit5_base.yaml
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel


class ModelCfg(BaseModel):
    name: str
    pretrained_id: str
    max_input_length: int
    max_output_length: int


class DataCfg(BaseModel):
    train_jsonl: str
    val_jsonl: str
    test_jsonl: str
    source_field: str = "article"
    summary_field: str = "summary"


class TrainCfg(BaseModel):
    epochs: int
    per_device_batch_size: int
    grad_accum: int
    lr: float
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    fp16: bool = True
    seed: int = 42
    output_dir: str


class GenCfg(BaseModel):
    num_beams: int = 4
    length_penalty: float = 1.0
    min_length: int
    max_length: int
    no_repeat_ngram_size: int = 3
    early_stopping: bool = True


class ExperimentCfg(BaseModel):
    model: ModelCfg
    data: DataCfg
    train: TrainCfg
    gen: GenCfg

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentCfg:
        """Load an :class:`ExperimentCfg` from a YAML file."""
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls.model_validate(raw)
