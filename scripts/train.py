"""Fine-tune a Vietnamese seq2seq summarizer from a single YAML config.

Usage::

    python scripts/train.py --config configs/vit5_base.yaml
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from vifs.models.backbones import load_model_and_tokenizer
from vifs.models.config import ExperimentCfg
from vifs.models.data import build_preprocess, load_pairs
from vifs.models.trainer import build_trainer


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fine-tune a vifs seq2seq summarizer.")
    ap.add_argument("--config", required=True, type=str, help="Path to experiment YAML.")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = ExperimentCfg.from_yaml(args.config)

    _seed_everything(cfg.train.seed)

    model, tokenizer = load_model_and_tokenizer(cfg.model)

    train_raw = load_pairs(cfg.data.train_jsonl, cfg.data.source_field, cfg.data.summary_field)
    val_raw = load_pairs(cfg.data.val_jsonl, cfg.data.source_field, cfg.data.summary_field)

    preprocess = build_preprocess(tokenizer, cfg.model, cfg.data)
    train_ds = train_raw.map(preprocess, batched=True, remove_columns=train_raw.column_names)
    val_ds = val_raw.map(preprocess, batched=True, remove_columns=val_raw.column_names)

    trainer = build_trainer(cfg, model, tokenizer, train_ds, val_ds)
    train_result = trainer.train()
    trainer.save_model()

    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Training loss history (step-level) + best-epoch validation metrics.
    loss_history = [
        {k: v for k, v in rec.items() if k in {"loss", "epoch", "step", "learning_rate"}}
        for rec in trainer.state.log_history
        if "loss" in rec
    ]
    eval_history = [rec for rec in trainer.state.log_history if "eval_rougeL" in rec]
    best_eval = max(eval_history, key=lambda r: r["eval_rougeL"], default=None)

    results = {
        "config": args.config,
        "model_name": cfg.model.name,
        "pretrained_id": cfg.model.pretrained_id,
        "train_runtime_sec": float(getattr(train_result.metrics, "train_runtime", 0.0))
        if not isinstance(train_result.metrics, dict)
        else float(train_result.metrics.get("train_runtime", 0.0)),
        "final_train_loss": float(train_result.training_loss)
        if train_result.training_loss is not None
        else None,
        "train_loss_history": loss_history,
        "best_eval": best_eval,
    }

    with (out_dir / "results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
