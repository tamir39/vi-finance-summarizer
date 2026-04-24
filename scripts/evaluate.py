"""Evaluate a saved vifs checkpoint on a held-out JSONL test split.

Usage::

    python scripts/evaluate.py --checkpoint outputs/vit5_base \\
        --test data/splits/test.jsonl --out outputs/vit5_base/test_results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    GenerationConfig,
)

from vifs.eval.aggregate import compute_all  # implemented by parallel agent


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate a vifs checkpoint.")
    ap.add_argument("--checkpoint", required=True, type=str)
    ap.add_argument("--test", required=True, type=str)
    ap.add_argument("--source-field", default="article", type=str)
    ap.add_argument("--summary-field", default="summary", type=str)
    ap.add_argument("--out", default="results.json", type=str)
    ap.add_argument("--batch-size", default=4, type=int)
    return ap.parse_args()


def _read_jsonl(path: str, src_field: str, tgt_field: str) -> tuple[list[str], list[str]]:
    articles: list[str] = []
    refs: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            articles.append(row.get(src_field, "") or "")
            refs.append(row.get(tgt_field, "") or "")
    return articles, refs


def main() -> None:
    args = _parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    ckpt_dir = Path(args.checkpoint)
    gen_cfg_path = ckpt_dir / "generation_config.json"
    if gen_cfg_path.exists():
        gen_config = GenerationConfig.from_pretrained(args.checkpoint)
    else:
        gen_config = model.generation_config

    articles, refs = _read_jsonl(args.test, args.source_field, args.summary_field)

    preds: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(articles), args.batch_size):
            batch = articles[start : start + args.batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=getattr(model.config, "max_position_embeddings", 1024) or 1024,
            ).to(device)
            out_ids = model.generate(**enc, generation_config=gen_config)
            preds.extend(tokenizer.batch_decode(out_ids, skip_special_tokens=True))

    metrics = compute_all(preds, refs, sources=articles)

    payload = {
        "checkpoint": args.checkpoint,
        "test_path": args.test,
        "n_examples": len(articles),
        "metrics": metrics,
        "predictions": preds,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
