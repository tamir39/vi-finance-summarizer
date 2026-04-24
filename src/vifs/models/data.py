"""JSONL loading and tokenization preprocessing for vifs seq2seq fine-tuning."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from datasets import Dataset, load_dataset

from vifs.models.config import DataCfg, ModelCfg


def load_pairs(
    jsonl_path: str,
    source_field: str,
    summary_field: str,
) -> Dataset:
    """Load ``(article, summary)`` pairs from a JSONL file into a ``datasets.Dataset``.

    Only the two named fields are retained so downstream ``.map(batched=True)``
    preprocessing sees a predictable column layout.
    """
    ds = load_dataset("json", data_files=jsonl_path, split="train")
    keep = {source_field, summary_field}
    drop = [c for c in ds.column_names if c not in keep]
    if drop:
        ds = ds.remove_columns(drop)
    return ds


def build_preprocess(
    tokenizer,
    model_cfg: ModelCfg,
    data_cfg: DataCfg,
) -> Callable[[dict[str, list[Any]]], dict[str, list[Any]]]:
    """Return a batched preprocess fn producing ``input_ids``/``attention_mask``/``labels``.

    Pad tokens inside ``labels`` are rewritten to ``-100`` so HF's cross-entropy
    loss ignores them.
    """
    src_field = data_cfg.source_field
    tgt_field = data_cfg.summary_field
    max_in = model_cfg.max_input_length
    max_out = model_cfg.max_output_length
    pad_id = tokenizer.pad_token_id

    def _preprocess(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        sources = [s if s is not None else "" for s in batch[src_field]]
        targets = [t if t is not None else "" for t in batch[tgt_field]]

        model_inputs = tokenizer(
            sources,
            max_length=max_in,
            truncation=True,
            padding=False,
        )

        labels = tokenizer(
            text_target=targets,
            max_length=max_out,
            truncation=True,
            padding=False,
        )

        # Mask pad tokens in labels so they don't contribute to the loss.
        label_ids = []
        for seq in labels["input_ids"]:
            label_ids.append([(tok if tok != pad_id else -100) for tok in seq])
        model_inputs["labels"] = label_ids
        return model_inputs

    return _preprocess
