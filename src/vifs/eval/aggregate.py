"""Aggregate all automatic evaluation metrics into a single flat dict.

The returned dict is suitable for ``json.dump`` into ``results.json`` and feeds
directly into the evaluation chapter's comparison table.
"""

from __future__ import annotations

from typing import Any

from vifs.eval.bertscore_vi import bertscore_vi
from vifs.eval.bleu_meteor import bleu_vi, meteor_vi
from vifs.eval.rouge_vi import rouge_vi

# Written by the parallel agent; imported lazily-safe via top-level import.
from vifs.eval.numbers import number_accuracy
from vifs.eval.length import length_compliance


def compute_all(
    preds: list[str],
    refs: list[str],
    sources: list[str] | None = None,
) -> dict[str, Any]:
    """Run ROUGE/BLEU/METEOR/BERTScore (+optional source-aware metrics)."""
    if len(preds) != len(refs):
        raise ValueError(
            f"preds/refs length mismatch: {len(preds)} vs {len(refs)}"
        )
    if sources is not None and len(sources) != len(preds):
        raise ValueError(
            f"sources length {len(sources)} must match preds length {len(preds)}"
        )

    rouge = rouge_vi(preds, refs)
    bleu = bleu_vi(preds, refs)
    meteor = meteor_vi(preds, refs)
    bs = bertscore_vi(preds, refs)

    out: dict[str, Any] = {
        "rouge1": rouge["rouge1"],
        "rouge2": rouge["rouge2"],
        "rougeL": rouge["rougeL"],
        "bleu": bleu,
        "meteor": meteor,
        "bertscore_precision": bs["precision"],
        "bertscore_recall": bs["recall"],
        "bertscore_f1": bs["f1"],
        "n_samples": len(preds),
    }

    if sources is not None and preds:
        # number_accuracy(summary, source) -> {"score": float, ...}
        num_scores = [
            number_accuracy(pred, src)["score"]
            for pred, src in zip(preds, sources)
        ]
        # length_compliance(summary, source) -> {"compliant": bool, "ratio": float, ...}
        len_reports = [length_compliance(pred, src) for pred, src in zip(preds, sources)]
        out["number_accuracy_mean"] = sum(num_scores) / len(num_scores)
        out["length_compliance_rate"] = sum(
            1.0 for r in len_reports if r["compliant"]
        ) / len(len_reports)
        out["length_ratio_mean"] = sum(r["ratio"] for r in len_reports) / len(len_reports)

    return out
