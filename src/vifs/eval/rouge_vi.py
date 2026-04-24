"""Vietnamese-aware ROUGE computation.

English ROUGE tokenizers split on whitespace, but Vietnamese words are often
multi-syllable (e.g. "ngân hàng", "tài chính"). Computing ROUGE on raw
space-split text conflates syllables with words and inflates spurious overlap.
We pre-segment with underthesea and then join the segmented tokens with single
spaces so rouge_score sees one "word" per whitespace-delimited unit.
"""

from __future__ import annotations

from rouge_score import rouge_scorer
from underthesea import word_tokenize


def tokenize_vi(text: str) -> list[str]:
    """Segment Vietnamese text into word tokens (lowercased, non-empty)."""
    tokens = word_tokenize(text or "")
    return [t.lower() for t in tokens if t and t.strip()]


def _segmented(text: str) -> str:
    """Join VN-segmented tokens with single spaces for ROUGE consumption."""
    return " ".join(tokenize_vi(text))


def rouge_vi(preds: list[str], refs: list[str]) -> dict[str, float]:
    """Compute mean ROUGE-1/2/L F1 over Vietnamese-segmented pred/ref pairs."""
    if len(preds) != len(refs):
        raise ValueError(
            f"preds/refs length mismatch: {len(preds)} vs {len(refs)}"
        )
    if not preds:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=False
    )
    sums = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for p, r in zip(preds, refs):
        scores = scorer.score(_segmented(r), _segmented(p))
        for k in sums:
            sums[k] += scores[k].fmeasure
    n = len(preds)
    return {k: v / n for k, v in sums.items()}
