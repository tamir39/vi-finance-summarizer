"""BERTScore for Vietnamese using multilingual contextual embeddings.

Default backbone is ``xlm-roberta-base`` (multilingual, broad coverage). For
Vietnamese-specific experiments prefer ``vinai/phobert-base`` — note that
PhoBERT expects pre-segmented Vietnamese input (use
``vifs.eval.rouge_vi.tokenize_vi`` + space-join before passing in).

We do NOT enable BERTScore's baseline rescaling (``rescale_with_baseline``)
because the published baselines target a handful of languages and are not
calibrated for our chosen backbones on Vietnamese finance text. Keeping raw
cosine scores makes cross-run comparisons inside this project consistent.
"""

from __future__ import annotations

import bert_score


def bertscore_vi(
    preds: list[str],
    refs: list[str],
    model_type: str = "xlm-roberta-base",
    batch_size: int = 32,
) -> dict[str, float]:
    """Return mean BERTScore precision/recall/F1 for the pred/ref pairs."""
    if len(preds) != len(refs):
        raise ValueError(
            f"preds/refs length mismatch: {len(preds)} vs {len(refs)}"
        )
    if not preds:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    P, R, F = bert_score.score(
        preds,
        refs,
        model_type=model_type,
        num_layers=None,
        batch_size=batch_size,
    )
    return {
        "precision": float(P.mean().item()),
        "recall": float(R.mean().item()),
        "f1": float(F.mean().item()),
    }
