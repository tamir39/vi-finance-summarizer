"""Vietnamese-aware BLEU and METEOR wrappers.

Both metrics are computed on text that has been pre-segmented with underthesea,
then re-joined with single spaces, so the underlying English-centric tokenizers
see one Vietnamese word per whitespace unit rather than per syllable.
"""

from __future__ import annotations

import evaluate
import sacrebleu

from vifs.eval.rouge_vi import tokenize_vi


def _segmented(text: str) -> str:
    """Join VN-segmented tokens with single spaces."""
    return " ".join(tokenize_vi(text))


def bleu_vi(preds: list[str], refs: list[str]) -> float:
    """Corpus-level sacrebleu score (0-100) over VN-segmented pred/ref pairs."""
    if len(preds) != len(refs):
        raise ValueError(
            f"preds/refs length mismatch: {len(preds)} vs {len(refs)}"
        )
    if not preds:
        return 0.0
    seg_preds = [_segmented(p) for p in preds]
    seg_refs = [_segmented(r) for r in refs]
    # sacrebleu corpus_bleu expects list-of-hypotheses, list-of-list-of-refs.
    result = sacrebleu.corpus_bleu(seg_preds, [seg_refs])
    return float(result.score)


def meteor_vi(preds: list[str], refs: list[str]) -> float:
    """METEOR over VN-segmented text (English-centric; reported per brief).

    NOTE: METEOR uses WordNet synonym and stemming matches that are tuned for
    English. On Vietnamese it effectively reduces to unigram precision/recall
    with alignment, so the absolute number is weaker than for English. We keep
    it because the course brief requires METEOR, and the limitation itself is
    worth discussing in the evaluation chapter.
    """
    if len(preds) != len(refs):
        raise ValueError(
            f"preds/refs length mismatch: {len(preds)} vs {len(refs)}"
        )
    if not preds:
        return 0.0
    seg_preds = [_segmented(p) for p in preds]
    seg_refs = [_segmented(r) for r in refs]
    meteor = evaluate.load("meteor")
    result = meteor.compute(predictions=seg_preds, references=seg_refs)
    return float(result["meteor"])
