"""Length-compliance metric for Vietnamese finance summaries.

The course brief requires every summary to be 20–25% of the source
length. The canonical unit is *words* — produced by ``underthesea``'s
word segmenter so compound words like ``"ngân_hàng"`` count as one
item. A tokenizer-based mode is also provided for experiments that
want to measure against a specific model tokenizer (e.g. ViT5).
"""

from __future__ import annotations

from typing import Any, Literal

from underthesea import word_tokenize


def count_words_vi(text: str) -> int:
    """Word count using underthesea, ignoring whitespace-only tokens."""
    if not text or not text.strip():
        return 0
    tokens = word_tokenize(text)
    return sum(1 for t in tokens if t and t.strip())


def count_tokens(text: str, tokenizer: Any | None = None) -> int:
    """Token count using a HF-style tokenizer, or word count as fallback."""
    if tokenizer is None:
        return count_words_vi(text)
    return len(tokenizer.tokenize(text))


def length_ratio(
    summary: str,
    source: str,
    mode: Literal["words", "tokens"] = "words",
    tokenizer: Any | None = None,
) -> float:
    """Return ``len(summary) / len(source)`` under the chosen unit.

    Returns ``0.0`` when the source is empty (defensive; the validator
    catches empty inputs separately).
    """
    if mode == "tokens":
        src_len = count_tokens(source, tokenizer)
        sum_len = count_tokens(summary, tokenizer)
    else:
        src_len = count_words_vi(source)
        sum_len = count_words_vi(summary)

    if src_len == 0:
        return 0.0
    return sum_len / src_len


def length_compliance(
    summary: str,
    source: str,
    lo: float = 0.20,
    hi: float = 0.25,
    **kwargs: Any,
) -> dict:
    """Check the 20–25% rule.

    ``lo`` and ``hi`` are inclusive bounds. ``**kwargs`` is forwarded
    to :func:`length_ratio` so callers can pass ``mode="tokens"`` and/or
    a ``tokenizer=`` without this wrapper needing to enumerate them.
    """
    ratio = length_ratio(summary, source, **kwargs)
    mode = kwargs.get("mode", "words")
    return {
        "ratio": ratio,
        "compliant": lo <= ratio <= hi,
        "lo": lo,
        "hi": hi,
        "mode": mode,
    }
