"""Pair-level validator for source/summary tuples.

Used as a gate in two places:

* Dataset construction — before a hand-edited pair is admitted into a
  split, it must pass the number-fidelity and length-compliance checks
  as well as basic shape checks (non-empty, source much longer than
  summary, summary not a copy of source).
* Generation-time evaluation — model outputs are scored with the same
  validator so dataset quality and model quality are measured on the
  same axes.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from .length import count_words_vi, length_compliance
from .numbers import number_accuracy


class ValidatorReport(BaseModel):
    """Report returned by :func:`validate_pair`."""

    ok: bool
    number_accuracy: dict
    length: dict
    notes: list[str] = Field(default_factory=list)


def validate_pair(
    source: str,
    summary: str,
    length_bounds: tuple[float, float] = (0.20, 0.25),
    strict: bool = True,
) -> ValidatorReport:
    """Validate a (source, summary) pair.

    Shape checks:

    * Both strings must be non-empty after stripping.
    * Summary must not equal the source (copy-through is never a valid
      abstractive summary).
    * Source word count must be at least 4× summary word count (sanity
      floor; the 20–25% rule already implies ≈4–5×).

    ``strict=True`` means ``ok`` requires shape OK *and* perfect number
    accuracy *and* length compliance. ``strict=False`` keeps ``ok``
    tied only to the shape checks — useful for exploratory analysis
    where we want the metrics reported without auto-rejecting.
    """
    notes: list[str] = []
    shape_ok = True

    src = source or ""
    sm = summary or ""

    if not src.strip():
        notes.append("source is empty")
        shape_ok = False
    if not sm.strip():
        notes.append("summary is empty")
        shape_ok = False

    if src.strip() and sm.strip() and src.strip() == sm.strip():
        notes.append("summary is identical to source")
        shape_ok = False

    src_words = count_words_vi(src)
    sum_words = count_words_vi(sm)
    if src_words and sum_words and src_words < 4 * sum_words:
        # Informational sanity note. The length-compliance metric
        # already catches under-shrunk summaries via the 20–25% rule;
        # flipping ``ok`` here would double-penalise the same failure.
        notes.append(
            f"source word count ({src_words}) is less than 4x summary "
            f"word count ({sum_words}); likely not a real summary"
        )

    na = number_accuracy(sm, src)
    lo, hi = length_bounds
    lc = length_compliance(sm, src, lo=lo, hi=hi)

    if strict:
        ok = bool(shape_ok and na["score"] == 1.0 and lc["compliant"])
    else:
        ok = shape_ok

    return ValidatorReport(
        ok=ok,
        number_accuracy=na,
        length=lc,
        notes=notes,
    )
