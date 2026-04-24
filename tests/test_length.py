"""Tests for vifs.eval.length."""

from __future__ import annotations

from vifs.eval.length import (
    count_tokens,
    count_words_vi,
    length_compliance,
    length_ratio,
)


# Simple numeric tokens: underthesea keeps bare integers as separate
# tokens, so these fixtures have predictable word counts regardless of
# segmentation quirks.
_SOURCE_20 = " ".join(str(i) for i in range(1, 21))  # 20 tokens
_SUM_4 = " ".join(str(i) for i in range(1, 5))       # 4 tokens -> 0.20
_SUM_5 = " ".join(str(i) for i in range(1, 6))       # 5 tokens -> 0.25
_SUM_3 = " ".join(str(i) for i in range(1, 4))       # 3 tokens -> 0.15
_SUM_6 = " ".join(str(i) for i in range(1, 7))       # 6 tokens -> 0.30


def test_count_words_vi_empty():
    assert count_words_vi("") == 0
    assert count_words_vi("   ") == 0


def test_count_words_vi_basic_vietnamese():
    # "Công ty báo lãi" -> at least 3 tokens after underthesea
    # segmentation (could fuse "công_ty"). Just assert > 0 and sane.
    n = count_words_vi("Công ty báo lãi quý 1.")
    assert n >= 3


def test_length_ratio_exact_boundaries():
    assert length_ratio(_SUM_4, _SOURCE_20) == 0.20
    assert length_ratio(_SUM_5, _SOURCE_20) == 0.25


def test_length_compliance_at_lower_bound():
    r = length_compliance(_SUM_4, _SOURCE_20)
    assert r["compliant"] is True
    assert r["ratio"] == 0.20
    assert r["mode"] == "words"


def test_length_compliance_at_upper_bound():
    r = length_compliance(_SUM_5, _SOURCE_20)
    assert r["compliant"] is True
    assert r["ratio"] == 0.25


def test_length_compliance_below_lower():
    r = length_compliance(_SUM_3, _SOURCE_20)
    assert r["compliant"] is False
    assert r["ratio"] < 0.20


def test_length_compliance_above_upper():
    r = length_compliance(_SUM_6, _SOURCE_20)
    assert r["compliant"] is False
    assert r["ratio"] > 0.25


def test_length_ratio_empty_source():
    assert length_ratio("anything", "") == 0.0


def test_count_tokens_fallback_to_words_when_no_tokenizer():
    text = "Công ty báo lãi quý 1."
    assert count_tokens(text) == count_words_vi(text)


def test_count_tokens_with_tokenizer_object():
    class Dummy:
        def tokenize(self, s: str) -> list[str]:
            return s.split()

    assert count_tokens("a b c d", tokenizer=Dummy()) == 4
