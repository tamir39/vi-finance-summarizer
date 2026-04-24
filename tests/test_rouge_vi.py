"""Tests for Vietnamese-aware ROUGE."""

from __future__ import annotations

import pytest

pytest.importorskip("underthesea")
pytest.importorskip("rouge_score")

from vifs.eval.rouge_vi import rouge_vi, tokenize_vi  # noqa: E402


VN_PREDS = [
    "Ngân hàng Nhà nước tăng lãi suất điều hành thêm 0,5 điểm phần trăm.",
    "Thị trường chứng khoán giảm điểm phiên cuối tuần.",
]
VN_REFS = [
    "Ngân hàng Nhà nước đã tăng lãi suất điều hành 0,5 điểm phần trăm.",
    "Chứng khoán giảm điểm trong phiên cuối tuần.",
]


def test_tokenize_vi_lowercases_and_drops_blanks() -> None:
    toks = tokenize_vi("  Ngân hàng Nhà nước  ")
    assert toks, "expected at least one token"
    assert all(t == t.lower() for t in toks)
    assert all(t.strip() for t in toks)


def test_tokenize_vi_handles_empty() -> None:
    assert tokenize_vi("") == []


def test_rouge_vi_structure_and_range() -> None:
    result = rouge_vi(VN_PREDS, VN_REFS)
    assert set(result.keys()) == {"rouge1", "rouge2", "rougeL"}
    for k, v in result.items():
        assert isinstance(v, float), f"{k} not float"
        assert 0.0 <= v <= 1.0, f"{k}={v} out of [0,1]"


def test_rouge_vi_identical_is_perfect() -> None:
    result = rouge_vi(VN_REFS, VN_REFS)
    assert result["rouge1"] == pytest.approx(1.0)
    assert result["rougeL"] == pytest.approx(1.0)


def test_rouge_vi_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        rouge_vi(["a"], ["a", "b"])


def test_rouge_vi_empty_inputs() -> None:
    result = rouge_vi([], [])
    assert result == {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
