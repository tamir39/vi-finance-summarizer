"""Tests for Vietnamese-aware BLEU and METEOR wrappers."""

from __future__ import annotations

import pytest

pytest.importorskip("underthesea")
pytest.importorskip("sacrebleu")


def pytest_configure(config: pytest.Config) -> None:  # pragma: no cover
    config.addinivalue_line("markers", "slow: mark test as slow (model/wordnet download)")


VN_PREDS = [
    "Ngân hàng Nhà nước tăng lãi suất điều hành thêm 0,5 điểm phần trăm.",
    "Thị trường chứng khoán giảm điểm phiên cuối tuần.",
]
VN_REFS = [
    "Ngân hàng Nhà nước đã tăng lãi suất điều hành 0,5 điểm phần trăm.",
    "Chứng khoán giảm điểm trong phiên cuối tuần.",
]


def test_bleu_vi_range() -> None:
    from vifs.eval.bleu_meteor import bleu_vi

    score = bleu_vi(VN_PREDS, VN_REFS)
    assert isinstance(score, float)
    assert 0.0 <= score <= 100.0


def test_bleu_vi_identical_high() -> None:
    from vifs.eval.bleu_meteor import bleu_vi

    score = bleu_vi(VN_REFS, VN_REFS)
    # Perfect match should be near 100.
    assert score > 90.0


def test_bleu_vi_length_mismatch_raises() -> None:
    from vifs.eval.bleu_meteor import bleu_vi

    with pytest.raises(ValueError):
        bleu_vi(["a"], ["a", "b"])


def test_bleu_vi_empty() -> None:
    from vifs.eval.bleu_meteor import bleu_vi

    assert bleu_vi([], []) == 0.0


@pytest.mark.slow
def test_meteor_vi_range() -> None:
    pytest.importorskip("evaluate")
    pytest.importorskip("nltk")
    from vifs.eval.bleu_meteor import meteor_vi

    score = meteor_vi(VN_PREDS, VN_REFS)
    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
