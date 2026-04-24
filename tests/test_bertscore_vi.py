"""Tests for BERTScore wrapper (slow: requires model download)."""

from __future__ import annotations

import pytest


def pytest_configure(config: pytest.Config) -> None:  # pragma: no cover
    config.addinivalue_line("markers", "slow: mark test as slow (model download)")


VN_PREDS = [
    "Ngân hàng Nhà nước tăng lãi suất điều hành thêm 0,5 điểm phần trăm.",
    "Thị trường chứng khoán giảm điểm phiên cuối tuần.",
]
VN_REFS = [
    "Ngân hàng Nhà nước đã tăng lãi suất điều hành 0,5 điểm phần trăm.",
    "Chứng khoán giảm điểm trong phiên cuối tuần.",
]


@pytest.mark.slow
def test_bertscore_vi_structure() -> None:
    pytest.importorskip("bert_score")
    pytest.importorskip("torch")
    from vifs.eval.bertscore_vi import bertscore_vi

    result = bertscore_vi(VN_PREDS, VN_REFS)
    assert set(result.keys()) == {"precision", "recall", "f1"}
    for k, v in result.items():
        assert isinstance(v, float), f"{k} not float"
        assert -1.0 <= v <= 1.0, f"{k}={v} out of [-1, 1]"


def test_bertscore_vi_length_mismatch_raises() -> None:
    pytest.importorskip("bert_score")
    from vifs.eval.bertscore_vi import bertscore_vi

    with pytest.raises(ValueError):
        bertscore_vi(["a"], ["a", "b"])


def test_bertscore_vi_empty() -> None:
    pytest.importorskip("bert_score")
    from vifs.eval.bertscore_vi import bertscore_vi

    assert bertscore_vi([], []) == {"precision": 0.0, "recall": 0.0, "f1": 0.0}
