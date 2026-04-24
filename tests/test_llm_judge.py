"""Tests for LLM-as-judge rubric schema and prompt builder."""

from __future__ import annotations

import pytest

pytest.importorskip("pydantic")

from pydantic import ValidationError  # noqa: E402

from vifs.eval.llm_judge import JudgeRubric, build_judge_prompt  # noqa: E402


SOURCE = "Ngân hàng Nhà nước công bố tăng lãi suất điều hành thêm 0,5%."
SUMMARY = "NHNN tăng lãi suất 0,5 điểm phần trăm."


def test_prompt_contains_source_and_summary() -> None:
    prompt = build_judge_prompt(SOURCE, SUMMARY)
    assert SOURCE in prompt
    assert SUMMARY in prompt


def test_prompt_mentions_all_rubric_fields() -> None:
    prompt = build_judge_prompt(SOURCE, SUMMARY)
    for field in (
        "factual_score",
        "number_faithful_score",
        "fluent_score",
        "concise_score",
        "rationale",
    ):
        assert field in prompt, f"prompt missing rubric field {field}"


def test_judge_rubric_accepts_valid_scores() -> None:
    r = JudgeRubric(
        factual_score=5,
        number_faithful_score=4,
        fluent_score=3,
        concise_score=2,
        rationale="Tóm tắt hợp lý, có một vài thiếu sót nhỏ.",
    )
    assert r.factual_score == 5
    assert r.concise_score == 2


@pytest.mark.parametrize("bad_value", [0, 6, -1, 100])
def test_judge_rubric_rejects_out_of_range(bad_value: int) -> None:
    with pytest.raises(ValidationError):
        JudgeRubric(
            factual_score=bad_value,
            number_faithful_score=3,
            fluent_score=3,
            concise_score=3,
            rationale="x",
        )


def test_judge_rubric_rejects_zero_on_any_field() -> None:
    for field in (
        "factual_score",
        "number_faithful_score",
        "fluent_score",
        "concise_score",
    ):
        kwargs = {
            "factual_score": 3,
            "number_faithful_score": 3,
            "fluent_score": 3,
            "concise_score": 3,
            "rationale": "x",
        }
        kwargs[field] = 0
        with pytest.raises(ValidationError):
            JudgeRubric(**kwargs)
