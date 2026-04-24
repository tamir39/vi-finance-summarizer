"""LLM-as-judge scaffolding: rubric schema and prompt builder (no API call yet).

This module is build-only: it defines the JSON schema the judge must return
(via pydantic) and a Vietnamese-language prompt that includes the rubric,
source document, and candidate summary. Wiring to an actual model provider
is intentionally deferred.
"""

# TODO(vifs): wire API call (OpenAI / Gemini / Anthropic) when keys provisioned

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class JudgeRubric(BaseModel):
    """Structured judge output: four 1-5 scores plus a free-form rationale."""

    factual_score: int = Field(..., description="Tính chính xác về mặt sự kiện (1-5).")
    number_faithful_score: int = Field(
        ..., description="Mức độ trung thực của con số so với nguồn (1-5)."
    )
    fluent_score: int = Field(..., description="Độ trôi chảy, ngữ pháp tiếng Việt (1-5).")
    concise_score: int = Field(..., description="Mức độ súc tích, không lan man (1-5).")
    rationale: str = Field(..., description="Giải thích ngắn gọn cho điểm số.")

    @field_validator(
        "factual_score",
        "number_faithful_score",
        "fluent_score",
        "concise_score",
    )
    @classmethod
    def _in_range(cls, v: int) -> int:
        if not (1 <= v <= 5):
            raise ValueError(f"score must be in [1, 5], got {v}")
        return v


_RUBRIC_VI = """\
Thang điểm (1 = rất kém, 5 = xuất sắc):
- factual_score: Bản tóm tắt có trung thành với sự kiện trong nguồn không?
- number_faithful_score: Các con số (giá, %, ngày, số liệu tài chính) có khớp với nguồn không?
- fluent_score: Tiếng Việt có tự nhiên, đúng ngữ pháp, đúng thuật ngữ tài chính không?
- concise_score: Có súc tích, không lặp lại, không lan man không?
- rationale: Một đoạn ngắn (1-3 câu) giải thích điểm số.
"""


def build_judge_prompt(source: str, summary: str) -> str:
    """Build a Vietnamese judge prompt asking for JudgeRubric-shaped JSON."""
    return (
        "Bạn là giám khảo đánh giá tóm tắt tin tức tài chính tiếng Việt.\n"
        "Hãy chấm điểm bản tóm tắt dưới đây dựa trên văn bản nguồn theo thang "
        "điểm sau.\n\n"
        f"{_RUBRIC_VI}\n"
        "=== VĂN BẢN NGUỒN ===\n"
        f"{source}\n"
        "=== HẾT VĂN BẢN NGUỒN ===\n\n"
        "=== BẢN TÓM TẮT CẦN CHẤM ===\n"
        f"{summary}\n"
        "=== HẾT BẢN TÓM TẮT ===\n\n"
        "Chỉ trả lời bằng một đối tượng JSON hợp lệ theo đúng schema sau, "
        "không kèm theo bất kỳ văn bản nào khác:\n"
        "{\n"
        '  "factual_score": <int 1-5>,\n'
        '  "number_faithful_score": <int 1-5>,\n'
        '  "fluent_score": <int 1-5>,\n'
        '  "concise_score": <int 1-5>,\n'
        '  "rationale": "<chuỗi tiếng Việt ngắn>"\n'
        "}\n"
    )
