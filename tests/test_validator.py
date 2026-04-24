"""Tests for vifs.eval.validator."""

from __future__ import annotations

from vifs.eval.length import count_words_vi
from vifs.eval.validator import ValidatorReport, validate_pair


# A Vietnamese-shaped source with a single number; length deliberately
# padded so the 4-word summary below lands inside the 20–25% band.
_SOURCE = (
    "Công ty A vừa công bố báo cáo tài chính quý 1 năm nay, "
    "ghi nhận lợi nhuận sau thuế đạt 2 tỷ đồng, "
    "tăng mạnh so với cùng kỳ năm trước."
)


def _make_summary_in_band(source: str, with_number: str = "2 tỷ") -> str:
    """Build a summary whose word count is 20–25% of source."""
    src_n = count_words_vi(source)
    target = max(1, round(src_n * 0.22))
    filler = ["công", "ty", "A", "lãi", with_number, "quý", "một", "tăng", "mạnh", "nay"]
    # Join enough filler words to reach ``target``.
    words: list[str] = []
    i = 0
    while count_words_vi(" ".join(words)) < target:
        words.append(filler[i % len(filler)])
        i += 1
        if i > 200:  # pragma: no cover — defensive
            break
    return " ".join(words)


def test_validator_returns_report_type():
    report = validate_pair(_SOURCE, _make_summary_in_band(_SOURCE))
    assert isinstance(report, ValidatorReport)


def test_validator_passes_good_pair():
    summary = _make_summary_in_band(_SOURCE, with_number="2 tỷ")
    report = validate_pair(_SOURCE, summary)
    assert report.number_accuracy["score"] == 1.0
    assert report.length["compliant"] is True
    assert report.ok is True


def test_validator_flags_hallucinated_number():
    # Summary invents "3 tỷ" which is not in source.
    summary = _make_summary_in_band(_SOURCE, with_number="3 tỷ")
    report = validate_pair(_SOURCE, summary)
    assert report.number_accuracy["score"] < 1.0
    assert "3000000000" in report.number_accuracy["hallucinated"]
    assert report.ok is False


def test_validator_flags_bad_length():
    # A summary that is too short to be 20–25% of source but is
    # otherwise faithful (contains only numbers that exist in source,
    # or no numbers at all).
    summary = "Công ty lãi."
    report = validate_pair(_SOURCE, summary)
    assert report.length["compliant"] is False
    assert report.ok is False


def test_validator_flags_identical_pair():
    report = validate_pair(_SOURCE, _SOURCE)
    assert any("identical" in n for n in report.notes)
    assert report.ok is False


def test_validator_flags_empty_source():
    report = validate_pair("", "abc")
    assert any("source" in n and "empty" in n for n in report.notes)
    assert report.ok is False


def test_validator_flags_empty_summary():
    report = validate_pair(_SOURCE, "")
    assert any("summary" in n and "empty" in n for n in report.notes)
    assert report.ok is False


def test_validator_non_strict_only_checks_shape():
    # A pair that fails number fidelity but is shape-OK should still
    # have ``ok=True`` in non-strict mode.
    summary = _make_summary_in_band(_SOURCE, with_number="3 tỷ")
    report = validate_pair(_SOURCE, summary, strict=False)
    assert report.ok is True
    assert report.number_accuracy["score"] < 1.0
