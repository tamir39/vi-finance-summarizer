"""Tests for vifs.eval.numbers."""

from __future__ import annotations

from vifs.eval.numbers import extract_numbers, number_accuracy


# ---------------------------------------------------------------------------
# extract_numbers
# ---------------------------------------------------------------------------

def test_dot_thousands_separator():
    assert "1000000" in extract_numbers("Doanh thu 1.000.000 đồng")


def test_comma_thousands_separator():
    assert "1000000" in extract_numbers("Doanh thu 1,000,000 đồng")


def test_bare_integer():
    assert "1000000" in extract_numbers("Doanh thu 1000000 đồng")


def test_percent_comma_decimal():
    assert extract_numbers("Lãi suất tăng 1,5%") == {"1.5%"}


def test_percent_with_space_and_dot():
    assert extract_numbers("Lãi suất tăng 1.5 %") == {"1.5%"}


def test_percent_with_space_and_comma():
    assert extract_numbers("Lãi suất tăng 1,5 %") == {"1.5%"}


def test_magnitude_ty():
    assert extract_numbers("Lợi nhuận 2 tỷ đồng") == {"2000000000"}


def test_magnitude_trieu():
    assert extract_numbers("Doanh thu 500 triệu đồng") == {"500000000"}


def test_magnitude_nghin_ty_with_decimal():
    assert extract_numbers("Vốn hóa 1,2 nghìn tỷ đồng") == {"1200000000000"}


def test_magnitude_with_thousands_sep_body():
    # "2.000 tỷ" should become 2000 * 10^9 = 2_000_000_000_000.
    nums = extract_numbers("Dự án trị giá 2.000 tỷ đồng")
    assert nums == {"2000000000000"}


def test_date_slash():
    assert extract_numbers("Họp ngày 05/03/2024") == {"2024-03-05"}


def test_date_dash():
    assert extract_numbers("Họp ngày 5-3-2024") == {"2024-03-05"}


def test_dates_same_canonical():
    nums = extract_numbers("So sánh 05/03/2024 với 5-3-2024")
    assert nums == {"2024-03-05"}


def test_tickers_excluded():
    # VN-Index and tickers carry no digits, should yield nothing.
    assert extract_numbers("VN-Index, HOSE: VNM và VCB không phải là số") == set()


def test_ticker_next_to_number_does_not_contaminate():
    # "VNM" must not appear in output; the "2" should.
    nums = extract_numbers("VNM tăng 2 phiên")
    assert "2" in nums
    assert all(not c.isalpha() for n in nums for c in n if c not in "-.%")


# ---------------------------------------------------------------------------
# number_accuracy
# ---------------------------------------------------------------------------

def test_number_accuracy_perfect():
    src = "Công ty báo lãi 2 tỷ trong quý 1/2024."
    sm = "Công ty lãi 2 tỷ quý 1."
    r = number_accuracy(sm, src)
    assert r["score"] == 1.0
    assert r["hallucinated"] == []


def test_number_accuracy_hallucination_drops_score():
    src = "Công ty báo lãi 2 tỷ đồng."
    sm = "Công ty báo lãi 3 tỷ đồng."
    r = number_accuracy(sm, src)
    assert r["score"] < 1.0
    assert "3000000000" in r["hallucinated"]


def test_number_accuracy_empty_summary_numbers_is_one():
    src = "Công ty báo lãi 2 tỷ đồng."
    sm = "Công ty kinh doanh tốt."
    r = number_accuracy(sm, src)
    assert r["score"] == 1.0
    assert r["summary_numbers"] == []
    assert "2000000000" in r["missing"]


def test_number_accuracy_missing_does_not_reduce_score():
    src = "Công ty lãi 2 tỷ, doanh thu 10 tỷ."
    sm = "Công ty lãi 2 tỷ."
    r = number_accuracy(sm, src)
    assert r["score"] == 1.0
    assert "10000000000" in r["missing"]
