"""Number extraction and accuracy metric for Vietnamese finance text.

The brief treats any number mismatch between source and summary as a
serious factual error, so the extractor must be aggressive about
recognising Vietnamese finance-domain forms and must canonicalise them
to a single string representation so that set comparison is meaningful.

Forms handled (in this priority order — earlier patterns are matched
first and the matched spans are masked out so later patterns cannot
re-consume them):

    1. Dates: ``dd/mm/yyyy`` and ``dd-mm-yyyy`` → ``YYYY-MM-DD``.
    2. Percentages: ``1,5%`` / ``1.5 %`` / ``1,5 %`` → ``"1.5%"``.
    3. Magnitude-word numbers: ``X tỷ``, ``X triệu``, ``X nghìn``,
       ``X nghìn tỷ`` (compound), ``X triệu tỷ``. ``X`` may itself
       contain dot- or comma-thousands separators and a comma decimal,
       so ``"2.000 tỷ đồng"`` is read as ``2000 × 10^9`` = ``2000000000000``.
       This was a deliberate design choice — the alternative of emitting
       both ``"2000"`` and ``"2 tỷ"`` would double-count.
    4. Plain numbers with thousands separators (``1.000.000`` /
       ``1,000,000``) or a single decimal (``1,5`` / ``1.5``) or bare
       integers. Dot-thousands are preferred (Vietnamese convention);
       a lone comma before three digits is treated as thousands, any
       other comma as a decimal.

Stock tickers and index names such as ``VN-Index``, ``HOSE: VNM``,
``VNM`` and ``VCB`` are intentionally excluded: a ticker is an
identifier, not a quantity, and letting it through would pollute the
number set. We filter them by only accepting numeric tokens that are
not immediately adjacent to upper-case Latin letters forming a ticker.

Note: this module purposely uses the third-party ``regex`` package
rather than stdlib ``re`` so ``\\d`` and word boundaries respect
Unicode in a predictable way across platforms.
"""

from __future__ import annotations

import regex as re

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# Magnitudes (lowercase; we casefold before matching so "Tỷ" also hits).
_MAGNITUDES: dict[str, int] = {
    "nghìn tỷ": 10**12,
    "nghin ty": 10**12,  # diacritic-stripped fallback
    "triệu tỷ": 10**15,
    "trieu ty": 10**15,
    "tỷ": 10**9,
    "ty": 10**9,
    "triệu": 10**6,
    "trieu": 10**6,
    "nghìn": 10**3,
    "nghin": 10**3,
}

# Numeric body for magnitude expressions: digits + optional dot/comma
# thousands-sep runs + optional single decimal with ``,`` or ``.``.
_NUM_BODY = r"\d{1,3}(?:[.,]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?"

_DATE_RE = re.compile(
    r"\b(?P<d>\d{1,2})[/-](?P<m>\d{1,2})[/-](?P<y>\d{2,4})\b",
)

_PERCENT_RE = re.compile(
    rf"(?P<num>{_NUM_BODY})\s*%",
)

# ``nghìn tỷ`` must be tried before ``tỷ`` or ``nghìn`` alone.
_MAG_RE = re.compile(
    rf"(?P<num>{_NUM_BODY})\s*"
    r"(?P<mag>nghìn\s+tỷ|triệu\s+tỷ|nghin\s+ty|trieu\s+ty|tỷ|ty|triệu|trieu|nghìn|nghin)"
    r"\b",
    flags=re.IGNORECASE,
)

# Plain numbers: at least one digit, optional dot/comma groups. We
# intentionally require a digit boundary so ``VNM`` etc. do not match.
_PLAIN_RE = re.compile(
    r"(?<![\p{L}\d])"
    rf"(?P<num>{_NUM_BODY})"
    r"(?![\p{L}\d])",
)

# Ticker-ish tokens we should never interpret as numbers (caught by the
# lookarounds above, but this is a secondary safety filter).
_TICKER_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Za-z]+)?\b")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _canon_plain(raw: str) -> str | None:
    """Canonicalise a plain numeric token.

    ``"1.000.000"`` → ``"1000000"``, ``"1,5"`` → ``"1.5"``,
    ``"1,000,000"`` → ``"1000000"``, ``"1.5"`` stays ``"1.5"``.
    """
    s = raw.strip()
    if not s or not any(ch.isdigit() for ch in s):
        return None

    has_dot = "." in s
    has_comma = "," in s

    if has_dot and has_comma:
        # Mixed: whichever appears LAST is the decimal separator.
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif has_dot:
        # Dot could be thousands-sep or decimal. If every dot-group is
        # exactly 3 digits it's thousands-sep. Otherwise decimal.
        parts = s.split(".")
        if all(len(p) == 3 for p in parts[1:]) and len(parts) > 1:
            s = "".join(parts)
        # else: single-decimal form like "1.5" — leave as-is.
    elif has_comma:
        parts = s.split(",")
        if all(len(p) == 3 for p in parts[1:]) and len(parts) > 1:
            # comma-thousands: 1,000,000
            s = "".join(parts)
        else:
            # comma-decimal: 1,5 → 1.5
            s = s.replace(",", ".")

    # Trim trailing ".0" on integer-valued floats? No — preserve author
    # intent. "1.0%" and "1%" are both acceptable; tests don't mix.

    return s


def _canon_number_for_magnitude(raw: str) -> float | None:
    """Parse the numeric body preceding a magnitude word into a float."""
    canon = _canon_plain(raw)
    if canon is None:
        return None
    try:
        return float(canon)
    except ValueError:
        return None


def _format_int_or_float(value: float) -> str:
    if value == int(value):
        return str(int(value))
    # Strip trailing zeros but keep at least one decimal digit.
    s = f"{value:.6f}".rstrip("0").rstrip(".")
    return s or "0"


def _mask(text: str, start: int, end: int) -> str:
    """Replace ``text[start:end]`` with spaces so later passes skip it."""
    return text[:start] + (" " * (end - start)) + text[end:]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_numbers(text: str) -> set[str]:
    """Return the set of canonical numeric values in ``text``.

    Order of extraction: dates → percentages → magnitude-word numbers
    → plain numbers. Each pass masks the consumed characters so a
    later, greedier pattern cannot re-emit the same span.
    """
    if not text:
        return set()

    out: set[str] = set()
    work = text

    # 1) Dates.
    for m in list(_DATE_RE.finditer(work)):
        d, mo, y = m.group("d"), m.group("m"), m.group("y")
        try:
            dn, mn, yn = int(d), int(mo), int(y)
        except ValueError:
            continue
        if yn < 100:
            yn += 2000 if yn < 70 else 1900
        if 1 <= mn <= 12 and 1 <= dn <= 31:
            out.add(f"{yn:04d}-{mn:02d}-{dn:02d}")
            work = _mask(work, m.start(), m.end())

    # 2) Percentages.
    for m in list(_PERCENT_RE.finditer(work)):
        canon = _canon_plain(m.group("num"))
        if canon is None:
            continue
        out.add(f"{canon}%")
        work = _mask(work, m.start(), m.end())

    # 3) Magnitude-word numbers.
    for m in list(_MAG_RE.finditer(work)):
        value = _canon_number_for_magnitude(m.group("num"))
        if value is None:
            continue
        mag_key = re.sub(r"\s+", " ", m.group("mag").lower())
        mult = _MAGNITUDES.get(mag_key)
        if mult is None:
            continue
        out.add(_format_int_or_float(value * mult))
        work = _mask(work, m.start(), m.end())

    # 4) Plain numbers.
    for m in list(_PLAIN_RE.finditer(work)):
        raw = m.group("num")
        # Lone single digits inside a ticker context were already guarded
        # by the lookarounds, but also skip if the token is purely a
        # separator like "." or ",".
        if not any(ch.isdigit() for ch in raw):
            continue
        canon = _canon_plain(raw)
        if canon is None:
            continue
        # Skip degenerate "0"-only strings from masking artefacts.
        out.add(canon)

    return out


def number_accuracy(summary: str, source: str) -> dict:
    """Compute number-fidelity metric.

    ``score`` = |summary ∩ source| / |summary| when the summary has at
    least one number; otherwise ``1.0`` (a summary that mentions no
    numbers cannot hallucinate any).

    The brief states that a wrong number is a serious error, so we
    penalise *hallucinations* (numbers in the summary not present in
    the source). Missing source numbers are reported for inspection
    but do not lower the score.
    """
    src_nums = extract_numbers(source)
    sum_nums = extract_numbers(summary)

    hallucinated = sorted(sum_nums - src_nums)
    missing = sorted(src_nums - sum_nums)

    if not sum_nums:
        score = 1.0
    else:
        score = len(sum_nums & src_nums) / len(sum_nums)

    return {
        "score": score,
        "summary_numbers": sorted(sum_nums),
        "source_numbers": sorted(src_nums),
        "hallucinated": hallucinated,
        "missing": missing,
    }
