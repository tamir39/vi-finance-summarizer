"""Unit tests for the scraper base layer.

These tests deliberately avoid the network: all HTTP traffic is served by
``httpx.MockTransport``.
"""

from __future__ import annotations

import httpx
import pytest

from vifs.data.scrape.base import Article, BaseScraper, sha256
from vifs.data.scrape.registry import get_scraper


# ---------------------------------------------------------------------------
# fetch_html retry behavior
# ---------------------------------------------------------------------------
class _NoDelayScraper(BaseScraper):
    """Concrete scraper used purely to exercise ``BaseScraper`` plumbing."""

    source_name = "test"
    # Keep the test fast: zero sleep between fetches.
    request_delay_seconds = 0.0

    # Selectors used by the parse_article fixture below.
    title_selector = "h1"
    sapo_selector = "p.sapo"
    body_selector = "div.body"

    def list_article_urls(self, limit: int) -> list[str]:  # pragma: no cover
        return []

    def parse_article(self, html: str, url: str) -> Article:
        from selectolax.parser import HTMLParser

        tree = HTMLParser(html)

        def _text(sel: str) -> str:
            node = tree.css_first(sel)
            return node.text(strip=True) if node else ""

        return Article(
            url=url,
            title=_text(self.title_selector),
            pub_date=None,
            sapo=_text(self.sapo_selector),
            body=_text(self.body_selector),
            source=self.source_name,
            raw_html_sha=sha256(html),
        )


def test_fetch_html_retries_on_500_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, text="<html>ok</html>")

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    scraper = _NoDelayScraper(client=client)

    html = scraper.fetch_html("https://example.test/article")

    assert html == "<html>ok</html>"
    assert calls["n"] == 3  # two 500s + one success


def test_fetch_html_gives_up_after_repeated_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    scraper = _NoDelayScraper(client=client)

    with pytest.raises(httpx.HTTPError):
        scraper.fetch_html("https://example.test/always-500")


# ---------------------------------------------------------------------------
# parse_article on a tiny hand-written fixture
# ---------------------------------------------------------------------------
_FIXTURE_HTML = """
<html>
  <head><title>ignored</title></head>
  <body>
    <h1>Giá vàng tăng mạnh phiên cuối tuần</h1>
    <p class="sapo">Giá vàng miếng SJC tăng 500.000 đồng/lượng trong phiên hôm nay.</p>
    <div class="body">
      Thị trường vàng trong nước ghi nhận mức tăng đáng kể sau khi giá vàng
      thế giới vượt mốc 2.400 USD/ounce. Các chuyên gia cho rằng...
    </div>
  </body>
</html>
"""


def test_parse_article_extracts_fields_from_fixture() -> None:
    scraper = _NoDelayScraper(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))

    article = scraper.parse_article(_FIXTURE_HTML, "https://example.test/x")

    assert article.url == "https://example.test/x"
    assert article.title == "Giá vàng tăng mạnh phiên cuối tuần"
    assert "SJC" in article.sapo
    assert "2.400 USD/ounce" in article.body
    assert article.source == "test"
    assert article.pub_date is None
    assert article.raw_html_sha == sha256(_FIXTURE_HTML)
    # sha should be the canonical 64-char hex digest.
    assert len(article.raw_html_sha) == 64


def test_parse_article_missing_fields_become_empty_strings() -> None:
    scraper = _NoDelayScraper(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))

    article = scraper.parse_article("<html><body></body></html>", "https://example.test/y")

    assert article.title == ""
    assert article.sapo == ""
    assert article.body == ""


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
def test_get_scraper_unknown_name_raises_with_helpful_message() -> None:
    with pytest.raises(KeyError) as excinfo:
        get_scraper("bogus")

    msg = str(excinfo.value)
    # Available names should be mentioned to help the caller.
    assert "cafef" in msg
    assert "vneconomy" in msg
    assert "vietstock" in msg


# ---------------------------------------------------------------------------
# Article round-trip
# ---------------------------------------------------------------------------
def test_article_round_trips_through_json() -> None:
    original = Article(
        url="https://example.test/a",
        title="Tiêu đề",
        pub_date="2025-01-02",
        sapo="Sapo ngắn",
        body="Nội dung bài viết.",
        source="cafef",
        raw_html_sha=sha256("<html/>"),
    )

    restored = Article.model_validate_json(original.model_dump_json())

    assert restored == original
