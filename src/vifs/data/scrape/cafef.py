"""CafeF (cafef.vn) scraper skeleton.

The CSS selectors below are plausible GUESSES based on typical CafeF
article layouts. They MUST be validated against live HTML during the
dataset-building pass before any splits are frozen.
"""

from __future__ import annotations

import re

from selectolax.parser import HTMLParser

from .base import Article, BaseScraper, sha256


class CafefScraper(BaseScraper):
    source_name = "cafef"

    # TODO(vifs): verify against live HTML during dataset-building
    listing_url_templates: list[str] = [
        "https://cafef.vn/thi-truong-chung-khoan.chn?page={page}",  # TODO(vifs): verify against live HTML during dataset-building
        "https://cafef.vn/tai-chinh-ngan-hang.chn?page={page}",  # TODO(vifs): verify against live HTML during dataset-building
    ]

    # TODO(vifs): verify against live HTML during dataset-building
    article_link_selector: str = "h3.title a"

    # TODO(vifs): verify against live HTML during dataset-building
    title_selector: str = "h1.title"
    # TODO(vifs): verify against live HTML during dataset-building
    sapo_selector: str = "h2.sapo"
    # TODO(vifs): verify against live HTML during dataset-building
    body_selector: str = "div.detail-content"
    # TODO(vifs): verify against live HTML during dataset-building
    pub_date_selector: str = "span.pdate"

    def list_article_urls(self, limit: int) -> list[str]:
        urls: list[str] = []
        page = 1
        seen: set[str] = set()
        while len(urls) < limit:
            any_added = False
            for template in self.listing_url_templates:
                html = self.fetch_html(template.format(page=page))
                tree = HTMLParser(html)
                for a in tree.css(self.article_link_selector):
                    href = a.attributes.get("href") or ""
                    if not href:
                        continue
                    if href.startswith("/"):
                        href = "https://cafef.vn" + href
                    if href in seen:
                        continue
                    seen.add(href)
                    urls.append(href)
                    any_added = True
                    if len(urls) >= limit:
                        break
                if len(urls) >= limit:
                    break
            if not any_added:
                break
            page += 1
        return urls[:limit]

    def parse_article(self, html: str, url: str) -> Article:
        tree = HTMLParser(html)

        def _text(selector: str) -> str:
            node = tree.css_first(selector)
            return node.text(strip=True) if node else ""

        title = _text(self.title_selector)
        sapo = _text(self.sapo_selector)
        body = _text(self.body_selector)
        pub_raw = _text(self.pub_date_selector)
        pub_date = _normalize_vn_date(pub_raw)

        return Article(
            url=url,
            title=title,
            pub_date=pub_date,
            sapo=sapo,
            body=body,
            source=self.source_name,
            raw_html_sha=sha256(html),
        )


_VN_DATE_RE = re.compile(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})")


def _normalize_vn_date(raw: str) -> str | None:
    """Return ``YYYY-MM-DD`` if ``raw`` contains a ``DD/MM/YYYY`` date."""
    if not raw:
        return None
    m = _VN_DATE_RE.search(raw)
    if not m:
        return None
    d, mo, y = m.groups()
    return f"{int(y):04d}-{int(mo):02d}-{int(d):02d}"
