"""Base types and helpers for the vifs article scrapers.

Respectful fetch policy
-----------------------
The scrapers in this package follow a conservative, auditable fetch policy
because they target public Vietnamese finance news sites (CafeF, VnEconomy,
Vietstock) for dataset construction:

* Identify-self User-Agent. ``BaseScraper.default_headers`` carries a project
  string (``vifs-scraper/0.1 ...``) so site operators can trace traffic and
  contact us if we are being rude.
* Rate limit. ``request_delay_seconds`` defaults to 1.0s, i.e. at most one
  request per second per scraper instance. Override per subclass only
  downwards in aggressiveness (higher delay), never upwards.
* No JS rendering. We use ``httpx`` + ``selectolax`` only. Pages that require
  a headless browser are considered out of scope; the caller should pick
  different URLs rather than escalating to Playwright here.
* robots.txt is the caller's responsibility. This module intentionally does
  NOT parse or enforce robots.txt. The dataset-building script (or a human)
  is expected to confirm each source's crawl policy before running at scale.
* Retries. Transient HTTP errors are retried with exponential backoff via
  ``tenacity``; we do NOT retry on 4xx semantic errors that indicate we are
  asking for the wrong thing.
"""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod

import httpx
from pydantic import BaseModel
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


def sha256(s: str) -> str:
    """Return the hex SHA-256 digest of ``s`` (UTF-8 encoded)."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


class Article(BaseModel):
    """A single scraped article in canonical vifs form.

    ``pub_date`` is an ISO ``YYYY-MM-DD`` string when the source date was
    parseable, otherwise ``None``. Missing textual fields are represented as
    the empty string, not ``None`` — downstream validators decide whether an
    empty field disqualifies the record.
    """

    url: str
    title: str
    pub_date: str | None
    sapo: str
    body: str
    source: str
    raw_html_sha: str


class BaseScraper(ABC):
    """Abstract base for per-site scrapers.

    Subclasses set :attr:`source_name` and implement
    :meth:`list_article_urls` and :meth:`parse_article`. They should also
    expose CSS selectors as class attributes so that re-tuning for site
    layout changes does not require code edits inside methods.
    """

    source_name: str = ""

    #: Identify-self User-Agent. The contact placeholder should be updated
    #: before any live crawl so site operators can reach the project.
    default_headers: dict[str, str] = {
        "User-Agent": (
            "vifs-scraper/0.1 (+https://github.com/<redacted>) "
            "contact:<you>"
        ),
        "Accept": "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "vi,en;q=0.8",
    }

    #: Minimum delay between successful fetches, in seconds. >= 1.0s.
    request_delay_seconds: float = 1.0

    def __init__(self, client: httpx.Client | None = None) -> None:
        # Tests inject a client backed by httpx.MockTransport; production
        # callers can pass a configured client or let us build a default one.
        self._client = client or httpx.Client(
            headers=self.default_headers, timeout=20.0
        )

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------
    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type(httpx.HTTPError),
        reraise=True,
    )
    def fetch_html(self, url: str) -> str:
        """Fetch ``url`` and return its HTML body as a string.

        Retries up to 4 attempts with exponential backoff on any
        ``httpx.HTTPError``. Sleeps ``request_delay_seconds`` after each
        successful fetch so the caller does not need to throttle manually.
        """
        response = self._client.get(url, headers=self.default_headers)
        response.raise_for_status()
        html = response.text
        time.sleep(self.request_delay_seconds)
        return html

    # ------------------------------------------------------------------
    # Abstract site-specific hooks
    # ------------------------------------------------------------------
    @abstractmethod
    def list_article_urls(self, limit: int) -> list[str]:
        """Return up to ``limit`` candidate article URLs from listing pages."""

    @abstractmethod
    def parse_article(self, html: str, url: str) -> Article:
        """Parse a single article page into an :class:`Article`."""
