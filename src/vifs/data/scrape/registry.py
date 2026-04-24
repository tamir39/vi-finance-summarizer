"""Registry of available scrapers, keyed by short source name."""

from __future__ import annotations

from .base import BaseScraper
from .cafef import CafefScraper
from .vietstock import VietstockScraper
from .vneconomy import VnEconomyScraper

SCRAPERS: dict[str, type[BaseScraper]] = {
    "cafef": CafefScraper,
    "vneconomy": VnEconomyScraper,
    "vietstock": VietstockScraper,
}


def get_scraper(name: str) -> BaseScraper:
    """Instantiate and return the scraper registered under ``name``.

    Raises :class:`KeyError` with a message listing the known sources when
    the name is not registered.
    """
    try:
        cls = SCRAPERS[name]
    except KeyError as exc:
        available = ", ".join(sorted(SCRAPERS))
        raise KeyError(
            f"Unknown scraper source: {name!r}. Available: {available}"
        ) from exc
    return cls()
