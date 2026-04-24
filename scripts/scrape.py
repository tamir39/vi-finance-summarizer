"""CLI entry point for running a single-source scrape pass.

Usage (from repo root)::

    python scripts/scrape.py --source cafef --limit 500 \
        --output data/raw/cafef.jsonl

Writes one JSON-serialized :class:`vifs.data.scrape.base.Article` per line.
Articles with an empty ``body`` are skipped; the count of skipped records is
printed on stderr at the end of the run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

from vifs.data.scrape.registry import SCRAPERS, get_scraper


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a vifs article scrape.")
    parser.add_argument(
        "--source",
        required=True,
        choices=sorted(SCRAPERS),
        help="Which site scraper to run.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help="Maximum number of articles to fetch (default: 500).",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to a .jsonl file to write articles into.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    scraper = get_scraper(args.source)
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    urls = scraper.list_article_urls(args.limit)

    kept = 0
    skipped = 0
    with output_path.open("w", encoding="utf-8") as fh:
        for url in tqdm(urls, desc=f"scrape:{args.source}"):
            try:
                html = scraper.fetch_html(url)
                article = scraper.parse_article(html, url)
            except Exception as exc:  # noqa: BLE001 — best-effort per-URL
                print(f"[warn] {url}: {exc}", file=sys.stderr)
                skipped += 1
                continue
            if not article.body:
                skipped += 1
                continue
            fh.write(article.model_dump_json() + "\n")
            kept += 1

    print(
        f"done source={args.source} kept={kept} skipped={skipped} "
        f"output={output_path}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
