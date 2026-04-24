# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

`vifs` (vi-finance-summarizer) is the final project for an undergraduate NLP course — **Đề tài 2**: Vietnamese abstractive summarization on a number-rich specialized domain. The team chose **finance/economy**. Authoritative brief: `Dự án cuối kỳ môn Nhập môn Xử lý ngôn ngữ tự nhiên.docx` at repo root.

## Hard constraints from the brief (grade-critical)

- Self-built dataset: ≥500 train pairs + ≥100 **hand-written** test pairs (no train overlap). Split 80/10/10.
- Every summary must preserve **100% of numerical values** from the source (money, dates, %, counts). One wrong number = serious error per the brief.
- Every summary must be **20–25%** of source length (words or tokens).
- Fine-tune **≥2** Vietnamese pretrained encoder-decoders (from: ViT5-base/large, BARTpho-word/syllable, mT5-base).
- Report must include a dedicated evaluation chapter covering ROUGE-1/2/L, BLEU, METEOR, BERTScore, LLM-as-judge, plus two custom metrics — **Number Accuracy** and **Length Compliance**.

These constraints drive architecture choices: the validator library (`src/vifs/eval/`) is built before training so the same number-fidelity and length checks gate both dataset construction and model outputs.

## Environment

Python is managed with **uv** (not pip/venv). Target: Python ≥3.11. Kaggle is the primary training environment (free T4/P100); Windows for local development.

```bash
uv sync                    # install all deps from pyproject.toml
uv sync --group dev        # include dev tools (pytest, ruff)
uv run python -m vifs...   # run anything in the project env
uv run pytest              # run tests
uv run ruff check .        # lint
```

Do **not** call `python`, `pip`, or `python -m venv` directly — they may not be on PATH, and the user has standardized on `uv`.

## Layout

```
src/vifs/
  data/      # scraping, pair construction, augmentation
  models/    # model wrappers, training loops
  eval/      # metrics (ROUGE/BLEU/METEOR/BERTScore/LLM-judge) + custom (numbers, length)
  utils/
scripts/     # CLI entry points (scrape_*, build_pairs, train, evaluate)
configs/     # per-experiment YAML (model, generation params, hyperparams)
notebooks/   # EDA, metric exploration, error analysis
data/{raw,processed,splits}/   # all gitignored; checkpoints/runs also gitignored
tests/
docs/        # brief, report drafts, slides
```

Import pattern: `from vifs.eval.numbers import ...` (src-layout, package name is `vifs`).

## Working notes

- Primary content language is Vietnamese. Use `underthesea` for word segmentation in both preprocessing and ROUGE computation (English-tokenized ROUGE on Vietnamese is misleading).
- Finance-domain numbers have specific forms: `1.000.000` (dot thousands sep), `1,5%` (comma decimal), `2 tỷ` / `500 triệu` (magnitude words), `VN-Index`, tickers, `dd/mm/yyyy`. The number extractor must handle these as a canonical set.
- Dataset-building workflow: LLM drafts → human edit (enforces number + length rules) → automated validator gate before a pair enters a split. The 100 test pairs are written by hand without LLM drafts.
- When adding a new metric or technique, wire it into `configs/*.yaml` rather than hardcoding — experiments need to be re-runnable for the report.
