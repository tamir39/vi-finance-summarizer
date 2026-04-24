# vi-finance-summarizer (`vifs`)

Vietnamese **abstractive summarization** for the finance / economy domain — final project for the Natural Language Processing course (**Đề tài 2**: summarization on a number-rich specialized domain).

The authoritative brief is `Dự án cuối kỳ môn Nhập môn Xử lý ngôn ngữ tự nhiên.docx` at the repo root.

## Goals

Fine-tune Vietnamese pretrained encoder-decoders on a self-built finance corpus and evaluate them with a metric suite that enforces two domain-critical properties: **numerical fidelity** and **length compliance**.

## Hard constraints from the brief

- **Self-built dataset**: ≥ 500 train pairs + ≥ 100 hand-written test pairs (no overlap with train). Split 80 / 10 / 10.
- **Numerical fidelity**: every summary must preserve 100 % of numerical values from the source — money, dates, percentages, counts. One wrong number is a serious error per the brief.
- **Length compliance**: every summary must be **20 – 25 %** of the source length (words / tokens).
- **Models**: fine-tune **≥ 2** Vietnamese pretrained encoder-decoders from ViT5-base/large, BARTpho-word/syllable, mT5-base.
- **Evaluation chapter** in the report: ROUGE-1/2/L, BLEU, METEOR, BERTScore, LLM-as-judge, plus two custom metrics — **Number Accuracy** and **Length Compliance**.

The evaluation library (`src/vifs/eval/`) is intentionally built before training so the same number-fidelity and length gates apply to both dataset construction and model outputs.

## Layout

```
src/vifs/
  data/      # scraping (CafeF, VnEconomy, Vietstock), pair construction, augmentation
  models/    # backbone wrappers, trainer, data collation, config loading
  eval/      # ROUGE / BLEU / METEOR / BERTScore / LLM-judge + numbers + length + aggregate
  utils/
scripts/     # CLI entry points: scrape.py, train.py, evaluate.py
configs/     # per-experiment YAML (vit5_base.yaml, bartpho_syllable.yaml, …)
notebooks/   # EDA, metric exploration, error analysis
data/{raw,processed,splits}/   # gitignored; checkpoints / runs also gitignored
tests/
docs/        # brief, report drafts, slides
```

Package import pattern (src-layout): `from vifs.eval.numbers import ...`.

## Environment

Python is managed with **[uv](https://docs.astral.sh/uv/)**. Target: Python ≥ 3.11. Training is run on Kaggle (free T4 / P100); Windows is used for local development.

```bash
uv sync                      # install all deps from pyproject.toml
uv sync --group dev          # include dev tools (pytest, ruff, ipykernel)
uv run python -m vifs...     # run anything in the project env
uv run pytest                # run tests
uv run ruff check .          # lint
```

Do **not** call `python`, `pip`, or `python -m venv` directly — the toolchain is standardized on `uv`.

## Workflow

1. **Scrape** candidate articles from Vietnamese finance outlets
   `uv run python scripts/scrape.py --source cafef|vneconomy|vietstock`
2. **Build pairs** — LLM drafts summaries → human edit (enforces number + length rules) → automated validator gate before a pair enters a split. The 100 test pairs are **written by hand** without LLM drafts.
3. **Train** a backbone via YAML config
   `uv run python scripts/train.py --config configs/vit5_base.yaml`
4. **Evaluate** checkpoints against the full metric suite
   `uv run python scripts/evaluate.py --config configs/vit5_base.yaml`

New metrics and techniques should be wired through `configs/*.yaml`, not hardcoded — the report requires experiments to be re-runnable.

## Domain notes

- Primary language is Vietnamese. Word segmentation uses **`underthesea`** in both preprocessing and ROUGE computation — English-tokenized ROUGE on Vietnamese is misleading.
- Vietnamese finance numbers have specific forms the extractor canonicalizes:
  `1.000.000` (dot thousands separator), `1,5%` (comma decimal), `2 tỷ` / `500 triệu` (magnitude words), `VN-Index`, stock tickers, `dd/mm/yyyy` dates.

## Status

Skeleton committed: package scaffold, evaluation library, scraper stubs, fine-tuning / evaluation entry points with YAML configs. Dataset construction and training runs are next.
