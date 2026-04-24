"""Load Vietnamese seq2seq backbones (ViT5, BARTpho, mT5) and their generation configs."""

from __future__ import annotations

from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from vifs.models.config import GenCfg, ModelCfg


def load_model_and_tokenizer(
    cfg: ModelCfg,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a HuggingFace seq2seq model + fast tokenizer from ``cfg.pretrained_id``."""
    model = AutoModelForSeq2SeqLM.from_pretrained(cfg.pretrained_id)
    tokenizer = AutoTokenizer.from_pretrained(cfg.pretrained_id, use_fast=True)
    return model, tokenizer


def get_generation_config(cfg: GenCfg) -> GenerationConfig:
    """Build a :class:`GenerationConfig` tuned to the 20-25% length window.

    ``min_length`` / ``max_length`` are measured in tokens and pinch decoding
    into the target range; the hard 20-25% constraint is still enforced
    post-hoc by ``vifs.eval.validator``.
    """
    return GenerationConfig(
        num_beams=cfg.num_beams,
        length_penalty=cfg.length_penalty,
        min_length=cfg.min_length,
        max_length=cfg.max_length,
        no_repeat_ngram_size=cfg.no_repeat_ngram_size,
        early_stopping=cfg.early_stopping,
    )
