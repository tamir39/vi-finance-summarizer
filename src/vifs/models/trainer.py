"""Build a ``Seq2SeqTrainer`` wired up for vifs configs.

NOTE: ``vifs.eval.aggregate.compute_all`` is implemented by a parallel agent.
The import below is intentional — do not stub it locally.
"""

from __future__ import annotations

import numpy as np
from transformers import (
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from vifs.eval.aggregate import compute_all  # implemented by parallel agent
from vifs.models.config import ExperimentCfg


def build_trainer(
    cfg: ExperimentCfg,
    model,
    tokenizer,
    train_ds,
    val_ds,
) -> Seq2SeqTrainer:
    """Wire up a ``Seq2SeqTrainer`` that optimizes ROUGE-L on the validation set."""

    args = Seq2SeqTrainingArguments(
        output_dir=cfg.train.output_dir,
        num_train_epochs=cfg.train.epochs,
        per_device_train_batch_size=cfg.train.per_device_batch_size,
        per_device_eval_batch_size=cfg.train.per_device_batch_size,
        gradient_accumulation_steps=cfg.train.grad_accum,
        learning_rate=cfg.train.lr,
        warmup_ratio=cfg.train.warmup_ratio,
        weight_decay=cfg.train.weight_decay,
        fp16=cfg.train.fp16,
        predict_with_generate=True,
        generation_max_length=cfg.gen.max_length,
        generation_num_beams=cfg.gen.num_beams,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        greater_is_better=True,
        logging_steps=50,
        seed=cfg.train.seed,
        report_to=["none"],
    )

    # TODO(vifs): LoRA/PEFT alternative — wrap ``model`` in a LoraConfig-based
    # PeftModel here once the ``peft`` dependency is approved. Keeps the T4
    # footprint smaller but out of scope for the first comparison pass.

    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]

        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_refs = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # ``sources=None``: full multi-metric eval (length window, number
        # preservation) runs in ``scripts/evaluate.py``. Here we only need
        # ROUGE for early-stopping / best-model selection.
        metrics = compute_all(decoded_preds, decoded_refs, sources=None)

        rouge = metrics.get("rouge", metrics)
        flat = {
            "rouge1": float(rouge.get("rouge1", 0.0)),
            "rouge2": float(rouge.get("rouge2", 0.0)),
            "rougeL": float(rouge.get("rougeL", 0.0)),
        }
        return flat

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )
    return trainer
