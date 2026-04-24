"""Smoke tests for ``vifs.models.config`` — pure YAML parsing, no model download."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from vifs.models.config import ExperimentCfg

REPO_ROOT = Path(__file__).resolve().parents[1]
VIT5_CFG = REPO_ROOT / "configs" / "vit5_base.yaml"


def test_from_yaml_loads_vit5_base():
    cfg = ExperimentCfg.from_yaml(VIT5_CFG)
    assert cfg.model.pretrained_id == "VietAI/vit5-base"
    assert cfg.model.name == "vit5_base"
    assert cfg.train.output_dir == "outputs/vit5_base"
    assert cfg.gen.min_length == 80
    assert cfg.gen.max_length == 200


def test_missing_required_field_raises(tmp_path: Path):
    raw = yaml.safe_load(VIT5_CFG.read_text(encoding="utf-8"))
    # Drop a required field from the nested ``model`` block.
    del raw["model"]["pretrained_id"]
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")

    with pytest.raises(ValidationError):
        ExperimentCfg.from_yaml(bad)
