import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import load_config, load_vocab, set_seed


def test_load_config_returns_dict(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("model:\n  d_model: 64\ntraining:\n  lr: 0.001\n", encoding="utf-8")
    cfg = load_config(str(cfg_path))
    assert cfg["model"]["d_model"] == 64
    assert cfg["training"]["lr"] == pytest.approx(1e-3)


def test_load_config_nested_values(tmp_path):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("a:\n  b:\n    c: 42\n", encoding="utf-8")
    assert load_config(str(cfg_path))["a"]["b"]["c"] == 42


def test_load_vocab(tmp_path):
    vocab = ["<PAD>", "<UNK>", "<BOS>", "<EOS>", "[C]", "[N]"]
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    result = load_vocab(str(tmp_path))
    assert result == vocab


def test_load_vocab_preserves_order(tmp_path):
    vocab = ["z", "a", "m", "b"]
    (tmp_path / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    assert load_vocab(str(tmp_path)) == ["z", "a", "m", "b"]


def test_set_seed_makes_torch_deterministic():
    import torch
    set_seed(0)
    a = torch.randn(5)
    set_seed(0)
    b = torch.randn(5)
    assert torch.allclose(a, b)


def test_set_seed_different_seeds_differ():
    import torch
    set_seed(1)
    a = torch.randn(10)
    set_seed(2)
    b = torch.randn(10)
    assert not torch.allclose(a, b)
