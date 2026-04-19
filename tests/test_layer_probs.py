"""Tests for layer_probs() and visualize_layer_probs helpers."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.transformer_lm import TransformerLM
from src.visualize_layer_probs import (
    plot_position_layer_probs,
    plot_toptoken_heatmap,
    plot_entropy,
)

VOCAB = 32
N_LAYERS = 3


def make_model(n_layers=N_LAYERS):
    return TransformerLM(
        vocab_size=VOCAB, d_model=32, n_heads=4, n_layers=n_layers,
        ffn_dim=64, max_seq_len=16, dropout=0.0, pad_id=0,
    )


def get_probs(model, seq_len=5):
    ids = torch.randint(1, VOCAB, (1, seq_len))
    return model.layer_probs(ids), ids


# ── layer_probs() shape and validity ─────────────────────────────────────────

def test_layer_probs_output_shape():
    model = make_model(n_layers=3)
    ids = torch.randint(1, VOCAB, (1, 6))
    probs = model.layer_probs(ids)
    # (n_layers+1, B, T, vocab_size)
    assert probs.shape == (4, 1, 6, VOCAB)


def test_layer_probs_embedding_layer_included():
    model = make_model(n_layers=2)
    ids = torch.randint(1, VOCAB, (1, 4))
    probs = model.layer_probs(ids)
    assert probs.shape[0] == 3   # 2 blocks + 1 embedding layer


def test_layer_probs_sum_to_one():
    model = make_model()
    ids = torch.randint(1, VOCAB, (1, 5))
    probs = model.layer_probs(ids)
    sums = probs.sum(dim=-1)  # (n_layers+1, B, T)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_layer_probs_all_non_negative():
    model = make_model()
    ids = torch.randint(1, VOCAB, (1, 5))
    probs = model.layer_probs(ids)
    assert (probs >= 0).all()


def test_layer_probs_no_nan():
    model = make_model()
    ids = torch.randint(1, VOCAB, (1, 5))
    probs = model.layer_probs(ids)
    assert not torch.isnan(probs).any()


def test_layer_probs_final_layer_matches_forward():
    """Last layer of layer_probs should match the softmax of forward().

    This verifies that layer_probs() uses the same ln_f + lm_head path as
    the normal forward pass — not a separate projection.
    """
    model = make_model()
    ids = torch.randint(1, VOCAB, (1, 5))
    probs = model.layer_probs(ids)           # (n_layers+1, 1, T, vocab)
    logits = model(ids)                      # (1, T, vocab)
    forward_probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs[-1, 0], forward_probs[0], atol=1e-5)


def test_layer_probs_different_across_layers():
    """Probabilities should generally differ between the embedding and final layer."""
    model = make_model(n_layers=3)
    ids = torch.randint(1, VOCAB, (1, 6))
    probs = model.layer_probs(ids)
    # Embedding layer vs final layer should not be identical
    assert not torch.allclose(probs[0], probs[-1], atol=1e-3)


def test_layer_probs_batch_size_1_only():
    """layer_probs is designed for single-sequence analysis (B=1)."""
    model = make_model()
    ids = torch.randint(1, VOCAB, (1, 4))
    probs = model.layer_probs(ids)
    assert probs.shape[1] == 1


# ── plotting helpers ──────────────────────────────────────────────────────────

def _make_all_probs(n_layers=3, T=5):
    model = make_model(n_layers=n_layers)
    ids = torch.randint(1, VOCAB, (1, T))
    all_probs = model.layer_probs(ids)[:, 0, :, :].cpu()  # (n_layers+1, T, vocab)
    return all_probs


TOKENS = ["<BOS>", "[C]", "[C]", "[O]", "<EOS>"]
VOCAB_LIST = [f"tok{i}" for i in range(VOCAB)]


def test_plot_position_layer_probs_creates_file(tmp_path):
    all_probs = _make_all_probs(T=len(TOKENS))
    plot_position_layer_probs(all_probs, TOKENS, VOCAB_LIST, position=1, top_k=4, out_dir=tmp_path)
    assert (tmp_path / "layer_probs_pos1.png").exists()


def test_plot_position_layer_probs_all_positions(tmp_path):
    all_probs = _make_all_probs(T=len(TOKENS))
    for pos in range(len(TOKENS)):
        plot_position_layer_probs(all_probs, TOKENS, VOCAB_LIST, position=pos, top_k=4, out_dir=tmp_path)
        assert (tmp_path / f"layer_probs_pos{pos}.png").exists()


def test_plot_toptoken_heatmap_creates_file(tmp_path):
    all_probs = _make_all_probs(T=len(TOKENS))
    plot_toptoken_heatmap(all_probs, TOKENS, VOCAB_LIST, tmp_path)
    assert (tmp_path / "layer_toptoken_heatmap.png").exists()


def test_plot_entropy_creates_file(tmp_path):
    all_probs = _make_all_probs(T=len(TOKENS))
    plot_entropy(all_probs, TOKENS, tmp_path)
    assert (tmp_path / "layer_entropy.png").exists()


def test_plot_entropy_single_layer(tmp_path):
    all_probs = _make_all_probs(n_layers=1, T=len(TOKENS))
    plot_entropy(all_probs, TOKENS, tmp_path)
    assert (tmp_path / "layer_entropy.png").exists()


def test_entropy_values_are_non_negative():
    all_probs = _make_all_probs()
    p = all_probs.clamp(min=1e-12)
    entropy = -(p * p.log()).sum(dim=-1)
    assert (entropy >= -1e-5).all()


def test_entropy_uniform_distribution_is_maximum():
    """A uniform distribution should have the highest entropy (log vocab_size)."""
    T, V = 4, VOCAB
    uniform = torch.full((1, T, V), 1.0 / V)
    p = uniform.clamp(min=1e-12)
    entropy = -(p * p.log()).sum(dim=-1)
    max_entropy = torch.log(torch.tensor(float(V)))
    assert torch.allclose(entropy, max_entropy.expand_as(entropy), atol=1e-4)
