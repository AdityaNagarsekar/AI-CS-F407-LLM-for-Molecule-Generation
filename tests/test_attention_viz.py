"""Tests for attention weight saving and visualize_attention helpers."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.attention import MultiHeadCausalSelfAttention
from src.model.transformer_lm import TransformerLM
from src.visualize_attention import extract_attention, plot_mean_attention, plot_layer_mean_attention


def make_model(n_layers=2):
    return TransformerLM(
        vocab_size=32, d_model=32, n_heads=4, n_layers=n_layers,
        ffn_dim=64, max_seq_len=16, dropout=0.0, pad_id=0,
    )


# ── _attn_weights is populated after forward ─────────────────────────────────

def test_attn_weights_saved_after_forward():
    attn = MultiHeadCausalSelfAttention(d_model=32, n_heads=4, dropout=0.0)
    x = torch.randn(1, 6, 32)
    attn(x)
    assert hasattr(attn, "_attn_weights")
    assert attn._attn_weights.shape == (1, 4, 6, 6)


def test_attn_weights_shape_batched():
    attn = MultiHeadCausalSelfAttention(d_model=32, n_heads=4, dropout=0.0)
    x = torch.randn(3, 8, 32)
    attn(x)
    assert attn._attn_weights.shape == (3, 4, 8, 8)


def test_attn_weights_sum_to_one_per_row():
    """Each row of the attention matrix must sum to 1 (valid probability distribution)."""
    attn = MultiHeadCausalSelfAttention(d_model=32, n_heads=4, dropout=0.0)
    attn.eval()
    x = torch.randn(1, 5, 32)
    attn(x)
    w = attn._attn_weights  # (1, 4, T, T) — upper triangle is 0 due to causal mask
    T = 5
    for t in range(T):
        # Slice only the causal window [:t+1] because future positions are masked
        # to -inf before softmax, so their contribution is exactly 0 and should
        # not be included when verifying the probability sum.
        row_sum = w[0, :, t, :t+1].sum(dim=-1)  # (n_heads,)
        assert torch.allclose(row_sum, torch.ones(4), atol=1e-5), \
            f"Row {t} does not sum to 1: {row_sum}"


def test_attn_weights_are_detached():
    attn = MultiHeadCausalSelfAttention(d_model=32, n_heads=4, dropout=0.0)
    x = torch.randn(1, 4, 32)
    attn(x)
    assert not attn._attn_weights.requires_grad


# ── extract_attention ─────────────────────────────────────────────────────────

def test_extract_attention_returns_one_tensor_per_layer():
    model = make_model(n_layers=3)
    ids = [2, 5, 6, 7, 3]
    attn_per_layer = extract_attention(model, ids, device="cpu")
    assert len(attn_per_layer) == 3


def test_extract_attention_shape():
    model = make_model(n_layers=2)
    ids = [2, 5, 6, 3]
    T = len(ids)
    attn_per_layer = extract_attention(model, ids, device="cpu")
    for layer_attn in attn_per_layer:
        assert layer_attn.shape == (4, T, T)  # (n_heads, T, T)


def test_extract_attention_values_in_unit_range():
    model = make_model()
    ids = [2, 5, 6, 7, 3]
    attn_per_layer = extract_attention(model, ids, device="cpu")
    for layer_attn in attn_per_layer:
        assert layer_attn.min() >= -1e-6
        assert layer_attn.max() <= 1.0 + 1e-6


# ── plotting helpers ──────────────────────────────────────────────────────────

def _get_attn_and_tokens(n_layers=2):
    model = make_model(n_layers=n_layers)
    ids = [2, 5, 6, 7, 3]
    tokens = ["<BOS>", "[C]", "[C]", "[O]", "<EOS>"]
    attn_per_layer = extract_attention(model, ids, device="cpu")
    return attn_per_layer, tokens


def test_plot_mean_attention_creates_file(tmp_path):
    attn_per_layer, tokens = _get_attn_and_tokens()
    plot_mean_attention(attn_per_layer, tokens, tmp_path)
    assert (tmp_path / "attn_mean.png").exists()


def test_plot_layer_mean_creates_file(tmp_path):
    attn_per_layer, tokens = _get_attn_and_tokens()
    plot_layer_mean_attention(attn_per_layer, tokens, tmp_path)
    assert (tmp_path / "attn_layer_mean.png").exists()


def test_plot_mean_attention_single_layer(tmp_path):
    attn_per_layer, tokens = _get_attn_and_tokens(n_layers=1)
    plot_mean_attention(attn_per_layer, tokens, tmp_path)
    assert (tmp_path / "attn_mean.png").exists()
