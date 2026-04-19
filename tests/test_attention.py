"""Tests for src/model/attention.py (MultiHeadCausalSelfAttention)."""
import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.attention import MultiHeadCausalSelfAttention


def make_attn(d_model=64, n_heads=4, dropout=0.0):
    return MultiHeadCausalSelfAttention(d_model, n_heads, dropout)


# ── Shape ────────────────────────────────────────────────────────────────────

def test_output_shape_batch():
    attn = make_attn()
    x = torch.randn(3, 10, 64)
    out = attn(x)
    assert out.shape == (3, 10, 64)


def test_output_shape_single():
    attn = make_attn()
    x = torch.randn(1, 5, 64)
    assert attn(x).shape == (1, 5, 64)


def test_sequence_length_1():
    attn = make_attn()
    x = torch.randn(2, 1, 64)
    assert attn(x).shape == (2, 1, 64)


# ── Causal masking ───────────────────────────────────────────────────────────

def test_causal_mask_future_tokens_do_not_affect_past():
    """Output at position t must not change if tokens at t+1..T-1 change."""
    torch.manual_seed(0)
    attn = make_attn(d_model=32, n_heads=4, dropout=0.0)
    attn.eval()

    x = torch.randn(1, 6, 32)
    out_original = attn(x)

    # Perturb only the last token
    x_perturbed = x.clone()
    x_perturbed[0, -1] = torch.randn(32)
    out_perturbed = attn(x_perturbed)

    # Check all but the last position.  The last position CAN see itself (it
    # attends to position T-1 which we changed), so it is legitimately different.
    assert torch.allclose(out_original[0, :-1], out_perturbed[0, :-1], atol=1e-5)


def test_causal_mask_first_token_unchanged_by_all_others():
    torch.manual_seed(42)
    attn = make_attn(d_model=32, n_heads=4, dropout=0.0)
    attn.eval()

    x = torch.randn(1, 8, 32)
    out1 = attn(x)

    x2 = x.clone()
    x2[0, 1:] = torch.randn(7, 32)
    out2 = attn(x2)

    assert torch.allclose(out1[0, 0], out2[0, 0], atol=1e-5)


# ── Numerical stability ───────────────────────────────────────────────────────

def test_no_nan_in_output():
    attn = make_attn()
    attn.eval()
    x = torch.randn(2, 12, 64)
    out = attn(x)
    assert not torch.isnan(out).any()


def test_no_inf_in_output():
    attn = make_attn()
    attn.eval()
    x = torch.randn(2, 12, 64)
    assert not torch.isinf(attn(x)).any()


# ── Architecture asserts ──────────────────────────────────────────────────────

def test_head_dim_divides_evenly():
    with pytest.raises(AssertionError):
        MultiHeadCausalSelfAttention(d_model=64, n_heads=5)


def test_projection_weight_shapes():
    attn = make_attn(d_model=64, n_heads=4)
    assert attn.W_q.weight.shape == (64, 64)
    assert attn.W_k.weight.shape == (64, 64)
    assert attn.W_v.weight.shape == (64, 64)
    assert attn.W_o.weight.shape == (64, 64)


def test_no_bias_on_projections():
    attn = make_attn()
    assert attn.W_q.bias is None
    assert attn.W_k.bias is None
    assert attn.W_v.bias is None
    assert attn.W_o.bias is None
