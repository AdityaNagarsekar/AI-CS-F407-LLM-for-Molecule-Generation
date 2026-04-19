"""Tests for src/model/block.py (FeedForward, TransformerBlock)."""
import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.block import FeedForward, TransformerBlock


# ── FeedForward ───────────────────────────────────────────────────────────────

def test_ffn_output_shape():
    ffn = FeedForward(d_model=64, ffn_dim=128, dropout=0.0)
    x = torch.randn(2, 10, 64)
    assert ffn(x).shape == (2, 10, 64)


def test_ffn_single_token():
    ffn = FeedForward(d_model=32, ffn_dim=64, dropout=0.0)
    x = torch.randn(1, 1, 32)
    assert ffn(x).shape == (1, 1, 32)


def test_ffn_no_nan():
    ffn = FeedForward(64, 128, dropout=0.0)
    out = ffn(torch.randn(2, 8, 64))
    assert not torch.isnan(out).any()


# ── TransformerBlock ──────────────────────────────────────────────────────────

def test_block_output_shape():
    block = TransformerBlock(d_model=64, n_heads=4, ffn_dim=128, dropout=0.0)
    x = torch.randn(2, 12, 64)
    assert block(x).shape == (2, 12, 64)


def test_block_preserves_input_shape_batch_1():
    block = TransformerBlock(d_model=32, n_heads=4, ffn_dim=64, dropout=0.0)
    x = torch.randn(1, 5, 32)
    assert block(x).shape == (1, 5, 32)


def test_block_single_token():
    block = TransformerBlock(d_model=32, n_heads=4, ffn_dim=64, dropout=0.0)
    x = torch.randn(1, 1, 32)
    assert block(x).shape == (1, 1, 32)


def test_block_no_nan():
    block = TransformerBlock(64, 4, 128, dropout=0.0)
    out = block(torch.randn(2, 8, 64))
    assert not torch.isnan(out).any()


def test_block_residual_connection_active():
    """With zero-init'd linear weights the block output should stay close to input.

    Because the pre-norm block computes x = x + f(LN(x)), if f always outputs 0
    (all weights zero) then the residual stream carries x unchanged.  This
    confirms the residual connection is wired correctly.
    """
    torch.manual_seed(7)
    block = TransformerBlock(d_model=32, n_heads=4, ffn_dim=64, dropout=0.0)
    for m in block.modules():
        if hasattr(m, "weight") and m.weight is not None:
            torch.nn.init.zeros_(m.weight)
        if hasattr(m, "bias") and m.bias is not None:
            torch.nn.init.zeros_(m.bias)
    x = torch.randn(1, 4, 32)
    out = block(x)
    assert torch.allclose(out, x, atol=1e-5)


def test_block_layer_norms_present():
    block = TransformerBlock(64, 4, 128)
    assert hasattr(block, "ln1") and hasattr(block, "ln2")
    assert isinstance(block.ln1, torch.nn.LayerNorm)
    assert isinstance(block.ln2, torch.nn.LayerNorm)


def test_block_stacking():
    """Two stacked blocks should still produce the right shape."""
    blocks = torch.nn.Sequential(
        TransformerBlock(64, 4, 128, dropout=0.0),
        TransformerBlock(64, 4, 128, dropout=0.0),
    )
    x = torch.randn(2, 8, 64)
    assert blocks(x).shape == (2, 8, 64)
