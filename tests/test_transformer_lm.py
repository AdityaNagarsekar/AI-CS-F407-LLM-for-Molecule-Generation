"""Tests for src/model/transformer_lm.py (TransformerLM)."""
import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.transformer_lm import TransformerLM

VOCAB = 64
D_MODEL = 32
N_HEADS = 4
N_LAYERS = 2
FFN_DIM = 64
MAX_SEQ = 16
PAD_ID = 0
BOS_ID = 2
EOS_ID = 3


def make_model(**kw) -> TransformerLM:
    defaults = dict(
        vocab_size=VOCAB, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, ffn_dim=FFN_DIM, max_seq_len=MAX_SEQ,
        dropout=0.0, pad_id=PAD_ID,
    )
    defaults.update(kw)
    return TransformerLM(**defaults)


# ── Forward pass shapes ───────────────────────────────────────────────────────

def test_forward_output_shape():
    model = make_model()
    x = torch.randint(0, VOCAB, (2, MAX_SEQ))
    assert model(x).shape == (2, MAX_SEQ, VOCAB)


def test_forward_batch_size_1():
    model = make_model()
    x = torch.randint(0, VOCAB, (1, 8))
    assert model(x).shape == (1, 8, VOCAB)


def test_forward_single_token():
    model = make_model()
    x = torch.randint(0, VOCAB, (1, 1))
    assert model(x).shape == (1, 1, VOCAB)


def test_forward_no_nan():
    model = make_model()
    x = torch.randint(0, VOCAB, (2, MAX_SEQ))
    assert not torch.isnan(model(x)).any()


# ── Weight tying ──────────────────────────────────────────────────────────────

def test_weight_tying():
    model = make_model()
    assert model.lm_head.weight is model.token_emb.weight


def test_weight_tying_grad_flows_through_both():
    model = make_model()
    x = torch.randint(1, VOCAB, (1, 4))
    logits = model(x)
    logits.sum().backward()
    assert model.token_emb.weight.grad is not None


# ── Padding token embedding is zero ──────────────────────────────────────────

def test_pad_embedding_is_zero():
    model = make_model()
    pad_vec = model.token_emb.weight[PAD_ID]
    assert torch.all(pad_vec == 0)


# ── Causality ─────────────────────────────────────────────────────────────────

def test_logits_at_t_independent_of_future_tokens():
    """Logits at position t must not change when tokens at t+1..T-1 change."""
    torch.manual_seed(0)
    model = make_model()
    model.eval()

    x = torch.randint(1, VOCAB, (1, 8))
    logits_orig = model(x)

    x2 = x.clone()
    x2[0, 4:] = torch.randint(1, VOCAB, (4,))  # change positions 4-7
    logits_new = model(x2)

    # Only the first 4 positions are checked; position 4+ can legitimately
    # differ because they attend to the changed tokens.
    assert torch.allclose(logits_orig[0, :4], logits_new[0, :4], atol=1e-5)


# ── Generate ──────────────────────────────────────────────────────────────────

def test_generate_starts_with_bos():
    model = make_model()
    ids = model.generate(BOS_ID, EOS_ID, max_new_tokens=5)
    assert ids[0] == BOS_ID


def test_generate_stops_at_eos():
    """Generate should stop (and include) EOS if it appears."""
    torch.manual_seed(1)
    model = make_model()
    ids = model.generate(BOS_ID, EOS_ID, max_new_tokens=100)
    if EOS_ID in ids:
        assert ids.index(EOS_ID) == len(ids) - 1


def test_generate_respects_max_new_tokens():
    model = make_model()
    ids = model.generate(BOS_ID, EOS_ID, max_new_tokens=5)
    # BOS + at most 5 new tokens
    assert len(ids) <= 6


def test_generate_returns_list_of_ints():
    model = make_model()
    ids = model.generate(BOS_ID, EOS_ID, max_new_tokens=4)
    assert all(isinstance(i, int) for i in ids)


def test_generate_temperature_1_no_crash():
    model = make_model()
    ids = model.generate(BOS_ID, EOS_ID, max_new_tokens=8, temperature=1.0, top_p=0.95)
    assert len(ids) >= 1


def test_generate_high_temperature_no_crash():
    model = make_model()
    ids = model.generate(BOS_ID, EOS_ID, max_new_tokens=8, temperature=2.0)
    assert len(ids) >= 1


# ── Parameter count ───────────────────────────────────────────────────────────

def test_parameter_count_is_positive():
    model = make_model()
    n = sum(p.numel() for p in model.parameters())
    assert n > 0


def test_n_layers_controls_depth():
    m2 = make_model(n_layers=2)
    m4 = make_model(n_layers=4)
    p2 = sum(p.numel() for p in m2.parameters())
    p4 = sum(p.numel() for p in m4.parameters())
    assert p4 > p2
