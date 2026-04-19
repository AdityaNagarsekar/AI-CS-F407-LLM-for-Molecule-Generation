"""Tests for src/tokenizer.py (SELFIES symbol-level tokenizer).

Each SELFIES token like [C] or [Branch1] is already an atomic unit, so no BPE
is needed — the vocab is simply the union of all symbols seen in training data.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tokenizer import SPECIAL_TOKENS, PAD, UNK, BOS, EOS, split_selfies, build_vocab, encode


ETHANOL_SF = "[C][C][O]"
ALANINE_SF = "[C][Branch1][C][N][C][C][=Branch1][C][=O][O]"


# ── split_selfies ────────────────────────────────────────────────────────────

def test_split_selfies_simple():
    assert split_selfies("[C][C][O]") == ["[C]", "[C]", "[O]"]


def test_split_selfies_branch():
    tokens = split_selfies("[C][Branch1][C][N]")
    assert "[Branch1]" in tokens
    assert "[C]" in tokens


def test_split_selfies_empty():
    assert split_selfies("") == []


def test_split_selfies_double_bond():
    tokens = split_selfies("[C][=C]")
    assert "[=C]" in tokens


# ── build_vocab ──────────────────────────────────────────────────────────────

def test_build_vocab_special_tokens_first():
    vocab = build_vocab([ETHANOL_SF])
    assert vocab[:4] == list(SPECIAL_TOKENS)


def test_build_vocab_contains_all_symbols():
    selfies_list = [ETHANOL_SF, "[N][C][C]"]
    vocab = build_vocab(selfies_list)
    for sym in ("[C]", "[O]", "[N]"):
        assert sym in vocab


def test_build_vocab_no_duplicates():
    vocab = build_vocab([ETHANOL_SF, ETHANOL_SF, "[C][C][C]"])
    assert len(vocab) == len(set(vocab))


def test_build_vocab_symbols_sorted():
    vocab = build_vocab(["[Z][A][M]"])
    symbols = vocab[len(SPECIAL_TOKENS):]
    assert symbols == sorted(symbols)


# ── encode ────────────────────────────────────────────────────────────────────

def _make_tokenizer(selfies_list):
    vocab = build_vocab(selfies_list)
    token_to_id = {t: i for i, t in enumerate(vocab)}
    return vocab, token_to_id


def test_encode_basic():
    vocab, t2i = _make_tokenizer([ETHANOL_SF])
    ids = encode(ETHANOL_SF, t2i, add_bos=False, add_eos=False)
    assert len(ids) == len(split_selfies(ETHANOL_SF))
    assert all(isinstance(i, int) for i in ids)


def test_encode_add_bos():
    vocab, t2i = _make_tokenizer([ETHANOL_SF])
    ids = encode(ETHANOL_SF, t2i, add_bos=True, add_eos=False)
    assert ids[0] == t2i[BOS]


def test_encode_add_eos():
    vocab, t2i = _make_tokenizer([ETHANOL_SF])
    ids = encode(ETHANOL_SF, t2i, add_bos=False, add_eos=True)
    assert ids[-1] == t2i[EOS]


def test_encode_bos_and_eos():
    vocab, t2i = _make_tokenizer([ETHANOL_SF])
    ids = encode(ETHANOL_SF, t2i, add_bos=True, add_eos=True)
    assert ids[0] == t2i[BOS]
    assert ids[-1] == t2i[EOS]
    assert len(ids) == len(split_selfies(ETHANOL_SF)) + 2


def test_encode_unknown_symbol_maps_to_unk():
    vocab, t2i = _make_tokenizer([ETHANOL_SF])  # only [C] [O]
    ids = encode("[N][C]", t2i, add_bos=False, add_eos=False)
    assert ids[0] == t2i[UNK]  # [N] unknown


def test_encode_decode_roundtrip():
    selfies_list = [ETHANOL_SF, ALANINE_SF]
    vocab, t2i = _make_tokenizer(selfies_list)
    ids = encode(ALANINE_SF, t2i, add_bos=False, add_eos=False)
    decoded = "".join(vocab[i] for i in ids)
    assert decoded == ALANINE_SF


# ── main script integration ───────────────────────────────────────────────────

def test_main_creates_vocab_and_encoded_files(tmp_path):
    import subprocess, sys as _sys
    data_dir = tmp_path / "processed"
    data_dir.mkdir()
    # Write minimal splits
    for split in ("train", "val", "test"):
        (data_dir / f"{split}_selfies.txt").write_text(
            ETHANOL_SF + "\n" + "[C][C][N]" + "\n", encoding="utf-8"
        )
    result = subprocess.run(
        [_sys.executable, "src/tokenizer.py", "--data_dir", str(data_dir)],
        capture_output=True, text=True,
        cwd=str(Path(__file__).resolve().parents[1]),
    )
    assert result.returncode == 0, result.stderr
    vocab = json.loads((data_dir / "vocab.json").read_text(encoding="utf-8"))
    assert vocab[:4] == list(SPECIAL_TOKENS)
    for split in ("train", "val", "test"):
        encoded = json.loads((data_dir / f"encoded_{split}.json").read_text(encoding="utf-8"))
        assert isinstance(encoded, list) and len(encoded) == 2
        # BOS at start, EOS at end
        t2i = {t: i for i, t in enumerate(vocab)}
        assert encoded[0][0] == t2i[BOS]
        assert encoded[0][-1] == t2i[EOS]
