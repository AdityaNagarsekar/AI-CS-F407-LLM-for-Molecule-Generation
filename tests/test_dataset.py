"""Tests for src/dataset.py (SelfiesDataset)."""
import json
import sys
from pathlib import Path

import torch
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import SelfiesDataset

PAD_ID = 0


def _write_encoded(path: Path, sequences: list[list[int]]) -> Path:
    path.write_text(json.dumps(sequences), encoding="utf-8")
    return path


# ── length and indexing ──────────────────────────────────────────────────────

def test_len(tmp_path):
    seqs = [[2, 5, 6, 3], [2, 7, 3], [2, 4, 5, 6, 7, 3]]
    f = _write_encoded(tmp_path / "enc.json", seqs)
    ds = SelfiesDataset(str(f), max_seq_len=8)
    assert len(ds) == 3


def test_item_is_input_target_pair(tmp_path):
    seqs = [[2, 5, 6, 7, 3]]
    f = _write_encoded(tmp_path / "enc.json", seqs)
    ds = SelfiesDataset(str(f), max_seq_len=8)
    x, y = ds[0]
    assert isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)


def test_target_is_input_shifted_right(tmp_path):
    seq = [2, 5, 6, 7, 3]
    f = _write_encoded(tmp_path / "enc.json", [seq])
    ds = SelfiesDataset(str(f), max_seq_len=8)
    x, y = ds[0]
    # x = seq[:-1], y = seq[1:], both padded to max_seq_len
    assert x[0].item() == seq[0]
    assert y[0].item() == seq[1]
    assert x[1].item() == seq[1]
    assert y[1].item() == seq[2]


def test_output_length_equals_max_seq_len(tmp_path):
    seq = [2, 5, 6, 3]
    f = _write_encoded(tmp_path / "enc.json", [seq])
    ds = SelfiesDataset(str(f), max_seq_len=10)
    x, y = ds[0]
    assert x.shape == (10,)
    assert y.shape == (10,)


def test_short_sequence_is_padded(tmp_path):
    seq = [2, 5, 3]          # 3 tokens: BOS, one chemical token, EOS
    f = _write_encoded(tmp_path / "enc.json", [seq])
    ds = SelfiesDataset(str(f), max_seq_len=8, pad_id=PAD_ID)
    x, y = ds[0]
    # After the one-step shift: x=[2,5], y=[5,3] — 2 real positions, 6 padded.
    # The loss ignores padded positions via CrossEntropyLoss(ignore_index=pad_id).
    assert x[2:].tolist() == [PAD_ID] * 6
    assert y[2:].tolist() == [PAD_ID] * 6


def test_long_sequence_is_truncated(tmp_path):
    seq = list(range(2, 22))  # 20 tokens
    f = _write_encoded(tmp_path / "enc.json", [seq])
    ds = SelfiesDataset(str(f), max_seq_len=8)
    x, y = ds[0]
    assert x.shape == (8,)
    assert y.shape == (8,)
    # x should be first 8 tokens of the (truncated-to-9) sequence
    assert x[0].item() == seq[0]
    assert x[7].item() == seq[7]


def test_custom_pad_id(tmp_path):
    seq = [2, 5, 3]
    f = _write_encoded(tmp_path / "enc.json", [seq])
    ds = SelfiesDataset(str(f), max_seq_len=6, pad_id=99)
    x, y = ds[0]
    assert x[2:].tolist() == [99] * 4


def test_dtype_is_long(tmp_path):
    seq = [2, 5, 6, 3]
    f = _write_encoded(tmp_path / "enc.json", [seq])
    ds = SelfiesDataset(str(f), max_seq_len=8)
    x, y = ds[0]
    assert x.dtype == torch.long
    assert y.dtype == torch.long
