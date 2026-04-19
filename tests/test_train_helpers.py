"""Tests for pure helper functions in src/train.py."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.train import get_lr


# ── get_lr (LR schedule) ──────────────────────────────────────────────────────

BASE_LR = 3e-4
MIN_LR = 1e-5
WARMUP = 100
MAX_STEPS = 1000


def test_lr_at_step_0_is_zero():
    assert get_lr(0, WARMUP, MAX_STEPS, BASE_LR, MIN_LR) == pytest.approx(0.0)


def test_lr_at_end_of_warmup_equals_base_lr():
    lr = get_lr(WARMUP, WARMUP, MAX_STEPS, BASE_LR, MIN_LR)
    assert lr == pytest.approx(BASE_LR)


def test_lr_warmup_is_linear():
    lrs = [get_lr(s, WARMUP, MAX_STEPS, BASE_LR, MIN_LR) for s in range(WARMUP + 1)]
    diffs = [lrs[i + 1] - lrs[i] for i in range(len(lrs) - 1)]
    # All diffs should be approximately equal (linear)
    assert max(diffs) - min(diffs) < 1e-10


def test_lr_decreases_after_warmup():
    lrs = [get_lr(s, WARMUP, MAX_STEPS, BASE_LR, MIN_LR) for s in range(WARMUP, MAX_STEPS + 1)]
    assert all(lrs[i] >= lrs[i + 1] for i in range(len(lrs) - 1))


def test_lr_at_max_steps_is_min_lr():
    assert get_lr(MAX_STEPS, WARMUP, MAX_STEPS, BASE_LR, MIN_LR) == pytest.approx(MIN_LR)


def test_lr_beyond_max_steps_is_min_lr():
    assert get_lr(MAX_STEPS + 999, WARMUP, MAX_STEPS, BASE_LR, MIN_LR) == pytest.approx(MIN_LR)


def test_lr_never_exceeds_base_lr():
    for step in range(0, MAX_STEPS + 1, 10):
        lr = get_lr(step, WARMUP, MAX_STEPS, BASE_LR, MIN_LR)
        assert lr <= BASE_LR + 1e-10


def test_lr_never_below_min_lr():
    # Only check post-warmup steps; during warmup LR starts at 0
    for step in range(WARMUP, MAX_STEPS + 1, 10):
        lr = get_lr(step, WARMUP, MAX_STEPS, BASE_LR, MIN_LR)
        assert lr >= MIN_LR - 1e-10


def test_lr_midpoint_between_base_and_min():
    """Cosine at 50% through decay should be halfway between base and min."""
    mid = WARMUP + (MAX_STEPS - WARMUP) // 2
    lr = get_lr(mid, WARMUP, MAX_STEPS, BASE_LR, MIN_LR)
    expected = MIN_LR + (BASE_LR - MIN_LR) * 0.5
    assert abs(lr - expected) < 1e-7


def test_no_warmup_starts_at_base_lr():
    # When warmup_steps=0, step 0 already satisfies step >= warmup_steps, so the
    # cosine branch applies with progress=0, which evaluates to exactly base_lr.
    lr = get_lr(0, warmup_steps=0, max_steps=100, base_lr=BASE_LR, min_lr=MIN_LR)
    assert lr == pytest.approx(BASE_LR)
