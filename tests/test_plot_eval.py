"""Tests for src/plot_eval.py (plotting helpers)."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — no display needed

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plot_eval import plot_loss_curve, plot_property_distributions, plot_diversity_histogram


def _make_train_log(run_dir: Path, n: int = 5) -> None:
    entries = [{"step": (i + 1) * 100, "loss": 2.5 - i * 0.2, "lr": 3e-4, "tok_per_sec": 1000}
               for i in range(n)]
    (run_dir / "train_log.jsonl").write_text(
        "\n".join(json.dumps(e) for e in entries), encoding="utf-8"
    )


def _make_val_log(run_dir: Path, n: int = 3) -> None:
    entries = [{"step": (i + 1) * 200, "val_loss": 2.3 - i * 0.15} for i in range(n)]
    (run_dir / "val_log.jsonl").write_text(
        "\n".join(json.dumps(e) for e in entries), encoding="utf-8"
    )


def _make_eval_log(run_dir: Path) -> None:
    results = {
        "n_generated": 100, "n_valid": 90, "n_unique": 85, "n_novel": 80,
        "validity": 0.90, "uniqueness": 0.94, "novelty": 0.94,
        "mean_qed": 0.65, "mean_mw": 310.0, "mean_logp": 2.1,
        "tanimoto_diversity": 0.72, "scaffold_novelty": 0.88,
        "qed_values": [0.5, 0.6, 0.7, 0.8, 0.9],
        "mw_values": [280.0, 310.0, 320.0, 340.0, 290.0],
        "logp_values": [1.5, 2.0, 2.5, 3.0, 1.8],
    }
    (run_dir / "eval_log.jsonl").write_text(json.dumps(results), encoding="utf-8")


# ── plot_loss_curve ───────────────────────────────────────────────────────────

def test_loss_curve_creates_png(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    _make_train_log(run_dir)
    plot_loss_curve(run_dir, plots_dir)
    assert (plots_dir / "loss_curve.png").exists()


def test_loss_curve_with_val_log(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    _make_train_log(run_dir)
    _make_val_log(run_dir)
    plot_loss_curve(run_dir, plots_dir)
    assert (plots_dir / "loss_curve.png").exists()


def test_loss_curve_no_train_log_no_crash(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    # Should just print a message and return
    plot_loss_curve(run_dir, plots_dir)
    assert not (plots_dir / "loss_curve.png").exists()


# ── plot_property_distributions ───────────────────────────────────────────────

def test_property_distributions_creates_png(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    _make_eval_log(run_dir)
    plot_property_distributions(run_dir, plots_dir)
    assert (plots_dir / "property_distributions.png").exists()


def test_property_distributions_no_eval_log_no_crash(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    plot_property_distributions(run_dir, plots_dir)
    assert not (plots_dir / "property_distributions.png").exists()


def test_property_distributions_empty_values(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    results = {
        "validity": 0.0, "uniqueness": 0.0, "novelty": 0.0,
        "qed_values": [], "mw_values": [], "logp_values": [],
    }
    (run_dir / "eval_log.jsonl").write_text(json.dumps(results), encoding="utf-8")
    plot_property_distributions(run_dir, plots_dir)
    assert (plots_dir / "property_distributions.png").exists()


# ── plot_diversity_histogram ──────────────────────────────────────────────────

def test_diversity_histogram_creates_png(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    _make_eval_log(run_dir)
    plot_diversity_histogram(run_dir, plots_dir)
    assert (plots_dir / "eval_metrics.png").exists()


def test_diversity_histogram_no_eval_log_no_crash(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    plots_dir = run_dir / "plots"
    plots_dir.mkdir()
    plot_diversity_histogram(run_dir, plots_dir)
    # Should not crash, no file created
    assert not (plots_dir / "eval_metrics.png").exists()
