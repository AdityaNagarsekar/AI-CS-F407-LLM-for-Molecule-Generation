"""
Plot training curves and evaluation results for a run.

Produces (under runs/<run_name>/plots/):
    loss_curve.png            — train + val loss over steps
    property_distributions.png — QED / MW / logP histograms

Usage:
    python src/plot_eval.py --run_dir runs/zinc_selfies_8x512
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def plot_loss_curve(run_dir: Path, plots_dir: Path) -> None:
    train_log_path = run_dir / "train_log.jsonl"
    val_log_path = run_dir / "val_log.jsonl"

    if not train_log_path.exists():
        print("No train_log.jsonl found, skipping loss curve.")
        return

    train_log = load_jsonl(train_log_path)
    steps = [e["step"] for e in train_log]
    losses = [e["loss"] for e in train_log]
    ppls = [e.get("ppl") for e in train_log]
    grad_norms = [e.get("grad_norm") for e in train_log]

    has_ppl = any(p is not None for p in ppls)
    has_grad = any(g is not None for g in grad_norms)

    n_cols = 1 + int(has_ppl) + int(has_grad)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
    if n_cols == 1:
        axes = [axes]

    # Loss
    axes[0].plot(steps, losses, label="train loss", alpha=0.75, linewidth=1)
    if val_log_path.exists():
        val_log = load_jsonl(val_log_path)
        val_steps = [e["step"] for e in val_log]
        val_losses = [e["val_loss"] for e in val_log]
        axes[0].plot(val_steps, val_losses, label="val loss", linewidth=2)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Loss")
    axes[0].legend()

    col = 1
    # Perplexity
    if has_ppl:
        if val_log_path.exists():
            val_log = load_jsonl(val_log_path)
            val_steps = [e["step"] for e in val_log]
            val_ppls = [e.get("val_ppl") for e in val_log]
            axes[col].plot(val_steps, val_ppls, label="val ppl", linewidth=2)
        axes[col].plot(steps, ppls, label="train ppl", alpha=0.75, linewidth=1)
        axes[col].set_xlabel("Step")
        axes[col].set_ylabel("Perplexity")
        axes[col].set_title("Perplexity")
        axes[col].legend()
        col += 1

    # Gradient norm
    if has_grad:
        axes[col].plot(steps, grad_norms, color="darkorange", alpha=0.75, linewidth=1)
        axes[col].set_xlabel("Step")
        axes[col].set_ylabel("Gradient norm")
        axes[col].set_title("Gradient Norm")

    fig.tight_layout()
    out = plots_dir / "loss_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_property_distributions(run_dir: Path, plots_dir: Path) -> None:
    # evaluate.py writes a JSON file (not JSONL) to eval_log.jsonl
    eval_path = run_dir / "eval_log.jsonl"
    if not eval_path.exists():
        print("No eval_log.jsonl found, skipping property distributions.")
        return

    try:
        results = json.loads(eval_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        print("eval_log.jsonl is not valid JSON (may be JSONL from training), skipping distributions.")
        return

    if "qed_values" not in results:
        print("eval_log.jsonl has no property distribution data.")
        return

    qed_vals = results.get("qed_values", [])
    mw_vals = results.get("mw_values", [])
    logp_vals = results.get("logp_values", [])

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, vals, title, xlabel in zip(
        axes,
        [qed_vals, mw_vals, logp_vals],
        ["QED Distribution", "MW Distribution", "logP Distribution"],
        ["QED", "MW (Da)", "logP"],
    ):
        if vals:
            ax.hist(vals, bins=40, edgecolor="none", alpha=0.8)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Count")

    fig.tight_layout()
    out = plots_dir / "property_distributions.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_diversity_histogram(run_dir: Path, plots_dir: Path) -> None:
    eval_path = run_dir / "eval_log.jsonl"
    if not eval_path.exists():
        return
    try:
        results = json.loads(eval_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return

    metrics = {
        k: results[k]
        for k in ("validity", "uniqueness", "novelty", "scaffold_novelty", "tanimoto_diversity")
        if k in results and results[k] is not None
    }
    # FCD is on a different scale (lower=better) — show separately if present
    fcd_score = results.get("fcd")
    if fcd_score is not None:
        print(f"  FCD: {fcd_score:.4f} (not shown in 0–1 bar chart)")
    if not metrics:
        return

    fig, ax = plt.subplots(figsize=(7, 4))
    labels = list(metrics.keys())
    values = [metrics[k] for k in labels]
    bars = ax.bar(labels, values, color="steelblue", edgecolor="none")
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Evaluation Metrics")
    fig.tight_layout()
    out = plots_dir / "eval_metrics.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    plot_loss_curve(run_dir, plots_dir)
    plot_property_distributions(run_dir, plots_dir)
    plot_diversity_histogram(run_dir, plots_dir)


if __name__ == "__main__":
    main()
