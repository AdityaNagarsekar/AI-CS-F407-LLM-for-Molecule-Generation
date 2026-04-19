"""
Compare base vs fine-tuned model: generate molecules from both, compute
property distributions, and produce publication-quality plots.

Outputs (runs/zinc_selfies_4x512_druglike/comparison/):
    distributions.png       — QED / SA / MW / logP overlaid histograms
    metrics_bar.png         — scalar metric bar chart
    mol_grid_base.svg       — 2D molecule grid from base model
    mol_grid_finetuned.svg  — 2D molecule grid from fine-tuned model
    loss_curve.png          — fine-tuning val loss curve
    molecules_base.txt      — raw generated SELFIES
    molecules_finetuned.txt

Usage:
    python src/compare_models.py \
        --base      runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
        --finetuned runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
        --num_samples 500
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, Lipinski
from rdkit.Chem import QED as QEDModule
from rdkit.Chem.Draw import rdMolDraw2D

try:
    from rdkit.Contrib.SA_Score import sascorer
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab

RDLogger.DisableLog("rdApp.*")

BASE_COLOR     = "#4C72B0"   # muted blue
FT_COLOR       = "#DD8452"   # muted orange
ALPHA          = 0.55
FONT_TITLE     = 13
FONT_AXIS      = 11


# ── Generation ────────────────────────────────────────────────────────────────

def load_model(ckpt_path: str, vocab, token_to_id, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg  = ckpt["config"]["model"]
    model = TransformerLM(
        vocab_size  = len(vocab),
        d_model     = cfg["d_model"],
        n_heads     = cfg["n_heads"],
        n_layers    = cfg["n_layers"],
        ffn_dim     = cfg["ffn_dim"],
        max_seq_len = cfg["max_seq_len"],
        dropout     = 0.0,
        pad_id      = token_to_id["<PAD>"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def generate(model, vocab, token_to_id, n, device, temperature=1.0, top_p=0.9):
    bos_id  = token_to_id["<BOS>"]
    eos_id  = token_to_id["<EOS>"]
    special = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    samples = []
    for i in range(n):
        ids = model.generate(bos_id=bos_id, eos_id=eos_id,
                             max_new_tokens=model.max_seq_len,
                             temperature=temperature, top_p=top_p, device=device)
        samples.append("".join(vocab[t] for t in ids if t not in special))
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{n}")
    return samples


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(selfies_list):
    mols, qed, sa, mw, logp, hbd, hba = [], [], [], [], [], [], []
    for s in selfies_list:
        try:
            mol = Chem.MolFromSmiles(sf.decoder(s))
        except Exception:
            mol = None
        if mol is None:
            continue
        mols.append(mol)
        qed.append(QEDModule.qed(mol))
        if _SA_AVAILABLE:
            v = sascorer.calculateScore(mol)
            sa.append(v if v is not None else float("nan"))
        mw.append(Descriptors.MolWt(mol))
        logp.append(Descriptors.MolLogP(mol))
        hbd.append(Lipinski.NumHDonors(mol))
        hba.append(Lipinski.NumHAcceptors(mol))

    sa_clean = [v for v in sa if v == v]
    lip = sum(1 for m, lp, d, a in zip(mw, logp, hbd, hba)
              if m < 500 and lp <= 5 and d <= 5 and a <= 10)

    return {
        "mols":    mols,
        "qed":     qed,
        "sa":      sa_clean,
        "mw":      mw,
        "logp":    logp,
        "validity": len(mols) / len(selfies_list) if selfies_list else 0.0,
        "lipinski_pct": 100 * lip / len(mols) if mols else 0.0,
        "qed_084_pct":  100 * sum(1 for q in qed if q >= 0.84) / len(qed) if qed else 0.0,
        "sa_25_pct":    100 * sum(1 for v in sa_clean if v <= 2.5) / len(sa_clean) if sa_clean else 0.0,
        "mean_qed":  sum(qed) / len(qed) if qed else 0.0,
        "mean_sa":   sum(sa_clean) / len(sa_clean) if sa_clean else 0.0,
        "mean_mw":   sum(mw) / len(mw) if mw else 0.0,
        "mean_logp": sum(logp) / len(logp) if logp else 0.0,
    }


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_distributions(base, ft, out_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    panels = [
        (axes[0, 0], "qed",  "QED",            (0, 1),    20),
        (axes[0, 1], "sa",   "SA Score",        (1, 6),    20),
        (axes[1, 0], "mw",   "Molecular Weight (Da)", (100, 600), 25),
        (axes[1, 1], "logp", "logP",            (-2, 8),   20),
    ]

    for ax, key, title, xlim, bins in panels:
        b_vals = np.array(base[key])
        f_vals = np.array(ft[key])

        bin_edges = np.linspace(
            min(b_vals.min(), f_vals.min()),
            max(b_vals.max(), f_vals.max()),
            bins + 1,
        )

        ax.hist(b_vals, bins=bin_edges, color=BASE_COLOR, alpha=ALPHA,
                density=True, label="Base model")
        ax.hist(f_vals, bins=bin_edges, color=FT_COLOR,  alpha=ALPHA,
                density=True, label="Fine-tuned")

        # vertical means
        ax.axvline(b_vals.mean(), color=BASE_COLOR, linewidth=2, linestyle="--")
        ax.axvline(f_vals.mean(), color=FT_COLOR,   linewidth=2, linestyle="--")

        ax.set_title(title, fontsize=FONT_TITLE, fontweight="bold")
        ax.set_xlabel(title, fontsize=FONT_AXIS)
        ax.set_ylabel("Density", fontsize=FONT_AXIS)
        ax.set_xlim(xlim)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)

    fig.suptitle("Property Distributions: Base vs Fine-tuned Model",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_metrics_bar(base, ft, out_path):
    metrics = [
        ("Mean QED",           base["mean_qed"],      ft["mean_qed"],      1.0),
        ("Mean SA Score\n(lower=better)", base["mean_sa"], ft["mean_sa"],   6.0),
        ("Mean MW / 500",      base["mean_mw"] / 500, ft["mean_mw"] / 500, 1.0),
        ("Lipinski Pass %",    base["lipinski_pct"],  ft["lipinski_pct"],   100),
        ("QED ≥ 0.84 %",       base["qed_084_pct"],   ft["qed_084_pct"],    100),
        ("SA ≤ 2.5 %",         base["sa_25_pct"],     ft["sa_25_pct"],      100),
    ]

    labels    = [m[0] for m in metrics]
    base_vals = [m[1] for m in metrics]
    ft_vals   = [m[2] for m in metrics]
    maxvals   = [m[3] for m in metrics]

    # Normalise to [0,1] for uniform bar height
    base_norm = [b / mx for b, mx in zip(base_vals, maxvals)]
    ft_norm   = [f / mx for f, mx in zip(ft_vals,   maxvals)]

    x     = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(13, 6))
    bars_b = ax.bar(x - width / 2, base_norm, width, label="Base model",
                    color=BASE_COLOR, alpha=0.85)
    bars_f = ax.bar(x + width / 2, ft_norm,   width, label="Fine-tuned",
                    color=FT_COLOR,  alpha=0.85)

    # Annotate with raw values
    for bar, raw in zip(bars_b, base_vals):
        h = bar.get_height()
        label = f"{raw:.3f}" if raw < 10 else f"{raw:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                label, ha="center", va="bottom", fontsize=8, color=BASE_COLOR)

    for bar, raw in zip(bars_f, ft_vals):
        h = bar.get_height()
        label = f"{raw:.3f}" if raw < 10 else f"{raw:.1f}"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01,
                label, ha="center", va="bottom", fontsize=8, color=FT_COLOR)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Normalised score", fontsize=FONT_AXIS)
    ax.set_ylim(0, 1.18)
    ax.set_title("Key Metrics: Base vs Fine-tuned Model",
                 fontsize=FONT_TITLE, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def mol_to_svg(mol, w=300, h=260):
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().addStereoAnnotation = False
    d.DrawMolecule(mol)
    d.FinishDrawing()
    svg = d.GetDrawingText()
    if svg.startswith("<?xml"):
        svg = svg[svg.index("<svg"):]
    return svg


def plot_mol_grid(mols, title, out_path, n=12, cols=4, cell_w=300, cell_h=260, label_h=30):
    mols = [m for m in mols if m is not None][:n]
    rows = (len(mols) + cols - 1) // cols
    grid_w = cols * cell_w
    grid_h = rows * (cell_h + label_h) + 40   # extra for title

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{grid_w}" height="{grid_h}">'
    ]

    # Title
    parts.append(
        f'<text x="{grid_w // 2}" y="28" text-anchor="middle" '
        f'font-size="16" font-family="sans-serif" font-weight="bold" fill="#222">'
        f'{title}</text>'
    )

    for i, mol in enumerate(mols):
        row, col = divmod(i, cols)
        x = col * cell_w
        y = row * (cell_h + label_h) + 40
        svg = mol_to_svg(mol, cell_w, cell_h)
        svg = svg.replace("<svg ", f'<svg x="{x}" y="{y}" ', 1)
        parts.append(svg)

        try:
            qed = QEDModule.qed(mol)
            sa  = sascorer.calculateScore(mol) if _SA_AVAILABLE else None
            lbl = f"QED={qed:.2f}" + (f"  SA={sa:.1f}" if sa else "")
        except Exception:
            lbl = ""

        parts.append(
            f'<text x="{x + cell_w // 2}" y="{y + cell_h + 20}" '
            f'text-anchor="middle" font-size="10" font-family="monospace" fill="#555">'
            f'{lbl}</text>'
        )

    parts.append("</svg>")
    out_path.write_text("".join(parts), encoding="utf-8")
    print(f"Saved -> {out_path}")


def plot_loss_curve(ft_run_dir: Path, out_path: Path):
    val_log = ft_run_dir / "val_log.jsonl"
    if not val_log.exists():
        print("  val_log.jsonl not found, skipping loss curve")
        return

    records = [json.loads(l) for l in val_log.read_text().splitlines() if l.strip()]
    steps = [r["step"] for r in records]
    losses = [r["val_loss"] for r in records]
    best_step = steps[losses.index(min(losses))]
    best_loss = min(losses)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(steps, losses, color=FT_COLOR, linewidth=2, label="Val loss (fine-tune)")
    ax.axvline(best_step, color="green", linestyle="--", linewidth=1.5,
               label=f"Best ckpt (step {best_step}, loss={best_loss:.4f})")
    ax.set_xlabel("Step", fontsize=FONT_AXIS)
    ax.set_ylabel("Validation Loss", fontsize=FONT_AXIS)
    ax.set_title("Fine-tuning Validation Loss Curve", fontsize=FONT_TITLE, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base",        default="runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt")
    parser.add_argument("--finetuned",   default="runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt")
    parser.add_argument("--data_dir",    default="data/processed")
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--out_dir",     default="runs/zinc_selfies_4x512_druglike/comparison")
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else \
             ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    vocab        = load_vocab(args.data_dir)
    token_to_id  = {t: i for i, t in enumerate(vocab)}

    # ── Generate ──────────────────────────────────────────────────────────────
    print(f"\nLoading base model ...")
    model_base = load_model(args.base, vocab, token_to_id, device)
    print(f"Generating {args.num_samples} molecules from base model ...")
    samples_base = generate(model_base, vocab, token_to_id, args.num_samples, device)
    del model_base

    print(f"\nLoading fine-tuned model ...")
    model_ft = load_model(args.finetuned, vocab, token_to_id, device)
    print(f"Generating {args.num_samples} molecules from fine-tuned model ...")
    samples_ft = generate(model_ft, vocab, token_to_id, args.num_samples, device)
    del model_ft

    # Save raw samples
    (out_dir / "molecules_base.txt").write_text("\n".join(samples_base), encoding="utf-8")
    (out_dir / "molecules_finetuned.txt").write_text("\n".join(samples_ft), encoding="utf-8")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\nEvaluating base model ...")
    base = evaluate(samples_base)
    print("\nEvaluating fine-tuned model ...")
    ft   = evaluate(samples_ft)

    # Print summary table
    print("\n" + "=" * 52)
    print(f"{'Metric':<22} {'Base':>12} {'Fine-tuned':>12}")
    print("=" * 52)
    rows = [
        ("Validity",       f"{base['validity']:.4f}",       f"{ft['validity']:.4f}"),
        ("Mean QED",       f"{base['mean_qed']:.4f}",       f"{ft['mean_qed']:.4f}"),
        ("Mean SA",        f"{base['mean_sa']:.4f}",        f"{ft['mean_sa']:.4f}"),
        ("Mean MW (Da)",   f"{base['mean_mw']:.1f}",        f"{ft['mean_mw']:.1f}"),
        ("Mean logP",      f"{base['mean_logp']:.2f}",      f"{ft['mean_logp']:.2f}"),
        ("Lipinski %",     f"{base['lipinski_pct']:.1f}%",  f"{ft['lipinski_pct']:.1f}%"),
        ("QED ≥ 0.84 %",   f"{base['qed_084_pct']:.1f}%",  f"{ft['qed_084_pct']:.1f}%"),
        ("SA ≤ 2.5 %",     f"{base['sa_25_pct']:.1f}%",    f"{ft['sa_25_pct']:.1f}%"),
    ]
    for label, b, f in rows:
        print(f"  {label:<20} {b:>12} {f:>12}")
    print("=" * 52)

    # Save summary JSON
    (out_dir / "comparison.json").write_text(json.dumps({
        "base":      {k: v for k, v in base.items() if k != "mols"},
        "finetuned": {k: v for k, v in ft.items()   if k != "mols"},
    }, indent=2), encoding="utf-8")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("\nGenerating plots ...")
    plot_distributions(base, ft, out_dir / "distributions.png")
    plot_metrics_bar(base, ft,   out_dir / "metrics_bar.png")
    plot_mol_grid(base["mols"],  "Base Model — Generated Molecules",
                  out_dir / "mol_grid_base.svg")
    plot_mol_grid(ft["mols"],    "Fine-tuned Model — Generated Molecules",
                  out_dir / "mol_grid_finetuned.svg")
    plot_loss_curve(Path(args.finetuned).parents[1], out_dir / "loss_curve.png")

    print(f"\nAll outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
