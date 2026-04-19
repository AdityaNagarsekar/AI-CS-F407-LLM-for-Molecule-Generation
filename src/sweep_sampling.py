"""
Post-hoc sampling hyperparameter sweep.

Varies temperature and top-p independently and tracks how generated molecule
quality changes. No retraining — just different sampling strategies at
inference time.

Metrics tracked per (temperature, top_p) combination:
    validity, uniqueness, novelty, mean QED, mean SA, mean MW, mean logP,
    Tanimoto diversity, scaffold novelty, Lipinski pass rate,
    mean token length, QED >= 0.84 %, SA <= 2.5 %

Outputs (out_dir/):
    sweep_results.json          — all scalar metrics per combination
    heatmap_<metric>.png        — grid heatmap: temperature x top_p
    line_temperature.png        — metrics vs temperature (top_p fixed at best)
    line_top_p.png              — metrics vs top_p (temperature fixed at best)
    sweep_summary.txt           — best combination per metric

Usage:
    python src/sweep_sampling.py \
        --checkpoint runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
        --num_samples 200

    # Custom grid:
    python src/sweep_sampling.py \
        --checkpoint runs/zinc_selfies_4x512_druglike/checkpoints/ckpt_best.pt \
        --temperatures 0.7 0.8 0.9 1.0 1.1 1.2 \
        --top_ps 0.7 0.8 0.9 0.95 1.0 \
        --num_samples 300
"""
import argparse
import json
import random
import sys
from itertools import product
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
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import BulkTanimotoSimilarity

try:
    from rdkit.Contrib.SA_Score import sascorer
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab

RDLogger.DisableLog("rdApp.*")

DEFAULT_TEMPERATURES = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
DEFAULT_TOP_PS       = [0.7, 0.8, 0.9, 0.95, 1.0]

# Metrics to plot as heatmaps
HEATMAP_METRICS = [
    ("validity",          "Validity",              True),   # (key, label, higher_is_better)
    ("uniqueness",        "Uniqueness",             True),
    ("mean_qed",          "Mean QED",               True),
    ("mean_sa",           "Mean SA Score",          False),
    ("tanimoto_diversity","Tanimoto Diversity",      True),
    ("scaffold_novelty",  "Scaffold Novelty",       True),
    ("lipinski_pct",      "Lipinski Pass %",        True),
    ("qed_084_pct",       "QED ≥ 0.84 %",           True),
    ("sa_25_pct",         "SA ≤ 2.5 %",             True),
    ("mean_token_length", "Mean Token Length",      None),
    ("mean_mw",           "Mean MW (Da)",           None),
    ("mean_logp",         "Mean logP",              None),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def selfies_to_mol(s):
    try:
        return Chem.MolFromSmiles(sf.decoder(s))
    except Exception:
        return None


def canonical_smiles(mol):
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold(mol):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        return ""


def compute_diversity(fps):
    if len(fps) < 2:
        return 0.0
    indices = list(range(len(fps)))
    random.shuffle(indices)
    sample = indices[:min(500, len(indices))]
    sims = []
    for i in sample:
        others = [fps[j] for j in indices if j != i][:50]
        if others:
            sims.extend(BulkTanimotoSimilarity(fps[i], others))
    return 1.0 - (sum(sims) / len(sims)) if sims else 0.0


# ── Generation ────────────────────────────────────────────────────────────────

def generate(model, vocab, token_to_id, n, device, temperature, top_p):
    bos_id  = token_to_id["<BOS>"]
    eos_id  = token_to_id["<EOS>"]
    special = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    samples = []
    for _ in range(n):
        ids = model.generate(bos_id=bos_id, eos_id=eos_id,
                             max_new_tokens=model.max_seq_len,
                             temperature=temperature, top_p=top_p,
                             device=device)
        samples.append("".join(vocab[t] for t in ids if t not in special))
    return samples


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate(selfies_list, train_smi, train_scaffolds):
    mols, canon = [], []
    for s in selfies_list:
        mol = selfies_to_mol(s)
        if mol is not None:
            mols.append(mol)
            canon.append(canonical_smiles(mol))

    n_gen = len(selfies_list)
    if not mols:
        return {k: 0.0 for k, *_ in HEATMAP_METRICS}

    unique_smi     = set(canon)
    novel_smi      = unique_smi - train_smi
    validity       = len(mols) / n_gen
    uniqueness     = len(unique_smi) / len(mols)
    novelty        = len(novel_smi) / len(unique_smi) if unique_smi else 0.0

    qed_vals  = [QEDModule.qed(m) for m in mols]
    mw_vals   = [Descriptors.MolWt(m) for m in mols]
    logp_vals = [Descriptors.MolLogP(m) for m in mols]
    hbd_vals  = [Lipinski.NumHDonors(m) for m in mols]
    hba_vals  = [Lipinski.NumHAcceptors(m) for m in mols]
    tok_lens  = [len(list(sf.split_selfies(s))) for s in selfies_list if s.strip()]

    sa_vals = []
    if _SA_AVAILABLE:
        for m in mols:
            v = sascorer.calculateScore(m)
            if v is not None:
                sa_vals.append(v)

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048) for m in mols]
    diversity = compute_diversity(fps)

    gen_scaffolds  = {murcko_scaffold(m) for m in mols}
    novel_scaffolds = gen_scaffolds - train_scaffolds
    scaffold_nov   = len(novel_scaffolds) / len(gen_scaffolds) if gen_scaffolds else 0.0

    lip_pass = sum(
        1 for mw, lp, hbd, hba in zip(mw_vals, logp_vals, hbd_vals, hba_vals)
        if mw < 500 and lp <= 5 and hbd <= 5 and hba <= 10
    )

    mean_sa = sum(sa_vals) / len(sa_vals) if sa_vals else None

    return {
        "validity":           validity,
        "uniqueness":         uniqueness,
        "novelty":            novelty,
        "mean_qed":           sum(qed_vals) / len(qed_vals),
        "mean_sa":            mean_sa,
        "mean_mw":            sum(mw_vals) / len(mw_vals),
        "mean_logp":          sum(logp_vals) / len(logp_vals),
        "tanimoto_diversity": diversity,
        "scaffold_novelty":   scaffold_nov,
        "lipinski_pct":       100 * lip_pass / len(mols),
        "qed_084_pct":        100 * sum(1 for q in qed_vals if q >= 0.84) / len(qed_vals),
        "sa_25_pct":          100 * sum(1 for v in sa_vals if v <= 2.5) / len(sa_vals) if sa_vals else 0.0,
        "mean_token_length":  sum(tok_lens) / len(tok_lens) if tok_lens else 0.0,
        "n_valid":            len(mols),
        "n_generated":        n_gen,
        # Raw distributions — kept for post-hoc stats and FCD
        "qed_values":   qed_vals,
        "sa_values":    sa_vals,
        "mw_values":    mw_vals,
        "logp_values":  logp_vals,
        "token_lengths": tok_lens,
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_heatmaps(results, temperatures, top_ps, out_dir):
    """One heatmap per metric: rows=temperature, cols=top_p."""
    T_labels  = [str(t) for t in temperatures]
    P_labels  = [str(p) for p in top_ps]

    for key, label, higher_better in HEATMAP_METRICS:
        matrix = np.full((len(temperatures), len(top_ps)), np.nan)
        for i, temp in enumerate(temperatures):
            for j, top_p in enumerate(top_ps):
                v = results[(temp, top_p)].get(key)
                if v is not None:
                    matrix[i, j] = v

        fig, ax = plt.subplots(figsize=(max(5, len(top_ps) * 1.2),
                                        max(4, len(temperatures) * 0.9)))
        cmap = "RdYlGn" if higher_better is True else \
               "RdYlGn_r" if higher_better is False else "viridis"
        im = ax.imshow(matrix, cmap=cmap, aspect="auto")

        ax.set_xticks(range(len(top_ps)))
        ax.set_xticklabels(P_labels, fontsize=9)
        ax.set_yticks(range(len(temperatures)))
        ax.set_yticklabels(T_labels, fontsize=9)
        ax.set_xlabel("top_p", fontsize=10)
        ax.set_ylabel("temperature", fontsize=10)
        ax.set_title(f"{label}\n(rows=temperature, cols=top_p)", fontsize=11)

        # Annotate cells
        for i in range(len(temperatures)):
            for j in range(len(top_ps)):
                v = matrix[i, j]
                if not np.isnan(v):
                    txt = f"{v:.2f}" if v < 100 else f"{v:.0f}"
                    ax.text(j, i, txt, ha="center", va="center",
                            fontsize=8, color="black")

        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        fig.tight_layout()
        fname = f"heatmap_{key}.png"
        fig.savefig(out_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved heatmaps -> {out_dir}/heatmap_*.png")


def plot_line(results, fixed_param, fixed_values, vary_values, vary_label,
              fixed_label, out_dir, fname):
    """Line plot: x = varying param, one line per fixed param value."""
    metrics_to_plot = [m for m in HEATMAP_METRICS
                       if m[0] not in ("mean_mw", "mean_logp", "mean_token_length")]

    ncols = 3
    nrows = (len(metrics_to_plot) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    cmap = plt.cm.tab10(np.linspace(0, 1, len(fixed_values)))

    for idx, (key, label, _) in enumerate(metrics_to_plot):
        ax = axes[idx]
        for fv, color in zip(fixed_values, cmap):
            vals = []
            for vv in vary_values:
                if fixed_param == "temperature":
                    v = results[(fv, vv)].get(key)
                else:
                    v = results[(vv, fv)].get(key)
                vals.append(v if v is not None else np.nan)
            ax.plot(vary_values, vals, marker="o", linewidth=2, markersize=5,
                    color=color, label=f"{fixed_label}={fv}")
        ax.set_title(label, fontsize=10)
        ax.set_xlabel(vary_label, fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.25)

    for idx in range(len(metrics_to_plot), len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"Metrics vs {vary_label}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_dir / fname}")


def write_summary(results, temperatures, top_ps, out_dir):
    """Print and save the best (temp, top_p) combination per metric."""
    lines = ["Best (temperature, top_p) per metric\n" + "=" * 50]
    for key, label, higher_better in HEATMAP_METRICS:
        if higher_better is None:
            continue
        best_combo = None
        best_val   = None
        for temp in temperatures:
            for top_p in top_ps:
                v = results[(temp, top_p)].get(key)
                if v is None:
                    continue
                if best_val is None or (higher_better and v > best_val) or \
                        (not higher_better and v < best_val):
                    best_val   = v
                    best_combo = (temp, top_p)
        if best_combo:
            lines.append(f"  {label:<25} temp={best_combo[0]}  top_p={best_combo[1]}"
                         f"  value={best_val:.4f}")

    summary = "\n".join(lines)
    print("\n" + summary)
    (out_dir / "sweep_summary.txt").write_text(summary, encoding="utf-8")
    print(f"Saved -> {out_dir / 'sweep_summary.txt'}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",   required=True)
    parser.add_argument("--data_dir",     default="data/processed")
    parser.add_argument("--num_samples",  type=int, default=200)
    parser.add_argument("--temperatures", type=float, nargs="+",
                        default=DEFAULT_TEMPERATURES)
    parser.add_argument("--top_ps",       type=float, nargs="+",
                        default=DEFAULT_TOP_PS)
    parser.add_argument("--out_dir",      default=None)
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else \
             ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt_path = Path(args.checkpoint)
    out_dir   = Path(args.out_dir) if args.out_dir else \
                ckpt_path.parents[1] / "sampling_sweep"
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab       = load_vocab(args.data_dir)
    token_to_id = {t: i for i, t in enumerate(vocab)}

    # Load training data for novelty checks
    train_path = Path(args.data_dir) / "train_selfies.txt"
    train_selfies = [s for s in train_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    print("Building training SMILES + scaffold sets ...")
    train_smi, train_scaffolds = set(), set()
    for s in train_selfies[:50_000]:
        mol = selfies_to_mol(s)
        if mol:
            train_smi.add(canonical_smiles(mol))
            train_scaffolds.add(murcko_scaffold(mol))
    print(f"  {len(train_smi):,} training SMILES, {len(train_scaffolds):,} scaffolds")

    # Load model
    ckpt  = torch.load(args.checkpoint, map_location=device)
    cfg   = ckpt["config"]["model"]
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

    temperatures = sorted(args.temperatures)
    top_ps       = sorted(args.top_ps)
    combos       = list(product(temperatures, top_ps))
    total        = len(combos)

    print(f"\nSweep: {len(temperatures)} temperatures × {len(top_ps)} top_p values "
          f"= {total} combinations × {args.num_samples} samples each")
    print(f"Temperatures : {temperatures}")
    print(f"top_p values : {top_ps}\n")

    samples_dir = out_dir / "samples"
    samples_dir.mkdir(exist_ok=True)

    results = {}
    for idx, (temp, top_p) in enumerate(combos, 1):
        print(f"[{idx:>2}/{total}] temp={temp}  top_p={top_p} ...", end="  ", flush=True)
        samples = generate(model, vocab, token_to_id, args.num_samples,
                           device, temp, top_p)

        # Save raw SELFIES for every combination.  FCD requires the full SMILES
        # list and cannot be recomputed from the scalar metrics alone.
        tag = f"temp{temp}_topp{top_p}"
        (samples_dir / f"samples_{tag}.txt").write_text(
            "\n".join(samples), encoding="utf-8")

        metrics = evaluate(samples, train_smi, train_scaffolds)
        results[(temp, top_p)] = metrics
        sa_str = f"{metrics['mean_sa']:.2f}" if metrics['mean_sa'] is not None else "N/A"
        print(f"valid={metrics['validity']:.3f}  QED={metrics['mean_qed']:.3f}  "
              f"SA={sa_str}  "
              f"div={metrics['tanimoto_diversity']:.3f}")

    # ── Save JSON (summary metrics + raw per-molecule distributions) ──────────
    json_out = {}
    for (t, p), v in results.items():
        key = f"temp={t}_top_p={p}"
        # Save full distributions alongside means so any stat can be recomputed
        json_out[key] = v
    (out_dir / "sweep_results.json").write_text(
        json.dumps(json_out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'sweep_results.json'}")
    print(f"Saved samples -> {samples_dir}/ ({len(combos)} files)")

    # ── Plots ─────────────────────────────────────────────────────────────────
    print("Generating plots ...")
    plot_heatmaps(results, temperatures, top_ps, out_dir)

    # Lines: vary temperature, one line per top_p
    plot_line(results,
              fixed_param="top_p",     fixed_values=top_ps,
              vary_values=temperatures, vary_label="Temperature",
              fixed_label="top_p",     out_dir=out_dir,
              fname="line_temperature.png")

    # Lines: vary top_p, one line per temperature
    plot_line(results,
              fixed_param="temperature", fixed_values=temperatures,
              vary_values=top_ps,        vary_label="top_p",
              fixed_label="temp",        out_dir=out_dir,
              fname="line_top_p.png")

    write_summary(results, temperatures, top_ps, out_dir)
    print(f"\nAll sweep outputs saved to {out_dir}")


if __name__ == "__main__":
    main()
