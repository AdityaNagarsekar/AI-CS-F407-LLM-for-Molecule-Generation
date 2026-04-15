"""
Compute additional post-hoc metrics from saved sample files and generate
supplementary analysis plots.

New scalar metrics (patched into all JSONs):
    mean_tpsa            — topological polar surface area
    mean_rotbonds        — rotatable bond count
    veber_pass_rate      — fraction with TPSA≤140 AND RotBonds≤10
    mean_ring_count      — average number of rings
    mean_aromatic_frac   — fraction of rings that are aromatic
    mean_nn_tanimoto     — mean nearest-neighbour Tanimoto to training set

Plots saved to <analysis_dir>/extras/:
    context_length_quality_checkpoints_base.png
    context_length_quality_checkpoints_finetuned.png
    context_length_quality_layers.png
    context_length_quality_autoregressive.png
    property_correlation_base.png
    property_correlation_finetuned.png
    qed_sa_scatter.png
    tpsa_distribution.png
    nn_tanimoto_evolution.png
    cross_tanimoto.png
    sweep_extra_heatmaps_base.png          (if sweep data available)
    sweep_extra_heatmaps_finetuned.png

Usage:
    python src/compute_posthoc_extras.py
    python src/compute_posthoc_extras.py --analysis_dir runs/analysis_full
    python src/compute_posthoc_extras.py --skip_nn    # skip NN Tanimoto (slower)
"""
import argparse
import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, QED as QEDModule, rdMolDescriptors
from rdkit.DataStructs import BulkTanimotoSimilarity

RDLogger.DisableLog("rdApp.*")

try:
    from rdkit.Contrib.SA_Score import sascorer
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False


# ── Molecular helpers ─────────────────────────────────────────────────────────

def selfies_to_mol(s):
    try:
        return Chem.MolFromSmiles(sf.decoder(s))
    except Exception:
        return None


def mol_fp(mol):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)


def _mean(lst):
    return sum(lst) / len(lst) if lst else None


# ── Per-file extras computation ───────────────────────────────────────────────

def compute_extras(selfies_list, train_fps=None):
    """
    Compute new per-molecule metrics from a list of SELFIES strings.

    Returns:
        scalars  — dict of mean/rate values suitable for JSON patching
        per_mol  — dict of per-molecule lists (for plotting):
                   token_lengths, qed, sa, mw, logp, tpsa, rotbonds,
                   ring_count, aromatic_frac, nn_tanimoto
    """
    per_mol = {k: [] for k in (
        "token_lengths", "qed", "sa", "mw", "logp",
        "tpsa", "rotbonds", "ring_count", "aromatic_frac", "nn_tanimoto",
    )}

    for s in selfies_list:
        per_mol["token_lengths"].append(len(list(sf.split_selfies(s))))
        mol = selfies_to_mol(s)
        if mol is None:
            continue

        per_mol["qed"].append(QEDModule.qed(mol))
        per_mol["mw"].append(Descriptors.MolWt(mol))
        per_mol["logp"].append(Descriptors.MolLogP(mol))

        tpsa    = rdMolDescriptors.CalcTPSA(mol)
        rotb    = rdMolDescriptors.CalcNumRotatableBonds(mol)
        nrings  = mol.GetRingInfo().NumRings()
        narom   = rdMolDescriptors.CalcNumAromaticRings(mol)

        per_mol["tpsa"].append(tpsa)
        per_mol["rotbonds"].append(rotb)
        per_mol["ring_count"].append(nrings)
        per_mol["aromatic_frac"].append(narom / nrings if nrings > 0 else 0.0)

        if _SA_AVAILABLE:
            v = sascorer.calculateScore(mol)
            if v is not None:
                per_mol["sa"].append(v)

        if train_fps is not None:
            fp   = mol_fp(mol)
            sims = BulkTanimotoSimilarity(fp, train_fps)
            per_mol["nn_tanimoto"].append(max(sims) if sims else 0.0)

    tp = per_mol["tpsa"]
    rb = per_mol["rotbonds"]
    veber_pairs = list(zip(tp, rb))

    scalars = {
        "mean_tpsa":          _mean(tp),
        "mean_rotbonds":      _mean(rb),
        "veber_pass_rate":    (sum(1 for t, r in veber_pairs if t <= 140 and r <= 10)
                               / len(veber_pairs) if veber_pairs else None),
        "mean_ring_count":    _mean(per_mol["ring_count"]),
        "mean_aromatic_frac": _mean(per_mol["aromatic_frac"]),
        "mean_nn_tanimoto":   _mean(per_mol["nn_tanimoto"]) if per_mol["nn_tanimoto"] else None,
    }
    return scalars, per_mol


def load_selfies(path):
    return [s.strip() for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


# ── JSON patching (mirrors compute_fcd_posthoc) ───────────────────────────────

def _patch_ckpt(data, step, scalars):
    for entry in data:
        if entry.get("step") == step:
            entry.setdefault("metrics", {}).update(scalars)
    return data


def _patch_layer(data, model_key, n_layers, scalars):
    for entry in data.get(model_key, []):
        if entry.get("n_layers") == n_layers:
            entry.setdefault("metrics", {}).update(scalars)
    return data


def _patch_autoregressive(data, layer_k, scalars):
    for entry in data.get("layer_summary", []):
        if entry.get("layer") == layer_k:
            entry.setdefault("metrics", {}).update(scalars)
    return data


def _patch_sweep(data, key, scalars):
    entry = data.setdefault(key, {})
    entry.update(scalars)
    return data


def _patch_comparison(data, tag, scalars):
    data.setdefault(tag, {}).update(scalars)
    return data


def apply_patch(json_path, patch_fn, scalars):
    json_path = Path(json_path)
    if not json_path.exists():
        return
    data = json.loads(json_path.read_text(encoding="utf-8"))
    result = patch_fn(data, scalars)
    if result is not None:
        data = result
    json_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


# ── File discovery (same structure as compute_fcd_posthoc) ───────────────────

def discover_tasks(analysis_dir):
    """
    Returns list of dicts:
        label, samples (Path), json_file (Path), patch_fn
    """
    tasks = []
    analysis_dir = Path(analysis_dir)

    for ckpt_tag in ["base/checkpoints_early", "base/checkpoints_full"]:
        d = analysis_dir / ckpt_tag
        if not d.exists():
            continue
        jf = d / "checkpoint_evolution_full.json"
        for f in sorted(d.glob("samples_step*.txt")):
            step = int(f.stem.replace("samples_step", ""))
            tasks.append({
                "label":    f"checkpoints/{ckpt_tag.split('/')[-1]}/step{step}",
                "samples":  f,
                "json_file": jf,
                "patch_fn": lambda data, sc, s=step: _patch_ckpt(data, s, sc),
            })

    for model_dir in ["base/layers", "finetuned/layers"]:
        d = analysis_dir / model_dir
        if not d.exists():
            continue
        jf = d / "layer_analysis_full.json"
        for f in sorted(d.glob("samples_*_layer*.txt")):
            parts   = f.stem.split("_layer")
            model_tag = parts[0].replace("samples_", "")
            layer_k   = int(parts[1])
            json_key  = "best_checkpoint" if "best" in model_tag else "random_init"
            tasks.append({
                "label":    f"{model_dir}/{model_tag}/layer{layer_k}",
                "samples":  f,
                "json_file": jf,
                "patch_fn": lambda data, sc, jk=json_key, k=layer_k:
                            _patch_layer(data, jk, k, sc),
            })

    for model_dir in ["base/autoregressive", "finetuned/autoregressive"]:
        d = analysis_dir / model_dir
        if not d.exists():
            continue
        jf = d / "layerwise_autoregressive_metric_evolution.json"
        for f in sorted(d.glob("autoregressive_layer_*.txt")):
            layer_k = int(f.stem.split("_layer_")[1])
            tasks.append({
                "label":    f"{model_dir}/layer{layer_k}",
                "samples":  f,
                "json_file": jf,
                "patch_fn": lambda data, sc, k=layer_k: _patch_autoregressive(data, k, sc),
            })

    comp_dir = analysis_dir / "comparison"
    if comp_dir.exists():
        jf = comp_dir / "comparison.json"
        for tag in ["base", "finetuned"]:
            f = comp_dir / f"molecules_{tag}.txt"
            if f.exists():
                tasks.append({
                    "label":    f"comparison/{tag}",
                    "samples":  f,
                    "json_file": jf,
                    "patch_fn": lambda data, sc, t=tag: _patch_comparison(data, t, sc),
                })

    for model_dir in ["base/sampling_sweep", "finetuned/sampling_sweep"]:
        d = analysis_dir / model_dir / "samples"
        if not d.exists():
            continue
        jf = analysis_dir / model_dir / "sweep_results.json"
        for f in sorted(d.glob("samples_temp*_topp*.txt")):
            stem  = f.stem.replace("samples_", "")
            parts = stem.split("_topp")
            temp  = float(parts[0].replace("temp", ""))
            top_p = float(parts[1])
            key   = f"temp={temp}_top_p={top_p}"
            tasks.append({
                "label":    f"{model_dir}/{stem}",
                "samples":  f,
                "json_file": jf,
                "patch_fn": lambda data, sc, k=key: _patch_sweep(data, k, sc),
            })

    return tasks


# ── Plotting helpers ──────────────────────────────────────────────────────────

def _binned_mean(x, y, n_bins=8):
    """Bin x into n_bins, return (bin_centres, mean_y, std_y)."""
    x, y = np.array(x), np.array(y)
    lo, hi = np.percentile(x, 2), np.percentile(x, 98)
    edges  = np.linspace(lo, hi, n_bins + 1)
    centres, means, stds = [], [], []
    for i in range(n_bins):
        mask = (x >= edges[i]) & (x < edges[i + 1])
        if mask.sum() >= 3:
            centres.append((edges[i] + edges[i + 1]) / 2)
            means.append(y[mask].mean())
            stds.append(y[mask].std())
    return np.array(centres), np.array(means), np.array(stds)


# ── Plot functions ────────────────────────────────────────────────────────────

def plot_context_length_quality(entries, title, out_path):
    """
    entries: list of (label, per_mol dict)
    Plots token_length vs QED and vs SA (binned) for each entry.
    """
    metrics = [("qed", "Mean QED"), ("sa", "Mean SA Score (↓ better)")]
    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    cmap = plt.cm.viridis(np.linspace(0, 1, max(len(entries), 2)))

    for ax, (key, ylabel) in zip(axes, metrics):
        for (label, pm), color in zip(entries, cmap):
            lengths = pm["token_lengths"]
            vals    = pm[key]
            if len(lengths) < 10 or len(vals) < 10:
                continue
            # pair token_lengths with vals — since validity≈1 they should match
            n_common = min(len(lengths), len(vals))
            cx, my, sy = _binned_mean(lengths[:n_common], vals[:n_common])
            if len(cx) < 2:
                continue
            ax.plot(cx, my, marker="o", linewidth=2, markersize=5,
                    color=color, label=label)
            ax.fill_between(cx, my - sy, my + sy, alpha=0.12, color=color)

        ax.set_xlabel("Token length (SELFIES symbols)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=11)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(True, alpha=0.25)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_property_correlation(per_mol, label, out_path):
    """Pearson correlation heatmap across key properties."""
    keys   = ["token_lengths", "qed", "sa", "mw", "logp", "tpsa", "rotbonds", "ring_count"]
    labels = ["Token len", "QED", "SA score", "MW", "logP", "TPSA", "RotBonds", "Rings"]

    # Build matrix of available per-molecule arrays (trim to equal length)
    cols, col_labels = [], []
    for k, lbl in zip(keys, labels):
        v = per_mol.get(k, [])
        if len(v) >= 20:
            cols.append(np.array(v, dtype=float))
            col_labels.append(lbl)

    if len(cols) < 2:
        print(f"  Not enough data for correlation plot: {label}")
        return

    n = min(len(c) for c in cols)
    mat = np.column_stack([c[:n] for c in cols])
    corr = np.corrcoef(mat.T)

    fig, ax = plt.subplots(figsize=(max(5, len(col_labels) * 0.9),
                                    max(4, len(col_labels) * 0.9)))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=9)
    ax.set_yticks(range(len(col_labels)))
    ax.set_yticklabels(col_labels, fontsize=9)

    for i in range(len(col_labels)):
        for j in range(len(col_labels)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                    fontsize=7.5, color="black")

    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label="Pearson r")
    ax.set_title(f"Property Correlation — {label}", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_qed_sa_scatter(entries, out_path):
    """
    Scatter QED vs SA for multiple sets.
    entries: list of (label, per_mol, color)
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, pm, color in entries:
        qed = np.array(pm["qed"])
        sa  = np.array(pm["sa"])
        n   = min(len(qed), len(sa))
        if n < 2:
            continue
        ax.scatter(qed[:n], sa[:n], alpha=0.25, s=10, color=color, label=label)
        # Mean marker
        ax.scatter([qed[:n].mean()], [sa[:n].mean()], s=120, color=color,
                   edgecolors="black", linewidth=1.2, zorder=5)

    # Drug-likeness target region
    ax.axvline(0.84, color="gray", linestyle="--", linewidth=1, alpha=0.6,
               label="QED ≥ 0.84")
    ax.axhline(2.5,  color="gray", linestyle=":",  linewidth=1, alpha=0.6,
               label="SA ≤ 2.5")

    ax.set_xlabel("QED (higher = more drug-like)", fontsize=11)
    ax.set_ylabel("SA Score (lower = easier to synthesise)", fontsize=11)
    ax.set_title("Drug-likeness vs Synthetic Accessibility", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_tpsa_distribution(entries, out_path):
    """
    Overlaid TPSA histograms, one per entry.
    entries: list of (label, per_mol, color)
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, pm, color in entries:
        vals = np.array(pm["tpsa"])
        if len(vals) < 2:
            continue
        ax.hist(vals, bins=30, density=True, alpha=0.45, color=color, label=label)
        ax.axvline(vals.mean(), color=color, linewidth=2, linestyle="--")

    ax.axvline(140, color="black", linewidth=1.5, linestyle=":", label="Veber limit (140 Å²)")
    ax.set_xlabel("Topological Polar Surface Area (Å²)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title("TPSA Distribution", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_nn_tanimoto_evolution(step_nn_pairs, title, out_path):
    """
    Line plot of mean NN Tanimoto to training vs step/layer.
    step_nn_pairs: list of (x_label, mean_nn_tanimoto)
    """
    labels = [str(p[0]) for p in step_nn_pairs]
    vals   = [p[1] for p in step_nn_pairs if p[1] is not None]
    xs     = [i for i, p in enumerate(step_nn_pairs) if p[1] is not None]

    if len(vals) < 2:
        print(f"  Not enough NN Tanimoto data for {title}")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(xs, vals, marker="o", linewidth=2, markersize=7, color="steelblue")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Mean NN Tanimoto to training", fontsize=10)
    ax.set_title(f"{title}\n(lower = more different from training)", fontsize=11)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_cross_tanimoto(base_smiles, ft_smiles, out_path):
    """
    Distribution of max Tanimoto similarity between base-generated and
    finetuned-generated sets (one value per base molecule).
    """
    def smi_to_fp(smi_list):
        fps = []
        for s in smi_list:
            mol = Chem.MolFromSmiles(s)
            if mol:
                fps.append(mol_fp(mol))
        return fps

    base_fps = smi_to_fp(base_smiles)
    ft_fps   = smi_to_fp(ft_smiles)

    if len(base_fps) < 2 or len(ft_fps) < 2:
        print("  Not enough valid SMILES for cross-Tanimoto plot")
        return

    # For each base mol, max similarity to any finetuned mol
    max_sims_b2f = [max(BulkTanimotoSimilarity(fp, ft_fps)) for fp in base_fps]
    # And vice versa
    max_sims_f2b = [max(BulkTanimotoSimilarity(fp, base_fps)) for fp in ft_fps]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, sims, title in [
        (axes[0], max_sims_b2f, "Base → Fine-tuned\n(max sim of each base mol to FT set)"),
        (axes[1], max_sims_f2b, "Fine-tuned → Base\n(max sim of each FT mol to base set)"),
    ]:
        ax.hist(sims, bins=30, color="mediumpurple", alpha=0.75, edgecolor="white")
        ax.axvline(np.mean(sims), color="black", linewidth=2, linestyle="--",
                   label=f"Mean = {np.mean(sims):.3f}")
        ax.set_xlabel("Max Tanimoto similarity", fontsize=10)
        ax.set_ylabel("Count", fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.2)

    fig.suptitle("Cross-Set Tanimoto Similarity: Base vs Fine-tuned",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


def plot_sweep_extra_heatmaps(sweep_data, temperatures, top_ps, extra_metrics, out_path):
    """
    Heatmaps for TPSA, Veber pass rate, ring count across temp×top_p grid.
    extra_metrics: list of (key, label)
    sweep_data: dict[(temp, top_p) -> scalars]
    """
    n = len(extra_metrics)
    if n == 0:
        return
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for idx, (key, label) in enumerate(extra_metrics):
        ax = axes[idx]
        matrix = np.full((len(temperatures), len(top_ps)), np.nan)
        for i, t in enumerate(temperatures):
            for j, p in enumerate(top_ps):
                v = sweep_data.get((t, p), {}).get(key)
                if v is not None:
                    matrix[i, j] = v

        im = ax.imshow(matrix, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(top_ps)))
        ax.set_xticklabels([str(p) for p in top_ps], fontsize=9)
        ax.set_yticks(range(len(temperatures)))
        ax.set_yticklabels([str(t) for t in temperatures], fontsize=9)
        ax.set_xlabel("top_p", fontsize=9)
        ax.set_ylabel("temperature", fontsize=9)
        ax.set_title(label, fontsize=10)
        for i in range(len(temperatures)):
            for j in range(len(top_ps)):
                v = matrix[i, j]
                if not np.isnan(v):
                    ax.text(j, i, f"{v:.2f}" if v < 100 else f"{v:.0f}",
                            ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Extra Metrics Sweep Heatmaps", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis_dir", default="runs/analysis_full")
    parser.add_argument("--data_dir",     default="data/processed")
    parser.add_argument("--skip_nn",      action="store_true",
                        help="Skip NN Tanimoto computation (faster but loses that metric)")
    parser.add_argument("--n_train_fps",  type=int, default=5000,
                        help="Number of training fingerprints for NN Tanimoto")
    parser.add_argument("--seed",         type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    analysis_dir = Path(args.analysis_dir)
    extras_dir   = analysis_dir / "extras"
    extras_dir.mkdir(parents=True, exist_ok=True)

    # ── Load training fingerprints for NN Tanimoto ────────────────────────────
    train_fps = None
    if not args.skip_nn:
        print("Loading training fingerprints for NN Tanimoto ...")
        train_path    = Path(args.data_dir) / "train_selfies.txt"
        train_selfies = [s.strip() for s in
                         train_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        train_fps = []
        for s in train_selfies:
            mol = selfies_to_mol(s)
            if mol:
                train_fps.append(mol_fp(mol))
            if len(train_fps) >= args.n_train_fps:
                break
        print(f"  Loaded {len(train_fps):,} training fingerprints")

    # ── Discover all sample files ─────────────────────────────────────────────
    tasks = discover_tasks(analysis_dir)
    print(f"\nFound {len(tasks)} sample files\n")

    # ── Process each file: compute extras, patch JSON ─────────────────────────
    all_extras = {}   # label -> (scalars, per_mol)

    for i, task in enumerate(tasks, 1):
        path  = task["samples"]
        label = task["label"]
        print(f"[{i:>2}/{len(tasks)}] {label} ...", end="  ", flush=True)

        selfies_list = load_selfies(path)
        if not selfies_list:
            print("empty, skip")
            continue

        scalars, per_mol = compute_extras(selfies_list, train_fps)
        all_extras[label] = (scalars, per_mol)

        # Report key scalars
        tpsa_s  = f"{scalars['mean_tpsa']:.1f}" if scalars["mean_tpsa"] else "N/A"
        veber_s = f"{scalars['veber_pass_rate']:.3f}" if scalars["veber_pass_rate"] else "N/A"
        nn_s    = (f"{scalars['mean_nn_tanimoto']:.3f}"
                   if scalars["mean_nn_tanimoto"] is not None else "—")
        print(f"TPSA={tpsa_s}  Veber={veber_s}  NN_sim={nn_s}")

        apply_patch(task["json_file"], task["patch_fn"], scalars)

    # Save extras summary
    summary = {k: v[0] for k, v in all_extras.items()}
    (analysis_dir / "extras_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved extras summary -> {analysis_dir / 'extras_results.json'}")

    # ─────────────────────────────────────────────────────────────────────────
    # PLOTS
    # ─────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("Generating extra plots ...")
    print("=" * 60)

    BASE_COLOR = "#4C72B0"
    FT_COLOR   = "#DD8452"

    # Helper to get per_mol for a label prefix
    def get_pm(label_fragment):
        for k, (sc, pm) in all_extras.items():
            if label_fragment in k:
                return pm
        return None

    # ── 1. Context length vs quality: checkpoint evolution ────────────────────
    for ckpt_tag, model_tag in [("checkpoints_early", "base"),
                                 ("checkpoints_full",  "base")]:
        entries = []
        prefix  = f"checkpoints/{ckpt_tag}/step"
        for k, (_, pm) in sorted(all_extras.items()):
            if prefix in k:
                step_label = k.split(prefix)[-1]
                entries.append((f"step {step_label}", pm))
        if entries:
            plot_context_length_quality(
                entries,
                f"Context Length vs Quality — Checkpoints ({ckpt_tag})",
                extras_dir / f"context_length_quality_{ckpt_tag}.png",
            )

    # ── 2. Context length vs quality: layers ──────────────────────────────────
    for model_dir in ["base/layers", "finetuned/layers"]:
        entries = []
        prefix  = f"{model_dir}/best_checkpoint/layer"
        for k, (_, pm) in sorted(all_extras.items()):
            if prefix in k:
                layer_label = k.split(prefix)[-1]
                entries.append((f"L{layer_label}", pm))
        if entries:
            tag = model_dir.split("/")[0]
            plot_context_length_quality(
                entries,
                f"Context Length vs Quality — Layers ({tag})",
                extras_dir / f"context_length_quality_layers_{tag}.png",
            )

    # ── 3. Context length vs quality: autoregressive ──────────────────────────
    for model_dir in ["base/autoregressive", "finetuned/autoregressive"]:
        entries = []
        prefix  = f"{model_dir}/layer"
        for k, (_, pm) in sorted(all_extras.items()):
            if prefix in k:
                layer_label = k.split(prefix)[-1]
                entries.append((f"L{layer_label}", pm))
        if entries:
            tag = model_dir.split("/")[0]
            plot_context_length_quality(
                entries,
                f"Context Length vs Quality — Autoregressive ({tag})",
                extras_dir / f"context_length_quality_autoregressive_{tag}.png",
            )

    # ── 4. Property correlation matrices ─────────────────────────────────────
    # Best checkpoint for base and finetuned (from layers analysis, most complete data)
    for model_dir, label_frag, out_tag in [
        ("base/layers",      "best_checkpoint/layer4", "base"),
        ("finetuned/layers", "best_checkpoint/layer4", "finetuned"),
    ]:
        pm = get_pm(f"{model_dir}/{label_frag.split('/')[0]}/layer4")
        if pm is None:
            # fall back to any best_checkpoint layer
            pm = get_pm(f"{model_dir}/best_checkpoint")
        if pm:
            plot_property_correlation(
                pm, f"{out_tag} (best checkpoint)",
                extras_dir / f"property_correlation_{out_tag}.png",
            )

    # ── 5. QED vs SA scatter: base vs finetuned ───────────────────────────────
    pm_base = get_pm("comparison/base")
    pm_ft   = get_pm("comparison/finetuned")
    if pm_base and pm_ft:
        plot_qed_sa_scatter(
            [("Base model", pm_base, BASE_COLOR),
             ("Fine-tuned",  pm_ft,   FT_COLOR)],
            extras_dir / "qed_sa_scatter.png",
        )

    # ── 6. TPSA distributions: base vs finetuned ─────────────────────────────
    if pm_base and pm_ft:
        plot_tpsa_distribution(
            [("Base model", pm_base, BASE_COLOR),
             ("Fine-tuned",  pm_ft,   FT_COLOR)],
            extras_dir / "tpsa_distribution.png",
        )

    # ── 7. NN Tanimoto evolution: checkpoints ────────────────────────────────
    if not args.skip_nn:
        for ckpt_tag in ["checkpoints_early", "checkpoints_full"]:
            prefix = f"checkpoints/{ckpt_tag}/step"
            pairs  = []
            for k, (sc, _) in sorted(all_extras.items()):
                if prefix in k:
                    step = int(k.split(prefix)[-1])
                    pairs.append((step, sc.get("mean_nn_tanimoto")))
            if pairs:
                plot_nn_tanimoto_evolution(
                    pairs,
                    f"NN Tanimoto to Training — Checkpoints ({ckpt_tag})",
                    extras_dir / f"nn_tanimoto_{ckpt_tag}.png",
                )

        # Layers comparison
        for model_dir in ["base/layers", "finetuned/layers"]:
            prefix = f"{model_dir}/best_checkpoint/layer"
            pairs  = []
            for k, (sc, _) in sorted(all_extras.items()):
                if prefix in k:
                    layer = int(k.split(prefix)[-1])
                    pairs.append((layer, sc.get("mean_nn_tanimoto")))
            if pairs:
                tag = model_dir.split("/")[0]
                plot_nn_tanimoto_evolution(
                    pairs,
                    f"NN Tanimoto to Training — Layers ({tag})",
                    extras_dir / f"nn_tanimoto_layers_{tag}.png",
                )

    # ── 8. Cross-set Tanimoto: base vs finetuned ──────────────────────────────
    comp_base = analysis_dir / "comparison" / "molecules_base.txt"
    comp_ft   = analysis_dir / "comparison" / "molecules_finetuned.txt"
    if comp_base.exists() and comp_ft.exists():
        def selfies_file_to_smiles(path):
            smiles = []
            for s in load_selfies(path):
                mol = selfies_to_mol(s)
                if mol:
                    smiles.append(Chem.MolToSmiles(mol, canonical=True))
            return smiles

        print("\nComputing cross-set Tanimoto (base ↔ finetuned) ...")
        base_smiles = selfies_file_to_smiles(comp_base)
        ft_smiles   = selfies_file_to_smiles(comp_ft)
        plot_cross_tanimoto(base_smiles, ft_smiles,
                            extras_dir / "cross_tanimoto.png")

    # ── 9. Sweep extra heatmaps ───────────────────────────────────────────────
    EXTRA_HEATMAP_METRICS = [
        ("mean_tpsa",       "Mean TPSA (Å²)"),
        ("veber_pass_rate", "Veber Pass Rate"),
        ("mean_ring_count", "Mean Ring Count"),
        ("mean_nn_tanimoto","Mean NN Tanimoto"),
    ]

    for model_dir in ["base/sampling_sweep", "finetuned/sampling_sweep"]:
        prefix = f"{model_dir}/"
        sweep_data = {}
        temps_set, tps_set = set(), set()
        for k, (sc, _) in all_extras.items():
            if k.startswith(prefix):
                stem = k[len(prefix):]   # e.g. temp0.7_topp0.9
                try:
                    t_part, p_part = stem.split("_topp")
                    temp  = float(t_part.replace("temp", ""))
                    top_p = float(p_part)
                    sweep_data[(temp, top_p)] = sc
                    temps_set.add(temp)
                    tps_set.add(top_p)
                except Exception:
                    pass
        if sweep_data:
            tag = model_dir.split("/")[0]
            plot_sweep_extra_heatmaps(
                sweep_data,
                sorted(temps_set),
                sorted(tps_set),
                [(k, l) for k, l in EXTRA_HEATMAP_METRICS
                 if not args.skip_nn or k != "mean_nn_tanimoto"],
                extras_dir / f"sweep_extra_heatmaps_{tag}.png",
            )

    print(f"\nAll extra plots saved to {extras_dir}/")


if __name__ == "__main__":
    main()
