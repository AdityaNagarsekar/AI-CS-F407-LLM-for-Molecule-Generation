"""
Per-layer generation analysis: what happens when you generate molecules
using only the first k layers of the model?

For each layer 0..n_layers (at both best checkpoint and random init),
generates molecules and computes: output prob distribution, validity,
uniqueness, novelty, QED, MW, logP, token length, Tanimoto diversity,
scaffold novelty, FCD.

This reveals which layers contribute what to molecular generation quality.

Usage:
    python src/analyze_layers.py \
        --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
        --num_samples 200 \
        --out_dir runs/zinc_selfies_4x512/analysis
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
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import selfies as sf
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import QED as QEDModule
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import BulkTanimotoSimilarity

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab

try:
    import fcd as fcd_lib
    _FCD_AVAILABLE = True
except ImportError:
    _FCD_AVAILABLE = False

RDLogger.DisableLog("rdApp.*")


# ── Evaluation helpers (same as analyze_checkpoints) ──────────────────────────

def selfies_to_mol(selfies_str):
    try:
        return Chem.MolFromSmiles(sf.decoder(selfies_str))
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
    sample = indices[:min(1000, len(indices))]
    sims = []
    for i in sample:
        others = [fps[j] for j in indices if j != i][:100]
        if others:
            sims.extend(BulkTanimotoSimilarity(fps[i], others))
    return 1.0 - (sum(sims) / len(sims)) if sims else 0.0


def compute_fcd(gen_smiles, ref_smiles, n_ref=10000):
    if not _FCD_AVAILABLE:
        return None
    gen = [s for s in gen_smiles if s]
    ref = random.sample(ref_smiles, min(n_ref, len(ref_smiles))) if ref_smiles else []
    if len(gen) < 2 or len(ref) < 2:
        return None
    try:
        return float(fcd_lib.get_fcd(gen, ref))
    except Exception:
        return None


def evaluate_selfies_list(selfies_list, train_smi, train_scaffolds, ref_smiles):
    mols, canon = [], []
    for s in selfies_list:
        mol = selfies_to_mol(s)
        if mol is not None:
            mols.append(mol)
            canon.append(canonical_smiles(mol))

    n_gen = len(selfies_list)
    validity = len(mols) / n_gen if n_gen else 0.0
    unique_smi = set(canon)
    uniqueness = len(unique_smi) / len(mols) if mols else 0.0
    novel_smi = unique_smi - train_smi
    novelty = len(novel_smi) / len(unique_smi) if unique_smi else 0.0

    qed_vals = [QEDModule.qed(m) for m in mols]
    mw_vals = [Descriptors.MolWt(m) for m in mols]
    logp_vals = [Descriptors.MolLogP(m) for m in mols]
    token_lengths = [len(list(sf.split_selfies(s))) for s in selfies_list if s.strip()]

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048) for m in mols]
    diversity = compute_diversity(fps)

    gen_scaffolds = {murcko_scaffold(m) for m in mols}
    novel_scaffolds = gen_scaffolds - train_scaffolds
    scaffold_novelty = len(novel_scaffolds) / len(gen_scaffolds) if gen_scaffolds else 0.0

    fcd_score = compute_fcd(list(unique_smi), ref_smiles)

    return {
        "n_generated": n_gen,
        "n_valid": len(mols),
        "validity": validity,
        "uniqueness": uniqueness,
        "novelty": novelty,
        "mean_qed": sum(qed_vals) / len(qed_vals) if qed_vals else 0.0,
        "mean_mw": sum(mw_vals) / len(mw_vals) if mw_vals else 0.0,
        "mean_logp": sum(logp_vals) / len(logp_vals) if logp_vals else 0.0,
        "tanimoto_diversity": diversity,
        "scaffold_novelty": scaffold_novelty,
        "fcd": fcd_score,
        "mean_token_length": sum(token_lengths) / len(token_lengths) if token_lengths else 0.0,
        "qed_values": qed_vals,
        "mw_values": mw_vals,
        "logp_values": logp_vals,
        "token_lengths": token_lengths,
    }


# ── Generation from layer k ──────────────────────────────────────────────────

def generate_from_layer(model, vocab, token_to_id, n_layers, num_samples, device,
                        temperature=1.0, top_p=0.9):
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    max_new_tokens = model.max_seq_len

    samples = []
    for _ in range(num_samples):
        ids = model.generate_from_layer(
            bos_id=bos_id, eos_id=eos_id,
            n_layers=n_layers,
            max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p,
            device=device,
        )
        symbols = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
        samples.append("".join(symbols))
    return samples


def compute_output_prob_distribution(model, vocab, token_to_id, n_layers, device, n_sequences=30):
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]

    all_probs = torch.zeros(len(vocab))
    n_tokens = 0

    for _ in range(n_sequences):
        ids = model.generate_from_layer(
            bos_id=bos_id, eos_id=eos_id,
            n_layers=n_layers,
            max_new_tokens=model.max_seq_len,
            temperature=1.0, top_p=0.9,
            device=device,
        )
        if len(ids) < 2:
            continue

        ctx = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model.forward_partial(ctx, n_layers)
        probs = torch.softmax(logits[0], dim=-1).cpu()
        all_probs += probs.sum(dim=0)
        n_tokens += probs.shape[0]

    if n_tokens > 0:
        all_probs /= n_tokens
    return all_probs


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_layer_evolution(results, model_label, out_dir):
    """Multi-panel plot showing metric evolution across layers."""
    layers = [r["n_layers"] for r in results]
    labels = [r["label"] for r in results]

    metrics = [
        ("validity", "Validity", (0, 1.05)),
        ("uniqueness", "Uniqueness", (0, 1.05)),
        ("novelty", "Novelty", (0, 1.05)),
        ("mean_qed", "Mean QED", (0, 1.0)),
        ("mean_mw", "Mean MW (Da)", None),
        ("mean_logp", "Mean logP", None),
        ("tanimoto_diversity", "Tanimoto Diversity", (0, 1.0)),
        ("scaffold_novelty", "Scaffold Novelty", (0, 1.05)),
        ("fcd", "FCD (lower=better)", None),
        ("mean_token_length", "Mean Token Length", None),
    ]

    n_metrics = len(metrics)
    ncols = 3
    nrows = (n_metrics + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for idx, (key, title, ylim) in enumerate(metrics):
        ax = axes[idx]
        vals = [r["metrics"].get(key) for r in results]
        valid_layers = [l for l, v in zip(layers, vals) if v is not None]
        valid_vals = [v for v in vals if v is not None]

        ax.plot(valid_layers, valid_vals, marker="o", linewidth=2, markersize=6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Number of Layers Used")
        if ylim:
            ax.set_ylim(ylim)
        ax.set_xticks(layers)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(True, alpha=0.3)

    for idx in range(n_metrics, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"Per-Layer Metric Evolution — {model_label}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fname = f"layer_evolution_{model_label.lower().replace(' ', '_')}.png"
    fig.savefig(out_dir / fname, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / fname}")


def plot_layer_prob_distributions(results, vocab, model_label, out_dir):
    n = len(results)
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, r in enumerate(results):
        ax = axes[idx]
        probs = r.get("output_probs")
        if probs is None:
            continue
        top_k = 20
        top_vals, top_ids = torch.topk(probs, top_k)
        token_names = [vocab[i] for i in top_ids.tolist()]
        ax.barh(range(top_k), top_vals.numpy(), color="steelblue")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels(token_names, fontsize=7)
        ax.set_xlabel("Mean probability")
        ax.set_title(f"{r['label']}", fontsize=9)
        ax.invert_yaxis()

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"Output Prob Distribution Per Layer — {model_label}", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fname = f"layer_prob_distributions_{model_label.lower().replace(' ', '_')}.png"
    fig.savefig(out_dir / fname, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / fname}")


def plot_comparison(best_results, init_results, out_dir):
    """Side-by-side comparison of trained vs init per-layer metrics."""
    metrics = [
        ("validity", "Validity"),
        ("mean_qed", "Mean QED"),
        ("tanimoto_diversity", "Diversity"),
        ("fcd", "FCD"),
        ("mean_token_length", "Token Length"),
        ("scaffold_novelty", "Scaffold Novelty"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for idx, (key, title) in enumerate(metrics):
        ax = axes[idx]

        for results, color, label in [
            (best_results, "steelblue", "Best ckpt"),
            (init_results, "coral", "Random init"),
        ]:
            layers = [r["n_layers"] for r in results]
            vals = [r["metrics"].get(key) for r in results]
            valid_layers = [l for l, v in zip(layers, vals) if v is not None]
            valid_vals = [v for v in vals if v is not None]
            ax.plot(valid_layers, valid_vals, marker="o", linewidth=2, markersize=5,
                    color=color, label=label)

        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Layers Used")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Per-Layer Metrics: Trained vs Random Init", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "layer_comparison.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'layer_comparison.png'}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to best checkpoint")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    run_dir = Path(args.checkpoint).parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = load_vocab(args.data_dir)
    token_to_id = {t: i for i, t in enumerate(vocab)}

    # Load training data
    train_path = Path(args.data_dir) / "train_selfies.txt"
    train_selfies = [s for s in train_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    print("Computing training SMILES and scaffolds ...")
    train_smi = set()
    train_scaffolds = set()
    for s in train_selfies[:50000]:
        mol = selfies_to_mol(s)
        if mol:
            train_smi.add(canonical_smiles(mol))
            train_scaffolds.add(murcko_scaffold(mol))
    ref_smiles = list(train_smi)
    print(f"  {len(train_smi):,} training SMILES, {len(train_scaffolds):,} training scaffolds")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    n_total_layers = cfg["model"]["n_layers"]

    # ── Evaluate per-layer at BEST checkpoint ─────────────────────────────────
    print(f"\n{'='*60}")
    print(f"PER-LAYER ANALYSIS — BEST CHECKPOINT ({n_total_layers} layers)")
    print(f"{'='*60}")

    model_best = TransformerLM(
        vocab_size=len(vocab),
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=n_total_layers,
        ffn_dim=cfg["model"]["ffn_dim"],
        max_seq_len=cfg["model"]["max_seq_len"],
        dropout=0.0,
        pad_id=token_to_id["<PAD>"],
    ).to(device)
    model_best.load_state_dict(ckpt["model_state_dict"])
    model_best.eval()

    best_results = []
    for k in range(n_total_layers + 1):  # 0 = embedding only, 1..n = after k blocks
        label = f"emb" if k == 0 else f"L{k}"
        print(f"\n  Layer {k}/{n_total_layers} ({label})")
        print(f"  Generating {args.num_samples} molecules ...")

        samples = generate_from_layer(model_best, vocab, token_to_id, k, args.num_samples, device)

        # Save samples
        (out_dir / f"samples_best_layer{k}.txt").write_text("\n".join(samples), encoding="utf-8")

        print("  Evaluating ...")
        metrics = evaluate_selfies_list(samples, train_smi, train_scaffolds, ref_smiles)

        print("  Computing output probability distribution ...")
        output_probs = compute_output_prob_distribution(model_best, vocab, token_to_id, k, device, n_sequences=20)

        print(f"  Validity={metrics['validity']:.3f}  QED={metrics['mean_qed']:.3f}  "
              f"Diversity={metrics['tanimoto_diversity']:.3f}  FCD={metrics['fcd']}")

        best_results.append({
            "n_layers": k,
            "label": label,
            "metrics": {k2: v for k2, v in metrics.items()
                       if k2 not in ("qed_values", "mw_values", "logp_values", "token_lengths")},
            "output_probs": output_probs,
        })
        best_results[-1]["metrics"]["qed_values"] = metrics["qed_values"]
        best_results[-1]["metrics"]["mw_values"] = metrics["mw_values"]
        best_results[-1]["metrics"]["logp_values"] = metrics["logp_values"]
        best_results[-1]["metrics"]["token_lengths"] = metrics["token_lengths"]

    del model_best

    # ── Evaluate per-layer at RANDOM INIT ─────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"PER-LAYER ANALYSIS — RANDOM INIT ({n_total_layers} layers)")
    print(f"{'='*60}")

    model_init = TransformerLM(
        vocab_size=len(vocab),
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=n_total_layers,
        ffn_dim=cfg["model"]["ffn_dim"],
        max_seq_len=cfg["model"]["max_seq_len"],
        dropout=0.0,
        pad_id=token_to_id["<PAD>"],
    ).to(device)
    model_init.eval()

    init_results = []
    for k in range(n_total_layers + 1):
        label = f"emb" if k == 0 else f"L{k}"
        print(f"\n  Layer {k}/{n_total_layers} ({label})")
        print(f"  Generating {args.num_samples} molecules ...")

        samples = generate_from_layer(model_init, vocab, token_to_id, k, args.num_samples, device)

        (out_dir / f"samples_init_layer{k}.txt").write_text("\n".join(samples), encoding="utf-8")

        print("  Evaluating ...")
        metrics = evaluate_selfies_list(samples, train_smi, train_scaffolds, ref_smiles)

        print("  Computing output probability distribution ...")
        output_probs = compute_output_prob_distribution(model_init, vocab, token_to_id, k, device, n_sequences=20)

        print(f"  Validity={metrics['validity']:.3f}  QED={metrics['mean_qed']:.3f}  "
              f"Diversity={metrics['tanimoto_diversity']:.3f}  FCD={metrics['fcd']}")

        init_results.append({
            "n_layers": k,
            "label": label,
            "metrics": {k2: v for k2, v in metrics.items()
                       if k2 not in ("qed_values", "mw_values", "logp_values", "token_lengths")},
            "output_probs": output_probs,
        })
        init_results[-1]["metrics"]["qed_values"] = metrics["qed_values"]
        init_results[-1]["metrics"]["mw_values"] = metrics["mw_values"]
        init_results[-1]["metrics"]["logp_values"] = metrics["logp_values"]
        init_results[-1]["metrics"]["token_lengths"] = metrics["token_lengths"]

    del model_init

    # ── Save JSON ─────────────────────────────────────────────────────────────
    def strip_raw(results):
        out = []
        for r in results:
            jr = {
                "n_layers": r["n_layers"],
                "label": r["label"],
                "metrics": {k: v for k, v in r["metrics"].items()
                           if k not in ("qed_values", "mw_values", "logp_values", "token_lengths")},
            }
            out.append(jr)
        return out

    def full_results(results):
        out = []
        for r in results:
            jr = {
                "n_layers": r["n_layers"],
                "label": r["label"],
                "metrics": r["metrics"],  # includes raw distributions
            }
            if r.get("output_probs") is not None:
                probs = r["output_probs"]
                top_vals, top_ids = torch.topk(probs, min(30, len(probs)))
                jr["output_prob_distribution"] = {
                    vocab[i]: round(v, 6) for v, i in zip(top_vals.tolist(), top_ids.tolist())
                }
            out.append(jr)
        return out

    # Summary (compact)
    (out_dir / "layer_analysis.json").write_text(json.dumps({
        "best_checkpoint": strip_raw(best_results),
        "random_init": strip_raw(init_results),
    }, indent=2), encoding="utf-8")
    print(f"\nSaved summary JSON -> {out_dir / 'layer_analysis.json'}")

    # Full (includes raw distributions and output prob distributions)
    (out_dir / "layer_analysis_full.json").write_text(json.dumps({
        "best_checkpoint": full_results(best_results),
        "random_init": full_results(init_results),
    }, indent=2), encoding="utf-8")
    print(f"Saved full JSON -> {out_dir / 'layer_analysis_full.json'}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_layer_evolution(best_results, "Best Checkpoint", out_dir)
    plot_layer_evolution(init_results, "Random Init", out_dir)
    plot_layer_prob_distributions(best_results, vocab, "Best Checkpoint", out_dir)
    plot_layer_prob_distributions(init_results, vocab, "Random Init", out_dir)
    plot_comparison(best_results, init_results, out_dir)

    print(f"\nAll per-layer analysis saved to {out_dir}")


if __name__ == "__main__":
    main()
