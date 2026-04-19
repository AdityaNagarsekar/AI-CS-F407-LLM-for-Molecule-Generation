"""
Evaluate metrics across training checkpoints to show how the model evolves.

For each checkpoint (init, every N-th step, best), generates molecules and
computes: output prob distribution, validity, uniqueness, novelty, QED, MW,
logP, token length, Tanimoto diversity, scaffold novelty, FCD.

Saves a JSON with all results and a multi-panel evolution plot.

Usage:
    python src/analyze_checkpoints.py \
        --run_dir runs/zinc_selfies_4x512 \
        --every 10000 \
    --max_step 10000 \
        --num_samples 200 \
        --out_dir runs/zinc_selfies_4x512/analysis
"""
import argparse
import json
import math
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


# ── Evaluation helpers ────────────────────────────────────────────────────────

def selfies_to_mol(selfies_str):
    try:
        smi = sf.decoder(selfies_str)
        return Chem.MolFromSmiles(smi)
    except Exception:
        return None


def canonical_smiles(mol):
    return Chem.MolToSmiles(mol, canonical=True)


def murcko_scaffold(mol):
    try:
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))
    except Exception:
        return ""


def compute_diversity(fps, max_pairs=10000):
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


def evaluate_selfies_list(selfies_list, train_smi, train_scaffolds, ref_smiles_for_fcd, skip_fcd=False):
    """Evaluate a list of SELFIES strings and return metrics dict."""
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

    # Token lengths
    token_lengths = [len(list(sf.split_selfies(s))) for s in selfies_list if s.strip()]

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048) for m in mols]
    diversity = compute_diversity(fps)

    gen_scaffolds = {murcko_scaffold(m) for m in mols}
    novel_scaffolds = gen_scaffolds - train_scaffolds
    scaffold_novelty = len(novel_scaffolds) / len(gen_scaffolds) if gen_scaffolds else 0.0

    fcd_score = None if skip_fcd else compute_fcd(list(unique_smi), ref_smiles_for_fcd)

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


# ── Generation ────────────────────────────────────────────────────────────────

def generate_samples(model, vocab, token_to_id, num_samples, device, temperature=1.0, top_p=0.9):
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    max_new_tokens = model.max_seq_len

    samples = []
    all_ids = []
    for i in range(num_samples):
        ids = model.generate(
            bos_id=bos_id, eos_id=eos_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p,
            device=device,
        )
        symbols = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
        samples.append("".join(symbols))
        all_ids.append(ids)
        if (i + 1) % 100 == 0:
            print(f"    Generated {i + 1}/{num_samples}")
    return samples, all_ids


def load_model_from_checkpoint(ckpt_path, vocab, token_to_id, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = TransformerLM(
        vocab_size=len(vocab),
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        ffn_dim=cfg["model"]["ffn_dim"],
        max_seq_len=cfg["model"]["max_seq_len"],
        dropout=0.0,
        pad_id=token_to_id["<PAD>"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, cfg


def create_init_model(cfg, vocab, token_to_id, device):
    """Create a randomly initialized model (step 0)."""
    model = TransformerLM(
        vocab_size=len(vocab),
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        ffn_dim=cfg["model"]["ffn_dim"],
        max_seq_len=cfg["model"]["max_seq_len"],
        dropout=0.0,
        pad_id=token_to_id["<PAD>"],
    ).to(device)
    model.eval()
    return model


# ── Output probability distribution ──────────────────────────────────────────

def compute_output_prob_distribution(model, vocab, token_to_id, device, samples_ids):
    """Compute mean output probability distribution from already-generated sequences.

    Args:
        samples_ids: list of token ID lists (the generated sequences)
    """
    all_probs = torch.zeros(len(vocab))
    n_tokens = 0

    for ids in samples_ids:
        if len(ids) < 2:
            continue
        ctx = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(ctx)
        probs = torch.softmax(logits[0], dim=-1).cpu()  # (T, vocab_size)
        all_probs += probs.sum(dim=0)
        n_tokens += probs.shape[0]

    if n_tokens > 0:
        all_probs /= n_tokens

    return all_probs


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_evolution(results, out_dir):
    """Multi-panel plot showing metric evolution across checkpoints."""
    steps = [r["step"] for r in results]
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
        # Handle None values (FCD can be None)
        valid_steps = [s for s, v in zip(steps, vals) if v is not None]
        valid_vals = [v for v in vals if v is not None]

        ax.plot(valid_steps, valid_vals, marker="o", linewidth=2, markersize=5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Step")
        if ylim:
            ax.set_ylim(ylim)
        valid_labels = [l for s, l, v in zip(steps, labels, vals) if v is not None]
        ax.set_xticks(valid_steps)
        ax.set_xticklabels(valid_labels, rotation=45, fontsize=7, ha="right")
        ax.grid(True, alpha=0.3)

    # Hide unused axes
    for idx in range(n_metrics, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Metric Evolution Across Training Checkpoints", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "checkpoint_evolution.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'checkpoint_evolution.png'}")


def plot_prob_distributions(results, vocab, out_dir):
    """Plot output probability distributions at each checkpoint."""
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
            ax.set_title(r["label"])
            continue

        # Show top 20 tokens
        top_k = 20
        top_vals, top_ids = torch.topk(probs, top_k)
        token_names = [vocab[i] for i in top_ids.tolist()]
        ax.barh(range(top_k), top_vals.numpy(), color="steelblue")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels(token_names, fontsize=7)
        ax.set_xlabel("Mean probability")
        ax.set_title(f"Step: {r['label']}", fontsize=9)
        ax.invert_yaxis()

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Output Probability Distribution (Top 20 Tokens)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "checkpoint_prob_distributions.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'checkpoint_prob_distributions.png'}")


def plot_property_evolution(results, out_dir):
    """Box plots of QED, MW, logP distributions at each checkpoint."""
    labels = [r["label"] for r in results]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, key, title, color in zip(
        axes,
        ["qed_values", "mw_values", "logp_values"],
        ["QED Distribution", "MW Distribution (Da)", "logP Distribution"],
        ["steelblue", "coral", "mediumseagreen"],
    ):
        data = [r["metrics"].get(key, []) for r in results]
        # Filter out empty lists
        valid_data = []
        valid_labels = []
        for d, l in zip(data, labels):
            if d:
                valid_data.append(d)
                valid_labels.append(l)

        if valid_data:
            bp = ax.boxplot(valid_data, labels=valid_labels, patch_artist=True)
            for patch in bp["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", rotation=45, labelsize=7)

    fig.suptitle("Property Distributions Across Checkpoints", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "checkpoint_property_distributions.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'checkpoint_property_distributions.png'}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--every", type=int, default=10000, help="Checkpoint step interval to evaluate")
    parser.add_argument("--max_step", type=int, default=None, help="Evaluate only checkpoints with step <= max_step")
    parser.add_argument("--num_samples", type=int, default=200, help="Molecules to generate per checkpoint")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_fcd", action="store_true", help="Skip FCD computation (saves ~30s per checkpoint)")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "checkpoints"
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = load_vocab(args.data_dir)
    token_to_id = {t: i for i, t in enumerate(vocab)}

    # Load training data for novelty checks
    train_path = Path(args.data_dir) / "train_selfies.txt"
    train_selfies = [s for s in train_path.read_text(encoding="utf-8").splitlines() if s.strip()]
    print("Computing training SMILES and scaffolds (for novelty) ...")
    train_smi = set()
    train_scaffolds = set()
    for s in train_selfies[:50000]:
        mol = selfies_to_mol(s)
        if mol:
            train_smi.add(canonical_smiles(mol))
            train_scaffolds.add(murcko_scaffold(mol))
    ref_smiles = list(train_smi)
    print(f"  {len(train_smi):,} training SMILES, {len(train_scaffolds):,} training scaffolds")

    # Gather checkpoints to evaluate
    checkpoints = []  # list of (step, path_or_None, label)

    # Find periodic checkpoints at the requested interval
    for pt in sorted(ckpt_dir.glob("ckpt_???????.pt")):
        step = int(pt.stem.split("_")[1])
        if args.max_step is not None and step > args.max_step:
            continue
        if step % args.every == 0:
            checkpoints.append((step, pt, f"{step // 1000}k"))

    # Best checkpoint
    best_pt = ckpt_dir / "ckpt_best.pt"
    if best_pt.exists():
        # Determine its step
        best_ckpt = torch.load(best_pt, map_location="cpu")
        best_step = best_ckpt.get("step", -1)
        if args.max_step is None or best_step <= args.max_step:
            checkpoints.append((best_step, best_pt, f"best ({best_step // 1000}k)"))
        cfg = best_ckpt["config"]
        del best_ckpt
    else:
        # Use last checkpoint for config
        last_pt = sorted(ckpt_dir.glob("ckpt_???????.pt"))[-1]
        cfg = torch.load(last_pt, map_location="cpu")["config"]

    # Sort and deduplicate by step
    checkpoints.sort(key=lambda x: x[0])
    seen_steps = set()
    unique_ckpts = []
    for step, path, label in checkpoints:
        if step not in seen_steps:
            seen_steps.add(step)
            unique_ckpts.append((step, path, label))
    checkpoints = unique_ckpts

    # Prepend step-0 (random init) as a baseline — path=None signals the evaluator
    # to build a fresh model with the same config but without loading any weights.
    checkpoints.insert(0, (0, None, "init"))

    print(f"\nWill evaluate {len(checkpoints)} checkpoints:")
    for step, path, label in checkpoints:
        print(f"  step {step:>6} — {label}")

    # ── Evaluate each checkpoint ──────────────────────────────────────────────
    all_results = []

    for step, ckpt_path, label in checkpoints:
        print(f"\n{'='*60}")
        print(f"Checkpoint: {label} (step {step})")
        print(f"{'='*60}")

        if ckpt_path is None:
            model = create_init_model(cfg, vocab, token_to_id, device)
        else:
            model, _ = load_model_from_checkpoint(ckpt_path, vocab, token_to_id, device)

        # Generate samples
        print(f"  Generating {args.num_samples} molecules ...")
        samples, all_ids = generate_samples(model, vocab, token_to_id, args.num_samples, device)

        # Save samples
        samples_file = out_dir / f"samples_step{step}.txt"
        samples_file.write_text("\n".join(samples), encoding="utf-8")

        # Evaluate
        print("  Evaluating ...")
        metrics = evaluate_selfies_list(samples, train_smi, train_scaffolds, ref_smiles, skip_fcd=args.skip_fcd)

        # Output prob distribution (reuses already-generated sequences, no extra generation)
        print("  Computing output probability distribution ...")
        output_probs = compute_output_prob_distribution(model, vocab, token_to_id, device, all_ids)

        print(f"  Validity={metrics['validity']:.3f}  Uniqueness={metrics['uniqueness']:.3f}  "
              f"Novelty={metrics['novelty']:.3f}")
        print(f"  QED={metrics['mean_qed']:.3f}  MW={metrics['mean_mw']:.1f}  "
              f"logP={metrics['mean_logp']:.2f}")
        print(f"  Diversity={metrics['tanimoto_diversity']:.3f}  "
              f"Scaffold_novelty={metrics['scaffold_novelty']:.3f}  "
              f"FCD={metrics['fcd']}")
        print(f"  Token_length={metrics['mean_token_length']:.1f}")

        result = {
            "step": step,
            "label": label,
            "metrics": {k: v for k, v in metrics.items()
                       if k not in ("qed_values", "mw_values", "logp_values", "token_lengths")},
            "output_probs": output_probs,
        }
        # Keep raw distributions for box plots
        result["metrics"]["qed_values"] = metrics["qed_values"]
        result["metrics"]["mw_values"] = metrics["mw_values"]
        result["metrics"]["logp_values"] = metrics["logp_values"]
        result["metrics"]["token_lengths"] = metrics["token_lengths"]

        all_results.append(result)

        del model
        torch.cuda.empty_cache() if device == "cuda" else None

    # ── Save results ──────────────────────────────────────────────────────────
    # Summary JSON (compact, without raw distributions)
    json_summary = []
    for r in all_results:
        jr = {
            "step": r["step"],
            "label": r["label"],
            "metrics": {k: v for k, v in r["metrics"].items()
                       if k not in ("qed_values", "mw_values", "logp_values", "token_lengths")},
        }
        json_summary.append(jr)

    (out_dir / "checkpoint_evolution.json").write_text(
        json.dumps(json_summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary JSON -> {out_dir / 'checkpoint_evolution.json'}")

    # Full JSON (includes raw distributions for reproducibility)
    json_full = []
    for r in all_results:
        jr = {
            "step": r["step"],
            "label": r["label"],
            "metrics": r["metrics"],  # includes qed_values, mw_values, etc.
        }
        # Save output probability distribution (top 30 tokens)
        if r.get("output_probs") is not None:
            probs = r["output_probs"]
            top_vals, top_ids = torch.topk(probs, min(30, len(probs)))
            jr["output_prob_distribution"] = {
                vocab[i]: round(v, 6) for v, i in zip(top_vals.tolist(), top_ids.tolist())
            }
        json_full.append(jr)

    (out_dir / "checkpoint_evolution_full.json").write_text(
        json.dumps(json_full, indent=2), encoding="utf-8")
    print(f"Saved full JSON -> {out_dir / 'checkpoint_evolution_full.json'}")

    # ── Plot everything ───────────────────────────────────────────────────────
    plot_evolution(all_results, out_dir)
    plot_prob_distributions(all_results, vocab, out_dir)
    plot_property_evolution(all_results, out_dir)

    print(f"\nAll analysis saved to {out_dir}")


if __name__ == "__main__":
    main()
