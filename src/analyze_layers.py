"""
Per-layer analysis using logit lens: generate molecules with the full model,
then for each molecule run ONE forward pass and extract each layer's predicted
tokens via logit-lens projection (ln_f + lm_head at each intermediate state).

This reveals what each layer contributes to molecular generation quality
without redundant generation loops.

For both best checkpoint and random init, computes per layer:
    output prob distribution, validity, uniqueness, novelty, QED, MW, logP,
    token length, Tanimoto diversity, scaffold novelty, FCD.

Usage:
    python src/analyze_layers.py \
        --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
        --num_samples 1000 \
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


# ── Evaluation helpers ────────────────────────────────────────────────────────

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


def evaluate_selfies_list(selfies_list, train_smi, train_scaffolds, ref_smiles, skip_fcd=False):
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

    fcd_score = None if skip_fcd else compute_fcd(list(unique_smi), ref_smiles)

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


# ── Generation + per-layer logit-lens extraction ─────────────────────────────

def generate_and_extract_layers(model, vocab, token_to_id, num_samples, device,
                                temperature=1.0, top_p=0.9):
    """
    Generate molecules with the full model. For each generated molecule,
    run ONE forward pass and extract per-layer predicted tokens via logit-lens.

    Returns:
        full_samples: list of SELFIES strings (from the full model)
        per_layer_samples: dict mapping layer_idx -> list of SELFIES strings
            layer 0 = embedding only, layer k = after k blocks
        per_layer_probs: dict mapping layer_idx -> aggregated prob distribution (tensor)
    """
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    pad_id = token_to_id["<PAD>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    max_new_tokens = model.max_seq_len
    n_layers = len(model.blocks)

    full_samples = []
    # per_layer_samples[k] will hold SELFIES decoded from layer k's argmax predictions
    per_layer_samples = {k: [] for k in range(n_layers + 1)}
    per_layer_probs = {k: torch.zeros(len(vocab)) for k in range(n_layers + 1)}
    per_layer_token_counts = {k: 0 for k in range(n_layers + 1)}

    for i in range(num_samples):
        # 1. Generate with full model
        ids = model.generate(
            bos_id=bos_id, eos_id=eos_id,
            max_new_tokens=max_new_tokens,
            temperature=temperature, top_p=top_p,
            device=device,
        )
        symbols = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
        full_samples.append("".join(symbols))

        # 2. Single forward pass with logit-lens to get per-layer predictions
        ctx = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            all_probs = model.layer_probs(ctx)  # (n_layers+1, 1, T, vocab_size)
        all_probs = all_probs[:, 0, :, :]  # (n_layers+1, T, vocab_size)

        T = len(ids)

        for k in range(n_layers + 1):
            layer_probs_k = all_probs[k].cpu()  # (T, vocab_size)

            # Accumulate mean probability distribution
            per_layer_probs[k] += layer_probs_k.sum(dim=0)
            per_layer_token_counts[k] += T

            # Take argmax at each position to form the "layer-k molecule"
            predicted_ids = layer_probs_k.argmax(dim=-1).tolist()  # (T,)

            # Decode: skip special tokens, join SELFIES symbols
            layer_symbols = [vocab[tok_id] for tok_id in predicted_ids
                           if tok_id not in special_ids]
            per_layer_samples[k].append("".join(layer_symbols))

        if (i + 1) % 100 == 0:
            print(f"    Generated & analyzed {i + 1}/{num_samples}")

    # Normalize probability distributions
    for k in range(n_layers + 1):
        if per_layer_token_counts[k] > 0:
            per_layer_probs[k] /= per_layer_token_counts[k]

    return full_samples, per_layer_samples, per_layer_probs


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_layer_evolution(results, model_label, out_dir):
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
        ax.set_xlabel("Number of Layers")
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


# ── Process one model (trained or init) ───────────────────────────────────────

def analyze_model(model, vocab, token_to_id, num_samples, device,
                  train_smi, train_scaffolds, ref_smiles, skip_fcd,
                  model_label, out_dir):
    n_layers = len(model.blocks)

    print(f"\n  Generating {num_samples} molecules & extracting per-layer predictions ...")
    full_samples, per_layer_samples, per_layer_probs = generate_and_extract_layers(
        model, vocab, token_to_id, num_samples, device
    )

    # Save full-model samples
    tag = model_label.lower().replace(" ", "_")
    (out_dir / f"samples_{tag}_full.txt").write_text("\n".join(full_samples), encoding="utf-8")

    results = []
    for k in range(n_layers + 1):
        label = "emb" if k == 0 else f"L{k}"
        print(f"\n  Evaluating layer {k}/{n_layers} ({label}) ...")

        layer_samples = per_layer_samples[k]

        # Save per-layer samples
        (out_dir / f"samples_{tag}_layer{k}.txt").write_text(
            "\n".join(layer_samples), encoding="utf-8")

        metrics = evaluate_selfies_list(layer_samples, train_smi, train_scaffolds,
                                        ref_smiles, skip_fcd=skip_fcd)

        print(f"  Validity={metrics['validity']:.3f}  Uniqueness={metrics['uniqueness']:.3f}  "
              f"Novelty={metrics['novelty']:.3f}")
        print(f"  QED={metrics['mean_qed']:.3f}  MW={metrics['mean_mw']:.1f}  "
              f"logP={metrics['mean_logp']:.2f}")
        print(f"  Diversity={metrics['tanimoto_diversity']:.3f}  "
              f"Scaffold_novelty={metrics['scaffold_novelty']:.3f}  "
              f"FCD={metrics['fcd']}")
        print(f"  Token_length={metrics['mean_token_length']:.1f}")

        results.append({
            "n_layers": k,
            "label": label,
            "metrics": metrics,
            "output_probs": per_layer_probs[k],
        })

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to best checkpoint")
    parser.add_argument("--num_samples", type=int, default=200)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_fcd", action="store_true", help="Skip FCD computation")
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

    # ── BEST CHECKPOINT ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"PER-LAYER ANALYSIS — BEST CHECKPOINT ({n_total_layers} layers)")
    print(f"  Using logit-lens: 1 generation pass, all layers extracted per molecule")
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

    best_results = analyze_model(
        model_best, vocab, token_to_id, args.num_samples, device,
        train_smi, train_scaffolds, ref_smiles, args.skip_fcd,
        "Best Checkpoint", out_dir,
    )
    del model_best

    # ── RANDOM INIT ───────────────────────────────────────────────────────────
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

    init_results = analyze_model(
        model_init, vocab, token_to_id, args.num_samples, device,
        train_smi, train_scaffolds, ref_smiles, args.skip_fcd,
        "Random Init", out_dir,
    )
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
                "metrics": r["metrics"],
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
