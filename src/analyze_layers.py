"""
Per-layer analysis: how does each layer contribute to generation quality?

Two complementary approaches:
  1. Autoregressive generation using only the first k layers (via generate_from_layer)
     → molecular quality metrics (validity, QED, MW, etc.)
  2. Logit-lens on full-model generated molecules (single forward pass)
     → per-layer probability distributions, entropy, prediction confidence

For both best checkpoint and random init.

Usage:
    python src/analyze_layers.py \
        --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
        --num_samples 500 \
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
from rdkit.Chem import AllChem, Descriptors, Lipinski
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

try:
    from rdkit.Contrib.SA_Score import sascorer
    _SA_AVAILABLE = True
except ImportError:
    _SA_AVAILABLE = False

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


def evaluate_selfies_list(selfies_list, train_smi, train_scaffolds, ref_smiles,
                          train_fps=None, train_property_vals=None, skip_fcd=False):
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

    # SA score
    if _SA_AVAILABLE:
        sa_vals = [v for m in mols for v in [sascorer.calculateScore(m)] if v is not None]
    else:
        sa_vals = []
    mean_sa = sum(sa_vals) / len(sa_vals) if sa_vals else None

    # Lipinski
    hbd_vals = [Lipinski.NumHDonors(m) for m in mols]
    hba_vals = [Lipinski.NumHAcceptors(m) for m in mols]
    n_lipinski_pass = sum(
        1 for m, hbd, hba in zip(mols, hbd_vals, hba_vals)
        if Descriptors.MolWt(m) < 500 and Descriptors.MolLogP(m) <= 5 and hbd <= 5 and hba <= 10
    )
    lipinski_pass_rate = n_lipinski_pass / len(mols) if mols else 0.0

    # Nearest neighbor
    nn_distances = []
    if train_fps and fps:
        for gfp in fps:
            sims = BulkTanimotoSimilarity(gfp, train_fps)
            nn_distances.append(1.0 - max(sims))
    mean_nn = sum(nn_distances) / len(nn_distances) if nn_distances else None

    # KL divergence
    kl_qed, kl_mw, kl_logp = None, None, None
    if train_property_vals and qed_vals:
        def _kl(p_vals, q_vals, n_bins=50):
            lo = min(min(p_vals), min(q_vals))
            hi = max(max(p_vals), max(q_vals))
            if lo == hi:
                return 0.0
            bins = np.linspace(lo, hi, n_bins + 1)
            p = np.histogram(p_vals, bins=bins, density=True)[0] + 1e-10
            q = np.histogram(q_vals, bins=bins, density=True)[0] + 1e-10
            p, q = p / p.sum(), q / q.sum()
            return float(np.sum(p * np.log(p / q)))
        kl_qed = _kl(qed_vals, train_property_vals["qed"])
        kl_mw = _kl(mw_vals, train_property_vals["mw"])
        kl_logp = _kl(logp_vals, train_property_vals["logp"])

    return {
        "n_generated": n_gen, "n_valid": len(mols),
        "validity": validity, "uniqueness": uniqueness, "novelty": novelty,
        "mean_qed": sum(qed_vals) / len(qed_vals) if qed_vals else 0.0,
        "mean_mw": sum(mw_vals) / len(mw_vals) if mw_vals else 0.0,
        "mean_logp": sum(logp_vals) / len(logp_vals) if logp_vals else 0.0,
        "tanimoto_diversity": diversity, "scaffold_novelty": scaffold_novelty,
        "fcd": fcd_score,
        "mean_token_length": sum(token_lengths) / len(token_lengths) if token_lengths else 0.0,
        "mean_sa_score": mean_sa, "lipinski_pass_rate": lipinski_pass_rate,
        "mean_hbd": sum(hbd_vals) / len(hbd_vals) if hbd_vals else 0.0,
        "mean_hba": sum(hba_vals) / len(hba_vals) if hba_vals else 0.0,
        "mean_nn_distance": mean_nn,
        "kl_qed": kl_qed, "kl_mw": kl_mw, "kl_logp": kl_logp,
        "qed_values": qed_vals, "mw_values": mw_vals, "logp_values": logp_vals,
        "token_lengths": token_lengths, "sa_values": sa_vals, "nn_distances": nn_distances,
    }


# ── Autoregressive generation from layer k ────────────────────────────────────

def generate_from_layer(model, vocab, token_to_id, n_layers, num_samples, device,
                        temperature=1.0, top_p=0.9):
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}

    samples = []
    for i in range(num_samples):
        ids = model.generate_from_layer(
            bos_id=bos_id, eos_id=eos_id,
            n_layers=n_layers,
            max_new_tokens=model.max_seq_len,
            temperature=temperature, top_p=top_p,
            device=device,
        )
        symbols = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
        samples.append("".join(symbols))
        if (i + 1) % 100 == 0:
            print(f"      Generated {i + 1}/{num_samples}")
    return samples


# ── Logit-lens: per-layer prob distributions from full-model molecules ────────

def compute_logit_lens(model, vocab, token_to_id, num_sequences, device):
    """
    Generate molecules with full model, then extract per-layer probability
    distributions and entropy via logit-lens (single forward pass per molecule).

    Returns:
        per_layer_probs: dict[int, Tensor] — mean output prob distribution per layer
        per_layer_entropy: dict[int, float] — mean entropy per layer
    """
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    n_layers = len(model.blocks)

    per_layer_probs = {k: torch.zeros(len(vocab)) for k in range(n_layers + 1)}
    per_layer_entropy_sum = {k: 0.0 for k in range(n_layers + 1)}
    per_layer_token_counts = {k: 0 for k in range(n_layers + 1)}

    for i in range(num_sequences):
        ids = model.generate(
            bos_id=bos_id, eos_id=eos_id,
            max_new_tokens=model.max_seq_len,
            temperature=1.0, top_p=0.9,
            device=device,
        )
        ctx = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            all_probs = model.layer_probs(ctx)  # (n_layers+1, 1, T, vocab_size)
        all_probs = all_probs[:, 0, :, :].cpu()  # (n_layers+1, T, vocab_size)

        T = len(ids)
        for k in range(n_layers + 1):
            p = all_probs[k]  # (T, vocab_size)
            per_layer_probs[k] += p.sum(dim=0)
            # Shannon entropy
            ent = -(p * (p + 1e-12).log()).sum(dim=-1).mean().item()
            per_layer_entropy_sum[k] += ent * T
            per_layer_token_counts[k] += T

        if (i + 1) % 50 == 0:
            print(f"      Logit-lens: {i + 1}/{num_sequences}")

    # Normalize
    per_layer_entropy = {}
    for k in range(n_layers + 1):
        if per_layer_token_counts[k] > 0:
            per_layer_probs[k] /= per_layer_token_counts[k]
            per_layer_entropy[k] = per_layer_entropy_sum[k] / per_layer_token_counts[k]
        else:
            per_layer_entropy[k] = 0.0

    return per_layer_probs, per_layer_entropy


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
        ("mean_sa_score", "SA Score (lower=easier)", None),
        ("lipinski_pass_rate", "Lipinski Pass Rate", (0, 1.05)),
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


def plot_layer_prob_distributions(layer_probs, vocab, model_label, out_dir):
    n = len(layer_probs)
    layers = sorted(layer_probs.keys())
    ncols = min(4, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for idx, k in enumerate(layers):
        ax = axes[idx]
        probs = layer_probs[k]
        top_k = 20
        top_vals, top_ids = torch.topk(probs, top_k)
        token_names = [vocab[i] for i in top_ids.tolist()]
        ax.barh(range(top_k), top_vals.numpy(), color="steelblue")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels(token_names, fontsize=7)
        ax.set_xlabel("Mean probability")
        label = "emb" if k == 0 else f"L{k}"
        ax.set_title(f"{label}", fontsize=9)
        ax.invert_yaxis()

    for idx in range(n, len(axes)):
        axes[idx].axis("off")

    fig.suptitle(f"Output Prob Distribution Per Layer (Logit Lens) — {model_label}",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fname = f"layer_prob_distributions_{model_label.lower().replace(' ', '_')}.png"
    fig.savefig(out_dir / fname, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / fname}")


def plot_entropy(entropy_best, entropy_init, out_dir):
    fig, ax = plt.subplots(figsize=(8, 5))
    layers = sorted(entropy_best.keys())
    labels = ["emb"] + [f"L{k}" for k in layers[1:]]

    ax.plot(layers, [entropy_best[k] for k in layers],
            marker="o", linewidth=2, label="Best ckpt", color="steelblue")
    ax.plot(layers, [entropy_init[k] for k in layers],
            marker="s", linewidth=2, label="Random init", color="coral")
    ax.set_xticks(layers)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Mean entropy (nats)")
    ax.set_title("Per-Layer Prediction Entropy (Logit Lens)\nLower = more confident")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "layer_entropy_comparison.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'layer_entropy_comparison.png'}")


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


# ── Process one model ─────────────────────────────────────────────────────────

def analyze_model(model, vocab, token_to_id, num_samples, device,
                  train_smi, train_scaffolds, ref_smiles, skip_fcd,
                  train_fps, train_property_vals,
                  model_label, out_dir):
    n_layers = len(model.blocks)
    tag = model_label.lower().replace(" ", "_")

    # ── Part 1: Autoregressive generation per layer (molecular quality) ───────
    print(f"\n  Part 1: Autoregressive generation per layer ...")
    results = []
    for k in range(n_layers + 1):
        label = "emb" if k == 0 else f"L{k}"
        print(f"\n    Layer {k}/{n_layers} ({label}): generating {num_samples} molecules ...")

        samples = generate_from_layer(model, vocab, token_to_id, k, num_samples, device)

        # Save samples
        (out_dir / f"samples_{tag}_layer{k}.txt").write_text(
            "\n".join(samples), encoding="utf-8")

        print(f"    Evaluating ...")
        metrics = evaluate_selfies_list(
            samples, train_smi, train_scaffolds, ref_smiles,
            train_fps=train_fps, train_property_vals=train_property_vals,
            skip_fcd=skip_fcd,
        )

        print(f"    Validity={metrics['validity']:.3f}  Uniqueness={metrics['uniqueness']:.3f}  "
              f"Novelty={metrics['novelty']:.3f}")
        print(f"    QED={metrics['mean_qed']:.3f}  MW={metrics['mean_mw']:.1f}  "
              f"logP={metrics['mean_logp']:.2f}")
        print(f"    Diversity={metrics['tanimoto_diversity']:.3f}  "
              f"Scaffold_novelty={metrics['scaffold_novelty']:.3f}  "
              f"FCD={metrics['fcd']}")
        print(f"    SA={metrics['mean_sa_score']}  Lipinski={metrics['lipinski_pass_rate']:.3f}  "
              f"NN_dist={metrics['mean_nn_distance']}")
        print(f"    Token_length={metrics['mean_token_length']:.1f}")

        results.append({
            "n_layers": k,
            "label": label,
            "metrics": metrics,
        })

    # ── Part 2: Logit-lens (prob distributions + entropy) ─────────────────────
    n_lens = min(100, num_samples)  # fewer needed for distribution stats
    print(f"\n  Part 2: Logit-lens on {n_lens} full-model molecules ...")
    layer_probs, layer_entropy = compute_logit_lens(
        model, vocab, token_to_id, n_lens, device
    )

    # Attach to results
    for r in results:
        k = r["n_layers"]
        r["output_probs"] = layer_probs[k]
        r["entropy"] = layer_entropy[k]

    return results, layer_probs, layer_entropy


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
    print("Computing training SMILES, scaffolds, fingerprints, and properties ...")
    train_smi = set()
    train_scaffolds = set()
    train_mols = []
    for s in train_selfies[:50000]:
        mol = selfies_to_mol(s)
        if mol:
            train_smi.add(canonical_smiles(mol))
            train_scaffolds.add(murcko_scaffold(mol))
            train_mols.append(mol)
    ref_smiles = list(train_smi)

    # Precompute training fingerprints and properties once and reuse across all
    # layer counts — recomputing per layer would multiply run time by n_layers+1.
    train_fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048)
                 for m in train_mols[:5000]]
    train_property_vals = {
        "qed": [QEDModule.qed(m) for m in train_mols[:5000]],
        "mw": [Descriptors.MolWt(m) for m in train_mols[:5000]],
        "logp": [Descriptors.MolLogP(m) for m in train_mols[:5000]],
    }
    print(f"  {len(train_smi):,} training SMILES, {len(train_scaffolds):,} scaffolds, "
          f"{len(train_fps):,} fingerprints")

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    n_total_layers = cfg["model"]["n_layers"]

    # ── BEST CHECKPOINT ───────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"PER-LAYER ANALYSIS — BEST CHECKPOINT ({n_total_layers} layers)")
    print(f"  Part 1: autoregressive generation per layer (quality metrics)")
    print(f"  Part 2: logit-lens on full-model molecules (prob distributions)")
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

    best_results, best_probs, best_entropy = analyze_model(
        model_best, vocab, token_to_id, args.num_samples, device,
        train_smi, train_scaffolds, ref_smiles, args.skip_fcd,
        train_fps, train_property_vals,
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

    init_results, init_probs, init_entropy = analyze_model(
        model_init, vocab, token_to_id, args.num_samples, device,
        train_smi, train_scaffolds, ref_smiles, args.skip_fcd,
        train_fps, train_property_vals,
        "Random Init", out_dir,
    )
    del model_init

    # ── Save JSON ─────────────────────────────────────────────────────────────
    def to_json(results):
        out = []
        for r in results:
            jr = {
                "n_layers": r["n_layers"],
                "label": r["label"],
                "entropy": r.get("entropy"),
                "metrics": {k: v for k, v in r["metrics"].items()
                           if k not in ("qed_values", "mw_values", "logp_values",
                                        "token_lengths", "sa_values", "nn_distances")},
            }
            if r.get("output_probs") is not None:
                probs = r["output_probs"]
                top_vals, top_ids = torch.topk(probs, min(30, len(probs)))
                jr["output_prob_distribution"] = {
                    vocab[i]: round(v, 6) for v, i in zip(top_vals.tolist(), top_ids.tolist())
                }
            out.append(jr)
        return out

    def to_json_full(results):
        out = []
        for r in results:
            jr = {
                "n_layers": r["n_layers"],
                "label": r["label"],
                "entropy": r.get("entropy"),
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

    (out_dir / "layer_analysis.json").write_text(json.dumps({
        "best_checkpoint": to_json(best_results),
        "random_init": to_json(init_results),
    }, indent=2), encoding="utf-8")
    print(f"\nSaved summary JSON -> {out_dir / 'layer_analysis.json'}")

    (out_dir / "layer_analysis_full.json").write_text(json.dumps({
        "best_checkpoint": to_json_full(best_results),
        "random_init": to_json_full(init_results),
    }, indent=2), encoding="utf-8")
    print(f"Saved full JSON -> {out_dir / 'layer_analysis_full.json'}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    plot_layer_evolution(best_results, "Best Checkpoint", out_dir)
    plot_layer_evolution(init_results, "Random Init", out_dir)
    plot_layer_prob_distributions(best_probs, vocab, "Best Checkpoint", out_dir)
    plot_layer_prob_distributions(init_probs, vocab, "Random Init", out_dir)
    plot_entropy(best_entropy, init_entropy, out_dir)
    plot_comparison(best_results, init_results, out_dir)

    print(f"\nAll per-layer analysis saved to {out_dir}")


if __name__ == "__main__":
    main()
