"""
Layer-wise autoregressive analysis.

This script samples molecules autoregressively with the full model and with
each truncated layer stack (0..N blocks). That makes it possible to compare
how the generation distribution changes as more transformer layers are used.

For each layer count, it computes:
    validity, uniqueness, novelty, QED, MW, logP,
    token length, Tanimoto diversity, scaffold novelty, FCD.

Usage:
    python src/analyze_autoregressive.py \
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

from src.analyze_layers import (
    canonical_smiles,
    evaluate_selfies_list,
    murcko_scaffold,
    selfies_to_mol,
)
from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab


def decode_selfies(ids, vocab, special_ids):
    symbols = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
    return "".join(symbols)


def sample_layerwise_autoregressive(
    model,
    vocab,
    token_to_id,
    num_samples,
    device,
    temperature=1.0,
    top_p=0.9,
):
    """Generate full sequences autoregressively for each layer count."""
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    n_layers = len(model.blocks)

    samples_by_layer = {k: [] for k in range(n_layers + 1)}

    for layer_count in range(n_layers + 1):
        print(f"\n  Sampling with {layer_count}/{n_layers} layers ...")
        for i in range(num_samples):
            ids = model.generate_from_layer(
                bos_id=bos_id,
                eos_id=eos_id,
                n_layers=layer_count,
                max_new_tokens=model.max_seq_len,
                temperature=temperature,
                top_p=top_p,
                device=device,
            )
            samples_by_layer[layer_count].append(decode_selfies(ids, vocab, special_ids))

            if (i + 1) % 100 == 0:
                print(f"    Generated & analyzed {i + 1}/{num_samples}")

    return samples_by_layer


def sample_layerwise_entropy(
    model,
    vocab,
    token_to_id,
    num_samples,
    device,
    temperature=1.0,
    top_p=0.9,
    max_steps=60,
):
    """
    Generate molecules with each layer count and record the prediction entropy
    at each generation step.

    Entropy = -sum p*log(p) over the next-token distribution.
    Lower entropy = more confident prediction.

    Returns:
        entropy_by_layer_step: dict[layer_count -> dict[step -> mean_entropy]]
        full_samples_by_layer: dict[layer_count -> list[selfies_str]]
    """
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}
    n_layers = len(model.blocks)

    # entropy_sums[layer][step] accumulates entropy; counts tracks how many
    # sequences reached that step (sequences vary in length)
    entropy_sums  = {k: {} for k in range(n_layers + 1)}
    entropy_counts = {k: {} for k in range(n_layers + 1)}
    full_samples_by_layer = {k: [] for k in range(n_layers + 1)}

    for layer_count in range(n_layers + 1):
        print(f"\n  Sampling with {layer_count}/{n_layers} layers ...")
        for i in range(num_samples):
            ids = [bos_id]
            for step in range(max_steps):
                ctx = ids[-model.max_seq_len:]
                ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)
                with torch.no_grad():
                    logits = model.forward_partial(ctx_tensor, layer_count)[0, -1]

                if temperature != 1.0:
                    logits = logits / temperature

                probs = torch.softmax(logits, dim=-1)

                # Shannon entropy of the prediction distribution
                ent = -(probs * (probs + 1e-10).log()).sum().item()
                entropy_sums[layer_count].setdefault(step, 0.0)
                entropy_sums[layer_count][step] += ent
                entropy_counts[layer_count].setdefault(step, 0)
                entropy_counts[layer_count][step] += 1

                # Sample next token (top-p)
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative = torch.cumsum(sorted_probs, dim=0)
                remove_mask = (cumulative - sorted_probs) > top_p
                sorted_probs[remove_mask] = 0.0
                sorted_probs /= sorted_probs.sum()
                next_id = sorted_indices[torch.multinomial(sorted_probs, num_samples=1)].item()

                ids.append(next_id)
                if next_id == eos_id:
                    break

            full_samples_by_layer[layer_count].append(decode_selfies(ids, vocab, special_ids))
            if (i + 1) % 100 == 0:
                print(f"    Generated & analyzed {i + 1}/{num_samples}")

    # Average entropy per (layer, step)
    entropy_by_layer_step = {}
    for layer_count in range(n_layers + 1):
        entropy_by_layer_step[layer_count] = {
            step: entropy_sums[layer_count][step] / entropy_counts[layer_count][step]
            for step in sorted(entropy_sums[layer_count])
        }

    return entropy_by_layer_step, full_samples_by_layer


def plot_layer_metrics(results, out_dir):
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

    layers = [r["layer"] for r in results]
    n_metrics = len(metrics)
    ncols = 3
    nrows = (n_metrics + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = axes.flatten()

    for idx, (key, title, ylim) in enumerate(metrics):
        ax = axes[idx]
        vals = [r["metrics"].get(key) for r in results]
        valid_layers = [s for s, v in zip(layers, vals) if v is not None]
        valid_vals = [v for v in vals if v is not None]

        ax.plot(valid_layers, valid_vals, marker="o", linewidth=2, markersize=6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Layers used")
        if ylim:
            ax.set_ylim(ylim)
        ax.grid(True, alpha=0.3)

    for idx in range(n_metrics, len(axes)):
        axes[idx].axis("off")

    fig.suptitle("Layer-wise Autoregressive Metric Evolution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "layerwise_autoregressive_metric_evolution.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'layerwise_autoregressive_metric_evolution.png'}")


def plot_entropy_heatmap(entropy_by_layer_step, out_dir):
    """
    Heatmap: x=generation step, y=layers used, colour=mean prediction entropy.
    Lower entropy = model is more confident about the next token.
    """
    layers = sorted(entropy_by_layer_step)
    all_steps = sorted({s for k in layers for s in entropy_by_layer_step[k]})

    matrix = []
    for layer in layers:
        row = [entropy_by_layer_step[layer].get(step, float("nan")) for step in all_steps]
        matrix.append(row)

    data = np.array(matrix, dtype=float)

    fig, ax = plt.subplots(figsize=(max(10, len(all_steps) * 0.35), max(4, len(layers) * 0.7)))
    im = ax.imshow(data, aspect="auto", origin="lower", interpolation="nearest", cmap="RdYlGn_r")
    ax.set_title("Prediction Entropy per Generation Step and Layer Count\n"
                 "(lower = more confident next-token prediction)", fontsize=11)
    ax.set_xlabel("Generation step", fontsize=10)
    ax.set_ylabel("Transformer layers used", fontsize=10)

    # Label every 5th step to avoid clutter
    xtick_idx = [i for i, s in enumerate(all_steps) if s % 5 == 0]
    ax.set_xticks(xtick_idx)
    ax.set_xticklabels([all_steps[i] for i in xtick_idx], fontsize=8)
    ax.set_yticks(range(len(layers)))
    ax.set_yticklabels(layers, fontsize=9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Mean entropy (nats)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "layer_step_entropy_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'layer_step_entropy_heatmap.png'}")


def plot_entropy_curves(entropy_by_layer_step, out_dir):
    """Line plot: entropy vs generation step, one curve per layer count."""
    layers = sorted(entropy_by_layer_step)
    cmap = plt.cm.viridis(np.linspace(0, 1, len(layers)))

    fig, ax = plt.subplots(figsize=(11, 5))
    for layer, color in zip(layers, cmap):
        steps = sorted(entropy_by_layer_step[layer])
        entropies = [entropy_by_layer_step[layer][s] for s in steps]
        label = "emb only" if layer == 0 else f"{layer} layer{'s' if layer > 1 else ''}"
        ax.plot(steps, entropies, color=color, linewidth=1.8, label=label)

    ax.set_xlabel("Generation step", fontsize=10)
    ax.set_ylabel("Mean prediction entropy (nats)", fontsize=10)
    ax.set_title("Prediction Confidence vs Generation Step per Layer Count\n"
                 "(lower = more confident)", fontsize=11)
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "layer_step_entropy_curves.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'layer_step_entropy_curves.png'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--out_dir", default="runs/zinc_selfies_4x512/analysis")
    parser.add_argument("--data_dir", default="data/processed", help="Directory containing vocab.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_fcd", action="store_true", help="Skip FCD computation")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]

    vocab = load_vocab(args.data_dir)
    token_to_id = {t: i for i, t in enumerate(vocab)}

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

    run_dir = Path(args.out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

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

    print(f"\n{'='*60}")
    print(f"LAYER-WISE AUTOREGRESSIVE ANALYSIS ({cfg['model']['n_layers']} layers)")
    print(f"  Part 1: molecule quality metrics per layer (end-of-sequence)")
    print(f"  Part 2: prediction entropy heatmap (layer x generation step)")
    print(f"{'='*60}")

    # Part 1: molecule quality per layer (full sequences)
    samples_by_layer = sample_layerwise_autoregressive(
        model, vocab, token_to_id, args.num_samples, device,
        temperature=args.temperature, top_p=args.top_p,
    )

    results = []
    for layer_count in sorted(samples_by_layer):
        layer_samples = samples_by_layer[layer_count]
        print(f"\n  Evaluating layer {layer_count} ...")
        metrics = evaluate_selfies_list(
            layer_samples, train_smi, train_scaffolds, ref_smiles,
            skip_fcd=args.skip_fcd,
        )
        print(f"  Validity={metrics['validity']:.3f}  QED={metrics['mean_qed']:.3f}  "
              f"Diversity={metrics['tanimoto_diversity']:.3f}  FCD={metrics['fcd']}")

        (run_dir / f"autoregressive_layer_{layer_count}.txt").write_text(
            "\n".join(layer_samples), encoding="utf-8")
        results.append({"layer": layer_count, "metrics": metrics})

    plot_layer_metrics(results, run_dir)

    # Part 2: prediction entropy per generation step per layer
    print(f"\n  Part 2: tracking prediction entropy step-by-step ...")
    entropy_by_layer_step, _ = sample_layerwise_entropy(
        model, vocab, token_to_id, args.num_samples, device,
        temperature=args.temperature, top_p=args.top_p,
    )

    plot_entropy_heatmap(entropy_by_layer_step, run_dir)
    plot_entropy_curves(entropy_by_layer_step, run_dir)

    # Save JSON (entropy values only — per-step raw lists stay small)
    (run_dir / "layerwise_autoregressive_metric_evolution.json").write_text(
        json.dumps({
            "layer_summary": [
                {"layer": r["layer"],
                 "metrics": {k: v for k, v in r["metrics"].items()
                             if k not in ("qed_values", "mw_values", "logp_values",
                                          "token_lengths", "sa_values", "nn_distances")}}
                for r in results
            ],
            "entropy_by_layer_step": {
                str(k): v for k, v in entropy_by_layer_step.items()
            },
        }, indent=2),
        encoding="utf-8",
    )

    print(f"\nAll layer-wise autoregressive analysis saved to {run_dir}")


if __name__ == "__main__":
    main()