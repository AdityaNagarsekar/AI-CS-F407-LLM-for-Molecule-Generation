"""
Attention analysis with semantic interpretation.

For each head in each layer, classifies the attention pattern and
generates per-head heatmaps + a summary of what each head is doing.

Attention pattern categories:
    - Local:     head attends mostly to the previous 1-3 tokens
    - Positional: head attends strongly to a fixed position (e.g. BOS)
    - BOS-sink:  head attends heavily to <BOS> from all positions
    - Branch:    head attends to branch/ring structure tokens
    - Global:    head has diffuse attention across many tokens
    - Diagonal:  head attends to self (current position)
    - Stripe:    head attends to a specific token type everywhere

Usage:
    python src/analyze_attention.py \
        --checkpoint runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt \
        --num_molecules 10 \
        --out_dir runs/zinc_selfies_4x512/analysis/attention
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

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab


# ── Attention pattern classification ──────────────────────────────────────────

BRANCH_TOKENS = {"[Branch1]", "[Branch2]", "[=Branch1]", "[=Branch2]",
                 "[#Branch1]", "[#Branch2]"}
RING_TOKENS = {"[Ring1]", "[Ring2]"}
STRUCTURE_TOKENS = BRANCH_TOKENS | RING_TOKENS


def classify_head(attn_matrix, tokens):
    """
    Classify a single attention head pattern.

    attn_matrix: (T, T) numpy array — attn[i,j] = how much position i attends to j
    tokens: list of token strings
    """
    T = attn_matrix.shape[0]
    patterns = {}

    # 1. BOS-sink: mean attention to position 0 (BOS) from non-BOS positions
    if T > 1:
        bos_attention = attn_matrix[1:, 0].mean()
        patterns["bos_sink"] = float(bos_attention)

    # 2. Diagonal (self-attention): mean of diagonal elements
    diag = np.diag(attn_matrix).mean()
    patterns["diagonal"] = float(diag)

    # 3. Local: mean attention to previous 1-3 positions
    local_sum = 0.0
    local_count = 0
    for i in range(1, T):
        for j in range(max(0, i - 3), i):
            local_sum += attn_matrix[i, j]
            local_count += 1
    patterns["local"] = float(local_sum / max(local_count, 1))

    # 4. Branch/Ring structure attention: how much attention goes to structure tokens
    struct_indices = [i for i, t in enumerate(tokens) if t in STRUCTURE_TOKENS]
    if struct_indices and T > 1:
        struct_attn = attn_matrix[:, struct_indices].mean()
        # Normalize by expected random attention
        expected = len(struct_indices) / T
        patterns["structure"] = float(struct_attn / max(expected, 0.01))
    else:
        patterns["structure"] = 0.0

    # 5. Global (diffuse): entropy of attention distribution
    eps = 1e-10
    entropy = -(attn_matrix * np.log(attn_matrix + eps)).sum(axis=-1).mean()
    max_entropy = np.log(T)
    patterns["global_entropy_ratio"] = float(entropy / max(max_entropy, eps))

    # 6. Positional: does any single column get disproportionate attention?
    col_means = attn_matrix.mean(axis=0)
    max_col_attn = col_means.max()
    patterns["max_positional"] = float(max_col_attn)
    patterns["max_positional_idx"] = int(col_means.argmax())

    # Fix entropy normalization: causal attention at position i can attend to
    # at most i+1 tokens, so max entropy is (1/T)*sum_{i=0}^{T-1} log(i+1),
    # not log(T). Recompute with causal-correct denominator.
    if T > 1:
        causal_max_entropy = sum(math.log(i + 1) for i in range(T)) / T
        patterns["global_entropy_ratio"] = float(
            entropy / max(causal_max_entropy, eps)
        )

    # Classify based on strongest signal (first match wins — order matters).
    # Thresholds are calibrated for causal LMs on ~20-50 token SELFIES sequences.
    # "global" is the fallback when no other signal is dominant.
    label = "global"
    confidence = patterns["global_entropy_ratio"]

    if patterns.get("bos_sink", 0) > 0.20:       # 20%+ mean attention to BOS
        label = "bos_sink"
        confidence = patterns["bos_sink"]
    elif patterns["diagonal"] > 0.30:             # 30%+ self-attention on average
        label = "diagonal (self)"
        confidence = patterns["diagonal"]
    elif patterns["local"] > 0.20:                # 20%+ mean to prev 1-3 tokens
        label = "local (prev 1-3)"
        confidence = patterns["local"]
    elif patterns["structure"] > 1.5:             # 50%+ above-random structure attn
        label = "structure (branch/ring)"
        confidence = patterns["structure"]
    elif patterns["max_positional"] > 0.25:       # single column dominates
        pos = patterns["max_positional_idx"]
        tok = tokens[pos] if pos < len(tokens) else f"pos{pos}"
        label = f"positional → {tok}"
        confidence = patterns["max_positional"]
    elif patterns["global_entropy_ratio"] > 0.75:
        label = "global (diffuse)"
        confidence = patterns["global_entropy_ratio"]

    return {
        "label": label,
        "confidence": round(confidence, 3),
        "scores": {k: round(v, 3) for k, v in patterns.items()},
    }


# ── Generate diverse molecules for analysis ───────────────────────────────────

def generate_analysis_molecules(model, vocab, token_to_id, n, device):
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}

    molecules = []
    for _ in range(n * 2):  # oversample
        ids = model.generate(
            bos_id=bos_id, eos_id=eos_id,
            max_new_tokens=model.max_seq_len,
            temperature=1.0, top_p=0.9,
            device=device,
        )
        symbols = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
        selfies_str = "".join(symbols)
        tokens = ["<BOS>"] + list(sf.split_selfies(selfies_str)) + ["<EOS>"]
        full_ids = [token_to_id["<BOS>"]] + \
                   [token_to_id.get(s, token_to_id["<UNK>"]) for s in sf.split_selfies(selfies_str)] + \
                   [token_to_id["<EOS>"]]

        if 10 <= len(tokens) <= 50:  # reasonable length for visualization
            molecules.append({"selfies": selfies_str, "tokens": tokens, "ids": full_ids})
        if len(molecules) >= n:
            break

    return molecules


# ── Extract and aggregate attention ───────────────────────────────────────────

def extract_attention(model, ids, device):
    model.eval()
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        model(x)
    attn_per_layer = []
    for block in model.blocks:
        w = block.attn._attn_weights  # (1, n_heads, T, T)
        attn_per_layer.append(w[0].cpu().numpy())  # (n_heads, T, T)
    return attn_per_layer


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_head_grid(all_attn, tokens, classifications, out_dir):
    """Plot all heads in a grid with classification labels."""
    n_layers = len(all_attn)
    n_heads = all_attn[0].shape[0]
    T = len(tokens)

    fig, axes = plt.subplots(n_layers, n_heads,
                             figsize=(3.5 * n_heads, 3.5 * n_layers))
    if n_layers == 1:
        axes = axes[np.newaxis, :]

    for l in range(n_layers):
        for h in range(n_heads):
            ax = axes[l, h]
            im = ax.imshow(all_attn[l][h], vmin=0, vmax=1, cmap="Blues", aspect="auto")
            cl = classifications[l][h]
            ax.set_title(f"L{l}H{h}: {cl['label']}\n(conf={cl['confidence']:.2f})",
                        fontsize=7, pad=2)
            if h == 0:
                ax.set_yticks(range(T))
                ax.set_yticklabels(tokens, fontsize=5)
            else:
                ax.set_yticks([])
            if l == n_layers - 1:
                ax.set_xticks(range(T))
                ax.set_xticklabels(tokens, rotation=90, fontsize=5)
            else:
                ax.set_xticks([])

    fig.suptitle("Attention Heads — Classification", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "attention_head_grid.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'attention_head_grid.png'}")


def plot_head_summary(classifications, out_dir):
    """Summary bar chart of head types."""
    from collections import Counter

    type_counts = Counter()
    for layer_cls in classifications:
        for head_cls in layer_cls:
            # Simplify label
            lbl = head_cls["label"]
            if lbl.startswith("positional"):
                lbl = "positional"
            type_counts[lbl] += 1

    labels = list(type_counts.keys())
    counts = list(type_counts.values())

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = plt.cm.Set2(np.linspace(0, 1, len(labels)))
    ax.barh(labels, counts, color=colors)
    ax.set_xlabel("Number of Heads")
    ax.set_title("Attention Head Type Distribution")
    for i, c in enumerate(counts):
        ax.text(c + 0.1, i, str(c), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "attention_head_types.png", dpi=150)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'attention_head_types.png'}")


def plot_individual_heads(all_attn, tokens, classifications, out_dir):
    """Save individual heatmaps for each head."""
    n_layers = len(all_attn)
    n_heads = all_attn[0].shape[0]
    T = len(tokens)

    for l in range(n_layers):
        for h in range(n_heads):
            cl = classifications[l][h]
            fig, ax = plt.subplots(figsize=(max(4, T * 0.35), max(4, T * 0.35)))
            im = ax.imshow(all_attn[l][h], vmin=0, vmax=1, cmap="Blues", aspect="auto")
            ax.set_xticks(range(T))
            ax.set_xticklabels(tokens, rotation=90, fontsize=7)
            ax.set_yticks(range(T))
            ax.set_yticklabels(tokens, fontsize=7)
            ax.set_title(f"Layer {l}  Head {h}\n{cl['label']} (conf={cl['confidence']:.2f})",
                        fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            fig.savefig(out_dir / f"attn_layer{l}_head{h}.png", dpi=130)
            plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--num_molecules", type=int, default=10,
                        help="Number of molecules to average attention patterns over")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    run_dir = Path(args.checkpoint).parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "analysis" / "attention"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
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

    n_layers = cfg["model"]["n_layers"]
    n_heads = cfg["model"]["n_heads"]

    # Generate molecules
    print(f"Generating {args.num_molecules} molecules for attention analysis ...")
    molecules = generate_analysis_molecules(model, vocab, token_to_id, args.num_molecules, device)
    print(f"  Got {len(molecules)} molecules (length 10-50)")

    # ── Aggregate attention patterns across molecules ─────────────────────────
    print("Extracting attention patterns ...")

    # For classification: aggregate attention statistics per head across molecules
    # For visualization: use the first molecule
    all_classifications = [[[] for _ in range(n_heads)] for _ in range(n_layers)]

    for mol in molecules:
        attn_per_layer = extract_attention(model, mol["ids"], device)
        for l in range(n_layers):
            for h in range(n_heads):
                cl = classify_head(attn_per_layer[l][h], mol["tokens"])
                all_classifications[l][h].append(cl)

    # Aggregate: pick the most common classification per head
    final_classifications = []
    for l in range(n_layers):
        layer_cls = []
        for h in range(n_heads):
            from collections import Counter
            labels = [c["label"] for c in all_classifications[l][h]]
            most_common = Counter(labels).most_common(1)[0][0]
            # Average confidence for the most common label
            confs = [c["confidence"] for c in all_classifications[l][h] if c["label"] == most_common]
            avg_conf = sum(confs) / len(confs) if confs else 0.0

            # Average scores across all molecules
            avg_scores = {}
            for key in all_classifications[l][h][0]["scores"]:
                vals = [c["scores"].get(key, 0) for c in all_classifications[l][h]]
                avg_scores[key] = round(sum(vals) / len(vals), 3)

            layer_cls.append({
                "label": most_common,
                "confidence": round(avg_conf, 3),
                "scores": avg_scores,
                "agreement": round(Counter(labels).most_common(1)[0][1] / len(labels), 2),
            })
        final_classifications.append(layer_cls)

    # ── Print summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("ATTENTION HEAD ANALYSIS SUMMARY")
    print(f"{'='*70}")

    summary_lines = []
    for l in range(n_layers):
        print(f"\n--- Layer {l} ---")
        for h in range(n_heads):
            cl = final_classifications[l][h]
            line = (f"  Head {h}: {cl['label']:<30s}  "
                    f"conf={cl['confidence']:.2f}  agree={cl['agreement']:.0%}")
            print(line)
            summary_lines.append({
                "layer": l,
                "head": h,
                "type": cl["label"],
                "confidence": cl["confidence"],
                "agreement": cl["agreement"],
                "scores": cl["scores"],
            })

    # ── Semantic interpretation ───────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("SEMANTIC INTERPRETATION")
    print(f"{'='*70}")

    interpretations = []
    for l in range(n_layers):
        for h in range(n_heads):
            cl = final_classifications[l][h]
            lbl = cl["label"]

            if "bos_sink" in lbl:
                interp = ("Attention sink: this head dumps excess attention to <BOS>. "
                         "Common in transformer LMs — <BOS> acts as a 'garbage collector' "
                         "when no other position is informative.")
            elif "local" in lbl:
                interp = ("Local context head: attends to previous 1-3 tokens. "
                         "Captures immediate chemical context — e.g. what atom/bond was "
                         "just placed, enabling correct valence and grammar.")
            elif "diagonal" in lbl:
                interp = ("Self-attention / identity head: attends to current position. "
                         "Passes through current token information largely unchanged, "
                         "acting as a residual pathway.")
            elif "structure" in lbl:
                interp = ("Structure head: attends to [Branch] and [Ring] tokens. "
                         "Tracks molecular branching and ring closure — essential for "
                         "generating valid ring systems and branched substructures.")
            elif "positional" in lbl:
                interp = ("Positional head: attends to a specific position. "
                         "May be tracking the overall sequence structure or a "
                         "key earlier token that conditions later generation.")
            elif "global" in lbl:
                interp = ("Global attention: diffuse attention across many positions. "
                         "Aggregates information from the full sequence — captures "
                         "long-range dependencies like overall molecular size/complexity.")
            else:
                interp = "Mixed attention pattern — no single dominant strategy."

            interpretations.append({
                "layer": l, "head": h,
                "type": lbl,
                "interpretation": interp,
            })
            print(f"\n  L{l}H{h} [{lbl}]:")
            print(f"    {interp}")

    # ── Visualize using most structurally rich molecule ───────────────────────
    # Pick the molecule with the most branch/ring tokens so structure heads
    # have something to attend to and all head types are meaningfully visible.
    def structural_richness(mol):
        return sum(1 for t in mol["tokens"] if t in STRUCTURE_TOKENS)

    viz_mol = max(molecules, key=structural_richness)
    n_struct = structural_richness(viz_mol)
    print(f"\nGenerating heatmaps (molecule with {n_struct} structure tokens): "
          f"{viz_mol['selfies'][:60]}...")
    attn = extract_attention(model, viz_mol["ids"], device)

    plot_head_grid(attn, viz_mol["tokens"], final_classifications, out_dir)
    plot_head_summary(final_classifications, out_dir)
    plot_individual_heads(attn, viz_mol["tokens"], final_classifications, out_dir)
    print(f"Saved individual head heatmaps -> {out_dir}/attn_layer*_head*.png")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    (out_dir / "attention_analysis.json").write_text(json.dumps({
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_molecules_analyzed": len(molecules),
        "heads": summary_lines,
        "interpretations": interpretations,
        "viz_molecule": viz_mol["selfies"],
        "viz_molecule_n_structure_tokens": n_struct,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved JSON -> {out_dir / 'attention_analysis.json'}")
    print(f"\nAll attention analysis saved to {out_dir}")


if __name__ == "__main__":
    main()
