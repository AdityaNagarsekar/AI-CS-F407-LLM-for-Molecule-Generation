"""
Logit-lens visualisation: how the probability distribution over the next token
shifts as the hidden state passes through each Transformer layer.

At every layer (0 = embedding, k = after block k) we project the hidden state
through ln_f + lm_head and take softmax.  This lets you see when the model
"decides" on a token and how confident it becomes across layers.

Three plots are produced:

  layer_probs_pos<P>.png
      For a chosen token position P, a line chart showing how the probability
      of each of the top-K tokens changes from layer 0 to the final layer.

  layer_toptoken_heatmap.png
      A 2-D grid (layers × token positions) coloured by the top-1 predicted
      token at that layer/position — shows when predictions lock in.

  layer_entropy.png
      Shannon entropy of the distribution at each (layer, position) — high
      entropy = uncertain, low = confident.

Usage:
    python src/visualize_layer_probs.py \\
        --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt \\
        --selfies "[C][C][O]" \\
        --out_dir runs/zinc_selfies_8x512/plots/layer_probs \\
        --top_k 8 \\
        --positions 1 2 3
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab


# ── helpers ───────────────────────────────────────────────────────────────────

def load_model_and_vocab(checkpoint: str, data_dir: str, device: str):
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt["config"]
    vocab = load_vocab(data_dir)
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
    return model, vocab, token_to_id


def encode_selfies(selfies_str: str, vocab: list[str], token_to_id: dict) -> tuple[list[str], list[int]]:
    import selfies as sf
    symbols = list(sf.split_selfies(selfies_str))
    ids = (
        [token_to_id["<BOS>"]]
        + [token_to_id.get(s, token_to_id["<UNK>"]) for s in symbols]
        + [token_to_id["<EOS>"]]
    )
    tokens = [vocab[i] for i in ids]
    return tokens, ids


# ── plot 1: probability of top-K tokens across layers at a given position ─────

def plot_position_layer_probs(
    all_probs: torch.Tensor,   # (n_layers+1, T, vocab_size)
    tokens: list[str],
    vocab: list[str],
    position: int,
    top_k: int,
    out_dir: Path,
) -> None:
    n_layers_plus1 = all_probs.shape[0]
    layers = list(range(n_layers_plus1))
    layer_labels = ["emb"] + [str(i) for i in range(n_layers_plus1 - 1)]

    # Find the top-K tokens by their probability at the final layer
    final_probs = all_probs[-1, position]  # (vocab_size,)
    top_ids = torch.topk(final_probs, top_k).indices.tolist()

    fig, ax = plt.subplots(figsize=(max(8, n_layers_plus1 * 0.7), 5))
    for tok_id in top_ids:
        probs_across_layers = all_probs[:, position, tok_id].numpy()
        ax.plot(layers, probs_across_layers, marker="o", markersize=4,
                label=vocab[tok_id], linewidth=1.5)

    ax.set_xticks(layers)
    ax.set_xticklabels(layer_labels, fontsize=8)
    ax.set_xlabel("Layer (0 = embedding)")
    ax.set_ylabel("Probability")
    ax.set_title(
        f'Top-{top_k} token probabilities across layers\n'
        f'Position {position}: predicting next token after "{tokens[position]}"'
    )
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_ylim(0, None)
    fig.tight_layout()
    out = out_dir / f"layer_probs_pos{position}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out}")


# ── plot 2: top-1 token heatmap across all layers and positions ───────────────

def plot_toptoken_heatmap(
    all_probs: torch.Tensor,   # (n_layers+1, T, vocab_size)
    tokens: list[str],
    vocab: list[str],
    out_dir: Path,
) -> None:
    n_layers_plus1, T, V = all_probs.shape
    top1_ids = all_probs.argmax(dim=-1)  # (n_layers+1, T)

    # Assign a unique colour index per distinct token that appears
    seen_ids = top1_ids.unique().tolist()
    id_to_colour = {tok_id: i for i, tok_id in enumerate(seen_ids)}
    colour_grid = torch.zeros(n_layers_plus1, T, dtype=torch.long)
    for l in range(n_layers_plus1):
        for t in range(T):
            colour_grid[l, t] = id_to_colour[top1_ids[l, t].item()]

    layer_labels = ["emb"] + [str(i) for i in range(n_layers_plus1 - 1)]

    fig, ax = plt.subplots(figsize=(max(6, T * 0.5), max(4, n_layers_plus1 * 0.4)))
    im = ax.imshow(colour_grid.numpy(), aspect="auto", cmap="tab20", interpolation="nearest")

    ax.set_xticks(range(T))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticks(range(n_layers_plus1))
    ax.set_yticklabels(layer_labels, fontsize=7)
    ax.set_xlabel("Input position")
    ax.set_ylabel("Layer")
    ax.set_title("Top-1 predicted next token per layer & position")

    # Annotate each cell with the token name
    for l in range(n_layers_plus1):
        for t in range(T):
            tok = vocab[top1_ids[l, t].item()]
            ax.text(t, l, tok, ha="center", va="center", fontsize=5, color="black")

    fig.tight_layout()
    out = out_dir / "layer_toptoken_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out}")


# ── plot 3: entropy across layers and positions ───────────────────────────────

def plot_entropy(
    all_probs: torch.Tensor,   # (n_layers+1, T, vocab_size)
    tokens: list[str],
    out_dir: Path,
) -> None:
    # Shannon entropy H = -sum(p * log(p)), clamp for numerical safety
    p = all_probs.clamp(min=1e-12)
    entropy = -(p * p.log()).sum(dim=-1)  # (n_layers+1, T)

    n_layers_plus1, T = entropy.shape
    layer_labels = ["emb"] + [str(i) for i in range(n_layers_plus1 - 1)]

    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, n_layers_plus1 * 0.35)))

    # Heatmap
    im = axes[0].imshow(entropy.numpy(), aspect="auto", cmap="viridis")
    axes[0].set_xticks(range(T))
    axes[0].set_xticklabels(tokens, rotation=90, fontsize=7)
    axes[0].set_yticks(range(n_layers_plus1))
    axes[0].set_yticklabels(layer_labels, fontsize=7)
    axes[0].set_xlabel("Input position")
    axes[0].set_ylabel("Layer")
    axes[0].set_title("Entropy H(p) per layer & position")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Mean entropy per layer (how uncertain the model is on average)
    mean_entropy = entropy.mean(dim=1).numpy()
    axes[1].plot(range(n_layers_plus1), mean_entropy, marker="o", linewidth=2)
    axes[1].set_xticks(range(n_layers_plus1))
    axes[1].set_xticklabels(layer_labels, fontsize=8)
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Mean entropy (nats)")
    axes[1].set_title("Mean entropy across positions per layer\n(decreasing = model becoming more confident)")

    fig.tight_layout()
    out = out_dir / "layer_entropy.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved -> {out}")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--selfies", required=True, help='SELFIES string, e.g. "[C][C][O]"')
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--top_k", type=int, default=8,
                        help="Number of top tokens to trace in position plots")
    parser.add_argument("--positions", type=int, nargs="*", default=None,
                        help="Token positions to plot (default: all)")
    args = parser.parse_args()

    device = (
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    model, vocab, token_to_id = load_model_and_vocab(args.checkpoint, args.data_dir, device)
    tokens, ids = encode_selfies(args.selfies, vocab, token_to_id)
    print(f"Tokens ({len(tokens)}): {tokens}")

    run_dir = Path(args.checkpoint).parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "plots" / "layer_probs"
    out_dir.mkdir(parents=True, exist_ok=True)

    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    all_probs = model.layer_probs(input_ids)   # (n_layers+1, 1, T, vocab_size)
    all_probs = all_probs[:, 0, :, :].cpu()    # (n_layers+1, T, vocab_size)

    T = len(tokens)
    positions = args.positions if args.positions else list(range(T))
    positions = [p for p in positions if 0 <= p < T]

    for pos in positions:
        plot_position_layer_probs(all_probs, tokens, vocab, pos, args.top_k, out_dir)

    plot_toptoken_heatmap(all_probs, tokens, vocab, out_dir)
    plot_entropy(all_probs, tokens, out_dir)

    print(f"\nAll plots saved to {out_dir}")


if __name__ == "__main__":
    main()
