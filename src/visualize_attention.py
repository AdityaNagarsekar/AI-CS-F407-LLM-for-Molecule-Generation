"""
Attention visualisation for a trained TransformerLM.

For a given SELFIES string, runs a forward pass, extracts the attention
weights from every layer and head, and saves:

    <out_dir>/attn_layer<L>_head<H>.png   — per-head heatmap
    <out_dir>/attn_mean.png               — mean across all heads/layers
    <out_dir>/attn_layer_mean.png         — mean per layer (one panel each)

Usage:
    python src/visualize_attention.py \
        --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt \
        --selfies "[C][C][O]" \
        --out_dir runs/zinc_selfies_8x512/plots/attention
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab


def get_tokens(selfies_str: str, vocab: list[str], token_to_id: dict) -> list[str]:
    import selfies as sf
    symbols = list(sf.split_selfies(selfies_str))
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    ids = [bos_id] + [token_to_id.get(s, token_to_id["<UNK>"]) for s in symbols] + [eos_id]
    tokens = [vocab[i] for i in ids]
    return tokens, ids


def extract_attention(model: TransformerLM, ids: list[int], device: str) -> list[torch.Tensor]:
    """
    Returns list of (n_heads, T, T) tensors, one per layer.
    """
    model.eval()
    x = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        model(x)
    attn_per_layer = []
    for block in model.blocks:
        w = block.attn._attn_weights  # (1, n_heads, T, T)
        attn_per_layer.append(w[0].cpu())  # (n_heads, T, T)
    return attn_per_layer


def plot_head_heatmaps(attn_per_layer: list[torch.Tensor], tokens: list[str], out_dir: Path) -> None:
    n_layers = len(attn_per_layer)
    n_heads = attn_per_layer[0].shape[0]
    T = len(tokens)

    for l, layer_attn in enumerate(attn_per_layer):
        for h in range(n_heads):
            fig, ax = plt.subplots(figsize=(max(4, T * 0.35), max(4, T * 0.35)))
            im = ax.imshow(layer_attn[h].numpy(), vmin=0, vmax=1, cmap="Blues", aspect="auto")
            ax.set_xticks(range(T))
            ax.set_xticklabels(tokens, rotation=90, fontsize=7)
            ax.set_yticks(range(T))
            ax.set_yticklabels(tokens, fontsize=7)
            ax.set_title(f"Layer {l}  Head {h}", fontsize=9)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            fig.savefig(out_dir / f"attn_layer{l}_head{h}.png", dpi=130)
            plt.close(fig)


def plot_mean_attention(attn_per_layer: list[torch.Tensor], tokens: list[str], out_dir: Path) -> None:
    T = len(tokens)
    # Mean across all layers and heads
    stacked = torch.stack([a.mean(0) for a in attn_per_layer])  # (n_layers, T, T)
    mean_all = stacked.mean(0).numpy()

    fig, ax = plt.subplots(figsize=(max(4, T * 0.4), max(4, T * 0.4)))
    im = ax.imshow(mean_all, vmin=0, cmap="Blues", aspect="auto")
    ax.set_xticks(range(T))
    ax.set_xticklabels(tokens, rotation=90, fontsize=7)
    ax.set_yticks(range(T))
    ax.set_yticklabels(tokens, fontsize=7)
    ax.set_title("Mean attention (all layers & heads)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_dir / "attn_mean.png", dpi=130)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'attn_mean.png'}")


def plot_layer_mean_attention(attn_per_layer: list[torch.Tensor], tokens: list[str], out_dir: Path) -> None:
    n_layers = len(attn_per_layer)
    T = len(tokens)
    ncols = min(4, n_layers)
    nrows = (n_layers + ncols - 1) // ncols
    cell = max(3, T * 0.3)
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * nrows))
    axes = [axes] if n_layers == 1 else axes.flatten().tolist()

    for l, (layer_attn, ax) in enumerate(zip(attn_per_layer, axes)):
        mean_l = layer_attn.mean(0).numpy()
        im = ax.imshow(mean_l, vmin=0, cmap="Blues", aspect="auto")
        ax.set_xticks(range(T))
        ax.set_xticklabels(tokens, rotation=90, fontsize=6)
        ax.set_yticks(range(T))
        ax.set_yticklabels(tokens, fontsize=6)
        ax.set_title(f"Layer {l}", fontsize=8)

    for ax in axes[n_layers:]:
        ax.axis("off")

    fig.suptitle("Mean attention per layer (across heads)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "attn_layer_mean.png", dpi=130)
    plt.close(fig)
    print(f"Saved -> {out_dir / 'attn_layer_mean.png'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--selfies", required=True, help='SELFIES string, e.g. "[C][C][O]"')
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--data_dir", default="data/processed")
    parser.add_argument("--all_heads", action="store_true", help="Also save per-head heatmaps")
    args = parser.parse_args()

    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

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

    tokens, ids = get_tokens(args.selfies, vocab, token_to_id)
    print(f"Tokens ({len(tokens)}): {tokens}")

    run_dir = Path(args.checkpoint).parents[1]
    out_dir = Path(args.out_dir) if args.out_dir else run_dir / "plots" / "attention"
    out_dir.mkdir(parents=True, exist_ok=True)

    attn_per_layer = extract_attention(model, ids, device)

    if args.all_heads:
        plot_head_heatmaps(attn_per_layer, tokens, out_dir)
        print(f"Saved per-head heatmaps -> {out_dir}/attn_layer*_head*.png")

    plot_mean_attention(attn_per_layer, tokens, out_dir)
    plot_layer_mean_attention(attn_per_layer, tokens, out_dir)


if __name__ == "__main__":
    main()
