"""
Sample novel molecules from a trained checkpoint.

The model generates SELFIES token sequences; we join the symbols to form a
SELFIES string (no separator needed — each symbol is a bracketed token).

Usage:
    python src/sample.py \
        --checkpoint runs/zinc_selfies_8x512/checkpoints/ckpt.pt \
        --num_samples 1000 \
        --temperature 1.0 \
        --top_p 0.9 \
        --out_file runs/zinc_selfies_8x512/samples.txt
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--out_file", required=True)
    parser.add_argument("--data_dir", default="data/processed", help="Directory containing vocab.json")
    args = parser.parse_args()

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
    bos_id = token_to_id["<BOS>"]
    eos_id = token_to_id["<EOS>"]
    special_ids = {token_to_id.get(t) for t in ("<PAD>", "<BOS>", "<EOS>", "<UNK>")}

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

    max_new_tokens = cfg.get("generation", {}).get("max_new_tokens", cfg["model"]["max_seq_len"])

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    samples: list[str] = []
    for i in range(args.num_samples):
        ids = model.generate(
            bos_id=bos_id,
            eos_id=eos_id,
            max_new_tokens=max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            device=device,
        )
        # Decode: drop special tokens, concatenate SELFIES symbols
        symbols = [vocab[tok_id] for tok_id in ids if tok_id not in special_ids]
        samples.append("".join(symbols))

        if (i + 1) % 100 == 0:
            print(f"Generated {i + 1}/{args.num_samples}")

    out_path.write_text("\n".join(samples), encoding="utf-8")
    print(f"Saved {len(samples)} samples -> {out_path}")


if __name__ == "__main__":
    main()
