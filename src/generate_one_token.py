"""
Generate exactly one next token from a checkpoint.

If --prefix_selfies is omitted, the model predicts the first token after BOS.
If --prefix_selfies is provided, the model predicts the next token after that
prefix without appending EOS.

Usage:
    python src/generate_one_token.py \
        --checkpoint runs/imported_model/checkpoints/ckpt_best.pt \
        --data_dir runs/imported_model/processed

    python src/generate_one_token.py \
        --checkpoint runs/imported_model/checkpoints/ckpt_best.pt \
        --data_dir runs/imported_model/processed \
        --prefix_selfies "[C][C][O]"
"""
import argparse
import sys
from pathlib import Path

import selfies as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.model.transformer_lm import TransformerLM
from src.utils import load_vocab, set_seed


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_prefix(prefix_selfies: str, token_to_id: dict[str, int]) -> list[int]:
    ids = [token_to_id["<BOS>"]]
    if prefix_selfies:
        ids.extend(token_to_id.get(tok, token_to_id["<UNK>"]) for tok in sf.split_selfies(prefix_selfies))
    return ids


def sample_next_token(logits: torch.Tensor, temperature: float, top_p: float) -> tuple[int, torch.Tensor, torch.Tensor]:
    if temperature <= 0:
        probs = torch.softmax(logits, dim=-1)
        next_id = int(torch.argmax(probs).item())
        top_probs, top_ids = torch.topk(probs, k=min(10, probs.shape[0]))
        return next_id, top_ids.cpu(), top_probs.cpu()

    scaled = logits / temperature
    probs = torch.softmax(scaled, dim=-1)

    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=0)
    remove_mask = (cumulative - sorted_probs) > top_p
    filtered_probs = sorted_probs.clone()
    filtered_probs[remove_mask] = 0.0
    filtered_probs /= filtered_probs.sum()

    next_id = int(sorted_indices[torch.multinomial(filtered_probs, num_samples=1)].item())
    top_probs = filtered_probs[: min(10, filtered_probs.shape[0])].cpu()
    top_ids = sorted_indices[: min(10, sorted_indices.shape[0])].cpu()
    return next_id, top_ids, top_probs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint file")
    parser.add_argument("--data_dir", required=True, help="Directory containing the matching vocab.json")
    parser.add_argument("--prefix_selfies", default="", help='Optional SELFIES prefix, e.g. "[C][C][O]"')
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = pick_device()
    print(f"Device: {device}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt["config"]
    vocab = load_vocab(args.data_dir)

    ckpt_vocab_size = ckpt.get("vocab_size")
    if ckpt_vocab_size is not None and len(vocab) != ckpt_vocab_size:
        raise ValueError(
            f"Vocab mismatch: checkpoint expects {ckpt_vocab_size} tokens, "
            f"but {args.data_dir} has {len(vocab)}"
        )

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

    ids = encode_prefix(args.prefix_selfies, token_to_id)
    ctx = ids[-cfg["model"]["max_seq_len"] :]
    ctx_tensor = torch.tensor([ctx], dtype=torch.long, device=device)

    with torch.no_grad():
        logits = model(ctx_tensor)[0, -1]

    next_id, top_ids, top_probs = sample_next_token(logits, args.temperature, args.top_p)
    next_token = vocab[next_id]
    context_tokens = [vocab[i] for i in ctx]

    print(f"context_tokens: {context_tokens}")
    print(f"generated_token: {next_token}")
    print("top_candidates:")
    for tok_id, prob in zip(top_ids.tolist(), top_probs.tolist()):
        print(f"  {vocab[tok_id]}: {prob:.4f}")


if __name__ == "__main__":
    main()
