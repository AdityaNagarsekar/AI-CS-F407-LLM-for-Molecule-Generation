"""
Extract a layer-wise probability + attention trace for molecule generation.

Saves generation_trace.json for use by the Manim animation.

Usage:
    python src/extract_generation_trace.py
    python src/extract_generation_trace.py --max_steps 6 --temperature 0.7
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model.transformer_lm import TransformerLM


def load_vocab(vocab_path):
    vocab_list = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    return {tok: i for i, tok in enumerate(vocab_list)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",        default="runs/zinc_selfies_4x512/checkpoints/ckpt_best.pt")
    parser.add_argument("--vocab",       default="data/processed/vocab.json")
    parser.add_argument("--max_steps",   type=int,   default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p",       type=float, default=0.9)
    parser.add_argument("--layers",      type=int,   default=4)
    parser.add_argument("--seed",        type=int,   default=42)
    parser.add_argument("--out",         default="generation_trace.json")
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    token_to_id = load_vocab(args.vocab)
    id_to_tok   = {v: k for k, v in token_to_id.items()}
    bos_id      = token_to_id["<BOS>"]
    eos_id      = token_to_id["<EOS>"]

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg  = ckpt["config"]["model"]

    model = TransformerLM(
        vocab_size  = len(token_to_id),
        d_model     = cfg["d_model"],
        n_heads     = cfg["n_heads"],
        n_layers    = cfg["n_layers"],
        ffn_dim     = cfg["ffn_dim"],
        max_seq_len = cfg["max_seq_len"],
        dropout     = 0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    show_layers = list(range(1, min(args.layers, cfg["n_layers"]) + 1))
    print(f"Model: {cfg['n_layers']}-layer  d_model={cfg['d_model']}  vocab={len(token_to_id)}")

    ids    = [bos_id]
    steps  = []
    trace  = {
        "model":          f"{cfg['n_layers']}-layer SELFIES Transformer (d_model={cfg['d_model']})",
        "n_layers_shown": len(show_layers),
    }

    with torch.no_grad():
        for step_i in range(args.max_steps):
            ctx   = ids[-cfg["max_seq_len"]:]
            ctx_t = torch.tensor([ctx], dtype=torch.long)
            T     = len(ctx)

            # layer_probs populates block.attn._attn_weights as a side-effect
            all_probs = model.layer_probs(ctx_t)

            step_data = {
                "step":         step_i + 1,
                "input_tokens": [id_to_tok.get(i, "?") for i in ids],
                "layer_top5":   [],
                "attn_weights": [],   # [layer][T][T], head-averaged
            }

            for layer_idx in show_layers:
                probs_vec = all_probs[layer_idx, 0, -1].numpy()
                top_idx   = probs_vec.argsort()[-5:][::-1]
                step_data["layer_top5"].append([
                    {"token": id_to_tok.get(int(j), "?"), "prob": round(float(probs_vec[j]), 4)}
                    for j in top_idx
                ])

                # attention weights: save both head-averaged and per-head
                w_all = model.blocks[layer_idx - 1].attn._attn_weights[0]  # (n_heads, T, T)
                step_data["attn_weights"].append(w_all.mean(0).tolist())
                if "attn_weights_heads" not in step_data:
                    step_data["attn_weights_heads"] = []
                step_data["attn_weights_heads"].append(w_all.tolist())

            # extract embedding values on the very first step for the deep-dive scene
            if step_i == 0:
                N = 48
                bos_t = torch.tensor([[ids[0]]])
                tok_v = model.token_emb(bos_t)[0, 0, :N].tolist()
                pos_v = model.pos_emb(torch.zeros(1, dtype=torch.long))[0, :N].tolist()
                trace["deep_dive"] = {
                    "n_dims":  N,
                    "tok_emb": tok_v,
                    "pos_emb": pos_v,
                }

            # sample next token from final layer
            logits = model(ctx_t)[0, -1]
            if args.temperature != 1.0:
                logits = logits / args.temperature
            probs  = torch.softmax(logits, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cum    = torch.cumsum(sp, dim=0)
            sp[(cum - sp) > args.top_p] = 0.0
            sp /= sp.sum()
            next_id = si[torch.multinomial(sp, 1)].item()

            step_data["selected"] = id_to_tok.get(int(next_id), "?")
            steps.append(step_data)
            print(f"  step {step_i+1:2d}: {step_data['input_tokens']}  → {step_data['selected']}")

            ids.append(next_id)
            if next_id == eos_id:
                break

    clean = [id_to_tok.get(i, "") for i in ids
             if id_to_tok.get(i, "") not in ("<BOS>", "<EOS>", "<PAD>")]
    final_selfies = "".join(clean)
    final_smiles  = ""
    try:
        import selfies as sf
        final_smiles = sf.decoder(final_selfies)
    except Exception:
        pass

    trace.update({
        "steps":         steps,
        "all_tokens":    [id_to_tok.get(i, "?") for i in ids],
        "final_selfies": final_selfies,
        "final_smiles":  final_smiles,
    })

    out = Path(args.out)
    out.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved → {out}  ({len(steps)} steps)")
    print(f"  SELFIES: {final_selfies}")
    print(f"  SMILES:  {final_smiles}")


if __name__ == "__main__":
    main()
