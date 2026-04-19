"""
Merge a LoRA adapter checkpoint into a base full-model checkpoint.

This script converts adapter-only checkpoints produced by `src/finetune_lora.py`
into a standard full checkpoint containing `model_state_dict`, compatible with
existing analysis scripts such as `src/analyze_layers.py`.

Usage:
    python src/merge_lora_checkpoint.py \
      --adapter_ckpt runs/zinc_selfies_8x512_druglike_ft/checkpoints/lora_best.pt

Optional explicit paths:
    python src/merge_lora_checkpoint.py \
      --adapter_ckpt runs/.../lora_best.pt \
      --base_ckpt runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt \
      --out_ckpt runs/zinc_selfies_8x512_druglike_ft/checkpoints/merged_best.pt
"""

import argparse
import copy
from pathlib import Path

import torch


def safe_torch_load(path: str | Path, map_location: str = "cpu"):
    """Use weights_only where available to reduce pickle attack surface."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter_ckpt", required=True, help="Path to LoRA adapter checkpoint (e.g., lora_best.pt)")
    parser.add_argument("--base_ckpt", default=None, help="Optional base full-model checkpoint override")
    parser.add_argument("--out_ckpt", default=None, help="Output merged checkpoint path")
    args = parser.parse_args()

    adapter_ckpt_path = Path(args.adapter_ckpt)
    if not adapter_ckpt_path.exists():
        raise FileNotFoundError(f"Adapter checkpoint not found: {adapter_ckpt_path}")

    adapter_ckpt = safe_torch_load(adapter_ckpt_path, map_location="cpu")
    if "lora_state_dict" not in adapter_ckpt:
        raise KeyError(
            "Adapter checkpoint does not contain 'lora_state_dict'. "
            "Expected a checkpoint produced by src/finetune_lora.py"
        )

    if args.base_ckpt is not None:
        base_ckpt_path = Path(args.base_ckpt)
    else:
        base_from_adapter = adapter_ckpt.get("base_checkpoint")
        if not base_from_adapter:
            raise KeyError(
                "Base checkpoint path not found in adapter checkpoint. "
                "Pass --base_ckpt explicitly."
            )
        base_ckpt_path = Path(base_from_adapter)

    if not base_ckpt_path.exists():
        raise FileNotFoundError(f"Base checkpoint not found: {base_ckpt_path}")

    base_ckpt = safe_torch_load(base_ckpt_path, map_location="cpu")
    if "model_state_dict" not in base_ckpt:
        raise KeyError("Base checkpoint does not contain 'model_state_dict'.")

    cfg = adapter_ckpt.get("config", {})
    lora_cfg = cfg.get("lora", {})
    rank = int(lora_cfg.get("rank", 0))
    alpha = float(lora_cfg.get("alpha", 0.0))
    if rank <= 0 or alpha <= 0:
        raise ValueError(
            "Could not read valid LoRA hyperparameters from adapter checkpoint config. "
            "Expected config.lora.rank > 0 and config.lora.alpha > 0."
        )
    scale = alpha / rank

    base_state = copy.deepcopy(base_ckpt["model_state_dict"])
    lora_state = adapter_ckpt["lora_state_dict"]

    a_keys = [k for k in lora_state.keys() if k.endswith(".lora_A")]
    if not a_keys:
        raise ValueError("No LoRA matrices found in adapter checkpoint.")

    merged_count = 0
    for a_key in a_keys:
        prefix = a_key[: -len(".lora_A")]
        b_key = prefix + ".lora_B"
        w_key = prefix + ".weight"

        if b_key not in lora_state:
            raise KeyError(f"Missing companion LoRA matrix for {a_key}: {b_key}")
        if w_key not in base_state:
            raise KeyError(f"Base weight not found for LoRA module: {w_key}")

        lora_a = lora_state[a_key].float()  # (r, in_features)
        lora_b = lora_state[b_key].float()  # (out_features, r)
        delta = (lora_b @ lora_a) * scale   # (out_features, in_features)

        base_w = base_state[w_key]
        base_state[w_key] = (base_w.float() + delta).to(base_w.dtype)
        merged_count += 1

    merged_ckpt = copy.deepcopy(base_ckpt)
    merged_ckpt["model_state_dict"] = base_state
    merged_ckpt["merged_from_lora"] = {
        "adapter_checkpoint": str(adapter_ckpt_path),
        "base_checkpoint": str(base_ckpt_path),
        "rank": rank,
        "alpha": alpha,
        "scale": scale,
        "merged_modules": merged_count,
    }

    if args.out_ckpt is not None:
        out_ckpt_path = Path(args.out_ckpt)
    else:
        out_ckpt_path = adapter_ckpt_path.with_name(adapter_ckpt_path.stem + "_merged.pt")

    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(merged_ckpt, out_ckpt_path)

    print(f"Merged {merged_count} LoRA modules.")
    print(f"Base checkpoint:    {base_ckpt_path}")
    print(f"Adapter checkpoint: {adapter_ckpt_path}")
    print(f"Saved merged model: {out_ckpt_path}")


if __name__ == "__main__":
    main()
