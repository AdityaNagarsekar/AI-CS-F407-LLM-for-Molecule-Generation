"""
LoRA-based fine-tuning for an existing TransformerLM checkpoint.

Default intent:
    - Start from the best 8x512 checkpoint
    - Fine-tune on data/processed_druglike
    - Train only LoRA adapter parameters (plus optional unfrozen blocks)

Usage:
    python src/finetune_lora.py --config configs/lora_finetune.yaml --run_name zinc_selfies_8x512_lora_druglike

Outputs (under runs/<run_name>/):
    run_info.json             - config snapshot + parameter counts
    train_log.jsonl           - per-log-interval training metrics
    val_log.jsonl             - per-eval-interval validation metrics
    checkpoints/              - adapter + full merged-model checkpoints
"""

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import SelfiesDataset
from src.model.transformer_lm import TransformerLM
from src.utils import load_config, load_vocab, set_seed


class LoRALinear(nn.Module):
    """
    Wrap a frozen nn.Linear with a trainable LoRA update:
        y = base(x) + scale * B(A(dropout(x)))
    where A: in_features -> rank and B: rank -> out_features.
    """

    def __init__(
        self,
        base: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float = 0.0,
    ):
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be > 0")

        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.drop = nn.Dropout(dropout)

        in_features = base.in_features
        out_features = base.out_features
        param_device = base.weight.device
        param_dtype = base.weight.dtype

        # Initialize LoRA as in the paper: A small random, B zeros.
        self.lora_A = nn.Parameter(
            torch.empty(rank, in_features, device=param_device, dtype=param_dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank, device=param_device, dtype=param_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

        # Freeze base weights; only LoRA params should update.
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_d = self.drop(x)
        lora_hidden = torch.matmul(x_d, self.lora_A.t())
        lora_out = torch.matmul(lora_hidden, self.lora_B.t())
        return base_out + self.scale * lora_out


def get_lr(step: int, warmup_steps: int, max_steps: int, base_lr: float, min_lr: float = 1e-6) -> float:
    """Linear warmup then cosine decay."""
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, (max_steps - warmup_steps))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def eval_loss(model: TransformerLM, loader: DataLoader, device: str, vocab_size: int, pad_id: int) -> float:
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            total += criterion(logits.view(-1, vocab_size), y.view(-1)).item()
            count += 1
    model.train()
    return total / max(count, 1)


def infer_default_base_checkpoint() -> str:
    """Pick a sensible default base checkpoint if user does not pass one."""
    candidates = [
        Path("runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt"),
        Path("runs/zinc_selfies_8x512/checkpoints/ckpt.pt"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    # Keep the best-checkpoint path as the default expectation even if missing.
    return str(candidates[0])


def safe_torch_load(path: str | Path, map_location: str):
    """
    Load checkpoint with `weights_only=True` when available to avoid
    future-warning noise and reduce unpickling attack surface.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # Older torch versions do not support `weights_only`.
        return torch.load(path, map_location=map_location)


def freeze_all(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False


def maybe_unfreeze_by_name(model: nn.Module, name_prefixes: list[str]) -> int:
    """Unfreeze params whose names start with any prefix from config."""
    if not name_prefixes:
        return 0
    trainable = 0
    for name, p in model.named_parameters():
        if any(name.startswith(pref) for pref in name_prefixes):
            p.requires_grad = True
            trainable += p.numel()
    return trainable


def inject_lora_modules(
    model: nn.Module,
    target_suffixes: list[str],
    rank: int,
    alpha: float,
    dropout: float,
) -> int:
    """
    Replace matching nn.Linear modules with LoRALinear wrappers.

    Matching rule: module full name endswith any of target_suffixes.
    Example target suffixes: ["attn.W_q", "attn.W_k", "attn.W_v", "attn.W_o"]
    """
    replaced = 0
    modules = dict(model.named_modules())

    # named_modules includes root; we only replace children so walk named modules
    for full_name, mod in list(modules.items()):
        if not isinstance(mod, nn.Linear):
            continue
        if not any(full_name.endswith(suf) for suf in target_suffixes):
            continue

        parent_name, child_name = full_name.rsplit(".", 1)
        parent = modules[parent_name]
        setattr(parent, child_name, LoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout))
        replaced += 1

    return replaced


def lora_state_dict(model: nn.Module) -> dict:
    """Return only LoRA adapter params for compact checkpoints."""
    state = {}
    for name, tensor in model.state_dict().items():
        if ".lora_A" in name or ".lora_B" in name:
            state[name] = tensor
    return state


def trainable_state_dict(model: nn.Module) -> dict:
    """Return all currently trainable parameters, preserving their state_dict names."""
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    state = model.state_dict()
    return {name: tensor for name, tensor in state.items() if name in trainable_names}


def merged_model_state_dict(model: nn.Module) -> dict:
    """
    Build a standard TransformerLM-compatible state_dict by folding LoRA deltas:
        W = W_base + (alpha/rank) * (B @ A)
    and mapping LoRA wrapper keys from `*.base.*` back to `*.*`.
    """
    state = model.state_dict()
    merged: dict[str, torch.Tensor] = {}

    # First pass: copy non-LoRA tensors, remapping `.base.` names.
    for name, tensor in state.items():
        if ".lora_A" in name or ".lora_B" in name:
            continue
        out_name = name.replace(".base.", ".")
        merged[out_name] = tensor.detach().clone()

    # Second pass: overwrite adapted weights with folded base + delta.
    for name, module in model.named_modules():
        if not isinstance(module, LoRALinear):
            continue
        base_w = module.base.weight.detach()
        delta = (module.lora_B.detach() @ module.lora_A.detach()) * module.scale
        merged[f"{name}.weight"] = (base_w + delta).to(base_w.dtype)
        if module.base.bias is not None:
            merged[f"{name}.bias"] = module.base.bias.detach().clone()

    return merged


def save_adapter_checkpoint(
    path: Path,
    step: int,
    model: TransformerLM,
    optimizer,
    cfg: dict,
    base_checkpoint: str,
    best_val_loss: float,
) -> None:
    torch.save(
        {
            "step": step,
            "base_checkpoint": base_checkpoint,
            "lora_state_dict": lora_state_dict(model),
            "trainable_state_dict": trainable_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "config": cfg,
        },
        path,
    )


def save_full_checkpoint(
    path: Path,
    step: int,
    model: TransformerLM,
    optimizer,
    cfg: dict,
    vocab_size: int,
    best_val_loss: float,
    base_checkpoint: str,
) -> None:
    torch.save(
        {
            "step": step,
            "model_state_dict": merged_model_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "vocab_size": vocab_size,
            "best_val_loss": best_val_loss,
            "base_checkpoint": base_checkpoint,
            "checkpoint_type": "full_merged_from_lora",
        },
        path,
    )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    entries: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        entries.append(json.loads(line))
    return entries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/lora_finetune.yaml")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--base_checkpoint",
        default=None,
        help="Path to pretrained checkpoint. Defaults to runs/zinc_selfies_8x512/checkpoints/ckpt_best.pt",
    )
    parser.add_argument(
        "--resume_adapter",
        default=None,
        help="Optional adapter checkpoint to resume LoRA fine-tuning.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)

    run_dir = Path("runs") / args.run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Data
    data_dir = Path(cfg["training"]["data_dir"])
    vocab = load_vocab(str(data_dir))
    vocab_size = len(vocab)
    pad_id = vocab.index("<PAD>")

    max_seq_len = cfg["model"]["max_seq_len"]
    batch_size = cfg["training"]["batch_size"]

    train_ds = SelfiesDataset(str(data_dir / "encoded_train.json"), max_seq_len, pad_id)
    val_ds = SelfiesDataset(str(data_dir / "encoded_val.json"), max_seq_len, pad_id)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Device
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # Model
    model = TransformerLM(
        vocab_size=vocab_size,
        d_model=cfg["model"]["d_model"],
        n_heads=cfg["model"]["n_heads"],
        n_layers=cfg["model"]["n_layers"],
        ffn_dim=cfg["model"]["ffn_dim"],
        max_seq_len=max_seq_len,
        dropout=cfg["model"]["dropout"],
        pad_id=pad_id,
    ).to(device)

    base_checkpoint = args.base_checkpoint or cfg["training"].get("base_checkpoint") or infer_default_base_checkpoint()
    if not Path(base_checkpoint).exists():
        raise FileNotFoundError(
            "Base checkpoint not found. Pass --base_checkpoint or set training.base_checkpoint in config. "
            f"Tried: {base_checkpoint}"
        )

    base_ckpt = safe_torch_load(base_checkpoint, map_location=device)
    model.load_state_dict(base_ckpt["model_state_dict"])

    # Freeze all base params before injecting LoRA.
    freeze_all(model)

    lora_cfg = cfg["lora"]
    replaced = inject_lora_modules(
        model,
        target_suffixes=lora_cfg["target_modules"],
        rank=lora_cfg["rank"],
        alpha=lora_cfg["alpha"],
        dropout=lora_cfg.get("dropout", 0.0),
    )
    if replaced == 0:
        raise ValueError(
            "No modules were replaced with LoRA. Check lora.target_modules in config against model module names."
        )

    # Optional: unfreeze extra parameter groups by prefix.
    extra_trainable = maybe_unfreeze_by_name(model, cfg["training"].get("unfreeze_prefixes", []))

    total_params, trainable_params = count_parameters(model)
    pct_trainable = 100.0 * trainable_params / max(total_params, 1)

    print(
        f"Device: {device} | Vocab size: {vocab_size:,} | Total params: {total_params:,} | "
        f"Trainable: {trainable_params:,} ({pct_trainable:.2f}%)"
    )
    print(f"LoRA-wrapped Linear layers: {replaced} | Extra unfrozen params: {extra_trainable:,}")

    # Optimizer only for trainable params.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        betas=(0.9, 0.95),
    )
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    start_step = 0
    best_val_loss = float("inf")

    if args.resume_adapter:
        ad_ckpt = safe_torch_load(args.resume_adapter, map_location=device)
        resume_state = ad_ckpt.get("trainable_state_dict", ad_ckpt["lora_state_dict"])
        missing, unexpected = model.load_state_dict(resume_state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected adapter keys when loading resume checkpoint: {unexpected}")
        # Missing keys are expected because we only load LoRA params.
        optimizer.load_state_dict(ad_ckpt["optimizer_state_dict"])
        start_step = ad_ckpt["step"]
        best_val_loss = ad_ckpt.get("best_val_loss", float("inf"))
        print(f"Resumed adapter training from step {start_step}")

    # Training config
    max_steps = cfg["training"]["max_steps"]
    warmup_steps = cfg["training"]["warmup_steps"]
    eval_interval = cfg["training"]["eval_interval"]
    save_interval = cfg["training"]["save_interval"]
    log_interval = cfg["training"].get("log_interval", 50)
    grad_clip = cfg["training"]["grad_clip"]
    base_lr = cfg["training"]["lr"]
    min_lr = cfg["training"].get("min_lr", 1e-6)

    # Run metadata
    start_time = datetime.now().isoformat(timespec="seconds")
    run_info = {
        "run_name": args.run_name,
        "started": start_time,
        "device": device,
        "vocab_size": vocab_size,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(pct_trainable, 4),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "config": cfg,
        "seed": args.seed,
        "base_checkpoint": base_checkpoint,
        "resumed_adapter": args.resume_adapter,
        "finished": None,
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    train_log: list[dict] = read_jsonl(run_dir / "train_log.jsonl") if args.resume_adapter else []
    val_log: list[dict] = read_jsonl(run_dir / "val_log.jsonl") if args.resume_adapter else []

    step = start_step
    model.train()
    t0 = time.perf_counter()

    print(f"LoRA fine-tuning for {max_steps:,} steps ...")
    while step < max_steps:
        for x, y in train_loader:
            if step >= max_steps:
                break

            lr = get_lr(step, warmup_steps, max_steps, base_lr, min_lr=min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            grad_norm = 0.0
            if grad_clip > 0:
                grad_norm = nn.utils.clip_grad_norm_(trainable, grad_clip).item()

            optimizer.step()
            step += 1

            if step % log_interval == 0:
                t1 = time.perf_counter()
                tok_per_sec = log_interval * batch_size * max_seq_len / (t1 - t0)
                t0 = t1
                loss_val = loss.item()
                entry = {
                    "step": step,
                    "loss": round(loss_val, 6),
                    "ppl": round(math.exp(min(loss_val, 20)), 4),
                    "grad_norm": round(grad_norm, 6),
                    "lr": lr,
                    "tok_per_sec": round(tok_per_sec),
                }
                train_log.append(entry)
                print(
                    f"step {step:6d} | loss {loss_val:.4f} | ppl {entry['ppl']:7.2f} "
                    f"| grad {grad_norm:.3f} | lr {lr:.2e} | {tok_per_sec:,.0f} tok/s"
                )
                (run_dir / "train_log.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in train_log), encoding="utf-8"
                )

            if step % eval_interval == 0:
                vl = eval_loss(model, val_loader, device, vocab_size, pad_id)
                entry = {
                    "step": step,
                    "val_loss": round(vl, 6),
                    "val_ppl": round(math.exp(min(vl, 20)), 4),
                }
                val_log.append(entry)
                is_best = vl < best_val_loss
                best_val_loss = min(best_val_loss, vl)
                print(
                    f"step {step:6d} | val_loss {vl:.4f} | val_ppl {entry['val_ppl']:.2f}"
                    + (" <- best" if is_best else "")
                )
                (run_dir / "val_log.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in val_log), encoding="utf-8"
                )

                if is_best:
                    best_path = ckpt_dir / "lora_best.pt"
                    save_adapter_checkpoint(
                        best_path,
                        step,
                        model,
                        optimizer,
                        cfg,
                        base_checkpoint=base_checkpoint,
                        best_val_loss=best_val_loss,
                    )
                    full_best_path = ckpt_dir / "full_best.pt"
                    save_full_checkpoint(
                        full_best_path,
                        step,
                        model,
                        optimizer,
                        cfg,
                        vocab_size=vocab_size,
                        best_val_loss=best_val_loss,
                        base_checkpoint=base_checkpoint,
                    )

            if step % save_interval == 0:
                ckpt_path = ckpt_dir / f"lora_{step:07d}.pt"
                save_adapter_checkpoint(
                    ckpt_path,
                    step,
                    model,
                    optimizer,
                    cfg,
                    base_checkpoint=base_checkpoint,
                    best_val_loss=best_val_loss,
                )
                latest_path = ckpt_dir / "lora_latest.pt"
                save_adapter_checkpoint(
                    latest_path,
                    step,
                    model,
                    optimizer,
                    cfg,
                    base_checkpoint=base_checkpoint,
                    best_val_loss=best_val_loss,
                )
                full_ckpt_path = ckpt_dir / f"full_{step:07d}.pt"
                save_full_checkpoint(
                    full_ckpt_path,
                    step,
                    model,
                    optimizer,
                    cfg,
                    vocab_size=vocab_size,
                    best_val_loss=best_val_loss,
                    base_checkpoint=base_checkpoint,
                )
                full_latest_path = ckpt_dir / "full_latest.pt"
                save_full_checkpoint(
                    full_latest_path,
                    step,
                    model,
                    optimizer,
                    cfg,
                    vocab_size=vocab_size,
                    best_val_loss=best_val_loss,
                    base_checkpoint=base_checkpoint,
                )
                print(f"Saved adapter checkpoint -> {ckpt_path}")

    # Always save explicit final checkpoints.
    save_adapter_checkpoint(
        ckpt_dir / "lora_final.pt",
        step,
        model,
        optimizer,
        cfg,
        base_checkpoint=base_checkpoint,
        best_val_loss=best_val_loss,
    )
    save_full_checkpoint(
        ckpt_dir / "full_final.pt",
        step,
        model,
        optimizer,
        cfg,
        vocab_size=vocab_size,
        best_val_loss=best_val_loss,
        base_checkpoint=base_checkpoint,
    )

    run_info["finished"] = datetime.now().isoformat(timespec="seconds")
    run_info["best_val_loss"] = best_val_loss
    run_info["final_step"] = step
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"LoRA fine-tuning complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
