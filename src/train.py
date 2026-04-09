"""
Training loop for the molecule generation Transformer.

Usage:
    python src/train.py --config configs/base.yaml --run_name zinc_selfies_8x512

Outputs (under runs/<run_name>/):
    run_info.json     — config snapshot, device, param count, start/end time
    train_log.jsonl   — per-log-interval: step, loss, perplexity, grad_norm, lr, tok/s
    val_log.jsonl     — per-eval-interval: step, val_loss, val_perplexity
    checkpoints/      — periodic checkpoints + ckpt.pt (latest) + ckpt_best.pt (best val)
"""
import argparse
import json
import math
import shutil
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


def get_lr(step: int, warmup_steps: int, max_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    """Linear warmup then cosine decay."""
    if step < warmup_steps:
        return base_lr * step / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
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


def save_checkpoint(path: Path, step: int, model: TransformerLM, optimizer, cfg: dict, vocab_size: int) -> None:
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg,
            "vocab_size": vocab_size,
        },
        path,
    )


def update_latest_checkpoint_alias(latest: Path, ckpt_path: Path) -> None:
    """
    Keep a stable `ckpt.pt` pointer to the most recent checkpoint.

    On Unix-like systems this is a symlink. On Windows, symlink creation often
    requires elevated privileges, so fall back to copying the checkpoint.
    """
    if latest.exists() or latest.is_symlink():
        latest.unlink()

    try:
        latest.symlink_to(ckpt_path.name)
    except OSError:
        shutil.copy2(ckpt_path, latest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--run_name", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--reset_lr", action="store_true",
                        help="Reset step counter to 0 when resuming (fresh LR schedule). "
                             "Use with a new --run_name and lower lr in config for fine-tuning.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)

    run_dir = Path("runs") / args.run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ────────────────────────────────────────────────────────────────
    data_dir = Path(cfg["training"]["data_dir"])
    vocab = load_vocab(str(data_dir))
    vocab_size = len(vocab)
    pad_id = vocab.index("<PAD>")

    max_seq_len = cfg["model"]["max_seq_len"]
    batch_size = cfg["training"]["batch_size"]

    train_ds = SelfiesDataset(str(data_dir / "encoded_train.json"), max_seq_len, pad_id)
    val_ds = SelfiesDataset(str(data_dir / "encoded_val.json"), max_seq_len, pad_id)

    # num_workers=0 is safest on MPS/Windows; pin_memory only helps on CUDA
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # ── Device ──────────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # ── Model ───────────────────────────────────────────────────────────────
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
    n_params = sum(p.numel() for p in model.parameters())

    print(f"Device: {device} | Vocab size: {vocab_size:,} | Parameters: {n_params:,}")

    # ── Optimizer ───────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
        betas=(0.9, 0.95),
    )
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)

    start_step = 0
    best_val_loss = float("inf")

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if args.reset_lr:
            # Fine-tune mode: keep weights, reset schedule so config lr/max_steps apply fresh
            start_step = 0
            best_val_loss = float("inf")
            print(f"Loaded weights from step {ckpt['step']} — LR schedule reset to step 0")
        else:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_step = ckpt["step"]
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            print(f"Resumed from step {start_step}")

    # ── Training config ─────────────────────────────────────────────────────
    max_steps = cfg["training"]["max_steps"]
    warmup_steps = cfg["training"]["warmup_steps"]
    eval_interval = cfg["training"]["eval_interval"]
    save_interval = cfg["training"]["save_interval"]
    log_interval = cfg["training"].get("log_interval", 50)
    grad_clip = cfg["training"]["grad_clip"]
    base_lr = cfg["training"]["lr"]

    # ── Run metadata ─────────────────────────────────────────────────────────
    start_time = datetime.now().isoformat(timespec="seconds")
    run_info = {
        "run_name": args.run_name,
        "started": start_time,
        "device": device,
        "vocab_size": vocab_size,
        "n_params": n_params,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "config": cfg,
        "seed": args.seed,
        "resumed_from": args.resume,
        "finished": None,
    }
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")

    train_log: list[dict] = []
    val_log: list[dict] = []

    step = start_step
    model.train()
    t0 = time.perf_counter()

    print(f"Training for {max_steps:,} steps ...")
    while step < max_steps:
        for x, y in train_loader:
            if step >= max_steps:
                break

            lr = get_lr(step, warmup_steps, max_steps, base_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            grad_norm = 0.0
            if grad_clip > 0:
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()

            optimizer.step()
            step += 1

            # ── Logging ─────────────────────────────────────────────────────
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

            # ── Validation ──────────────────────────────────────────────────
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
                    + (" | best" if is_best else "")
                )
                (run_dir / "val_log.jsonl").write_text(
                    "\n".join(json.dumps(e) for e in val_log), encoding="utf-8"
                )

                if is_best:
                    best_path = ckpt_dir / "ckpt_best.pt"
                    save_checkpoint(best_path, step, model, optimizer, cfg, vocab_size)

            # ── Periodic checkpoint ──────────────────────────────────────────
            if step % save_interval == 0:
                ckpt_path = ckpt_dir / f"ckpt_{step:07d}.pt"
                save_checkpoint(ckpt_path, step, model, optimizer, cfg, vocab_size)
                latest = ckpt_dir / "ckpt.pt"
                update_latest_checkpoint_alias(latest, ckpt_path)
                print(f"Saved checkpoint -> {ckpt_path}")

    # ── Finalise ─────────────────────────────────────────────────────────────
    run_info["finished"] = datetime.now().isoformat(timespec="seconds")
    run_info["best_val_loss"] = best_val_loss
    run_info["final_step"] = step
    (run_dir / "run_info.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    print(f"Training complete. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
