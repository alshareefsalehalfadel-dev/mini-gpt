"""CUDA-accelerated training loop for MiniGPT with CSV loss telemetry."""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import torch

from model import GPTConfig, MiniGPT, PRESETS

FALLBACK_CORPUS = (
    "First-principles engineering demands clarity in memory, compute, and signal flow. "
    "Transformers project tokens into query, key, and value subspaces, enforcing causal "
    "structure via triangular attention masks and stabilizing gradients with pre-layer normalization. "
) * 200


class CharTokenizer:
    """Minimal reproducible character-level tokenizer."""

    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi: Dict[str, int] = {ch: i for i, ch in enumerate(chars)}
        self.itos: Dict[int, str] = {i: ch for i, ch in enumerate(chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, tokens: list[int]) -> str:
        return "".join(self.itos[i] for i in tokens if i in self.itos)


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


@torch.no_grad()
def estimate_loss(
    model: MiniGPT,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    eval_iters: int,
    block_size: int,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    out: Dict[str, float] = {}
    for split, split_data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            xb, yb = get_batch(split_data, block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = float(losses.mean().item())
    model.train()
    return out


def get_lr(step: int, warmup_iters: int, max_iters: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_iters:
        return max_lr * (step + 1) / max(1, warmup_iters)
    if step >= max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / max(1, max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MiniGPT on CUDA or CPU.")
    parser.add_argument("--data", type=str, default="", help="Path to UTF-8 text corpus.")
    parser.add_argument("--preset", choices=list(PRESETS.keys()), default="small")
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-iters", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", type=str, default="checkpoints")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[MiniGPT] Device: {device} | AMP: {use_amp}")

    if args.data and Path(args.data).exists():
        text = Path(args.data).read_text(encoding="utf-8")
    else:
        print("[MiniGPT] No --data file provided; using built-in verification corpus.")
        text = FALLBACK_CORPUS

    tokenizer = CharTokenizer(text)
    encoded = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_idx = int(0.9 * len(encoded))
    train_data, val_data = encoded[:split_idx], encoded[split_idx:]

    cfg_kwargs = dict(PRESETS[args.preset])
    cfg_kwargs["vocab_size"] = tokenizer.vocab_size
    if len(val_data) <= cfg_kwargs["block_size"] + 2:
        cfg_kwargs["block_size"] = max(16, len(val_data) - 4)

    config = GPTConfig(**cfg_kwargs)
    model = MiniGPT(config).to(device)
    print(f"[MiniGPT] Preset: {args.preset} | Parameters: {model.num_parameters():,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "loss_log.csv"
    best_val = float("inf")

    warmup_iters = max(20, args.max_iters // 10)
    min_lr = args.lr * 0.1
    t0 = time.perf_counter()

    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss", "lr", "elapsed_sec"])

        for step in range(args.max_iters + 1):
            lr = get_lr(step, warmup_iters, args.max_iters, args.lr, min_lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            if step % args.eval_interval == 0 or step == args.max_iters:
                metrics = estimate_loss(
                    model, train_data, val_data, args.eval_iters, config.block_size, args.batch_size, device
                )
                elapsed = time.perf_counter() - t0
                writer.writerow([step, f"{metrics['train']:.4f}", f"{metrics['val']:.4f}", f"{lr:.6e}", f"{elapsed:.2f}"])
                f.flush()
                print(
                    f"step {step:5d} | train {metrics['train']:.4f} | val {metrics['val']:.4f} | "
                    f"lr {lr:.2e} | {elapsed:.1f}s"
                )

                if metrics["val"] < best_val:
                    best_val = metrics["val"]
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "config": config.__dict__,
                            "stoi": tokenizer.stoi,
                            "itos": tokenizer.itos,
                            "step": step,
                            "val_loss": best_val,
                        },
                        out_dir / "minigpt_best.pt",
                    )

            xb, yb = get_batch(train_data, config.block_size, args.batch_size, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                _, loss = model(xb, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

    print(f"[MiniGPT] Training complete. Best val loss: {best_val:.4f} | Log: {log_path}")


if __name__ == "__main__":
    main()
