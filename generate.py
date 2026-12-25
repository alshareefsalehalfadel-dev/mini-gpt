"""Autoregressive text generation CLI for MiniGPT checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from model import GPTConfig, MiniGPT


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample text from a trained MiniGPT checkpoint.")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/minigpt_best.pt")
    parser.add_argument("--prompt", type=str, default="First-principles ")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Run train.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    config = GPTConfig(**ckpt["config"])
    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    stoi = ckpt["stoi"]
    itos = ckpt["itos"]
    prompt_ids = [stoi[c] for c in args.prompt if c in stoi] or [0]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    text = "".join(itos[int(t)] for t in out[0].tolist() if int(t) in itos)
    print(text)


if __name__ == "__main__":
    main()
