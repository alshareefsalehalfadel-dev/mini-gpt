"""Plot MiniGPT training and validation convergence curves from CSV telemetry."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot MiniGPT convergence loss curve.")
    parser.add_argument("--log", type=str, default="checkpoints/loss_log.csv")
    parser.add_argument("--out", type=str, default="checkpoints/loss_curve.png")
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        raise FileNotFoundError(f"Telemetry log not found: {log_path}")

    steps, train_losses, val_losses = [], [], []
    with log_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.plot(steps, train_losses, label="Train Loss", color="#ffffff", linewidth=2.0)
    ax.plot(steps, val_losses, label="Validation Loss", color="#a3a3a3", linestyle="--", linewidth=1.8)
    ax.set_title("MiniGPT Convergence Telemetry", fontsize=13, pad=12)
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(color="#262626", linestyle=":", linewidth=0.8)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(args.out, facecolor="#000000")
    print(f"[MiniGPT] Saved convergence chart to {args.out}")


if __name__ == "__main__":
    main()
