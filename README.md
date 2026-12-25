# MiniGPT — Custom CUDA Autoregressive Transformer

A first-principles implementation of a decoder-only GPT-style autoregressive transformer written in pure PyTorch with CUDA mixed-precision training, cosine learning-rate scheduling, and convergence loss telemetry.

**Author:** Al-Sharif Saleh Al-Fadel (Computer Engineering, AASTMT · Co-Founder, SynTech)

---

## Architecture Overview

`MiniGPT` implements every transformer primitive directly without high-level model wrappers:

- **Token & Learned Positional Embeddings** ($E_{\text{tok}} + E_{\text{pos}}$)
- **Pre-LayerNorm Transformer Blocks** with residual connections
- **Causal Multi-Head Self-Attention** using an upper-triangular causal mask (or PyTorch `scaled_dot_product_attention` Flash/Memory-Efficient kernel on CUDA)
- **Feed-Forward Network** ($4\times$ expansion with GELU activation)
- **Weight Tying** between the input token embedding matrix and the final linear language-modeling head
- **Autoregressive Sampling** with temperature scaling and top-$k$ filtering

### Default Model Configurations

| Preset | Layers | Heads | Embed Dim | Block Size | Approx. Params (char-level) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `nano` | 4 | 4 | 128 | 128 | ~0.8M |
| `small` | 6 | 6 | 384 | 256 | ~10.7M |
| `medium` | 8 | 8 | 512 | 256 | ~25.3M |

---

## Repository Structure

```text
mini-gpt/
├── model.py          # GPTConfig, CausalSelfAttention, TransformerBlock, MiniGPT
├── train.py          # CUDA/AMP training loop, cosine LR decay, checkpointing, CSV telemetry
├── generate.py       # Autoregressive text sampling CLI (temperature + top-k)
├── plot_loss.py      # Convergence loss curve visualizer from telemetry CSV
├── requirements.txt  # PyTorch, NumPy, Matplotlib dependencies
├── LICENSE           # MIT License
└── .gitignore
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

*(For NVIDIA CUDA GPUs, install the matching CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/).)*

### 2. Train on Your Own Corpus

Place any UTF-8 text file (e.g., `data/input.txt`) and run:

```bash
python train.py --data data/input.txt --preset small --max-iters 3000 --batch-size 64
```

If `--data` is omitted, `train.py` runs on a built-in synthetic engineering corpus so you can verify CUDA throughput and loss convergence immediately.

Outputs saved to `checkpoints/`:
- `checkpoints/minigpt_best.pt` — lowest validation-loss checkpoint + tokenizer metadata
- `checkpoints/loss_log.csv` — step-by-step training/validation loss & learning-rate telemetry

### 3. Plot Convergence Loss

```bash
python plot_loss.py --log checkpoints/loss_log.csv --out checkpoints/loss_curve.png
```

### 4. Generate Text

```bash
python generate.py --checkpoint checkpoints/minigpt_best.pt --prompt "The architecture of " --max-new-tokens 250 --temperature 0.8 --top-k 40
```

---

## License

MIT License — see [LICENSE](LICENSE).
