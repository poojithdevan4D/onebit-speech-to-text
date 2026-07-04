# OneBit Speech-to-Text — 1.58-bit Transformer STT from Scratch

A **1.58-bit quantized** Transformer-based Speech-to-Text model built from scratch in PyTorch.
Raw audio waveforms go in, text transcriptions come out. Every weight in the network
is constrained to **{-1, 0, +1}** (ternary) using BitNet b1.58-style quantization.

Rebuilt from [Mayankpratapsingh022/Speech-to-text-model-from-scratch](https://github.com/Mayankpratapsingh022/Speech-to-text-model-from-scratch) in OneBit format.

## Architecture

```
Audio (B, T) at 16kHz
  → Unsqueeze (B, 1, T)
  → BitConv Downsampling (~32x reduction) → (B, T', D)
  → BitTransformer Encoder (8 layers, 4 heads) → (B, T', D)
  → Residual VQ (4 codebooks × 1024) → (B, T', D)
  → Linear + log_softmax → (B, T', vocab)
  → Text Output
```

## What Makes This "OneBit"

| Layer | Standard | OneBit |
|-------|----------|--------|
| `nn.Linear` | FP32 weights | **BitLinear** — weights ∈ {-1, 0, +1} |
| `nn.Conv1d` | FP32 kernels | **BitConv1d** — ternary kernels |
| Normalization | LayerNorm/BN | **RMSNorm** pre-activation |
| Activations | Quantized to INT8 range via absmax scaling |

**Full precision kept for:** VQ codebooks, output projection, positional encoding buffers.

## Model Stats

- **Parameters:** 733,405 trainable
- **Weight distribution:** ~37.6% = -1, ~25.0% = 0, ~37.4% = +1
- **Effective bits per weight:** 1.58 bits (log₂3)
- **Architecture:** 8 transformer layers, 4 heads, embedding dim 64

## Project Structure

```
tts_onebit/
├── config.py              # All hyperparameters
├── onebit_layers.py        # BitLinear, BitConv1d, RMSNorm primitives
├── downsampling.py         # Conv downsampling with BitConv1d
├── transformer.py          # Transformer encoder with BitLinear
├── vector_quantizer.py     # VQ module (full precision codebooks)
├── rvq.py                  # Residual Vector Quantizer
├── transcribe.py           # Full model assembly
├── tokenizer.py            # Character tokenizer (28 tokens)
├── dataset.py              # HuggingFace dataset loading
├── ctc_utils.py            # CTC loss and greedy decoding
├── train.py                # QAT training loop
├── main.py                 # Entry point
└── requirements.txt        # Dependencies
```

## Getting Started

```bash
cd tts_onebit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Quick overfit test (default config)
python main.py
tensorboard --logdir runs/
```

## Configuration

Key hyperparameters in `config.py`:

```python
# Model (OneBit)
EMBEDDING_DIM = 64        # Doubled from original to compensate for quantization
HIDDEN_DIM = 32
NUM_LAYERS = 8            # Extra capacity for ternary weights
NUM_HEADS = 4

# Training (QAT-tuned)
LEARNING_RATE = 3e-4      # Lower for QAT stability
WEIGHT_DECAY = 0.01       # AdamW regularization
LR_WARMUP_STEPS = 500     # Critical for QAT convergence
GRAD_CLIP_NORM = 1.0      # Tighter than original (10.0)
```

## How BitNet b1.58 Quantization Works

### Weight Quantization (Ternary)
```
α = mean(|W|)                      # absmean scaling factor
W_q = round(W / α), clipped to {-1, 0, +1}   # ternary quantization
```

### Activation Quantization (INT8)
```
γ = max(|x|)                       # absmax scaling
x_q = round(x × 127 / γ), clipped to [-128, 127]
```

### STE (Straight-Through Estimator)
Forward: uses quantized weights/activations
Backward: gradients flow through as if quantization didn't happen

## References

- [The Era of 1-bit LLMs](https://arxiv.org/abs/2402.17764) — BitNet b1.58
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Transformer
- [CTC Loss](https://www.cs.toronto.edu/~graves/icml_2006.pdf) — Graves et al.
- [VQ-VAE](https://arxiv.org/abs/1711.00937) — Vector Quantization
- [SoundStream](https://arxiv.org/abs/2107.03312) — RVQ for audio
