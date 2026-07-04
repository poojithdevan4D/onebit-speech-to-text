"""
OneBit Speech-to-Text Configuration
====================================
All hyperparameters and paths for the 1.58-bit (BitNet b1.58) STT model.
Architecture mirrors the original Transformer STT but with ternary weight
quantization ({-1, 0, +1}) throughout the network.
"""

import os
import torch

# --- Paths ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
TOKENIZER_PATH = os.path.join(PROJECT_ROOT, "tokenizer.json")

# --- Hugging Face Dataset Config ---
HF_DATASET_NAME = "m-aliabbas/idrak_timit_subsample1"

# --- Audio Config ---
SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 80

# --- Training Config ---
BATCH_SIZE = 1
NUM_WORKERS = 2
PIN_MEMORY = True
MAX_AUDIO_LENGTH = 16000 * 4  # 4 seconds max
TRAIN_SPLIT = 0.9
VAL_SPLIT = 0.1

# --- Overfit Config ---
OVERFIT_MODE = False
OVERFIT_NUM_EXAMPLES = 10
OVERFIT_MAX_TEXT_LENGTH = 50

# --- Device Config ---
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[OneBit STT] Using device: {DEVICE}")

# --- Text Config ---
PAD_TOKEN = "▁"
UNK_TOKEN = "<unk>"
CTC_BLANK_TOKEN = "▁"

# --- Model Config (OneBit) ---
INPUT_CHANNELS = 1
HIDDEN_DIM = 32          # Doubled from original (16) to compensate for quantization loss
EMBEDDING_DIM = 64        # Doubled from original (32) — more capacity for ternary weights
STRIDES = (2, 2, 2, 2)   # 16x downsampling from conv blocks
KERNEL_SIZE = 8
INITIAL_POOLING_KERNEL = 2  # 2x from mean pooling → total ~32x

# --- Transformer Config (OneBit) ---
NUM_HEADS = 4
NUM_LAYERS = 8            # Increased from 6 — extra capacity for ternary weight constraints
MAX_SEQ_LENGTH = 10000
FF_HIDDEN_MULT = 4
DROPOUT = 0.1

# --- VQ / RVQ Config ---
# Codebooks stay full precision — discrete lookup tables need it
CODEBOOK_SIZE = 1024
NUM_CODEBOOKS = 4
COMMITMENT_COST = 0.25

# --- OneBit Quantization Config ---
ONEBIT_EPS = 1e-5         # Epsilon for RMSNorm and quantization stability
ACTIVATION_BITS = 8       # INT8 range for activation quantization (absmax)
WEIGHT_QUANT_GROUP_SIZE = 0  # 0 = no grouping (quantize full weight tensor)

# --- Training / Loss Config ---
VQ_INITIAL_LOSS_WEIGHT = 10.0
VQ_WARMUP_STEPS = 1000
VQ_FINAL_LOSS_WEIGHT = 0.5
NUM_EPOCHS = 1000
NUM_BATCH_REPEATS = 1
LEARNING_RATE = 3e-4      # Slightly lower than original for QAT stability
WEIGHT_DECAY = 0.01       # AdamW weight decay for ternary regularization
LR_WARMUP_STEPS = 500     # Warmup critical for QAT convergence
GRAD_CLIP_NORM = 1.0      # Tighter than original (10.0) for QAT stability
MODEL_ID = "onebit_stt_v1"
LOG_DIR = f"runs/{MODEL_ID}"
MODELS_DIR = f"models/{MODEL_ID}"

os.makedirs(MODELS_DIR, exist_ok=True)
