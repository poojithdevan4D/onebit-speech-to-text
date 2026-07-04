"""
OneBit Layer Primitives (BitNet b1.58)
=======================================
Core building blocks for 1.58-bit quantized neural networks.

Weight quantization: {-1, 0, +1} via absmean scaling + round_clip
Activation quantization: INT8 range [-127, 127] via absmax scaling
Gradient flow: Straight-Through Estimator (STE) — gradients pass unchanged

Reference: "The Era of 1-bit LLMs" (Ma et al., 2024)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import config


# ─────────────────────────────────────────────────────────────────────
# RMSNorm — Pre-activation norm used before quantization (BitNet style)
# ─────────────────────────────────────────────────────────────────────
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Used as pre-activation normalization in BitNet b1.58 before
    weight/activation quantization. Simpler than LayerNorm (no mean shift).
    """
    def __init__(self, dim: int, eps: float = config.ONEBIT_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., dim)
        rms = torch.sqrt(torch.mean(x ** 2, dim=-1, keepdim=True) + self.eps)
        return x / rms * self.weight


# ─────────────────────────────────────────────────────────────────────
# Quantization Functions (with STE)
# ─────────────────────────────────────────────────────────────────────
def quantize_weights_ternary(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize weights to {-1, 0, +1} using absmean scaling.
    
    Process:
        1. Compute α = mean(|W|) as the scaling factor
        2. Scale weights: W_scaled = W / α
        3. Round and clip to {-1, 0, +1}
        4. STE: forward uses quantized, backward uses full precision
    
    Args:
        w: Full-precision weight tensor of any shape
        
    Returns:
        w_quant: Ternary weight tensor {-1, 0, +1}
        alpha: Per-tensor scaling factor (mean absolute value)
    """
    alpha = w.abs().mean().clamp(min=config.ONEBIT_EPS)
    w_scaled = w / alpha
    
    # Round to nearest integer and clip to [-1, +1]
    # This gives us {-1, 0, +1} — the 1.58-bit quantization
    w_quant = w_scaled.round().clamp(-1, 1)
    
    # Straight-through estimator: use quantized for forward, original for backward
    w_quant = w + (w_quant * alpha - w).detach()
    
    return w_quant, alpha


def quantize_activations_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Quantize activations to INT8 range [-127, 127] using absmax scaling.
    
    Process:
        1. Compute γ = max(|x|) per-tensor
        2. Scale to INT8: x_q = round(x * 127 / γ), clipped to [-128, 127]
        3. STE for gradient flow
    
    Args:
        x: Input activation tensor
        
    Returns:
        x_quant: Quantized activation in INT8 range
        gamma: Per-tensor absmax scaling factor
    """
    gamma = x.abs().max().clamp(min=config.ONEBIT_EPS)
    x_scaled = x * 127.0 / gamma
    x_quant = x_scaled.round().clamp(-128, 127)
    
    # STE: forward uses quantized, backward flows through original
    x_quant = x + (x_quant * gamma / 127.0 - x).detach()
    
    return x_quant, gamma


# ─────────────────────────────────────────────────────────────────────
# BitLinear — 1.58-bit Linear Layer
# ─────────────────────────────────────────────────────────────────────
class BitLinear(nn.Module):
    """
    1.58-bit Linear layer (BitNet b1.58 style).
    
    Forward pass:
        1. RMSNorm the input (pre-activation normalization)
        2. Quantize activations to INT8 range (absmax)
        3. Quantize weights to ternary {-1, 0, +1} (absmean)
        4. Perform matrix multiplication
        5. Rescale output: y = matmul(x_q, W_q) * (α * γ / 127)
    
    During training, full-precision weights are maintained for gradient updates.
    The ternary quantization is applied on-the-fly with STE for gradient flow.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Full-precision weights (latent weights for QAT)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        
        # Optional bias (BitNet typically omits bias)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # Pre-activation RMSNorm
        self.input_norm = RMSNorm(in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Pre-norm
        x_norm = self.input_norm(x)
        
        # 2. Quantize activations → INT8 range
        x_q, gamma = quantize_activations_int8(x_norm)
        
        # 3. Quantize weights → ternary {-1, 0, +1}
        w_q, alpha = quantize_weights_ternary(self.weight)
        
        # 4. Matrix multiply with quantized operands
        out = F.linear(x_q, w_q, self.bias)
        
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"quant=ternary_1.58bit"
        )


# ─────────────────────────────────────────────────────────────────────
# BitConv1d — 1.58-bit 1D Convolution
# ─────────────────────────────────────────────────────────────────────
class BitConv1d(nn.Module):
    """
    1.58-bit Conv1d layer.
    
    Same quantization scheme as BitLinear but applied to convolution kernels:
        - Weights quantized to {-1, 0, +1} via absmean
        - Input activations quantized to INT8 via absmax
        - RMSNorm applied channel-wise before quantization
    
    Supports stride, padding, dilation, and groups like standard Conv1d.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        
        # Full-precision weights (latent weights for QAT)
        self.weight = nn.Parameter(
            torch.empty(out_channels, in_channels // groups, kernel_size)
        )
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # Channel-wise RMSNorm for conv input
        self.input_norm = RMSNorm(in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, in_channels, time)
        """
        # 1. Pre-norm (channel-wise): transpose to (B, T, C), norm, transpose back
        B, C, T = x.shape
        x_t = x.transpose(1, 2)           # (B, T, C)
        x_t = self.input_norm(x_t)         # (B, T, C)
        x_norm = x_t.transpose(1, 2)      # (B, C, T)
        
        # 2. Quantize activations → INT8
        x_q, gamma = quantize_activations_int8(x_norm)
        
        # 3. Quantize weights → ternary
        w_q, alpha = quantize_weights_ternary(self.weight)
        
        # 4. Convolution with quantized operands
        out = F.conv1d(
            x_q, w_q,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )
        
        return out

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"kernel_size={self.kernel_size}, "
            f"stride={self.stride}, "
            f"padding={self.padding}, "
            f"quant=ternary_1.58bit"
        )


# ─────────────────────────────────────────────────────────────────────
# Utility: Count ternary weight statistics
# ─────────────────────────────────────────────────────────────────────
def count_ternary_stats(model: nn.Module) -> dict:
    """
    Count the distribution of {-1, 0, +1} in quantized weights.
    Useful for monitoring codebook utilization during training.
    """
    stats = {"total": 0, "minus_one": 0, "zero": 0, "plus_one": 0}
    
    for name, param in model.named_parameters():
        if "weight" in name and param.dim() >= 2:
            with torch.no_grad():
                alpha = param.abs().mean().clamp(min=config.ONEBIT_EPS)
                w_q = (param / alpha).round().clamp(-1, 1)
                
                n = w_q.numel()
                stats["total"] += n
                stats["minus_one"] += (w_q == -1).sum().item()
                stats["zero"] += (w_q == 0).sum().item()
                stats["plus_one"] += (w_q == 1).sum().item()
    
    return stats
