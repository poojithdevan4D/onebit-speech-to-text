"""
Residual Vector Quantizer (Full Precision)
===========================================
Multiple VQ codebooks in sequence. Each quantizes the residual error
of the previous, capturing progressively finer details.
"""

import torch
import torch.nn as nn
from vector_quantizer import VectorQuantizer
import config


class ResidualVectorQuantizer(nn.Module):
    """RVQ: 4 codebooks × 1024 entries each, quantizing residuals."""
    def __init__(self, num_codebooks=config.NUM_CODEBOOKS,
                 codebook_size=config.CODEBOOK_SIZE,
                 embedding_dim=config.EMBEDDING_DIM,
                 commitment_cost=config.COMMITMENT_COST):
        super().__init__()
        self.codebooks = nn.ModuleList([
            VectorQuantizer(codebook_size, embedding_dim, commitment_cost)
            for _ in range(num_codebooks)
        ])

    def forward(self, x):
        """
        x: (batch, seq_len, embedding_dim)
        returns: out (reconstructed), total_loss
        """
        residual = x
        out = torch.zeros_like(x)
        total_loss = 0.0

        for codebook in self.codebooks:
            quantized_diff, loss = codebook(residual)
            out = out + quantized_diff
            residual = residual - quantized_diff
            total_loss = total_loss + loss

        return out, total_loss
