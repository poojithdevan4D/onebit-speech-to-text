"""
Vector Quantizer Module (Full Precision)
=========================================
VQ codebooks stay full precision — discrete lookup tables need exact
distance computation for stable codebook learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """Standard VQ module. Encodes input vectors to nearest codebook vector."""
    def __init__(self, num_embeddings, embedding_dim, commitment_cost=0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)

    def forward(self, x):
        """
        x: (batch, seq_len, embedding_dim)
        returns: quantized, loss
        """
        B, T, D = x.shape
        flat_x = x.reshape(B * T, D)

        distances = torch.cdist(flat_x, self.embedding.weight, p=2)
        encoding_indices = torch.argmin(distances, dim=1)
        quantized = self.embedding(encoding_indices).view(B, T, D)

        # VQ-VAE losses
        e_latent_loss = F.mse_loss(quantized.detach(), x)
        q_latent_loss = F.mse_loss(quantized, x.detach())
        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        # Straight-through estimator
        quantized = x + (quantized - x).detach()
        return quantized, loss
