"""
OneBit Transcription Model — Full Assembly
============================================
Wires together: BitConv Downsampling → BitTransformer → RVQ → Output.
Output projection (Linear → vocab) stays full precision for CTC accuracy.
"""

import torch
import torch.nn as nn
import config
from downsampling import DownsamplingNetwork
from transformer import TransformerEncoder
from rvq import ResidualVectorQuantizer


class TranscribeModel(nn.Module):
    def __init__(self, num_codebooks=config.NUM_CODEBOOKS,
                 codebook_size=config.CODEBOOK_SIZE,
                 embedding_dim=config.EMBEDDING_DIM,
                 vocab_size=50,
                 strides=config.STRIDES,
                 initial_mean_pooling_kernel_size=config.INITIAL_POOLING_KERNEL,
                 num_transformer_layers=config.NUM_LAYERS,
                 max_seq_length=config.MAX_SEQ_LENGTH,
                 num_heads=config.NUM_HEADS):
        super().__init__()

        self.options = {
            "num_codebooks": num_codebooks,
            "codebook_size": codebook_size,
            "embedding_dim": embedding_dim,
            "vocab_size": vocab_size,
            "strides": strides,
            "num_transformer_layers": num_transformer_layers,
            "initial_mean_pooling_kernel_size": initial_mean_pooling_kernel_size,
            "max_seq_length": max_seq_length,
            "num_heads": num_heads,
        }

        # 1) BitConv downsampling front-end
        self.downsampling_network = DownsamplingNetwork(
            embedding_dim=embedding_dim,
            hidden_dim=embedding_dim // 2,
            in_channels=1,
            initial_mean_pooling_kernel_size=initial_mean_pooling_kernel_size,
            strides=strides,
        )

        # 2) BitTransformer encoder
        self.pre_rvq_transformer = TransformerEncoder(
            embed_size=embedding_dim,
            num_layers=num_transformer_layers,
            max_seq_length=max_seq_length,
            num_heads=num_heads,
        )

        # 3) RVQ (full precision codebooks)
        self.rvq = ResidualVectorQuantizer(
            num_codebooks=num_codebooks,
            codebook_size=codebook_size,
            embedding_dim=embedding_dim,
        )

        # 4) Output projection — full precision for CTC accuracy
        self.output_layer = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        """
        x: (batch, time) raw audio waveform
        returns: log_probs (B, T', vocab), vq_loss scalar
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (B, 1, T) for Conv1d

        x = self.downsampling_network(x)    # (B, T', D)
        x = self.pre_rvq_transformer(x)     # (B, T', D)
        x, vq_loss = self.rvq(x)            # (B, T', D)
        x = self.output_layer(x)            # (B, T', vocab)
        log_probs = torch.nn.functional.log_softmax(x, dim=-1)

        return log_probs, vq_loss

    def save(self, path):
        print(f"Saving OneBit model to {path}")
        torch.save({"model": self.state_dict(), "options": self.options}, path)

    @staticmethod
    def load(path, map_location=None):
        print(f"Loading OneBit model from {path}")
        checkpoint = torch.load(path, map_location=map_location)
        model = TranscribeModel(**checkpoint["options"])
        model.load_state_dict(checkpoint["model"])
        return model
