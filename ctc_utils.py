"""
CTC Loss and Greedy Decoding Utilities
========================================
Handles the alignment-free training with CTC loss and greedy decoding.
Identical to original — loss computation is independent of quantization.
"""

import torch
import torch.nn as nn


def run_loss_function(log_probs, target, blank_token):
    """
    Computes CTC Loss.
    
    Args:
        log_probs: (batch, T, vocab) — log-probabilities from model
        target: (batch, U) — ground truth token IDs (padded)
        blank_token: token ID for CTC blank
    
    Returns:
        loss: scalar CTC loss
    """
    loss_function = nn.CTCLoss(blank=blank_token, zero_infinity=True)

    input_lengths = tuple(log_probs.shape[1] for _ in range(log_probs.shape[0]))
    target_lengths = (target != blank_token).sum(dim=1)
    target_lengths = tuple(t.item() for t in target_lengths)

    # CTC expects (T, batch, vocab)
    input_seq_first = log_probs.permute(1, 0, 2)
    loss = loss_function(input_seq_first, target, input_lengths, target_lengths)
    return loss


def decode_ctc_output(log_probs_batch, tokenizer, blank_token):
    """
    Greedy CTC decoding: argmax at each timestep, collapse repeats, remove blanks.
    """
    pred_ids = log_probs_batch.argmax(dim=-1)  # (B, T)
    decoded_texts = []

    for seq in pred_ids:
        prev = blank_token
        ids = []
        for t in seq.tolist():
            if t != blank_token and t != prev:
                ids.append(t)
            prev = t

        if len(ids) == 0:
            decoded_texts.append("")
        else:
            decoded_texts.append(tokenizer.decode(ids))

    return decoded_texts
