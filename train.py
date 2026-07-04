"""
OneBit STT Training Loop
==========================
QAT-aware training with:
- AdamW optimizer (weight decay for ternary regularization)
- Learning rate warmup (critical for QAT convergence)
- Tighter gradient clipping (1.0 vs original 10.0)
- Ternary weight statistics logging
"""

import os
import shutil
import torch
from torch.utils.tensorboard import SummaryWriter
import config
from dataset import get_dataloaders
from transcribe import TranscribeModel
from tokenizer import get_tokenizer
from ctc_utils import run_loss_function, decode_ctc_output
from onebit_layers import count_ternary_stats


def get_lr_scale(step, warmup_steps=config.LR_WARMUP_STEPS):
    """Linear warmup schedule."""
    if step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    return 1.0


def train_model():
    log_dir = config.LOG_DIR
    models_dir = config.MODELS_DIR

    # Reset log dir
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir)

    # Tokenizer
    tokenizer = get_tokenizer()
    blank_token = tokenizer.token_to_id(config.CTC_BLANK_TOKEN)
    if blank_token is None:
        print(f"Warning: {config.CTC_BLANK_TOKEN} not found, using 0")
        blank_token = 0

    device = torch.device(config.DEVICE)
    print(f"[OneBit STT] Device: {device}")

    # Load or create model
    latest_path = f"{models_dir}/model_latest.pth"
    steps = 0

    if os.path.exists(latest_path):
        print(f"Loading model from {latest_path}")
        model = TranscribeModel.load(latest_path, map_location=device)
        model = model.to(device)
    else:
        print("Creating new OneBit STT model...")
        model = TranscribeModel(
            num_codebooks=config.NUM_CODEBOOKS,
            codebook_size=config.CODEBOOK_SIZE,
            embedding_dim=config.EMBEDDING_DIM,
            vocab_size=tokenizer.get_vocab_size(),
            strides=config.STRIDES,
            initial_mean_pooling_kernel_size=config.INITIAL_POOLING_KERNEL,
            num_transformer_layers=config.NUM_LAYERS,
            max_seq_length=config.MAX_SEQ_LENGTH,
            num_heads=config.NUM_HEADS,
        ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[OneBit STT] Trainable parameters: {num_params:,}")

    # Log initial ternary weight distribution
    ternary_stats = count_ternary_stats(model)
    if ternary_stats["total"] > 0:
        print(f"[OneBit STT] Weight distribution: "
              f"-1: {ternary_stats['minus_one']/ternary_stats['total']:.1%}, "
              f" 0: {ternary_stats['zero']/ternary_stats['total']:.1%}, "
              f"+1: {ternary_stats['plus_one']/ternary_stats['total']:.1%}")

    # AdamW optimizer (weight decay helps regularize toward ternary)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    # Dataset
    print("Loading dataset...")
    train_loader, val_loader = get_dataloaders(
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
    )

    ctc_losses = []
    vq_losses = []

    print("Starting OneBit QAT training...")
    for epoch in range(config.NUM_EPOCHS):
        model.train()
        for idx, batch in enumerate(train_loader):
            for _ in range(config.NUM_BATCH_REPEATS):
                audio = batch["audio"].to(device)
                target = batch["input_ids"].to(device)

                # Pad audio if target is longer
                if target.shape[1] > audio.shape[1]:
                    diff = target.shape[1] - audio.shape[1]
                    audio = torch.nn.functional.pad(audio, (0, diff))

                # LR warmup
                lr_scale = get_lr_scale(steps)
                for pg in optimizer.param_groups:
                    pg['lr'] = config.LEARNING_RATE * lr_scale

                optimizer.zero_grad()
                output, vq_loss = model(audio)

                ctc_loss = run_loss_function(output, target, blank_token)

                # VQ warmup schedule
                vq_loss_weight = max(
                    config.VQ_FINAL_LOSS_WEIGHT,
                    config.VQ_INITIAL_LOSS_WEIGHT
                    - (config.VQ_INITIAL_LOSS_WEIGHT
                       - config.VQ_FINAL_LOSS_WEIGHT)
                    * (steps / config.VQ_WARMUP_STEPS),
                )

                if vq_loss is None:
                    loss = ctc_loss
                else:
                    loss = ctc_loss + vq_loss_weight * vq_loss

                if torch.isinf(loss) or torch.isnan(loss):
                    print("Loss invalid, skipping step",
                          audio.shape, target.shape)
                    continue

                loss.backward()

                # Tighter gradient clipping for QAT stability
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=config.GRAD_CLIP_NORM)
                optimizer.step()

                ctc_losses.append(ctc_loss.item())
                if vq_loss is not None:
                    vq_losses.append(vq_loss.item())

                steps += 1

                if steps % 5 == 0:
                    avg_ctc = sum(ctc_losses) / len(ctc_losses)
                    avg_vq = (sum(vq_losses) / len(vq_losses)
                              if vq_losses else 0.0)
                    avg_loss = avg_ctc + vq_loss_weight * avg_vq

                    print(
                        f"Epoch {epoch+1:02d} | Step {steps:03d} | "
                        f"Loss: {avg_loss:.3f} (CTC: {avg_ctc:.3f}, VQ: {avg_vq:.3f}) | "
                        f"LR: {lr_scale * config.LEARNING_RATE:.6f}")

                    writer.add_scalar("loss/ctc", avg_ctc, steps)
                    writer.add_scalar("loss/vq", avg_vq, steps)
                    writer.add_scalar("loss/total", avg_loss, steps)
                    writer.add_scalar("loss/vq_weight",
                                      vq_loss_weight, steps)
                    writer.add_scalar("lr", lr_scale * config.LEARNING_RATE,
                                      steps)

                    ctc_losses = []
                    vq_losses = []

                # Log ternary stats every 100 steps
                if steps % 100 == 0:
                    ts = count_ternary_stats(model)
                    if ts["total"] > 0:
                        writer.add_scalar("ternary/minus_one",
                                          ts["minus_one"]/ts["total"], steps)
                        writer.add_scalar("ternary/zero",
                                          ts["zero"]/ts["total"], steps)
                        writer.add_scalar("ternary/plus_one",
                                          ts["plus_one"]/ts["total"], steps)

        # Evaluation
        evaluate(model, val_loader, tokenizer, blank_token, device, epoch)

        # Checkpoint
        model.save(latest_path)

    writer.close()


def evaluate(model, dataloader, tokenizer, blank_token, device, epoch):
    print(f"\n--- OneBit STT Evaluation (Epoch {epoch+1}) ---")
    model.eval()
    with torch.no_grad():
        try:
            batch = next(iter(dataloader))
            audio = batch["audio"].to(device)
            ground_truth_texts = batch["text"]

            output, _ = model(audio)
            predicted_texts = decode_ctc_output(output, tokenizer, blank_token)

            for i in range(min(5, len(ground_truth_texts))):
                print(f'  Ground Truth: "{ground_truth_texts[i]}"')
                print(f'  Prediction:   "{predicted_texts[i]}"')
        except Exception as e:
            print(f"Evaluation failed: {e}")

    print("-----------------------------------------------\n")
    model.train()


if __name__ == "__main__":
    train_model()
