"""
Training loop for ECAPA-TDNN backbone with GE2E loss.
"""

import math
import os
import time
import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional

from models.ecapa_tdnn import ECAPATDNN
from training.ge2e_loss import GE2ELossVectorized
from evaluation.eer import compute_eer_from_loader


def train_one_epoch(
    model: ECAPATDNN,
    criterion: GE2ELossVectorized,
    loader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    ge2e_config,
    train_config,
    scaler,
    epoch: int,
):
    """Train for one epoch. Returns average loss."""
    model.train()
    criterion.train()

    total_loss = 0.0
    num_batches = 0
    N = ge2e_config.speakers_per_batch
    M = ge2e_config.utterances_per_speaker

    for batch_idx, (fbanks, labels) in enumerate(loader):
        fbanks = fbanks.to(train_config.device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if train_config.use_amp:
            with torch.amp.autocast(device_type="cuda"):
                embeddings = model(fbanks)
                # Actual N might be smaller if not enough speakers
                actual_N = fbanks.shape[0] // M
                loss = criterion(embeddings, actual_N, M)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()),
                train_config.grad_clip_norm,
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            embeddings = model(fbanks)
            actual_N = fbanks.shape[0] // M
            loss = criterion(embeddings, actual_N, M)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(criterion.parameters()),
                train_config.grad_clip_norm,
            )
            optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if (batch_idx + 1) % 20 == 0:
            avg = total_loss / num_batches
            w_val = criterion.w.item()
            b_val = criterion.b.item()
            print(
                f"  [Epoch {epoch}] Batch {batch_idx+1}/{len(loader)} | "
                f"Loss: {avg:.4f} | w: {w_val:.2f} | b: {b_val:.2f}"
            )

    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss


def train(
    model: ECAPATDNN,
    criterion: GE2ELossVectorized,
    train_loader,
    val_loader,
    config,
):
    """Full training loop."""
    train_cfg = config.train
    ge2e_cfg = config.ge2e

    # Optimizer: Adam for model, separate for GE2E learnable params
    optimizer = torch.optim.AdamW(
        [
            {"params": model.parameters(), "lr": train_cfg.lr, "weight_decay": train_cfg.weight_decay},
            {"params": criterion.parameters(), "lr": train_cfg.lr, "weight_decay": 0.0},
        ]
    )

    # Cosine annealing with warmup
    def lr_lambda(epoch):
        if epoch < train_cfg.warmup_epochs:
            return (epoch + 1) / train_cfg.warmup_epochs
        progress = (epoch - train_cfg.warmup_epochs) / max(
            1, train_cfg.epochs - train_cfg.warmup_epochs
        )
        return max(train_cfg.lr_min / train_cfg.lr, 0.5 * (1.0 + math.cos(progress * math.pi)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # AMP scaler
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.use_amp)

    # Checkpoint directory
    ckpt_dir = Path(train_cfg.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_eer = 1.0

    print(f"\n{'='*60}")
    print(f"ICLAS Stage 1 — ECAPA-TDNN Training")
    print(f"{'='*60}")
    print(f"  Epochs: {train_cfg.epochs}")
    print(f"  GE2E batch: {ge2e_cfg.speakers_per_batch} speakers × "
          f"{ge2e_cfg.utterances_per_speaker} utterances")
    print(f"  LR: {train_cfg.lr} → {train_cfg.lr_min} (cosine)")
    print(f"  AMP: {train_cfg.use_amp}")
    print(f"  Device: {train_cfg.device}")
    print(f"{'='*60}\n")

    for epoch in range(1, train_cfg.epochs + 1):
        t0 = time.time()

        # Train
        avg_loss = train_one_epoch(
            model, criterion, train_loader, optimizer, scheduler,
            ge2e_cfg, train_cfg, scaler, epoch
        )
        scheduler.step()

        elapsed = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch}/{train_cfg.epochs} | "
            f"Loss: {avg_loss:.4f} | LR: {lr_now:.6f} | "
            f"Time: {elapsed:.1f}s"
        )

        # Validate with EER every 5 epochs
        if epoch % train_cfg.save_every_n_epochs == 0 or epoch == train_cfg.epochs:
            eer = compute_eer_from_loader(
                model, val_loader, config.data, config.features, config.eval,
                device=train_cfg.device,
            )
            print(f"  → Validation EER: {eer*100:.2f}%")

            # Save checkpoint
            is_best = eer < best_eer
            if is_best:
                best_eer = eer

            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "criterion_state_dict": criterion.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "eer": eer,
                "loss": avg_loss,
            }
            torch.save(ckpt, ckpt_dir / f"epoch_{epoch}.pt")
            if is_best:
                torch.save(ckpt, ckpt_dir / "best.pt")
                print(f"  → New best model saved (EER: {eer*100:.2f}%)")

    print(f"\nTraining complete. Best validation EER: {best_eer*100:.2f}%")
    return best_eer
