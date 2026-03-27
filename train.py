"""
train.py — Main training entry point for SimpleCNN on CIFAR-10.

Usage:
    python train.py                          # train from scratch
    python train.py --resume checkpoints/last.pth  # resume from checkpoint

Wires together:
    models/mlp.py         → SimpleCNN
    datasets/cifar_dataset.py → DataLoaders
    engine/optimizer.py   → optimizer + scheduler
    engine/trainer.py     → train_one_epoch + evaluate
    engine/checkpoint.py  → save / load checkpoint
    utils/visualization.py → TensorBoard logging
"""

import argparse
import torch
import torch.nn as nn

from datasets.cifar_dataset import get_cifar_dataloaders
from engine.checkpoint import load_checkpoint, save_checkpoint
from engine.optimizer import build_optimizer, build_scheduler
from engine.trainer import evaluate, train_one_epoch
from models.mlp import SimpleCNN
from utils.visualization import TensorBoardLogger


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train SimpleCNN on CIFAR-10")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument(
        "--optimizer", type=str, default="adamw", choices=["adam", "adamw", "sgd"]
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--scheduler", type=str, default="cosine", choices=["cosine", "onecycle"]
    )
    p.add_argument(
        "--clip-grad", type=float, default=1.0, help="Max gradient norm (0 = disabled)"
    )
    p.add_argument(
        "--resume", type=str, default=None, help="Path to checkpoint to resume from"
    )
    p.add_argument("--log-dir", type=str, default="runs/cifar_cnn")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    # ── Data ────────────────────────────────────────────────────────────────
    # num_workers=0 for MPS/CPU compatibility; increase for CUDA
    num_workers = 4 if device.type == "cuda" else 0
    train_loader, val_loader = get_cifar_dataloaders(
        batch_size=args.batch_size,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # ── Model ───────────────────────────────────────────────────────────────
    model = SimpleCNN(num_classes=10).to(device)

    # ── Optimizer & Scheduler ───────────────────────────────────────────────
    optimizer = build_optimizer(
        model, args.optimizer, lr=args.lr, weight_decay=args.weight_decay
    )

    if args.scheduler == "cosine":
        scheduler = build_scheduler(optimizer, "cosine", T_max=args.epochs)
    else:
        scheduler = build_scheduler(
            optimizer,
            "onecycle",
            max_lr=args.lr,
            steps_per_epoch=len(train_loader),
            epochs=args.epochs,
        )

    # ── Loss ─────────────────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss()

    # ── Resume ───────────────────────────────────────────────────────────────
    start_epoch = 0
    if args.resume:
        start_epoch = load_checkpoint(args.resume, model, optimizer, scheduler, device)

    # ── Logger ───────────────────────────────────────────────────────────────
    logger = TensorBoardLogger(log_dir=args.log_dir)

    # ── Training Loop ────────────────────────────────────────────────────────
    best_val_loss = float("inf")

    for epoch in range(start_epoch, args.epochs):
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            scheduler=scheduler if args.scheduler == "onecycle" else None,
            max_grad_norm=args.clip_grad,
            epoch=epoch,
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        # CosineAnnealingLR steps per epoch, not per batch
        if args.scheduler == "cosine":
            scheduler.step()

        logger.log_epoch(epoch, train_loss, val_loss, train_acc, val_acc, optimizer)

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch+1:>3}/{args.epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.1f}% | "
            f"val loss {val_loss:.4f} acc {val_acc:.1f}% | "
            f"lr {lr:.2e}"
        )

        # Save best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                epoch,
                model,
                optimizer,
                scheduler,
                val_loss,
                path=f"{args.ckpt_dir}/best.pth",
            )

        # Save latest checkpoint for resuming
        save_checkpoint(
            epoch,
            model,
            optimizer,
            scheduler,
            val_loss,
            path=f"{args.ckpt_dir}/last.pth",
        )

    logger.close()
    print("Training complete.")


if __name__ == "__main__":
    main()
