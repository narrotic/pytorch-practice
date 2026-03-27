import os
import torch
import torch.nn as nn


def save_checkpoint(
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    loss: float,
    path: str,
) -> None:
    """
    Saves a full training checkpoint to disk.

    Saves both model AND optimizer state so training can resume exactly where it
    left off — including adaptive momentum buffers (Adam's m/v terms) and the
    current LR schedule position.

    Checkpoint dict keys:
        epoch     - last completed epoch (resume from epoch + 1)
        model     - model weights (parameters + buffers)
        optimizer - optimizer state (momentum, adaptive terms, lr)
        scheduler - scheduler state (step count, last LR)
        loss      - validation loss at this checkpoint (for best-model tracking)
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "loss": loss,
        },
        path,
    )
    print(f"[Checkpoint] Saved → {path}  (epoch {epoch}, loss {loss:.4f})")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler=None,
    device: torch.device = torch.device("cpu"),
) -> int:
    """
    Loads a checkpoint and restores model, optimizer, and scheduler state.
    Returns the epoch to resume training from (last saved epoch + 1).

    Pass optimizer=None to load weights only (e.g. for inference).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"No checkpoint found at: {path}")

    # map_location ensures the checkpoint loads onto the correct device
    # even if it was saved on a different one (e.g. GPU → CPU)
    ckpt = torch.load(path, map_location=device)

    model.load_state_dict(ckpt["model"])

    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])

    if scheduler is not None and ckpt["scheduler"] is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    resume_epoch = ckpt["epoch"] + 1
    print(f"[Checkpoint] Loaded ← {path}  (resuming from epoch {resume_epoch})")
    return resume_epoch
