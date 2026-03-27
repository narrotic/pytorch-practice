import torch
import torch.nn as nn
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR


def build_optimizer(
    model: nn.Module,
    name: str,
    lr: float,
    weight_decay: float = 0.0,
    momentum: float = 0.9,
) -> torch.optim.Optimizer:
    """
    Factory that returns the requested optimizer.

    Adam:  Adaptive per-parameter lr. Fast convergence, good default.
    AdamW: Adam + decoupled weight decay. Weight decay only penalizes weights,
           not the adaptive momentum terms — the correct way to regularize.
    SGD:   Classic momentum SGD. Slower but often generalizes better with tuning.
    """
    params = model.parameters()

    if name == "adam":
        # weight_decay here is L2 applied inside the adaptive update (not decoupled)
        return Adam(params, lr=lr, weight_decay=weight_decay)

    elif name == "adamw":
        # weight_decay is decoupled from the gradient update — preferred over Adam
        return AdamW(params, lr=lr, weight_decay=weight_decay)

    elif name == "sgd":
        # Nesterov momentum is the industry-standard SGD variant
        return SGD(
            params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True
        )

    else:
        raise ValueError(f"Unknown optimizer: '{name}'. Choose from: adam, adamw, sgd")


def build_scheduler(
    optimizer: torch.optim.Optimizer, name: str, **kwargs
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Factory that returns the requested LR scheduler.

    CosineAnnealingLR: Smoothly decays LR from max → min following a cosine curve.
                       Avoids sharp LR drops. Needs T_max (total epochs).
    OneCycleLR:        Warms up LR from low → max, then anneals down.
                       Very effective for fast training. Needs max_lr + total steps.
    """
    if name == "cosine":
        # T_max: number of epochs until LR reaches its minimum
        return CosineAnnealingLR(
            optimizer, T_max=kwargs["T_max"], eta_min=kwargs.get("eta_min", 0.0)
        )

    elif name == "onecycle":
        # steps_per_epoch × epochs = total_steps
        return OneCycleLR(
            optimizer,
            max_lr=kwargs["max_lr"],
            steps_per_epoch=kwargs["steps_per_epoch"],
            epochs=kwargs["epochs"],
            pct_start=kwargs.get("pct_start", 0.3),  # 30% of steps used for warmup
        )

    else:
        raise ValueError(f"Unknown scheduler: '{name}'. Choose from: cosine, onecycle")


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """
    Clips all parameter gradients so their total L2 norm <= max_norm.
    Call this AFTER loss.backward() and BEFORE optimizer.step().

    Returns the gradient norm before clipping (useful for logging).
    Without clipping, large gradients can cause exploding updates that
    destabilize or crash training — especially in deep or recurrent networks.
    """
    return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()
