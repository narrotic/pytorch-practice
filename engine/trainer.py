import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from engine.optimizer import clip_gradients
from utils.metrics import AverageMeter, compute_accuracy


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scheduler=None,
    max_grad_norm: float = 0.0,
    epoch: int = 0,
) -> tuple[float, float]:
    """
    Runs one full pass over the training set.

    Order of operations per batch (the canonical training loop):
        1. zero_grad()     — clear stale gradients from the previous step
        2. forward pass    — compute predictions
        3. loss            — compare predictions to targets
        4. backward()      — compute gradients via autograd
        5. clip_gradients  — (optional) prevent exploding gradients
        6. optimizer.step()— update weights using gradients
        7. scheduler.step()— update LR (OneCycleLR steps per batch, not per epoch)

    Returns: (avg_loss, avg_accuracy)
    """
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        output = model(images)
        # output: [B, num_classes], labels: [B]
        loss = criterion(output, labels)

        loss.backward()

        if max_grad_norm > 0.0:
            clip_gradients(model, max_grad_norm)

        optimizer.step()

        # OneCycleLR must step every batch, not every epoch
        if scheduler is not None and isinstance(
            scheduler, torch.optim.lr_scheduler.OneCycleLR
        ):
            scheduler.step()

        batch_size = images.size(0)
        loss_meter.update(loss.item(), n=batch_size)
        acc_meter.update(compute_accuracy(output, labels), n=batch_size)

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """
    Evaluates the model on the validation/test set.

    @torch.no_grad() disables gradient tracking entirely — no computation graph
    is built, which halves memory usage and speeds up inference significantly.

    Returns: (avg_loss, avg_accuracy)
    """
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        output = model(images)
        loss = criterion(output, labels)

        batch_size = images.size(0)
        loss_meter.update(loss.item(), n=batch_size)
        acc_meter.update(compute_accuracy(output, labels), n=batch_size)

    return loss_meter.avg, acc_meter.avg
