import torch


class AverageMeter:
    """
    Tracks a running average of any scalar metric (loss, accuracy, grad norm).

    Usage:
        meter = AverageMeter()
        for batch in loader:
            meter.update(loss.item(), n=batch_size)
        print(meter.avg)
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1):
        # n is the batch size — needed because the last batch may be smaller
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / self.count if self.count > 0 else 0.0


def compute_accuracy(output: torch.Tensor, target: torch.Tensor) -> float:
    """
    Computes top-1 accuracy for a batch.

    Args:
        output: raw logits from the model, shape [B, num_classes]
        target: ground truth class indices, shape [B]

    Returns:
        Accuracy as a percentage (0-100).
    """
    # argmax over class dim → predicted class index for each sample
    pred = output.argmax(dim=1)
    correct = pred.eq(target).sum().item()
    return 100.0 * correct / target.size(0)
