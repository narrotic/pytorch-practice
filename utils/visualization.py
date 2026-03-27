import torch.optim

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class TensorBoardLogger:
    """
    Thin wrapper around TensorBoard's SummaryWriter.

    Logs training loss, validation loss, accuracy, and learning rate
    each as a separate scalar — visible in TensorBoard's side-by-side panels.

    Run TensorBoard with:
        tensorboard --logdir=runs/

    Install if needed:
        pip install tensorboard
    """

    def __init__(self, log_dir: str = "runs/experiment"):
        if not TENSORBOARD_AVAILABLE:
            raise ImportError("TensorBoard not installed. Run: pip install tensorboard")
        self.writer = SummaryWriter(log_dir=log_dir)
        print(f"[TensorBoard] Logging to: {log_dir}")
        print(f"[TensorBoard] Visualize with: tensorboard --logdir={log_dir}")

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """Log any scalar value (loss, accuracy, grad norm, etc.)."""
        self.writer.add_scalar(tag, value, global_step=step)

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_acc: float,
        val_acc: float,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        """
        Convenience method — logs all standard training metrics for one epoch.
        Extracts current LR from the optimizer's first param group.
        """
        current_lr = optimizer.param_groups[0]["lr"]

        self.writer.add_scalar("Loss/train", train_loss, epoch)
        self.writer.add_scalar("Loss/val", val_loss, epoch)
        self.writer.add_scalar("Accuracy/train", train_acc, epoch)
        self.writer.add_scalar("Accuracy/val", val_acc, epoch)
        self.writer.add_scalar("LearningRate", current_lr, epoch)

    def close(self) -> None:
        """Flush and close the writer. Call this at end of training."""
        self.writer.close()
