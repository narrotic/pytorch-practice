import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    A 3-block CNN for CIFAR-10 classification.

    Architecture:
        Input:   [B, 3, 32, 32]
        Block 1: Conv(3→32)   + BN + ReLU → MaxPool → [B, 32, 16, 16]
        Block 2: Conv(32→64)  + BN + ReLU → MaxPool → [B, 64, 8, 8]
        Block 3: Conv(64→128) + BN + ReLU → MaxPool → [B, 128, 4, 4]
        Flatten: [B, 2048]
        FC head: Linear(2048→256) + ReLU + Dropout → Linear(256→10)
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 3 → 32 channels, spatial 32×32 → 16×16
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 2: 32 → 64 channels, spatial 16×16 → 8×8
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            # Block 3: 64 → 128 channels, spatial 8×8 → 4×4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            # 128 channels × 4×4 spatial = 2048 features
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)  # [B, 128, 4, 4]
        x = x.flatten(start_dim=1)  # [B, 2048]
        x = self.classifier(x)  # [B, 10]
        return x
