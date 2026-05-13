"""
src/model.py
CNN architecture for EMNIST classification.
Instantiated by train.py using values from configs/config.yaml.
"""

import torch
import torch.nn as nn


class EMNISTClassifier(nn.Module):
    """
    A simple but effective CNN for 28x28 grayscale character images.

    Architecture:
      Block 1: Conv(1→C1) → ReLU → Conv(C1→C1) → ReLU → MaxPool → Dropout2d
      Block 2: Conv(C1→C2) → ReLU → Conv(C2→C2) → ReLU → MaxPool → Dropout2d
      FC:      Flatten → Linear(C2*7*7 → hidden) → ReLU → Dropout → Linear(hidden → classes)
    """

    def __init__(
        self,
        num_classes: int = 47,
        conv_channels: list = [32, 64],
        fc_hidden: int = 512,
        dropout_conv: float = 0.25,
        dropout_fc: float = 0.5,
    ):
        super().__init__()

        c1, c2 = conv_channels

        self.features = nn.Sequential(
            # ── Block 1 ──────────────────────────────────
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),       # 28x28 → 14x14
            nn.Dropout2d(dropout_conv),

            # ── Block 2 ──────────────────────────────────
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),       # 14x14 → 7x7
            nn.Dropout2d(dropout_conv),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_fc),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
