from __future__ import annotations

# GenAI acknowledgment: Microsoft Copilot powered by GPT-5.6 was used to help
# complete and review this CNN implementation.
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Small CNN that predicts Gaussian noise from a noisy MNIST image."""

    def __init__(self, hidden_channels: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_channels, 1, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
