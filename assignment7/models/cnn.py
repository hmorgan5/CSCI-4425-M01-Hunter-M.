from __future__ import annotations

# GenAI acknowledgment:
# Microsoft Copilot powered by GPT-5.6 was used to help complete,
# review, comment, and document this CNN implementation.

import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Predict Gaussian noise from a noisy MNIST image.

    The model receives tensors with shape (batch_size, 1, 28, 28)
    and returns tensors with the same shape.

    This beginner model does not use a U-Net architecture or
    explicit timestep conditioning.
    """

    def __init__(self, hidden_channels: int = 32) -> None:
        """Create the convolutional noise-prediction network.

        Args:
            hidden_channels: Number of feature maps used by the
                two hidden convolutional layers.
        """

        # Initialize the PyTorch nn.Module parent class.
        super().__init__()

        # Sequentially apply three convolutional layers.
        #
        # padding=1 preserves the 28x28 spatial dimensions when
        # using a 3x3 convolution kernel.
        self.net = nn.Sequential(
            # Convert the one-channel image into hidden feature maps.
            nn.Conv2d(
                in_channels=1,
                out_channels=hidden_channels,
                kernel_size=3,
                padding=1,
            ),

            # Introduce nonlinearity after the first convolution.
            nn.ReLU(),

            # Process the hidden feature maps while preserving
            # their number and spatial dimensions.
            nn.Conv2d(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                kernel_size=3,
                padding=1,
            ),

            # Introduce nonlinearity after the second convolution.
            nn.ReLU(),

            # Convert the hidden feature maps back to one channel.
            # The output represents predicted Gaussian noise.
            nn.Conv2d(
                in_channels=hidden_channels,
                out_channels=1,
                kernel_size=3,
                padding=1,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict the Gaussian noise contained in an input image.

        Args:
            x: Noisy image tensor with shape
                (batch_size, 1, 28, 28).

        Returns:
            Predicted noise with the same shape as x.
        """

        return self.net(x)