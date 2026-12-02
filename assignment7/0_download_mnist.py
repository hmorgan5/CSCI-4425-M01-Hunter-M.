from __future__ import annotations

from pathlib import Path

import torchvision
from torchvision import transforms


# Get the directory containing this Python script.
BASE_DIR = Path(__file__).resolve().parent

# Store the downloaded MNIST dataset inside assignment7/data.
DATA_DIR = BASE_DIR / "data"


def main() -> None:
    """Download the MNIST training and test datasets."""

    # Create the data directory if it does not already exist.
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Convert each MNIST image to a PyTorch tensor.
    # Normalize pixel values from [0, 1] to [-1, 1].
    #
    # For a pixel x in [0, 1], torchvision applies:
    # normalized_x = (x - 0.5) / 0.5
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # Download and load the 60,000-image MNIST training set.
    train_dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform,
    )

    # Download and load the 10,000-image MNIST test set.
    test_dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform,
    )

    # Display the download location and dataset sizes.
    print(f"MNIST downloaded to: {DATA_DIR}")
    print(f"Training examples: {len(train_dataset)}")
    print(f"Test examples: {len(test_dataset)}")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()