from pathlib import Path

# GenAI acknowledgment:
# Microsoft Copilot powered by GPT-5.6 was used to help implement,
# debug, comment, and document the diffusion-model training workflow.

import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler


# Get the directory containing this Python script.
BASE_DIR = Path(__file__).resolve().parent

# Directory containing MNIST data and the trained checkpoint.
DATA_DIR = BASE_DIR / "data"

# Directory where images, loss data, and plots are saved.
OUT_DIR = BASE_DIR / "out"

# Path where the trained model checkpoint will be stored.
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"


# Number of training images processed in each batch.
BATCH_SIZE = 128

# Number of complete passes through the training dataset.
EPOCHS = 100

# Step size used by the Adam optimizer.
LEARNING_RATE = 1e-3

# Total number of forward and reverse diffusion steps.
NUM_STEPS = 200

# Initial noise variance used by the linear noise schedule.
BETA_START = 1e-4

# Final noise variance used by the linear noise schedule.
BETA_END = 0.02

# Number of feature channels used inside the CNN.
HIDDEN_CHANNELS = 32

# Seed used to make random operations more reproducible.
SEED = 42


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """Convert images from the training range [-1, 1] to [0, 1].

    save_image() expects image values in the range [0, 1].
    detach() removes the tensor from the gradient graph, and cpu()
    moves it to system memory before saving.
    """

    return ((images.detach().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def main() -> None:
    """Load MNIST, demonstrate forward diffusion, and train the CNN."""

    # Set PyTorch's random seed for reproducibility.
    torch.manual_seed(SEED)

    # Create the required directories if they do not already exist.
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Use an NVIDIA GPU when CUDA is available.
    # Otherwise, use the CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Convert MNIST images to tensors and normalize their pixel values
    # from [0, 1] to [-1, 1].
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    # Load the MNIST training dataset.
    # download=False is used because 0_download_mnist.py should be run first.
    dataset = torchvision.datasets.MNIST(
        root=DATA_DIR,
        train=True,
        download=False,
        transform=transform,
    )

    # Display basic dataset information required for Part 1.
    print(f"Training samples: {len(dataset)}")
    print(f"Image shape: {dataset[0][0].shape}")

    # Collect the first three MNIST images into one tensor.
    # Each individual image has shape (1, 28, 28), so the stacked
    # tensor has shape (3, 1, 28, 28).
    first_three_images = torch.stack(
        [dataset[i][0] for i in range(3)]
    )

    # Save the first three clean images in one horizontal row.
    save_image(
        denormalize(first_three_images),
        OUT_DIR / "first_3_clean.png",
        nrow=3,
    )

    # Create the linear DDPM-style noise scheduler.
    scheduler = SimpleNoiseScheduler(
        num_steps=NUM_STEPS,
        beta_start=BETA_START,
        beta_end=BETA_END,
        device=device,
    )

    # Use three different timesteps to demonstrate low, medium,
    # and higher noise levels.
    example_timesteps = torch.tensor(
        [10, 50, 100],
        device=device,
    )

    # Move the clean example images to the selected device.
    clean_examples = first_three_images.to(device)

    # Create Gaussian noise with the same shape as the images.
    example_noise = torch.randn_like(clean_examples)

    # Apply forward diffusion to each image at its selected timestep.
    noisy_examples = scheduler.add_noise(
        clean_examples,
        example_timesteps,
        example_noise,
    )

    # Combine the three clean images and three noisy images.
    # The first row will contain clean images, and the second row
    # will contain their noisy versions.
    comparison = torch.cat(
        [clean_examples, noisy_examples],
        dim=0,
    )

    # Save the clean/noisy comparison as a two-row image.
    save_image(
        denormalize(comparison),
        OUT_DIR / "clean_and_noisy.png",
        nrow=3,
    )

    # Create a DataLoader that:
    # - divides the dataset into batches,
    # - shuffles the training examples each epoch,
    # - uses the main process for loading data,
    # - uses pinned memory when training with CUDA.
    data_loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # Create the CNN that will predict added Gaussian noise.
    model = SimpleCNN(
        hidden_channels=HIDDEN_CHANNELS
    ).to(device)

    # Adam updates the model weights using computed gradients.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Mean squared error compares the predicted noise with
    # the actual Gaussian noise added to each image.
    loss_fn = nn.MSELoss()

    # Store the average loss from each epoch for later analysis.
    loss_history: list[float] = []

    # Put the model into training mode.
    model.train()

    # Repeat training for the requested number of epochs.
    for epoch in range(1, EPOCHS + 1):
        # Accumulate batch losses across the current epoch.
        running_loss = 0.0

        # Track the number of images processed during this epoch.
        sample_count = 0

        # Load one batch of clean images at a time.
        # MNIST labels are not needed for diffusion training,
        # so the label is stored in the unused "_" variable.
        for clean_images, _ in data_loader:
            # Move the clean images to the CPU or GPU.
            clean_images = clean_images.to(
                device,
                non_blocking=True,
            )

            # Generate the true Gaussian noise that the CNN
            # will be trained to predict.
            noise = torch.randn_like(clean_images)

            # Select one random diffusion timestep for every image
            # in the current batch.
            timesteps = torch.randint(
                low=0,
                high=NUM_STEPS,
                size=(clean_images.size(0),),
                device=device,
            )

            # Apply the forward diffusion equation to create
            # noisy versions of the clean images.
            noisy_images = scheduler.add_noise(
                clean_images,
                timesteps,
                noise,
            )

            # Clear gradients left over from the previous batch.
            optimizer.zero_grad(set_to_none=True)

            # Ask the CNN to predict the noise in each noisy image.
            predicted_noise = model(noisy_images)

            # Compare the CNN's predicted noise with the true noise.
            loss = loss_fn(predicted_noise, noise)

            # Calculate gradients for all trainable model parameters.
            loss.backward()

            # Update the CNN's weights using the calculated gradients.
            optimizer.step()

            # Multiply the batch-average loss by the batch size
            # so that an exact epoch average can be calculated.
            running_loss += loss.item() * clean_images.size(0)

            # Add the number of images in this batch to the total.
            sample_count += clean_images.size(0)

        # Calculate the average MSE loss across the entire epoch.
        epoch_loss = running_loss / sample_count

        # Save the epoch loss for the CSV file and loss plot.
        loss_history.append(epoch_loss)

        # Display training progress.
        print(
            f"Epoch {epoch:03d}/{EPOCHS} - "
            f"loss: {epoch_loss:.6f}"
        )

    # Save the learned model weights and all configuration values
    # needed to recreate the model and scheduler during inference.
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hidden_channels": HIDDEN_CHANNELS,
            "num_steps": NUM_STEPS,
            "beta_start": BETA_START,
            "beta_end": BETA_END,
            "uses_timestep_conditioning": False,
        },
        CHECKPOINT_PATH,
    )

    # Save the numerical loss history as a CSV file.
    with open(
        OUT_DIR / "loss_history.csv",
        "w",
        encoding="utf-8",
    ) as file_obj:
        # Write the CSV column headings.
        file_obj.write("epoch,loss\n")

        # Write one epoch and loss value per row.
        for epoch, value in enumerate(loss_history, start=1):
            file_obj.write(f"{epoch},{value:.8f}\n")

    # Create a graph of average loss versus training epoch.
    plt.figure(figsize=(7, 4))
    plt.plot(range(1, EPOCHS + 1), loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Mean MSE loss")
    plt.title("Diffusion training loss")
    plt.tight_layout()

    # Save the loss graph as a PNG file.
    plt.savefig(
        OUT_DIR / "training_loss.png",
        dpi=160,
    )

    # Close the figure and release its memory.
    plt.close()

    print(f"Saved checkpoint to: {CHECKPOINT_PATH}")
    print(f"Saved outputs to: {OUT_DIR}")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()