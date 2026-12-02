from pathlib import Path

# GenAI acknowledgment:
# Microsoft Copilot powered by GPT-5.6 was used to help implement,
# review, comment, and document checkpoint loading and reverse diffusion.

import torch
from torchvision.utils import save_image

from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler


# Get the directory containing this script.
BASE_DIR = Path(__file__).resolve().parent

# Directory containing the trained model checkpoint.
DATA_DIR = BASE_DIR / "data"

# Directory where generated images will be saved.
OUT_DIR = BASE_DIR / "out"

# Location of the checkpoint saved by the training script.
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"

# Number of individual random-noise examples to generate.
NUM_START_NOISES = 3

# Width and height of the additional generated image grid.
GRID_SIZE = 3

# Seed used to produce reproducible starting noise.
SEED = 42


def denormalize(images: torch.Tensor) -> torch.Tensor:
    """Convert image values from [-1, 1] to [0, 1].

    The returned tensors are moved to the CPU so that torchvision
    can save them as image files.
    """

    return ((images.detach().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def run_reverse_diffusion(
    model: SimpleCNN,
    scheduler: SimpleNoiseScheduler,
    images: torch.Tensor,
) -> torch.Tensor:
    """Repeatedly remove predicted noise from a batch of images.

    Reverse diffusion starts at the final scheduler timestep and
    proceeds backward until timestep zero.
    """

    # Put the model into evaluation mode.
    model.eval()

    # Disable gradient tracking because inference does not update
    # the model's parameters.
    with torch.inference_mode():
        # Count backward from the final timestep to timestep zero.
        for step in range(
            scheduler.num_steps - 1,
            -1,
            -1,
        ):
            # Create a timestep tensor containing the current step
            # for every image in the batch.
            timestep = torch.full(
                (images.size(0),),
                step,
                device=images.device,
                dtype=torch.long,
            )

            # Predict the noise currently contained in the images.
            predicted_noise = model(images)

            # Use the scheduler to estimate the images at the
            # preceding diffusion timestep.
            images = scheduler.sample_prev_step(
                images,
                timestep,
                predicted_noise,
            )

    # Return the images produced at timestep zero.
    return images


def main() -> None:
    """Load the checkpoint and generate images using reverse diffusion."""

    # Set the random seed so that starting noise can be reproduced.
    torch.manual_seed(SEED)

    # Create the output directory if it does not already exist.
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Use CUDA when an NVIDIA GPU is available.
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device}")

    # Stop with a clear message if training has not created
    # the required model checkpoint.
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            "Checkpoint not found. "
            "Run 1_train_simple_diffusion.py first."
        )

    # Load the checkpoint onto the selected CPU or GPU device.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    # Rebuild the same CNN architecture used during training.
    model = SimpleCNN(
        hidden_channels=checkpoint["hidden_channels"]
    ).to(device)

    # Restore the trained CNN weights.
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # Recreate the scheduler using the settings saved during training.
    scheduler = SimpleNoiseScheduler(
        num_steps=checkpoint["num_steps"],
        beta_start=checkpoint["beta_start"],
        beta_end=checkpoint["beta_end"],
        device=device,
    )

    # Create three independent 28x28 Gaussian-noise images.
    start_noise = torch.randn(
        NUM_START_NOISES,
        1,
        28,
        28,
        device=device,
    )

    # Save the initial noise so it can be compared with the
    # final reverse-diffusion results.
    save_image(
        denormalize(start_noise),
        OUT_DIR / "starting_noise_3.png",
        nrow=3,
    )

    # Clone the starting images so reverse diffusion does not
    # overwrite the original noise tensor.
    generated = run_reverse_diffusion(
        model,
        scheduler,
        start_noise.clone(),
    )

    # Save the three final generated images.
    save_image(
        denormalize(generated),
        OUT_DIR / "generated_from_3_noise.png",
        nrow=3,
    )

    # Create nine additional random-noise images for a 3x3 grid.
    grid_noise = torch.randn(
        GRID_SIZE * GRID_SIZE,
        1,
        28,
        28,
        device=device,
    )

    # Apply reverse diffusion to all nine images.
    generated_grid = run_reverse_diffusion(
        model,
        scheduler,
        grid_noise,
    )

    # Save the nine generated samples in a 3x3 grid.
    save_image(
        denormalize(generated_grid),
        OUT_DIR / "generated_grid_3x3.png",
        nrow=GRID_SIZE,
    )

    print(f"Outputs saved in: {OUT_DIR}")


# Run main() only when this file is executed directly.
if __name__ == "__main__":
    main()