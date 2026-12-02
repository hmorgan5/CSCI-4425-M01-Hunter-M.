from pathlib import Path

# GenAI acknowledgment: Microsoft Copilot powered by GPT-5.6 was used to help
# implement and review checkpoint loading and reverse diffusion.
import torch
from torchvision.utils import save_image
from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"
NUM_START_NOISES = 3
GRID_SIZE = 3
SEED = 42


def denormalize(images: torch.Tensor) -> torch.Tensor:
    return ((images.detach().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def run_reverse_diffusion(model, scheduler, images):
    model.eval()
    with torch.inference_mode():
        for step in range(scheduler.num_steps - 1, -1, -1):
            timestep = torch.full((images.size(0),), step, device=images.device, dtype=torch.long)
            predicted_noise = model(images)
            images = scheduler.sample_prev_step(images, timestep, predicted_noise)
    return images


def main() -> None:
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError("Checkpoint not found. Run 1_train_simple_diffusion.py first.")

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model = SimpleCNN(hidden_channels=checkpoint["hidden_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    scheduler = SimpleNoiseScheduler(checkpoint["num_steps"], checkpoint["beta_start"],
                                     checkpoint["beta_end"], device)

    start_noise = torch.randn(NUM_START_NOISES, 1, 28, 28, device=device)
    save_image(denormalize(start_noise), OUT_DIR / "starting_noise_3.png", nrow=3)
    generated = run_reverse_diffusion(model, scheduler, start_noise.clone())
    save_image(denormalize(generated), OUT_DIR / "generated_from_3_noise.png", nrow=3)

    grid_noise = torch.randn(GRID_SIZE * GRID_SIZE, 1, 28, 28, device=device)
    generated_grid = run_reverse_diffusion(model, scheduler, grid_noise)
    save_image(denormalize(generated_grid), OUT_DIR / "generated_grid_3x3.png", nrow=GRID_SIZE)
    print(f"Outputs saved in: {OUT_DIR}")

if __name__ == "__main__":
    main()
