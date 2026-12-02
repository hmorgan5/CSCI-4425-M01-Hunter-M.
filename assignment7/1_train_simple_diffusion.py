from pathlib import Path

# GenAI acknowledgment: Microsoft Copilot powered by GPT-5.6 was used to help
# implement, debug, and document the training workflow.
import matplotlib.pyplot as plt
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
from models.cnn import SimpleCNN
from schedulers.simple_noise_scheduler import SimpleNoiseScheduler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "out"
CHECKPOINT_PATH = DATA_DIR / "simple_cnn_diffusion.pth"
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 1e-3
NUM_STEPS = 200
BETA_START = 1e-4
BETA_END = 0.02
HIDDEN_CHANNELS = 32
SEED = 42


def denormalize(images: torch.Tensor) -> torch.Tensor:
    return ((images.detach().cpu() + 1.0) / 2.0).clamp(0.0, 1.0)


def main() -> None:
    torch.manual_seed(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    dataset = torchvision.datasets.MNIST(root=DATA_DIR, train=True, download=False, transform=transform)
    print(f"Training samples: {len(dataset)}")
    print(f"Image shape: {dataset[0][0].shape}")

    first_three_images = torch.stack([dataset[i][0] for i in range(3)])
    save_image(denormalize(first_three_images), OUT_DIR / "first_3_clean.png", nrow=3)

    scheduler = SimpleNoiseScheduler(NUM_STEPS, BETA_START, BETA_END, device)
    # Low, medium, and high noise levels, all valid for NUM_STEPS=200.
    example_timesteps = torch.tensor([10, 50, 100], device=device)
    clean_examples = first_three_images.to(device)
    example_noise = torch.randn_like(clean_examples)
    noisy_examples = scheduler.add_noise(clean_examples, example_timesteps, example_noise)
    comparison = torch.cat([clean_examples, noisy_examples], dim=0)
    save_image(denormalize(comparison), OUT_DIR / "clean_and_noisy.png", nrow=3)

    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                             num_workers=0, pin_memory=(device.type == "cuda"))
    model = SimpleCNN(HIDDEN_CHANNELS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()
    loss_history: list[float] = []

    model.train()
    for epoch in range(1, EPOCHS + 1):
        running_loss = 0.0
        sample_count = 0
        for clean_images, _ in data_loader:
            clean_images = clean_images.to(device, non_blocking=True)
            noise = torch.randn_like(clean_images)
            timesteps = torch.randint(0, NUM_STEPS, (clean_images.size(0),), device=device)
            noisy_images = scheduler.add_noise(clean_images, timesteps, noise)
            optimizer.zero_grad(set_to_none=True)
            predicted_noise = model(noisy_images)
            loss = loss_fn(predicted_noise, noise)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * clean_images.size(0)
            sample_count += clean_images.size(0)
        epoch_loss = running_loss / sample_count
        loss_history.append(epoch_loss)
        print(f"Epoch {epoch:03d}/{EPOCHS} - loss: {epoch_loss:.6f}")

    torch.save({
        "model_state_dict": model.state_dict(), "hidden_channels": HIDDEN_CHANNELS,
        "num_steps": NUM_STEPS, "beta_start": BETA_START, "beta_end": BETA_END,
        "uses_timestep_conditioning": False,
    }, CHECKPOINT_PATH)

    with open(OUT_DIR / "loss_history.csv", "w", encoding="utf-8") as f:
        f.write("epoch,loss\n")
        for epoch, value in enumerate(loss_history, 1):
            f.write(f"{epoch},{value:.8f}\n")

    plt.figure(figsize=(7, 4))
    plt.plot(range(1, EPOCHS + 1), loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Mean MSE loss")
    plt.title("Diffusion training loss")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "training_loss.png", dpi=160)
    plt.close()
    print(f"Saved checkpoint to: {CHECKPOINT_PATH}")

if __name__ == "__main__":
    main()
