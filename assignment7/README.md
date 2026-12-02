# Assignment 7: Simple Diffusion Model on MNIST

> Generative AI acknowledgment: Microsoft Copilot powered by GPT-5.6 was used to help implement, debug, and document portions of this assignment. I reviewed and tested the submitted code and remain responsible for the final work.

## Setup and execution

```bash
conda create -n env_csci4425 python=3.12.2
conda activate env_csci4425
pip install -r requirements.txt
python 0_download_mnist.py
python 1_train_simple_diffusion.py
python 2_inference_simple_diffusion.py
```

The scripts automatically use CUDA when available and otherwise use the CPU.

## Part 1: Dataset loading and exploration

The project uses the MNIST training set from `torchvision.datasets.MNIST`. The downloaded training set contains 60,000 images. Each transformed image has shape `(1, 28, 28)` and is normalized from `[0, 1]` to `[-1, 1]`.

### First three training images

![First three clean MNIST images](out/first_3_clean.png)

## Part 2: Forward diffusion and noise addition

A `SimpleNoiseScheduler` with 200 diffusion steps, `beta_start=0.0001`, and `beta_end=0.02` adds Gaussian noise according to the cumulative noise schedule. The examples below use timesteps 10, 50, and 100. The top row contains the clean images, and the bottom row contains the corresponding noisy images.

![Clean and noisy MNIST images](out/clean_and_noisy.png)

## Part 3: CNN model and training

`SimpleCNN` uses three 3x3 convolution layers. The first layer maps one input channel to 32 hidden channels, the second keeps 32 hidden channels, and the final layer maps back to one channel. ReLU follows the first two layers. The output has shape `(batch_size, 1, 28, 28)` and represents predicted Gaussian noise.

Training uses Adam with learning rate `0.001`, batch size `128`, 100 epochs, and mean squared error between predicted and true noise. For every batch, the code samples a random timestep, adds random Gaussian noise, predicts that noise, and updates the network.

### Training loss

![Training loss across epochs](out/training_loss.png)

**Replace this paragraph after running training:** The loss changed from **[first loss]** to **[final loss]**. The curve **[decreased smoothly / fluctuated / became unstable]**, indicating that training was **[stable / unstable]**. Use `out/loss_history.csv` for the exact values.

## Part 4: Inference and reverse diffusion

Inference loads the checkpoint, reconstructs the CNN and scheduler from the saved settings, and begins with Gaussian noise. Starting at timestep 199, the script repeatedly predicts noise and applies `sample_prev_step` until timestep 0.

### Initial random noise

![Three initial random-noise images](out/starting_noise_3.png)

### Final generated images

![Three generated images](out/generated_from_3_noise.png)

### Additional 3x3 generated grid

![Generated 3x3 digit grid](out/generated_grid_3x3.png)

## Part 5: Analysis and interpretation

**Replace the bracketed statements after inspecting the real outputs.**

The model **[does / does not]** appear to learn the denoising task successfully. Evidence includes **[recognizable digit-like shapes, reduced random texture, or specific remaining artifacts]** in the generated samples. The final images **[are / are not]** as sharp as real MNIST digits.

The clean images contain clear digit strokes. As the timestep increases, the noisy images lose visible structure because a larger Gaussian-noise component is mixed into each image. During reverse diffusion, the trained CNN attempts to estimate that noise at each step. The final results show **[how much digit structure was recovered]**.

A key limitation is that this beginner model does not receive the timestep as an input. The same CNN must therefore predict noise across every noise level without explicit knowledge of the current step, which can reduce generation quality.

## Submitted files

- `0_download_mnist.py`
- `1_train_simple_diffusion.py`
- `2_inference_simple_diffusion.py`
- `models/cnn.py`
- `schedulers/simple_noise_scheduler.py`
- `data/simple_cnn_diffusion.pth` after training
- `out/` figures and `loss_history.csv`
- `requirements.txt`, `.gitignore`, and this `README.md`

The downloaded `data/MNIST/` directory is excluded from Git and should not be submitted.
