# Assignment 7: Simple Diffusion Model on MNIST

## Generative AI acknowledgment

Microsoft Copilot powered by GPT-5.6 was used to help implement, debug, and document portions of this assignment. Copilot helped complete the CNN architecture, training loop, reverse-diffusion workflow, and README organization. I reviewed and tested the generated code and remain solely responsible for the submitted work.

## Setup and execution

### Option 1: Conda

Create and activate the required environment:

```bash
conda create -n env_csci4425 python=3.12.2
conda activate env_csci4425
pip install -r requirements.txt
```

Run the programs in this order:

```bash
python 0_download_mnist.py
python 1_train_simple_diffusion.py
python 2_inference_simple_diffusion.py
```

The first script downloads MNIST. The second script trains the model and saves its checkpoint. The third script loads the checkpoint and generates new images through reverse diffusion.

### Option 2: Micromamba

On a system where Conda is unavailable:

```bash
micromamba create -n env_csci4425 python=3.12.2 pip -c conda-forge -y
micromamba activate env_csci4425
```

For an NVIDIA GPU with a compatible driver:

```bash
pip install --no-cache-dir \
  torch==2.5.1 \
  torchvision==0.20.1 \
  torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121

pip install --no-cache-dir numpy==2.4.1 matplotlib==3.10.8
```

The scripts automatically use CUDA when available and otherwise use the CPU. The completed training run used an NVIDIA H100 NVL GPU and PyTorch 2.5.1 with CUDA 12.1 support.


---

## Part 1: Dataset loading and exploration

The project uses the MNIST dataset loaded through `torchvision.datasets.MNIST`. The training set contains 60,000 handwritten digit images, and the test set contains 10,000 images.

Each image is converted to a PyTorch tensor and normalized from the original `[0, 1]` range to `[-1, 1]`. An individual transformed image has the following shape:

```text
torch.Size([1, 28, 28])
```

The dimensions represent one grayscale channel, a height of 28 pixels, and a width of 28 pixels.

### First three training images

![First three MNIST training images](out/first_3_clean.png)

The first three images are recognizable handwritten digits. These clean images provide a baseline for comparing the effects of forward diffusion and the quality of the generated samples.

---

## Part 2: Forward diffusion and noise addition

The forward diffusion process gradually adds Gaussian noise to clean images. The `SimpleNoiseScheduler` was initialized with the following values:

```text
Number of steps: 200
Beta start: 0.0001
Beta end: 0.02
Example timesteps: 10, 50, and 100
```

The scheduler first creates linearly increasing beta values. From these values, it calculates alpha values and cumulative alpha products. A noisy image at timestep `t` is produced using:

```text
x_t = sqrt(alpha_bar_t) * x_0
      + sqrt(1 - alpha_bar_t) * noise
```

Here, `x_0` is the clean image and `noise` is randomly sampled Gaussian noise.

### Clean and noisy image comparison

![Clean and noisy MNIST image comparison](out/clean_and_noisy.png)

The top row contains the original digits, which appear to be 5, 0, and 4. The bottom row contains the corresponding noisy images at timesteps 10, 50, and 100.

The image at timestep 10 remains very similar to the clean digit because the scheduler has introduced relatively little noise. The image at timestep 50 contains more visible grain and distortion. At timestep 100, the noise is substantially stronger, although some of the original digit structure remains visible. This progression demonstrates that the amount of corruption increases with the diffusion timestep.

---

## Part 3: CNN model and training

### Model architecture

The noise-prediction model is implemented by the `SimpleCNN` class in `models/cnn.py`. It contains three convolutional layers:

1. `Conv2d(1, 32, kernel_size=3, padding=1)`
2. ReLU activation
3. `Conv2d(32, 32, kernel_size=3, padding=1)`
4. ReLU activation
5. `Conv2d(32, 1, kernel_size=3, padding=1)`

The input and output both have shape:

```text
(batch_size, 1, 28, 28)
```

The input is a noisy MNIST image. The output is the CNN's estimate of the Gaussian noise that was added to the clean image.

### Training configuration

The model was trained using:

```text
Epochs: 100
Batch size: 128
Learning rate: 0.001
Optimizer: Adam
Loss function: Mean squared error
Diffusion steps: 200
Hidden channels: 32
Beta start: 0.0001
Beta end: 0.02
```

For every training batch, the program performed the following operations:

1. Loaded a batch of clean MNIST images.
2. Sampled Gaussian noise with `torch.randn_like`.
3. Sampled a random diffusion timestep for each image.
4. Used the scheduler to mix the clean images with the sampled noise.
5. Passed the noisy images through the CNN.
6. Calculated mean squared error between the predicted and true noise.
7. Performed backpropagation.
8. Updated the CNN parameters using Adam.

### Training loss

![Training loss across 100 epochs](out/training_loss.png)

The loss decreased from `0.208169` during epoch 1 to `0.088878` during epoch 100. Most of the improvement occurred during the first portion of training. The loss reached approximately `0.101244` by epoch 10, `0.096255` by epoch 20, and `0.093504` by epoch 30.

After the initial reduction, the loss continued to decline more gradually. During the final epochs, it generally remained between approximately `0.088` and `0.090`. Small increases occurred during some epochs, including an increase from `0.088447` at epoch 89 to `0.089154` at epoch 90. These small fluctuations are expected because the training loop randomly samples new Gaussian noise and timesteps for each batch.

The overall downward trend, followed by a relatively stable plateau, indicates that the optimization process was stable. The CNN learned to predict the added Gaussian noise more accurately than it could at the beginning of training.

The complete numerical loss history is stored in:

```text
out/loss_history.csv
```

### Saved checkpoint

After training, the following checkpoint was created:

```text
data/simple_cnn_diffusion.pth
```

The checkpoint contains:

- `model_state_dict`
- `hidden_channels`
- `num_steps`
- `beta_start`
- `beta_end`
- `uses_timestep_conditioning`

These values allow the inference program to recreate the same model architecture and noise scheduler used during training.

---

## Part 4: Inference and reverse diffusion

Inference begins by loading `data/simple_cnn_diffusion.pth`. The saved `hidden_channels` value is used to reconstruct `SimpleCNN`, and `model.load_state_dict()` restores the trained weights.

The saved `num_steps`, `beta_start`, and `beta_end` values are used to reconstruct the same `SimpleNoiseScheduler` used during training.

The inference script then creates random tensors with shape:

```text
(number_of_images, 1, 28, 28)
```

Starting at timestep 199, the program repeatedly performs the following operations:

1. Passes the current noisy image through the CNN.
2. Predicts the noise contained in the image.
3. Uses `scheduler.sample_prev_step()` to estimate the image at the previous timestep.
4. Repeats the process until timestep 0.

### Initial random-noise images

![Three initial random-noise images](out/starting_noise_3.png)

The initial images contain Gaussian noise without meaningful digit structure.

### Final images from three noise samples

![Generated images from three noise samples](out/generated_from_3_noise.png)

The three final images contain bright, connected stroke patterns against dark backgrounds. The random pixel-level appearance of the initial noise has been substantially reduced. However, the outputs are distorted and do not form clearly recognizable handwritten digits.

The first sample contains several overlapping bright regions. The second sample contains crossing diagonal and vertical strokes. The third sample contains a curved upper region and a brighter lower-right stroke. These patterns demonstrate that reverse diffusion introduced spatial structure, but the generated samples remain ambiguous.

### Additional 3×3 generated grid

![Generated 3 by 3 image grid](out/generated_grid_3x3.png)

The 3×3 grid shows similar behavior across nine independent noise samples. Most samples contain concentrated white or gray strokes surrounded by black backgrounds. Some samples contain loops or curved structures that weakly resemble parts of handwritten digits. Others contain irregular lines and disconnected regions.

The samples are not merely random white noise because the output pixels have been organized into connected shapes. However, none of the nine samples is consistently as clear or recognizable as an original MNIST digit.

---

## Part 5: Analysis and interpretation

### Did the model learn the denoising task?

The model learned part of the denoising task, but the qualitative generation quality is limited. The decreasing training loss shows that the CNN became more accurate at predicting the Gaussian noise used during training. The generated images also contain more organized shapes and less random pixel-level variation than the starting noise.

However, successful noise prediction did not produce consistently recognizable handwritten digits. The generated samples contain distorted stroke patterns, overlapping shapes, and residual artifacts. Therefore, the model learned useful denoising behavior, but it did not learn the MNIST image distribution well enough to generate high-quality digits.

### Was training stable?

Training appears stable. The loss fell from `0.208169` to `0.088878`, with the largest reduction occurring during the early epochs. The loss later reached a plateau around `0.088` to `0.090`. There were no extreme increases, numerical errors, or divergence during the 100 epochs.

The small epoch-to-epoch fluctuations near the plateau are reasonable because random timesteps and Gaussian noise are sampled throughout training.

### Comparison of clean, noisy, and generated images

The clean MNIST images contain clear, narrow strokes that form recognizable digits. The forward-diffusion examples show that increasing the timestep adds more visible Gaussian noise and gradually obscures those strokes.

The generated images demonstrate the reverse process. Instead of beginning with a recognizable digit, inference begins with random Gaussian noise. The trained CNN repeatedly estimates and removes noise, transforming the initial random textures into connected, high-contrast shapes. The final images recover some image structure, but the recovered structure does not consistently match complete MNIST digits. This demonstrates that reducing noise alone is not sufficient. The network must also learn a strong representation of the underlying digit distribution.

### Model limitations

An important limitation is that this beginner CNN does not receive the current timestep as an input. The same CNN must predict noise at every diffusion level without being told whether the input contains a small, medium, or large amount of noise.

More advanced diffusion models use timestep embeddings so that the network can adjust its prediction according to the current noise level. They also commonly use U-Net architectures with downsampling, upsampling, skip connections, and more feature channels.

The simple architecture used in this assignment is sufficient to demonstrate forward diffusion, noise prediction, checkpoint saving, and reverse diffusion. However, its limited capacity and lack of timestep conditioning likely contributed to the distorted generated samples.

---

## Project structure

```text
assignment7/
├── data/
│   └── simple_cnn_diffusion.pth
├── models/
│   └── cnn.py
├── out/
│   ├── clean_and_noisy.png
│   ├── first_3_clean.png
│   ├── generated_from_3_noise.png
│   ├── generated_grid_3x3.png
│   ├── loss_history.csv
│   ├── starting_noise_3.png
│   └── training_loss.png
├── schedulers/
│   └── simple_noise_scheduler.py
├── 0_download_mnist.py
├── 1_train_simple_diffusion.py
├── 2_inference_simple_diffusion.py
├── README.md
└── requirements.txt
```

The downloaded MNIST dataset is not included in the repository. Running `0_download_mnist.py` recreates `data/MNIST/` automatically.

## Reproducibility

The source code required to reproduce the experiment is included as ordinary Python files. The Python scripts do not need to be converted to JSON or CSV.

The following files are needed to reproduce training and inference:

- `0_download_mnist.py`
- `1_train_simple_diffusion.py`
- `2_inference_simple_diffusion.py`
- `models/cnn.py`
- `schedulers/simple_noise_scheduler.py`
- `requirements.txt`

The following files preserve the completed experiment:

- `data/simple_cnn_diffusion.pth`, containing trained model weights and configuration
- `out/loss_history.csv`, containing the loss for all 100 epochs
- `out/*.png`, containing dataset, noise, loss, and inference visualizations

Because random seeds are set in the training and inference scripts, rerunning the code under the same software and hardware configuration should produce reproducible or closely comparable results. Some small numerical differences may still occur between CPU and GPU execution.