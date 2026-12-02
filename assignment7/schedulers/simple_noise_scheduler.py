from __future__ import annotations

import torch


class SimpleNoiseScheduler:
    """Implement a minimal DDPM-style linear noise schedule.

    The scheduler supports both:
    1. Forward diffusion for adding Gaussian noise.
    2. Reverse diffusion for estimating the previous timestep.
    """

    def __init__(
        self,
        num_steps: int = 200,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str | torch.device = "cpu",
    ) -> None:
        """Create the diffusion schedule.

        Args:
            num_steps: Total number of diffusion timesteps.
            beta_start: Noise variance at the beginning of the schedule.
            beta_end: Noise variance at the end of the schedule.
            device: CPU or CUDA device used to store scheduler tensors.
        """

        # Store the total number of diffusion steps.
        self.num_steps = num_steps

        # Convert the device argument to a PyTorch device object.
        self.device = torch.device(device)

        # Create a linearly increasing sequence of beta values.
        # Beta controls how much new noise is introduced at each step.
        self.betas = torch.linspace(
            beta_start,
            beta_end,
            num_steps,
            device=self.device,
        )

        # Alpha represents the proportion of the previous image
        # retained at each diffusion step.
        self.alphas = 1.0 - self.betas

        # alpha_bars[t] is the cumulative product of alpha values
        # from timestep zero through timestep t.
        #
        # This allows a noisy image at any timestep to be created
        # directly from the original clean image.
        self.alpha_bars = torch.cumprod(
            self.alphas,
            dim=0,
        )

    def add_noise(
        self,
        clean_images: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Add Gaussian noise to clean images at selected timesteps.

        Args:
            clean_images: Original images with shape
                (batch_size, channels, height, width).
            timesteps: One diffusion timestep for each image.
            noise: Optional pre-generated Gaussian noise. If no
                noise is supplied, new random noise is generated.

        Returns:
            Noisy images with the same shape as clean_images.
        """

        # Generate Gaussian noise when the caller does not provide it.
        if noise is None:
            noise = torch.randn_like(clean_images)

        # Convert timestep values to integer indices and flatten
        # them into a one-dimensional tensor.
        timesteps = timesteps.long().view(-1)

        # Select the cumulative alpha value for every image.
        #
        # Reshape from (batch_size,) to (batch_size, 1, 1, 1)
        # so each value can be broadcast across the image's
        # channel, height, and width dimensions.
        alpha_bar_t = self.alpha_bars[timesteps].view(
            -1,
            1,
            1,
            1,
        )

        # Apply the forward-diffusion equation:
        #
        # x_t = sqrt(alpha_bar_t) * x_0
        #       + sqrt(1 - alpha_bar_t) * noise
        #
        # The clean-image contribution decreases as the timestep
        # increases, while the noise contribution increases.
        return (
            torch.sqrt(alpha_bar_t) * clean_images
            + torch.sqrt(1.0 - alpha_bar_t) * noise
        )

    def sample_prev_step(
        self,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
        predicted_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate images at the preceding diffusion timestep.

        Args:
            noisy_images: Current images x_t.
            timesteps: Current timestep for each image.
            predicted_noise: Noise predicted by the CNN.

        Returns:
            Estimated images x_(t-1).
        """

        # Convert timestep values to integer indices and flatten them.
        timesteps = timesteps.long().view(-1)

        # Select beta, alpha, and cumulative alpha values for
        # every image in the batch.
        beta_t = self.betas[timesteps].view(-1, 1, 1, 1)
        alpha_t = self.alphas[timesteps].view(-1, 1, 1, 1)
        alpha_bar_t = self.alpha_bars[timesteps].view(
            -1,
            1,
            1,
            1,
        )

        # Calculate the mean of the reverse-process distribution.
        # The predicted Gaussian noise is removed from x_t to obtain
        # an estimate of the image at the previous timestep.
        mean = (
            noisy_images
            - (
                beta_t
                / torch.sqrt(1.0 - alpha_bar_t)
            )
            * predicted_noise
        ) / torch.sqrt(alpha_t)

        # Initialize alpha_bar_prev to one.
        #
        # At timestep zero, there is no previous cumulative alpha
        # value, so one is used as the boundary condition.
        alpha_bar_prev = torch.ones_like(
            timesteps,
            dtype=self.alpha_bars.dtype,
            device=noisy_images.device,
        )

        # Identify images whose timestep is greater than zero.
        nonzero_timesteps = timesteps > 0

        # For nonzero timesteps, retrieve alpha_bar at timestep t - 1.
        alpha_bar_prev[nonzero_timesteps] = self.alpha_bars[
            timesteps[nonzero_timesteps] - 1
        ]

        # Reshape the values so they broadcast across image dimensions.
        alpha_bar_prev = alpha_bar_prev.view(-1, 1, 1, 1)

        # Compute the posterior variance used during reverse diffusion.
        posterior_variance = (
            beta_t
            * (1.0 - alpha_bar_prev)
            / (1.0 - alpha_bar_t)
        )

        # Prevent numerical problems when taking the square root.
        posterior_variance = torch.clamp(
            posterior_variance,
            min=1e-20,
        )

        # Generate random Gaussian noise for stochastic sampling.
        noise = torch.randn_like(noisy_images)

        # Create a mask that is one for t > 0 and zero for t = 0.
        # No random noise should be introduced after the final step.
        noise_mask = nonzero_timesteps.float().view(
            -1,
            1,
            1,
            1,
        )

        # Return the estimated previous image.
        return (
            mean
            + torch.sqrt(posterior_variance)
            * noise
            * noise_mask
        )