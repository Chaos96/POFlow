# Copyright 2024-2025 POFlow Implementation
"""
POFlow-enhanced sampling with Object-Persistence Guided Denoising.

Provides sampling functions with gradient-based guidance for object persistence.
"""

import torch
import torch.nn.functional as F
from typing import List, Optional, Callable, Tuple


class POFlowGuidedSampler:
    """
    POFlow guided sampler with persistence-aware gradient guidance.

    Implements OP-Guided sampling that prevents object collapse during
    flow-matching sampling through targeted gradient guidance.

    Args:
        base_scheduler: Base flow-matching scheduler (e.g., FlowDPMSolverMultistepScheduler)
        lambda_g: Guidance strength (default: 800.0)
        tau_p: Persistence threshold for guidance activation (default: 0.3)
        enable_guidance: Whether to enable persistence guidance (default: True)
    """

    def __init__(
        self,
        base_scheduler,
        lambda_g: float = 800.0,
        tau_p: float = 0.3,
        enable_guidance: bool = True
    ):
        self.base_scheduler = base_scheduler
        self.lambda_g = lambda_g
        self.tau_p = tau_p
        self.enable_guidance = enable_guidance

    def guided_step(
        self,
        model_output: torch.Tensor,
        timestep: torch.Tensor,
        sample: torch.Tensor,
        persistence_gradient: Optional[torch.Tensor] = None,
        return_dict: bool = True
    ):
        """
        Perform one sampling step with optional persistence guidance.

        Args:
            model_output: Velocity prediction from model
            timestep: Current timestep
            sample: Current noisy sample
            persistence_gradient: Optional gradient for persistence guidance
            return_dict: Whether to return dict or tuple

        Returns:
            Previous sample (denoised) or SchedulerOutput
        """
        # Standard step from base scheduler
        if hasattr(self.base_scheduler, 'step'):
            prev_sample = self.base_scheduler.step(
                model_output=model_output,
                timestep=timestep,
                sample=sample,
                return_dict=False
            )[0]
        else:
            # Fallback: simple Euler step for flow matching
            # dx/dt = v(x, t)
            # x_{t-dt} = x_t + v(x_t, t) * dt
            dt = self.compute_timestep_delta(timestep)
            prev_sample = sample + model_output * dt

        # Apply persistence guidance if provided
        if self.enable_guidance and persistence_gradient is not None:
            # Add gradient term: x_{t-dt} += lambda_g * grad
            prev_sample = prev_sample + self.lambda_g * persistence_gradient

        if return_dict:
            return {'prev_sample': prev_sample}
        else:
            return (prev_sample,)

    def compute_timestep_delta(self, timestep: torch.Tensor) -> float:
        """
        Compute timestep delta for integration.

        Args:
            timestep: Current timestep tensor

        Returns:
            Delta t for this step
        """
        if hasattr(self.base_scheduler, 'timesteps'):
            timesteps = self.base_scheduler.timesteps
            current_idx = (timesteps == timestep).nonzero(as_tuple=True)[0]

            if len(current_idx) > 0 and current_idx[0] < len(timesteps) - 1:
                dt = (timesteps[current_idx[0] + 1] - timesteps[current_idx[0]]).item()
                return abs(dt)

        # Default: assume uniform spacing
        if hasattr(self.base_scheduler, 'config'):
            num_steps = self.base_scheduler.config.num_train_timesteps
            return -1.0 / num_steps
        else:
            return -0.001  # Small default step

    def __call__(
        self,
        model_fn: Callable,
        initial_sample: torch.Tensor,
        persistence_model: Optional[Callable] = None,
        object_masks: Optional[List[torch.Tensor]] = None,
        grid_sizes: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_lens: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        freqs: Optional[torch.Tensor] = None,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        negative_prompt_embeds: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Full sampling loop with persistence guidance.

        Args:
            model_fn: Function to call model, signature: (x, e, seq_lens, grid_sizes, freqs, context, context_lens)
            initial_sample: Initial noise [B, L, C]
            persistence_model: Optional persistence prediction model
            object_masks: Optional list of object masks for guidance
            grid_sizes: Grid sizes [B, 3]
            context: Text/image context
            context_lens: Context lengths
            seq_lens: Sequence lengths
            freqs: RoPE frequencies
            num_inference_steps: Number of sampling steps
            guidance_scale: Classifier-free guidance scale
            negative_prompt_embeds: Optional negative prompt embeddings

        Returns:
            Denoised sample [B, L, C]
        """
        # Set timesteps
        self.base_scheduler.set_timesteps(num_inference_steps, device=initial_sample.device)
        timesteps = self.base_scheduler.timesteps

        # Initialize sample
        sample = initial_sample

        # Sampling loop
        for i, t in enumerate(timesteps):
            # Expand timestep
            timestep = t.expand(sample.shape[0])

            # Create time embedding (simplified, adapt to your model)
            e = self.create_time_embedding(timestep, sample.shape[-1])

            # Model prediction
            if guidance_scale > 1.0 and negative_prompt_embeds is not None:
                # Classifier-free guidance
                model_output_cond = model_fn(
                    sample, e, seq_lens, grid_sizes, freqs, context, context_lens
                )
                model_output_uncond = model_fn(
                    sample, e, seq_lens, grid_sizes, freqs, negative_prompt_embeds, context_lens
                )
                model_output = model_output_uncond + guidance_scale * (model_output_cond - model_output_uncond)
            else:
                model_output = model_fn(
                    sample, e, seq_lens, grid_sizes, freqs, context, context_lens
                )

            # Compute persistence gradient if enabled
            persistence_gradient = None
            if self.enable_guidance and persistence_model is not None and object_masks is not None:
                # Enable gradients on sample
                sample_with_grad = sample.detach().requires_grad_(True)

                # Compute persistence gradient
                persistence_gradient = persistence_model.compute_persistence_gradient(
                    sample_with_grad,
                    object_masks,
                    grid_sizes,
                    threshold=self.tau_p
                )

                # Detach sample
                sample = sample.detach()

            # Perform guided step
            result = self.guided_step(
                model_output=model_output,
                timestep=t,
                sample=sample,
                persistence_gradient=persistence_gradient,
                return_dict=False
            )
            sample = result[0]

        return sample

    def create_time_embedding(self, timestep: torch.Tensor, dim: int) -> torch.Tensor:
        """
        Create time embedding for model.

        Args:
            timestep: Timestep tensor [B]
            dim: Embedding dimension

        Returns:
            Time embedding [B, 6, dim]
        """
        # Simplified sinusoidal embedding
        half_dim = dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timestep.device) * -emb)
        emb = timestep[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        # Expand to [B, 6, dim] format expected by Wan model
        emb = emb.unsqueeze(1).expand(-1, 6, -1)

        if emb.shape[-1] < dim:
            # Pad if needed
            padding = dim - emb.shape[-1]
            emb = F.pad(emb, (0, padding))
        elif emb.shape[-1] > dim:
            # Truncate if needed
            emb = emb[..., :dim]

        return emb


def create_poflow_sampler(
    base_scheduler,
    lambda_g: float = 800.0,
    tau_p: float = 0.3,
    enable_guidance: bool = True
) -> POFlowGuidedSampler:
    """
    Create POFlow guided sampler.

    Args:
        base_scheduler: Base flow-matching scheduler
        lambda_g: Guidance strength
        tau_p: Persistence threshold
        enable_guidance: Whether to enable guidance

    Returns:
        POFlowGuidedSampler instance
    """
    return POFlowGuidedSampler(
        base_scheduler=base_scheduler,
        lambda_g=lambda_g,
        tau_p=tau_p,
        enable_guidance=enable_guidance
    )
