# Copyright 2024-2025 POFlow Implementation
"""
POFlow-enhanced DiT model with Object-Persistence Guided Denoising.

Adds lightweight persistence prediction head to the flow-matching model
for object presence detection during sampling.
"""

import torch
import torch.nn as nn
from typing import List, Optional, Tuple

from .model import WanModel
from .poflow_losses import PersistencePredictionHead, PersistenceLoss


class POFlowDiT(nn.Module):
    """
    POFlow-enhanced DiT with persistence prediction.

    Wraps the standard WanModel and adds object persistence prediction
    capability for OP-Guided sampling.

    Args:
        base_model: Base WanModel instance
        latent_dim: Dimension of latent features (default: 16 for Wan VAE)
        hidden_dim: Hidden dimension for persistence MLP (default: 256)
        enable_persistence: Whether to enable persistence prediction (default: True)
        gamma: Weight for persistence loss (default: 0.5)
    """

    def __init__(
        self,
        base_model: WanModel,
        latent_dim: int = 16,
        hidden_dim: int = 256,
        enable_persistence: bool = True,
        gamma: float = 0.5
    ):
        super().__init__()
        self.base_model = base_model
        self.enable_persistence = enable_persistence
        self.latent_dim = latent_dim

        # Persistence prediction head
        if enable_persistence:
            self.persistence_head = PersistencePredictionHead(
                latent_dim=latent_dim,
                hidden_dim=hidden_dim
            )
            self.persistence_loss = PersistenceLoss(gamma=gamma)
        else:
            self.persistence_head = None
            self.persistence_loss = None

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        context: torch.Tensor,
        context_lens: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass through base DiT model.

        Args:
            x: Noisy latent tensor [B, L, C]
            e: Time embedding [B, 6, C]
            seq_lens: Sequence lengths [B]
            grid_sizes: Grid sizes [B, 3] (F, H, W)
            freqs: RoPE frequencies
            context: Text/image context [B, L_ctx, C]
            context_lens: Context lengths [B]

        Returns:
            Velocity prediction [B, L, C]
        """
        return self.base_model(x, e, seq_lens, grid_sizes, freqs, context, context_lens)

    def predict_persistence(
        self,
        noisy_latent: torch.Tensor,
        masks: List[torch.Tensor],
        grid_sizes: torch.Tensor
    ) -> List[torch.Tensor]:
        """
        Predict object persistence probabilities.

        Args:
            noisy_latent: Noisy latent at timestep t, shape [B, L, C]
            masks: List of object masks, each [B, H, W]
            grid_sizes: Grid sizes [B, 3] containing (F, H, W)

        Returns:
            List of persistence probabilities, each [B, 1]
        """
        if not self.enable_persistence or self.persistence_head is None:
            return []

        B, L, C = noisy_latent.shape

        # Extract spatial dimensions from grid_sizes
        # grid_sizes: [B, 3] where second dim is (F, H, W)
        F = grid_sizes[0, 0].item()
        H = grid_sizes[0, 1].item()
        W = grid_sizes[0, 2].item()

        # For simplicity, use first frame (or average over frames)
        # Reshape to [B*F, H*W, C]
        latent_reshaped = noisy_latent.view(B, F, H, W, C)

        # Use first frame for persistence prediction
        # Shape: [B, C, H, W]
        latent_frame = latent_reshaped[:, 0, :, :, :].permute(0, 3, 1, 2)

        # Predict persistence for each object
        predictions = self.persistence_head(latent_frame, masks)

        return predictions

    def compute_persistence_loss(
        self,
        noisy_latent: torch.Tensor,
        masks: List[torch.Tensor],
        labels: List[torch.Tensor],
        grid_sizes: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute persistence prediction loss.

        Args:
            noisy_latent: Noisy latent [B, L, C]
            masks: List of object masks
            labels: List of ground truth presence labels
            grid_sizes: Grid sizes [B, 3]

        Returns:
            Persistence loss scalar
        """
        if not self.enable_persistence:
            return torch.tensor(0.0, device=noisy_latent.device)

        predictions = self.predict_persistence(noisy_latent, masks, grid_sizes)

        if len(predictions) == 0:
            return torch.tensor(0.0, device=noisy_latent.device)

        loss = self.persistence_loss(predictions, labels)
        return loss

    def compute_persistence_gradient(
        self,
        noisy_latent: torch.Tensor,
        masks: List[torch.Tensor],
        grid_sizes: torch.Tensor,
        threshold: float = 0.3
    ) -> Optional[torch.Tensor]:
        """
        Compute gradient for persistence-guided sampling.

        Args:
            noisy_latent: Noisy latent [B, L, C], requires_grad=True
            masks: List of object masks
            grid_sizes: Grid sizes [B, 3]
            threshold: Persistence threshold (default: 0.3)

        Returns:
            Gradient tensor [B, L, C] or None if no fading objects
        """
        if not self.enable_persistence or len(masks) == 0:
            return None

        # Predict persistence probabilities
        predictions = self.predict_persistence(noisy_latent, masks, grid_sizes)

        # Find objects predicted to be fading
        fading_objects = []
        for i, pred in enumerate(predictions):
            if pred.mean() < threshold:
                fading_objects.append(i)

        if len(fading_objects) == 0:
            return None

        # Compute gradient of log probability for fading objects
        total_log_prob = 0.0
        for obj_idx in fading_objects:
            pred = predictions[obj_idx]
            # log p(present)
            log_prob = torch.log(pred + 1e-8)
            total_log_prob += log_prob.mean()

        # Compute gradient
        if noisy_latent.requires_grad:
            grad = torch.autograd.grad(
                outputs=total_log_prob,
                inputs=noisy_latent,
                create_graph=False,
                retain_graph=False
            )[0]
        else:
            # Enable gradients temporarily
            noisy_latent.requires_grad_(True)
            grad = torch.autograd.grad(
                outputs=total_log_prob,
                inputs=noisy_latent,
                create_graph=False,
                retain_graph=False
            )[0]
            noisy_latent.requires_grad_(False)

        return grad


def create_poflow_dit(
    base_model: WanModel,
    latent_dim: int = 16,
    hidden_dim: int = 256,
    enable_persistence: bool = True,
    gamma: float = 0.5
) -> POFlowDiT:
    """
    Create POFlow-enhanced DiT model.

    Args:
        base_model: Base WanModel instance
        latent_dim: Latent feature dimension
        hidden_dim: Hidden dimension for persistence MLP
        enable_persistence: Whether to enable persistence prediction
        gamma: Persistence loss weight

    Returns:
        POFlowDiT instance
    """
    poflow_dit = POFlowDiT(
        base_model=base_model,
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        enable_persistence=enable_persistence,
        gamma=gamma
    )

    return poflow_dit
