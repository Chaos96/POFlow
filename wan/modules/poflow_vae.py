# Copyright 2024-2025 POFlow Implementation
"""
POFlow-enhanced VAE with CBOP (Chunk-Boundary Object Preservation).

Extends WanVAE with object-level latent continuity enforcement across
temporal chunk boundaries.
"""

import logging

import torch
import torch.nn as nn
from typing import List, Optional, Tuple

from .poflow_losses import CBOPLoss
from .vae import WanVAE


class POFlowVAE(nn.Module):
    """
    POFlow-enhanced Wan VAE with CBOP loss.

    Wraps the standard WanVAE and adds chunk-boundary object preservation
    capabilities for training.

    Args:
        base_vae: Base WanVAE instance
        lambda_cb: Weight for CBOP loss (default: 10.0)
        tau_iou: IoU threshold for object matching (default: 0.5)
        tau_c: Temperature for contrastive loss (default: 0.07)
        enable_cbop: Whether to enable CBOP loss (default: True)
    """

    def __init__(
        self,
        base_vae: WanVAE,
        lambda_cb: float = 10.0,
        tau_iou: float = 0.5,
        tau_c: float = 0.07,
        enable_cbop: bool = True
    ):
        super().__init__()
        self.base_vae = base_vae
        self.enable_cbop = enable_cbop

        # CBOP loss module
        if enable_cbop:
            self.cbop_loss = CBOPLoss(
                lambda_cb=lambda_cb,
                tau_iou=tau_iou,
                tau_c=tau_c
            )
        else:
            self.cbop_loss = None

        self.dtype = base_vae.dtype
        self.device = base_vae.device

    def encode(self, videos: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Encode videos to latent space.

        Args:
            videos: List of video tensors, each [C, T, H, W]

        Returns:
            List of latent tensors, each [C, T, H_latent, W_latent]
        """
        return self.base_vae.encode(videos)

    def decode(self, latents: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Decode latents to video space.

        Args:
            latents: List of latent tensors, each [C, T, H_latent, W_latent]

        Returns:
            List of video tensors, each [C, T, H, W]
        """
        return self.base_vae.decode(latents)

    def encode_with_cbop(
        self,
        videos: List[torch.Tensor],
        chunk_size: int = 81,
        object_masks: Optional[List[List[torch.Tensor]]] = None
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """
        Encode videos with CBOP loss computation.

        Args:
            videos: List of video tensors, each [C, T, H, W]
            chunk_size: Number of frames per chunk (default: 81)
            object_masks: Optional list of object masks per video.
                         Each element is a list of masks for that video,
                         where each mask is [T, H, W]

        Returns:
            Tuple of (encoded_latents, cbop_loss)
        """
        if not self.enable_cbop or object_masks is None:
            latents = self.encode(videos)
            return latents, torch.tensor(0.0, device=self.device)

        # Encode all videos
        latents = self.encode(videos)

        # Compute CBOP loss at chunk boundaries
        total_cbop_loss = 0.0
        num_boundaries = 0

        for video_idx, (video, video_latents) in enumerate(zip(videos, latents)):
            T = video.size(1)
            num_chunks = (T + chunk_size - 1) // chunk_size

            if num_chunks <= 1:
                continue

            # Get masks for this video
            video_object_masks = object_masks[video_idx] if video_idx < len(object_masks) else []

            # Process each chunk boundary
            for chunk_idx in range(num_chunks - 1):
                chunk_end = min((chunk_idx + 1) * chunk_size, T)
                next_chunk_start = chunk_end

                if next_chunk_start >= T:
                    break

                # Get latents at boundary: shape [C, H, W]
                latent_k_L = video_latents[:, chunk_end - 1, :, :]
                latent_k1_1 = video_latents[:, next_chunk_start, :, :]

                # Add batch dimension: [1, C, H, W]
                latent_k_L = latent_k_L.unsqueeze(0)
                latent_k1_1 = latent_k1_1.unsqueeze(0)

                # Get object masks at boundary frames
                masks_k_L = []
                masks_k1_1 = []

                for obj_mask in video_object_masks:
                    # obj_mask has shape [T, H, W]
                    if chunk_end - 1 < obj_mask.size(0):
                        mask_last = obj_mask[chunk_end - 1]  # [H, W]
                        mask_last = mask_last.unsqueeze(0)  # [1, H, W]
                        masks_k_L.append(mask_last)

                    if next_chunk_start < obj_mask.size(0):
                        mask_next = obj_mask[next_chunk_start]  # [H, W]
                        mask_next = mask_next.unsqueeze(0)  # [1, H, W]
                        masks_k1_1.append(mask_next)

                # Compute CBOP loss for this boundary
                if len(masks_k_L) > 0 and len(masks_k1_1) > 0:
                    cbop_result = self.cbop_loss(
                        latent_k_L,
                        latent_k1_1,
                        masks_k_L,
                        masks_k1_1
                    )

                    total_cbop_loss += cbop_result['total_loss']
                    num_boundaries += 1

        # Average CBOP loss across boundaries
        if num_boundaries > 0:
            avg_cbop_loss = total_cbop_loss / num_boundaries
        else:
            avg_cbop_loss = torch.tensor(0.0, device=self.device)

        return latents, avg_cbop_loss

    def forward(
        self,
        videos: List[torch.Tensor],
        chunk_size: int = 81,
        object_masks: Optional[List[List[torch.Tensor]]] = None,
        return_cbop_loss: bool = False
    ) -> Tuple[List[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass through VAE with optional CBOP loss.

        Args:
            videos: List of video tensors, each [C, T, H, W]
            chunk_size: Number of frames per chunk
            object_masks: Optional object masks for CBOP loss
            return_cbop_loss: Whether to compute and return CBOP loss

        Returns:
            Tuple of (reconstructed_videos, cbop_loss)
            cbop_loss is None if return_cbop_loss=False
        """
        if return_cbop_loss and self.enable_cbop:
            latents, cbop_loss = self.encode_with_cbop(videos, chunk_size, object_masks)
            reconstructed = self.decode(latents)
            return reconstructed, cbop_loss
        else:
            latents = self.encode(videos)
            reconstructed = self.decode(latents)
            return reconstructed, None

    def get_latent_size(self, video_size: Tuple[int, int]) -> Tuple[int, int]:
        """
        Get latent spatial dimensions for given video size.

        Args:
            video_size: (H, W) of video frames

        Returns:
            (H_latent, W_latent) with downsampling factor of 8
        """
        h, w = video_size
        return (h // 8, w // 8)


def create_poflow_vae(
    vae_path: str,
    z_dim: int = 16,
    dtype: torch.dtype = torch.float,
    device: str = "cuda",
    enable_cbop: bool = True,
    lambda_cb: float = 10.0,
    tau_iou: float = 0.5,
    tau_c: float = 0.07
) -> POFlowVAE:
    """
    Create POFlow-enhanced VAE from checkpoint.

    Args:
        vae_path: Path to base VAE checkpoint
        z_dim: Latent dimension (default: 16)
        dtype: Data type for computation
        device: Device to load model on
        enable_cbop: Whether to enable CBOP loss
        lambda_cb: CBOP loss weight
        tau_iou: IoU threshold for object matching
        tau_c: Contrastive loss temperature

    Returns:
        POFlowVAE instance
    """
    # Create base VAE
    base_vae = WanVAE(
        z_dim=z_dim,
        vae_pth=vae_path,
        dtype=dtype,
        device=device
    )

    # Wrap with POFlow enhancements
    poflow_vae = POFlowVAE(
        base_vae=base_vae,
        lambda_cb=lambda_cb,
        tau_iou=tau_iou,
        tau_c=tau_c,
        enable_cbop=enable_cbop
    )

    logging.info(f"Created POFlow VAE with CBOP {'enabled' if enable_cbop else 'disabled'}")

    return poflow_vae
