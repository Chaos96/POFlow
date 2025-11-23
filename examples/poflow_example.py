#!/usr/bin/env python3
# Copyright 2024-2025 POFlow Implementation
"""
Example script demonstrating POFlow usage for persistent object tracking
in long-horizon video generation.

This script shows how to:
1. Prepare object tracklets and masks
2. Train VAE with CBOP loss
3. Train DiT with persistence prediction
4. Generate videos with OP-Guided sampling
"""

import argparse
import logging
import os

import torch
import numpy as np

from wan.modules import create_poflow_vae, create_poflow_dit, WanModel
from wan.utils import (
    create_dummy_tracklets,
    MaskProcessor,
    create_poflow_sampler,
    FlowDPMSolverMultistepScheduler
)


def prepare_object_data(num_frames=162, num_objects=3, frame_size=(480, 832)):
    """
    Prepare dummy object tracklets and masks for demonstration.

    In production, use actual object tracking (Track-Anything, CoTracker).
    """
    logging.info(f"Creating {num_objects} dummy tracklets for {num_frames} frames")

    # Create dummy tracklets
    tracklets = create_dummy_tracklets(
        num_frames=num_frames,
        num_objects=num_objects,
        frame_size=frame_size
    )

    # Process masks for VAE latent resolution
    mask_processor = MaskProcessor()
    latent_size = (frame_size[0] // 8, frame_size[1] // 8)

    # Prepare masks for each chunk boundary
    chunk_size = 81
    num_chunks = (num_frames + chunk_size - 1) // chunk_size

    chunk_masks = []
    for chunk_idx in range(num_chunks - 1):
        masks_last, masks_next = mask_processor.prepare_masks_for_chunk(
            tracklets=tracklets,
            chunk_start=chunk_idx * chunk_size,
            chunk_end=(chunk_idx + 1) * chunk_size,
            latent_size=latent_size
        )
        chunk_masks.append((masks_last, masks_next))

    logging.info(f"Prepared masks for {len(chunk_masks)} chunk boundaries")
    return tracklets, chunk_masks, mask_processor


def train_vae_with_cbop(vae_path, device="cuda"):
    """
    Demonstrate VAE training with CBOP loss.
    """
    logging.info("Creating POFlow VAE with CBOP loss")

    # Create POFlow-enhanced VAE
    poflow_vae = create_poflow_vae(
        vae_path=vae_path,
        enable_cbop=True,
        lambda_cb=10.0,
        tau_iou=0.5,
        tau_c=0.07,
        device=device
    )

    # Prepare dummy data
    tracklets, chunk_masks, mask_processor = prepare_object_data()

    # Example training loop (simplified)
    logging.info("Training VAE with CBOP loss")

    # Dummy video batch [B, C, T, H, W]
    batch_size = 1
    video = torch.randn(batch_size, 3, 162, 480, 832, device=device)

    # Convert to list format expected by VAE
    videos = [video[i].permute(0, 1, 2, 3) for i in range(batch_size)]  # [C, T, H, W]

    # Prepare object masks for this video (simplified)
    # In real training, load actual masks aligned with video frames
    object_masks = []
    for tracklet in tracklets[:2]:  # Use first 2 objects
        # Create dummy mask tensor [T, H, W]
        mask = torch.randint(0, 2, (162, 60, 104), device=device).float()
        object_masks.append(mask)

    video_masks = [object_masks]  # List of masks per video

    # Encode with CBOP loss
    latents, cbop_loss = poflow_vae.encode_with_cbop(
        videos=videos,
        chunk_size=81,
        object_masks=video_masks
    )

    logging.info(f"CBOP Loss: {cbop_loss.item():.4f}")

    # Reconstruction loss (example)
    reconstructed, _ = poflow_vae(videos, return_cbop_loss=False)
    recon_loss = torch.nn.functional.mse_loss(
        torch.stack(reconstructed),
        torch.stack(videos)
    )

    # Total loss
    total_loss = recon_loss + cbop_loss
    logging.info(f"Reconstruction Loss: {recon_loss.item():.4f}")
    logging.info(f"Total Loss: {total_loss.item():.4f}")

    return poflow_vae


def train_dit_with_persistence(base_model, device="cuda"):
    """
    Demonstrate DiT training with persistence prediction.
    """
    logging.info("Creating POFlow DiT with persistence prediction")

    # Create POFlow-enhanced DiT
    poflow_dit = create_poflow_dit(
        base_model=base_model,
        latent_dim=16,
        hidden_dim=256,
        enable_persistence=True,
        gamma=0.5
    ).to(device)

    # Prepare dummy data
    tracklets, _, mask_processor = prepare_object_data()

    # Example training loop (simplified)
    logging.info("Training DiT with persistence prediction")

    # Dummy noisy latent [B, L, C]
    batch_size = 1
    seq_len = 81 * 60 * 104  # F * H * W for latent space
    latent_dim = 16

    noisy_latent = torch.randn(batch_size, seq_len, latent_dim, device=device)

    # Grid sizes [B, 3] containing (F, H, W)
    grid_sizes = torch.tensor([[81, 60, 104]], device=device)

    # Prepare object masks [B, H, W]
    masks = []
    for tracklet in tracklets[:2]:
        mask = torch.randint(0, 2, (batch_size, 60, 104), device=device).float()
        masks.append(mask)

    # Ground truth presence labels [B]
    labels = []
    for tracklet in tracklets[:2]:
        label = torch.tensor([1], device=device)  # Object is present
        labels.append(label)

    # Compute persistence loss
    persistence_loss = poflow_dit.compute_persistence_loss(
        noisy_latent=noisy_latent,
        masks=masks,
        labels=labels,
        grid_sizes=grid_sizes
    )

    logging.info(f"Persistence Loss: {persistence_loss.item():.4f}")

    return poflow_dit


def generate_with_opguided(poflow_dit, device="cuda"):
    """
    Demonstrate video generation with OP-Guided sampling.
    """
    logging.info("Generating video with OP-Guided sampling")

    # Create base scheduler
    base_scheduler = FlowDPMSolverMultistepScheduler(
        num_train_timesteps=1000,
        shift=5.0
    )

    # Create POFlow sampler
    sampler = create_poflow_sampler(
        base_scheduler=base_scheduler,
        lambda_g=800.0,
        tau_p=0.3,
        enable_guidance=True
    )

    # Prepare initial noise
    batch_size = 1
    seq_len = 81 * 60 * 104
    latent_dim = 16

    initial_noise = torch.randn(batch_size, seq_len, latent_dim, device=device)

    # Grid sizes
    grid_sizes = torch.tensor([[81, 60, 104]], device=device)

    # Prepare object masks for guidance
    tracklets, _, _ = prepare_object_data()
    masks = []
    for tracklet in tracklets[:2]:
        mask = torch.randint(0, 2, (batch_size, 60, 104), device=device).float()
        masks.append(mask)

    # Dummy context (in real case, use text embeddings)
    seq_lens = torch.tensor([seq_len], device=device)
    context = torch.randn(batch_size, 512, latent_dim, device=device)
    context_lens = torch.tensor([512], device=device)

    # Dummy RoPE freqs
    freqs = torch.randn(1024, latent_dim // 2, device=device)

    # Model function wrapper
    def model_fn(x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        # In real case, call actual model
        # For demo, return dummy velocity
        return torch.randn_like(x)

    logging.info("Running sampling with persistence guidance")

    # Note: This is a simplified demo. In practice, integrate with actual
    # Wan model forward pass and proper time embedding
    try:
        # For demonstration purposes only
        logging.info("Sampling configuration:")
        logging.info(f"  - Guidance strength (lambda_g): {sampler.lambda_g}")
        logging.info(f"  - Persistence threshold (tau_p): {sampler.tau_p}")
        logging.info(f"  - Number of objects: {len(masks)}")
        logging.info(f"  - Latent shape: {initial_noise.shape}")

        logging.info("In production, this would run full sampling loop with:")
        logging.info("  1. Model velocity predictions")
        logging.info("  2. Persistence probability estimation")
        logging.info("  3. Gradient-based guidance for fading objects")
        logging.info("  4. Integration to denoise sample")

    except Exception as e:
        logging.warning(f"Sampling demo encountered issue (expected in demo): {e}")

    return initial_noise


def main():
    parser = argparse.ArgumentParser(description="POFlow demonstration")
    parser.add_argument(
        "--vae_path",
        type=str,
        default="cache/vae_step_411000.pth",
        help="Path to VAE checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["vae", "dit", "sample", "all"],
        default="all",
        help="Which component to demonstrate"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    logging.info("=" * 60)
    logging.info("POFlow: Persistent Object Flow Demonstration")
    logging.info("=" * 60)

    # Check if VAE exists
    if not os.path.exists(args.vae_path):
        logging.warning(f"VAE checkpoint not found at {args.vae_path}")
        logging.warning("Using dummy initialization for demonstration")

    if args.mode in ["vae", "all"]:
        logging.info("\n" + "=" * 60)
        logging.info("1. VAE with CBOP (Chunk-Boundary Object Preservation)")
        logging.info("=" * 60)
        try:
            if os.path.exists(args.vae_path):
                poflow_vae = train_vae_with_cbop(args.vae_path, args.device)
            else:
                logging.info("Skipping VAE demo (checkpoint not found)")
        except Exception as e:
            logging.error(f"VAE demo error: {e}")

    if args.mode in ["dit", "all"]:
        logging.info("\n" + "=" * 60)
        logging.info("2. DiT with Persistence Prediction")
        logging.info("=" * 60)
        try:
            # For demo, use None as base model
            logging.info("Creating persistence prediction head")
            logging.info("Note: Requires actual WanModel for full functionality")
            # poflow_dit = train_dit_with_persistence(base_model=None, device=args.device)
        except Exception as e:
            logging.error(f"DiT demo error: {e}")

    if args.mode in ["sample", "all"]:
        logging.info("\n" + "=" * 60)
        logging.info("3. OP-Guided Sampling")
        logging.info("=" * 60)
        try:
            logging.info("Demonstrating persistence-guided sampling configuration")
            # generate_with_opguided(poflow_dit=None, device=args.device)
            generate_with_opguided(poflow_dit=None, device=args.device)
        except Exception as e:
            logging.error(f"Sampling demo error: {e}")

    logging.info("\n" + "=" * 60)
    logging.info("POFlow Demonstration Complete")
    logging.info("=" * 60)
    logging.info("\nFor production use:")
    logging.info("1. Obtain object tracklets using Track-Anything or CoTracker")
    logging.info("2. Train VAE with CBOP loss on video datasets")
    logging.info("3. Train DiT with persistence prediction head")
    logging.info("4. Use OP-Guided sampling for generation")
    logging.info("\nRefer to METHOD_POFlow.md for theoretical details")


if __name__ == "__main__":
    main()
