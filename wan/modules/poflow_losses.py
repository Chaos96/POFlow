# Copyright 2024-2025 POFlow Implementation
"""
POFlow: Persistent Object Flow for Long-Horizon Video Generation
CBOP (Chunk-Boundary Object Preservation) Loss Implementation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBOPLoss(nn.Module):
    """
    Chunk-Boundary Object Preservation Loss

    Enforces object-level latent continuity across temporal chunk boundaries
    through L2 consistency and InfoNCE contrastive losses.

    Args:
        lambda_cb: Weight for CBOP loss (default: 10.0)
        tau_iou: IoU threshold for boundary object matching (default: 0.5)
        tau_c: Temperature for InfoNCE contrastive loss (default: 0.07)
        epsilon: Small constant for numerical stability (default: 1e-6)
    """

    def __init__(self, lambda_cb=10.0, tau_iou=0.5, tau_c=0.07, epsilon=1e-6):
        super().__init__()
        self.lambda_cb = lambda_cb
        self.tau_iou = tau_iou
        self.tau_c = tau_c
        self.epsilon = epsilon

    def extract_object_embedding(self, latent, mask):
        """
        Extract object-centric latent embedding using masked average pooling.

        Args:
            latent: Latent tensor, shape [B, C, H, W]
            mask: Binary mask tensor, shape [B, 1, H, W] or [B, H, W]

        Returns:
            Object embedding, shape [B, C]
        """
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)

        # Ensure mask is on same device as latent
        mask = mask.to(latent.device).float()

        # Masked average pooling: sum over spatial dims / mask area
        masked_sum = (latent * mask).sum(dim=(2, 3))
        mask_area = mask.sum(dim=(2, 3)) + self.epsilon

        embedding = masked_sum / mask_area
        return embedding

    def compute_mask_iou(self, mask1, mask2):
        """
        Compute IoU between two masks.

        Args:
            mask1, mask2: Binary masks, shape [B, H, W] or [B, 1, H, W]

        Returns:
            IoU score, shape [B]
        """
        if mask1.dim() == 4:
            mask1 = mask1.squeeze(1)
        if mask2.dim() == 4:
            mask2 = mask2.squeeze(1)

        intersection = (mask1 * mask2).sum(dim=(1, 2))
        union = ((mask1 + mask2) > 0).float().sum(dim=(1, 2))

        iou = intersection / (union + self.epsilon)
        return iou

    def l2_consistency_loss(self, embeddings_k_L, embeddings_k1_1):
        """
        L2 consistency loss between boundary embeddings.

        Args:
            embeddings_k_L: Object embeddings from end of chunk k, shape [N, C]
            embeddings_k1_1: Object embeddings from start of chunk k+1, shape [N, C]

        Returns:
            L2 loss scalar
        """
        return F.mse_loss(embeddings_k_L, embeddings_k1_1)

    def infonce_contrastive_loss(self, embeddings_k_L, embeddings_k1_1):
        """
        InfoNCE contrastive loss for object embedding alignment.

        Args:
            embeddings_k_L: Object embeddings from end of chunk k, shape [N, C]
            embeddings_k1_1: Object embeddings from start of chunk k+1, shape [N, C]

        Returns:
            Contrastive loss scalar
        """
        N = embeddings_k_L.size(0)

        # Normalize embeddings
        emb_k_L_norm = F.normalize(embeddings_k_L, dim=1)
        emb_k1_1_norm = F.normalize(embeddings_k1_1, dim=1)

        # Compute similarity matrix: [N, N]
        sim_matrix = torch.mm(emb_k_L_norm, emb_k1_1_norm.t()) / self.tau_c

        # Labels: diagonal elements are positive pairs
        labels = torch.arange(N, device=sim_matrix.device)

        # Cross-entropy loss (InfoNCE)
        loss = F.cross_entropy(sim_matrix, labels)

        return loss

    def forward(self, latents_k_L, latents_k1_1, masks_k_L, masks_k1_1):
        """
        Compute CBOP loss for chunk boundary.

        Args:
            latents_k_L: Latents from last frame of chunk k, shape [B, C, H, W]
            latents_k1_1: Latents from first frame of chunk k+1, shape [B, C, H, W]
            masks_k_L: Object masks for last frame of chunk k, list of [B, H, W] tensors
            masks_k1_1: Object masks for first frame of chunk k+1, list of [B, H, W] tensors

        Returns:
            Dictionary with 'l2_loss', 'contrastive_loss', 'total_loss'
        """
        if len(masks_k_L) == 0 or len(masks_k1_1) == 0:
            return {
                'l2_loss': torch.tensor(0.0, device=latents_k_L.device),
                'contrastive_loss': torch.tensor(0.0, device=latents_k_L.device),
                'total_loss': torch.tensor(0.0, device=latents_k_L.device)
            }

        # Find matching objects across boundary based on IoU
        matching_pairs = []
        for i, mask_k_L in enumerate(masks_k_L):
            for j, mask_k1_1 in enumerate(masks_k1_1):
                iou = self.compute_mask_iou(mask_k_L, mask_k1_1)
                if iou.mean() > self.tau_iou:
                    matching_pairs.append((i, j))

        if len(matching_pairs) == 0:
            return {
                'l2_loss': torch.tensor(0.0, device=latents_k_L.device),
                'contrastive_loss': torch.tensor(0.0, device=latents_k_L.device),
                'total_loss': torch.tensor(0.0, device=latents_k_L.device)
            }

        # Extract embeddings for matching objects
        embeddings_k_L = []
        embeddings_k1_1 = []

        for idx_k, idx_k1 in matching_pairs:
            emb_k_L = self.extract_object_embedding(latents_k_L, masks_k_L[idx_k])
            emb_k1_1 = self.extract_object_embedding(latents_k1_1, masks_k1_1[idx_k1])
            embeddings_k_L.append(emb_k_L)
            embeddings_k1_1.append(emb_k1_1)

        embeddings_k_L = torch.stack(embeddings_k_L)
        embeddings_k1_1 = torch.stack(embeddings_k1_1)

        # Compute losses
        l2_loss = self.l2_consistency_loss(embeddings_k_L, embeddings_k1_1)
        contrastive_loss = self.infonce_contrastive_loss(embeddings_k_L, embeddings_k1_1)

        total_loss = self.lambda_cb * (l2_loss + contrastive_loss)

        return {
            'l2_loss': l2_loss,
            'contrastive_loss': contrastive_loss,
            'total_loss': total_loss
        }


class PersistencePredictionHead(nn.Module):
    """
    Lightweight persistence prediction head for object presence detection.

    Predicts object persistence probability from noisy latents during
    flow-matching sampling.

    Args:
        latent_dim: Dimension of latent features (default: 16)
        hidden_dim: Hidden dimension for MLP (default: 256)
        epsilon: Small constant for numerical stability (default: 1e-6)
    """

    def __init__(self, latent_dim=16, hidden_dim=256, epsilon=1e-6):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.epsilon = epsilon

        # Two-layer MLP
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def extract_object_features(self, noisy_latent, mask):
        """
        Extract object-specific features from noisy latent using mask.

        Args:
            noisy_latent: Noisy latent tensor, shape [B, C, H, W]
            mask: Binary object mask, shape [B, H, W] or [B, 1, H, W]

        Returns:
            Pooled features, shape [B, C]
        """
        if mask.dim() == 3:
            mask = mask.unsqueeze(1)

        mask = mask.to(noisy_latent.device).float()

        # Masked average pooling
        masked_sum = (noisy_latent * mask).sum(dim=(2, 3))
        mask_area = mask.sum(dim=(2, 3)) + self.epsilon

        features = masked_sum / mask_area
        return features

    def forward(self, noisy_latent, masks):
        """
        Predict persistence probability for each object.

        Args:
            noisy_latent: Noisy latent at timestep t, shape [B, C, H, W]
            masks: List of object masks, each [B, H, W]

        Returns:
            List of persistence probabilities, each [B, 1]
        """
        predictions = []

        for mask in masks:
            # Extract features for this object
            features = self.extract_object_features(noisy_latent, mask)

            # Predict persistence probability
            prob = self.mlp(features)
            predictions.append(prob)

        return predictions


class PersistenceLoss(nn.Module):
    """
    Binary cross-entropy loss for persistence prediction.

    Args:
        gamma: Weight for persistence loss (default: 0.5)
    """

    def __init__(self, gamma=0.5):
        super().__init__()
        self.gamma = gamma
        self.bce_loss = nn.BCELoss()

    def forward(self, predictions, labels):
        """
        Compute persistence prediction loss.

        Args:
            predictions: List of predicted probabilities, each [B, 1]
            labels: List of ground truth presence labels, each [B] or [B, 1]

        Returns:
            Loss scalar
        """
        if len(predictions) == 0:
            return torch.tensor(0.0, device=predictions[0].device if predictions else None)

        total_loss = 0.0
        count = 0

        for pred, label in zip(predictions, labels):
            if label.dim() == 1:
                label = label.unsqueeze(1).float()
            else:
                label = label.float()

            label = label.to(pred.device)
            loss = self.bce_loss(pred, label)
            total_loss += loss
            count += 1

        if count == 0:
            return torch.tensor(0.0)

        return self.gamma * (total_loss / count)
