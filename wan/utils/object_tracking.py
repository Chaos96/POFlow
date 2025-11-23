# Copyright 2024-2025 POFlow Implementation
"""
Object tracking and mask preprocessing utilities for POFlow.

Provides tools for extracting object tracklets and generating masks
for use in CBOP and OP-Guided components.
"""

import json
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


class ObjectTracklet:
    """
    Represents an object tracklet across video frames.

    Attributes:
        object_id: Unique identifier for the object
        masks: Dictionary mapping frame_idx to binary mask (H, W) numpy array
        presence: Dictionary mapping frame_idx to presence boolean
        bbox: Dictionary mapping frame_idx to bounding box (x, y, w, h)
    """

    def __init__(self, object_id: int):
        self.object_id = object_id
        self.masks = {}
        self.presence = {}
        self.bbox = {}

    def add_frame(self, frame_idx: int, mask: np.ndarray, bbox: Tuple[int, int, int, int] = None):
        """
        Add mask and presence information for a frame.

        Args:
            frame_idx: Frame index
            mask: Binary mask, shape (H, W)
            bbox: Optional bounding box (x, y, w, h)
        """
        self.masks[frame_idx] = mask
        self.presence[frame_idx] = mask.sum() > 0
        if bbox is not None:
            self.bbox[frame_idx] = bbox

    def get_mask(self, frame_idx: int) -> np.ndarray:
        """Get mask for specific frame, returns empty mask if not present."""
        return self.masks.get(frame_idx, None)

    def is_present(self, frame_idx: int) -> bool:
        """Check if object is present in frame."""
        return self.presence.get(frame_idx, False)

    def get_frame_indices(self) -> List[int]:
        """Get all frame indices where object appears."""
        return sorted(self.masks.keys())


class ObjectTracker:
    """
    Base class for object tracking in videos.

    This provides a simple interface. For production use, integrate with
    specialized trackers like Track-Anything or CoTracker.
    """

    def __init__(self):
        self.tracklets = []

    def track_video(self, video_path: str, num_objects: int = None) -> List[ObjectTracklet]:
        """
        Track objects in video and generate tracklets.

        Args:
            video_path: Path to video file
            num_objects: Optional number of objects to track

        Returns:
            List of ObjectTracklet instances
        """
        raise NotImplementedError("Use specialized tracker like Track-Anything or CoTracker")

    def save_tracklets(self, tracklets: List[ObjectTracklet], output_dir: str):
        """
        Save tracklets to disk.

        Args:
            tracklets: List of ObjectTracklet instances
            output_dir: Directory to save tracklets
        """
        os.makedirs(output_dir, exist_ok=True)

        for tracklet in tracklets:
            obj_dir = os.path.join(output_dir, f"object_{tracklet.object_id}")
            os.makedirs(obj_dir, exist_ok=True)

            # Save metadata
            metadata = {
                'object_id': tracklet.object_id,
                'frame_indices': tracklet.get_frame_indices(),
                'presence': {str(k): v for k, v in tracklet.presence.items()},
                'bbox': {str(k): v for k, v in tracklet.bbox.items()}
            }

            with open(os.path.join(obj_dir, 'metadata.json'), 'w') as f:
                json.dump(metadata, f, indent=2)

            # Save masks
            for frame_idx, mask in tracklet.masks.items():
                mask_path = os.path.join(obj_dir, f"mask_{frame_idx:06d}.png")
                cv2.imwrite(mask_path, (mask * 255).astype(np.uint8))

    def load_tracklets(self, input_dir: str) -> List[ObjectTracklet]:
        """
        Load tracklets from disk.

        Args:
            input_dir: Directory containing saved tracklets

        Returns:
            List of ObjectTracklet instances
        """
        tracklets = []

        for obj_dirname in sorted(os.listdir(input_dir)):
            if not obj_dirname.startswith('object_'):
                continue

            obj_dir = os.path.join(input_dir, obj_dirname)
            metadata_path = os.path.join(obj_dir, 'metadata.json')

            if not os.path.exists(metadata_path):
                continue

            with open(metadata_path, 'r') as f:
                metadata = json.load(f)

            tracklet = ObjectTracklet(metadata['object_id'])

            for frame_idx in metadata['frame_indices']:
                mask_path = os.path.join(obj_dir, f"mask_{frame_idx:06d}.png")
                if os.path.exists(mask_path):
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype(np.uint8)

                    bbox = metadata['bbox'].get(str(frame_idx), None)
                    tracklet.add_frame(frame_idx, mask, bbox)

            tracklets.append(tracklet)

        return tracklets


class MaskProcessor:
    """
    Process object masks for POFlow training and inference.

    Handles resizing, batching, and conversion to tensors.
    """

    def __init__(self, target_size: Tuple[int, int] = None):
        """
        Args:
            target_size: Target (H, W) for resizing masks to match latent resolution
        """
        self.target_size = target_size

    def resize_mask(self, mask: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """
        Resize mask to target size using bilinear interpolation.

        Args:
            mask: Binary mask, shape (H, W)
            target_size: Target (H, W)

        Returns:
            Resized mask, shape (target_H, target_W)
        """
        mask_resized = cv2.resize(
            mask.astype(np.float32),
            (target_size[1], target_size[0]),
            interpolation=cv2.INTER_LINEAR
        )
        return (mask_resized > 0.5).astype(np.uint8)

    def prepare_masks_for_chunk(
        self,
        tracklets: List[ObjectTracklet],
        chunk_start: int,
        chunk_end: int,
        latent_size: Tuple[int, int]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Prepare masks for a video chunk boundary.

        Args:
            tracklets: List of ObjectTracklet instances
            chunk_start: Start frame index of current chunk
            chunk_end: End frame index of current chunk (exclusive)
            latent_size: (H, W) of latent space

        Returns:
            Tuple of (masks_at_chunk_end, masks_at_next_chunk_start)
            Each is a list of tensors with shape [1, H, W]
        """
        last_frame = chunk_end - 1
        next_frame = chunk_end

        masks_last = []
        masks_next = []

        for tracklet in tracklets:
            # Get masks for boundary frames
            mask_last = tracklet.get_mask(last_frame)
            mask_next = tracklet.get_mask(next_frame)

            if mask_last is not None and mask_next is not None:
                # Resize to latent resolution
                mask_last_resized = self.resize_mask(mask_last, latent_size)
                mask_next_resized = self.resize_mask(mask_next, latent_size)

                # Convert to tensors
                mask_last_tensor = torch.from_numpy(mask_last_resized).float().unsqueeze(0)
                mask_next_tensor = torch.from_numpy(mask_next_resized).float().unsqueeze(0)

                masks_last.append(mask_last_tensor)
                masks_next.append(mask_next_tensor)

        return masks_last, masks_next

    def get_object_labels(
        self,
        tracklets: List[ObjectTracklet],
        frame_indices: List[int]
    ) -> List[List[int]]:
        """
        Get presence labels for objects across frames.

        Args:
            tracklets: List of ObjectTracklet instances
            frame_indices: List of frame indices

        Returns:
            List of label lists, one per tracklet.
            Each label list contains 0/1 for absence/presence at each frame.
        """
        labels = []

        for tracklet in tracklets:
            tracklet_labels = []
            for frame_idx in frame_indices:
                tracklet_labels.append(1 if tracklet.is_present(frame_idx) else 0)
            labels.append(tracklet_labels)

        return labels

    def batch_masks(self, masks: List[torch.Tensor], batch_size: int) -> torch.Tensor:
        """
        Stack individual masks into batched tensor.

        Args:
            masks: List of tensors, each [1, H, W]
            batch_size: Number of samples in batch

        Returns:
            Batched tensor [B, 1, H, W] or [B, H, W]
        """
        if len(masks) == 0:
            return None

        # Stack masks and expand to batch size if needed
        stacked = torch.stack(masks, dim=0)

        # If we have fewer masks than batch size, replicate
        if stacked.size(0) < batch_size:
            repeats = (batch_size + stacked.size(0) - 1) // stacked.size(0)
            stacked = stacked.repeat(repeats, 1, 1, 1)[:batch_size]

        return stacked


def create_dummy_tracklets(num_frames: int, num_objects: int, frame_size: Tuple[int, int]) -> List[ObjectTracklet]:
    """
    Create dummy tracklets for testing purposes.

    Args:
        num_frames: Number of frames in video
        num_objects: Number of objects to track
        frame_size: (H, W) of video frames

    Returns:
        List of ObjectTracklet instances with random masks
    """
    tracklets = []

    for obj_id in range(num_objects):
        tracklet = ObjectTracklet(obj_id)

        # Random starting position
        x = np.random.randint(0, frame_size[1] - 50)
        y = np.random.randint(0, frame_size[0] - 50)
        w = np.random.randint(30, 50)
        h = np.random.randint(30, 50)

        # Simulate object moving across frames
        for frame_idx in range(num_frames):
            # Create simple rectangular mask
            mask = np.zeros(frame_size, dtype=np.uint8)

            # Randomly decide if object is present (80% chance)
            if np.random.random() < 0.8:
                # Add some random motion
                x_offset = np.random.randint(-5, 6)
                y_offset = np.random.randint(-5, 6)

                x_curr = np.clip(x + x_offset, 0, frame_size[1] - w)
                y_curr = np.clip(y + y_offset, 0, frame_size[0] - h)

                mask[y_curr:y_curr+h, x_curr:x_curr+w] = 1

                tracklet.add_frame(frame_idx, mask, (x_curr, y_curr, w, h))

                # Update position for next frame
                x = x_curr
                y = y_curr

        tracklets.append(tracklet)

    return tracklets
