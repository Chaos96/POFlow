## Overview

POFlow consists of two core components that operate at complementary stages of the video diffusion pipeline:

1. **CBOP (Chunk-Boundary Object Preservation)**: VAE-level object latent continuity enforcement
2. **OP-Guided (Object-Persistence Guided Denoising)**: Flow-matching sampling with gradient guidance

Both components share offline-computed object masks and require no additional instance segmentation at inference time.

## Architecture

### File Structure

```
wan/
├── modules/
│   ├── poflow_losses.py          # CBOP and persistence losses
│   ├── poflow_vae.py              # POFlow-enhanced VAE wrapper
│   ├── poflow_dit.py              # POFlow-enhanced DiT wrapper
│   └── __init__.py                # Module exports
└── utils/
    ├── object_tracking.py         # Object tracklet and mask utilities
    ├── poflow_sampling.py         # OP-Guided sampling implementation
    └── __init__.py                # Utility exports

examples/
└── poflow_example.py              # Usage demonstration
```

## Component Details

### 1. CBOP: Chunk-Boundary Object Preservation

**Location**: `wan/modules/poflow_losses.py`, `wan/modules/poflow_vae.py`

**Purpose**: Enforce object-level latent continuity across temporal chunk boundaries in the VAE.

#### Implementation

The VAE processes long videos by splitting them into non-overlapping chunks of L frames (default L=81). CBOP addresses the systematic latent drift that occurs at chunk boundaries.

**Key Classes**:

- `CBOPLoss`: Implements boundary consistency losses
  - L2 consistency loss between boundary embeddings
  - InfoNCE contrastive loss for cross-chunk alignment
  - Automatic object matching based on IoU threshold

- `POFlowVAE`: Wrapper around standard WanVAE
  - Extends `encode()` with CBOP loss computation
  - Supports training mode with loss tracking
  - Maintains compatibility with base VAE interface

**Algorithm**:

```python
# For each chunk boundary k -> k+1:
1. Extract latents: z_k_L (last frame of chunk k), z_k1_1 (first frame of chunk k+1)
2. For each object i with masks M_k_L, M_k1_1:
   a. Extract object embedding via masked average pooling:
      o_k_L = sum(z_k_L * M_k_L) / sum(M_k_L)
      o_k1_1 = sum(z_k1_1 * M_k1_1) / sum(M_k1_1)

3. Compute L2 loss: ||o_k_L - o_k1_1||^2
4. Compute InfoNCE loss with temperature tau_c = 0.07
5. Total CBOP loss = lambda_cb * (L2_loss + InfoNCE_loss)
   where lambda_cb = 10.0
```

**Hyperparameters**:
- `lambda_cb = 10.0`: CBOP loss weight
- `tau_iou = 0.5`: IoU threshold for object matching across boundaries
- `tau_c = 0.07`: Temperature for InfoNCE contrastive loss
- `epsilon = 1e-6`: Numerical stability constant

**Usage**:

```python
from wan.modules import create_poflow_vae

# Create enhanced VAE
poflow_vae = create_poflow_vae(
    vae_path="path/to/checkpoint.pth",
    enable_cbop=True,
    lambda_cb=10.0,
    tau_iou=0.5,
    tau_c=0.07
)

# Training with CBOP
latents, cbop_loss = poflow_vae.encode_with_cbop(
    videos=video_list,
    chunk_size=81,
    object_masks=mask_list
)

# Total training loss
total_loss = reconstruction_loss + cbop_loss
```

### 2. OP-Guided: Object-Persistence Guided Denoising

**Location**: `wan/modules/poflow_dit.py`, `wan/utils/poflow_sampling.py`

**Purpose**: Prevent object collapse during flow-matching sampling through lightweight persistence prediction and gradient guidance.

#### Implementation

**Key Classes**:

- `PersistencePredictionHead`: 2-layer MLP predicting object presence probability
  - Input: Masked pooled features from noisy latent
  - Output: Persistence probability in (0, 1)
  - Hidden dimension: 256

- `POFlowDiT`: Wrapper around WanModel
  - Adds persistence prediction head
  - Computes persistence gradients for guidance
  - Maintains base model functionality

- `POFlowGuidedSampler`: Enhanced flow-matching sampler
  - Integrates persistence gradient into sampling steps
  - Applies guidance only for fading objects (p < tau_p)

**Algorithm**:

```python
# Training:
1. For noisy latent x_t and object mask M:
   h = masked_pool(x_t, M)  # Extract object features
   p = MLP(h)               # Predict persistence probability

2. Loss = BCE(p, y_gt)      # Binary cross-entropy with ground truth
   where y_gt = 1 if object present, 0 otherwise

# Inference (OP-Guided Sampling):
1. At each timestep t:
   a. Compute model velocity: v = model(x_t, t, context)

   b. Predict persistence: p_i = head(x_t, M_i) for each object i

   c. Identify fading objects: F = {i : p_i < tau_p}

   d. If F not empty:
      - Compute gradient: grad = d/dx_t [sum_i log p_i for i in F]
      - Apply guidance: x_{t-dt} = x_t + v*dt + lambda_g * grad

   e. Else:
      - Standard step: x_{t-dt} = x_t + v*dt
```

**Hyperparameters**:
- `hidden_dim = 256`: MLP hidden dimension
- `gamma = 0.5`: Persistence loss weight during training
- `lambda_g = 800.0`: Gradient guidance strength at inference
- `tau_p = 0.3`: Persistence threshold for triggering guidance

**Usage**:

```python
from wan.modules import create_poflow_dit
from wan.utils import create_poflow_sampler

# Create enhanced DiT
poflow_dit = create_poflow_dit(
    base_model=wan_model,
    enable_persistence=True,
    gamma=0.5
)

# Training: compute persistence loss
persistence_loss = poflow_dit.compute_persistence_loss(
    noisy_latent=x_t,
    masks=object_masks,
    labels=presence_labels,
    grid_sizes=grid_sizes
)

# Inference: create guided sampler
sampler = create_poflow_sampler(
    base_scheduler=flow_scheduler,
    lambda_g=800.0,
    tau_p=0.3,
    enable_guidance=True
)

# Sample with guidance
output = sampler(
    model_fn=model_forward,
    initial_sample=noise,
    persistence_model=poflow_dit,
    object_masks=masks,
    grid_sizes=grid_sizes,
    ...
)
```

### 3. Object Tracking and Preprocessing

**Location**: `wan/utils/object_tracking.py`

**Purpose**: Provide utilities for object tracklet management and mask preprocessing.

#### Key Components

**ObjectTracklet**:
- Represents a single object tracked across video frames
- Stores per-frame masks, presence flags, and bounding boxes
- Provides methods for querying object state at specific frames

**ObjectTracker**:
- Base interface for object tracking integration
- Designed to work with specialized trackers like:
  - Track-Anything: SAM-based object tracking
  - CoTracker: Optical flow-based tracking
- Provides save/load functionality for tracklet persistence

**MaskProcessor**:
- Handles mask resizing to match VAE latent resolution
- Prepares masks for chunk boundary processing
- Converts between different tensor formats
- Batch processing utilities

**Usage**:

```python
from wan.utils import ObjectTracker, MaskProcessor

# Load pre-computed tracklets
tracker = ObjectTracker()
tracklets = tracker.load_tracklets("path/to/tracklets/")

# Prepare masks for training
processor = MaskProcessor()
latent_size = (60, 104)  # H/8, W/8 for 480x832 video

masks_last, masks_next = processor.prepare_masks_for_chunk(
    tracklets=tracklets,
    chunk_start=0,
    chunk_end=81,
    latent_size=latent_size
)
```

## Integration with Wan Pipeline

### Training Workflow

1. **Data Preparation**:
   ```python
   # Run object tracking on training videos
   # Using Track-Anything or CoTracker (external tools)
   tracklets = track_objects(video_path)

   # Save tracklets for reuse
   tracker.save_tracklets(tracklets, output_dir)
   ```

2. **VAE Training with CBOP**:
   ```python
   # Load video and tracklets
   video = load_video(video_path)
   tracklets = tracker.load_tracklets(tracklet_dir)

   # Prepare masks
   processor = MaskProcessor()
   object_masks = prepare_masks(tracklets, video)

   # Forward pass with CBOP
   poflow_vae = create_poflow_vae(vae_path, enable_cbop=True)
   latents, cbop_loss = poflow_vae.encode_with_cbop(
       videos=[video],
       object_masks=[object_masks]
   )

   # Standard VAE training
   reconstructed = poflow_vae.decode(latents)
   recon_loss = mse_loss(reconstructed, video)

   # Combined loss
   loss = recon_loss + cbop_loss
   loss.backward()
   ```

3. **DiT Training with Persistence**:
   ```python
   # Create POFlow DiT
   base_model = WanModel(...)
   poflow_dit = create_poflow_dit(base_model, enable_persistence=True)

   # Standard flow-matching training
   noise = torch.randn_like(latents)
   t = torch.rand(batch_size)
   x_t = t * latents + (1 - t) * noise

   # Velocity prediction
   v_pred = poflow_dit(x_t, t_emb, ...)
   flow_loss = mse_loss(v_pred, latents - noise)

   # Persistence prediction
   persistence_loss = poflow_dit.compute_persistence_loss(
       noisy_latent=x_t,
       masks=object_masks,
       labels=presence_labels,
       grid_sizes=grid_sizes
   )

   # Combined loss
   loss = flow_loss + persistence_loss
   loss.backward()
   ```

### Inference Workflow

```python
# 1. Load models
poflow_vae = create_poflow_vae(vae_path, enable_cbop=False)  # CBOP only for training
base_model = WanModel.from_pretrained(model_path)
poflow_dit = create_poflow_dit(base_model, enable_persistence=True)

# 2. Load object masks (optional, for guidance)
tracklets = tracker.load_tracklets(tracklet_dir)
processor = MaskProcessor()
object_masks = processor.prepare_masks(tracklets, ...)

# 3. Create guided sampler
scheduler = FlowDPMSolverMultistepScheduler(...)
sampler = create_poflow_sampler(
    base_scheduler=scheduler,
    lambda_g=800.0,
    tau_p=0.3,
    enable_guidance=True
)

# 4. Sample latents with OP-Guided
initial_noise = torch.randn(latent_shape)
latents = sampler(
    model_fn=lambda x, e, *args: poflow_dit(x, e, *args),
    initial_sample=initial_noise,
    persistence_model=poflow_dit,
    object_masks=object_masks,
    ...
)

# 5. Decode to video
video = poflow_vae.decode([latents])[0]
```

## Performance Characteristics

### Computational Overhead

**Training**:
- CBOP: Negligible overhead, only computed at chunk boundaries
  - ~1-2% additional time per training step
  - Memory: +O(N_objects * C) for object embeddings

- Persistence Head: Minimal overhead
  - 2-layer MLP with 256 hidden units
  - ~0.5% additional parameters vs base DiT
  - Memory: +O(N_objects * hidden_dim)

**Inference**:
- OP-Guided: Per-step overhead
  - Persistence prediction: ~1-2ms per object
  - Gradient computation: ~5-10ms when triggered
  - Overall: ~5-10% slowdown with guidance enabled
  - Can be disabled for faster generation without object tracking

### Memory Requirements

For 480P video (81 frames, 480x832):
- Base Wan: ~8-12 GB VRAM
- POFlow additions:
  - Object masks: ~5-10 MB per object
  - Persistence head: ~1 MB
  - Gradient buffers: ~100-200 MB (when guidance active)
- Total overhead: < 500 MB for typical use cases

## Hyperparameter Tuning Guide

### CBOP Parameters

- **lambda_cb** (default: 10.0):
  - Increase if objects still disappear at chunk boundaries
  - Decrease if VAE reconstruction quality degrades
  - Range: 5.0 - 20.0

- **tau_iou** (default: 0.5):
  - Lower for stricter object matching across boundaries
  - Higher to match more objects (may include false positives)
  - Range: 0.3 - 0.7

- **tau_c** (default: 0.07):
  - InfoNCE temperature, affects contrastive learning
  - Lower for harder negative mining
  - Higher for softer similarities
  - Range: 0.05 - 0.1

### OP-Guided Parameters

- **lambda_g** (default: 800.0):
  - Guidance strength during sampling
  - Increase if objects still fade during generation
  - Decrease if video quality degrades or artifacts appear
  - Range: 200.0 - 1500.0

- **tau_p** (default: 0.3):
  - Persistence threshold for triggering guidance
  - Lower to apply guidance more aggressively
  - Higher to be more selective
  - Range: 0.1 - 0.5

- **gamma** (default: 0.5):
  - Weight for persistence loss during training
  - Balance with flow-matching loss
  - Range: 0.1 - 1.0

## Troubleshooting

### Objects Still Disappear

1. Check object masks quality:
   - Ensure masks accurately cover objects
   - Verify mask temporal consistency
   - Check for tracking failures

2. Increase CBOP strength:
   - Raise `lambda_cb` to 15.0 or 20.0
   - Lower `tau_iou` for stricter matching

3. Increase OP-Guided strength:
   - Raise `lambda_g` to 1000.0 or higher
   - Lower `tau_p` to trigger guidance earlier

### Video Quality Degradation

1. If artifacts appear:
   - Reduce `lambda_g` (try 400.0 - 600.0)
   - Reduce `lambda_cb` (try 5.0 - 8.0)

2. If motion is unnatural:
   - Increase `tau_p` to reduce guidance frequency
   - Check if base model is properly trained

### Training Issues

1. CBOP loss not decreasing:
   - Verify masks are correctly aligned with frames
   - Check chunk_size matches training configuration
   - Ensure IoU threshold is appropriate

2. Persistence loss unstable:
   - Reduce `gamma` to 0.2 - 0.3
   - Check ground truth labels are correct
   - Verify mask quality

## Example Scripts

See `examples/poflow_example.py` for complete demonstration of:
- Creating dummy tracklets for testing
- Training VAE with CBOP loss
- Training DiT with persistence prediction
- Generating videos with OP-Guided sampling



## References

- Base Wan model: https://github.com/Wan-Video/Wan2.1
- Track-Anything: https://github.com/gaomingqi/Track-Anything
- CoTracker: https://github.com/facebookresearch/co-tracker
- Flow Matching: Lipman et al., 2023
- InfoNCE Loss: Oord et al., 2018