#!/usr/bin/env python3
"""
Test script to verify POFlow module imports.
"""

import sys


def test_poflow_imports():
    """Test that all POFlow components can be imported."""
    print("Testing POFlow module imports...")

    try:
        # Test module imports
        from wan.modules import (
            CBOPLoss,
            PersistencePredictionHead,
            PersistenceLoss,
            POFlowVAE,
            create_poflow_vae,
            POFlowDiT,
            create_poflow_dit
        )
        print("  ✓ wan.modules imports successful")

        # Test utility imports
        from wan.utils import (
            ObjectTracklet,
            ObjectTracker,
            MaskProcessor,
            create_dummy_tracklets,
            POFlowGuidedSampler,
            create_poflow_sampler
        )
        print("  ✓ wan.utils imports successful")

        # Test class instantiation (without actual models)
        print("\nTesting class instantiation...")

        # CBOP Loss
        cbop_loss = CBOPLoss(lambda_cb=10.0, tau_iou=0.5, tau_c=0.07)
        print("  ✓ CBOPLoss instantiated")

        # Persistence Head
        persistence_head = PersistencePredictionHead(latent_dim=16, hidden_dim=256)
        print("  ✓ PersistencePredictionHead instantiated")

        # Persistence Loss
        persistence_loss = PersistenceLoss(gamma=0.5)
        print("  ✓ PersistenceLoss instantiated")

        # Object Tracklet
        tracklet = ObjectTracklet(object_id=0)
        print("  ✓ ObjectTracklet instantiated")

        # Object Tracker
        tracker = ObjectTracker()
        print("  ✓ ObjectTracker instantiated")

        # Mask Processor
        processor = MaskProcessor(target_size=(60, 104))
        print("  ✓ MaskProcessor instantiated")

        # Create dummy tracklets
        dummy_tracklets = create_dummy_tracklets(
            num_frames=81,
            num_objects=2,
            frame_size=(480, 832)
        )
        print(f"  ✓ Created {len(dummy_tracklets)} dummy tracklets")

        print("\n" + "=" * 60)
        print("All POFlow imports and instantiation tests passed!")
        print("=" * 60)
        return True

    except ImportError as e:
        print(f"\n✗ Import error: {e}")
        return False
    except Exception as e:
        print(f"\n✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_poflow_imports()
    sys.exit(0 if success else 1)
