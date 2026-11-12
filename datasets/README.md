# AthletiQ AI — Dataset Governance & Benchmark Clips

This directory manages benchmark media and metadata references for Phase 2+ model evaluation.

## Strict Dataset Rules

1. **Never Blindly Download External Datasets:** Large public datasets (e.g., COCO, Human3.6M, Fit3D, SportsPose) must not be bulk-downloaded into the repository.
2. **Commercial vs. Research-Only Separation:**
   - **Research-only datasets** (Human3.6M, MPII Human Pose, 3DPW, Fit3D, SportsPose, AI Challenger) must **never** be used for commercial model training, commercial fine-tuning, or media redistribution without explicit written commercial licenses from their rights holders.
   - **Permissive/Attribution datasets** (COCO Keypoints annotations under CC BY 4.0; FineGym annotations under CC BY 4.0 — subject to underlying video/image copyright review) are documented separately in [docs/dataset-licensing.md](../docs/dataset-licensing.md).
3. **Standardized Phase 2 Benchmark Clips:**
   - Phase 2 benchmarking will evaluate candidate models on a curated set of **legally usable, non-restricted test videos** (synthetic/creative-commons/self-recorded sample clips covering squat, running, and cricket batting viewpoints) stored locally under `datasets/benchmark_clips/` (git-ignored) alongside checksum manifests and structured ground-truth/reference metadata where available.

See [docs/dataset-licensing.md](../docs/dataset-licensing.md) for the full Phase 1 audit of all candidate datasets.

