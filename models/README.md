# AthletiQ AI — Model Checkpoints & Governance

This directory holds **on-demand** pose estimation and detection weights used for Phase 2 benchmarking and production inference.

## Strict Model Governance Rules

1. **No Auto-Download During Application Startup:** Web API servers (`FastAPI`) and UI clients must start cleanly without pulling multi-hundred-megabyte checkpoints. Checkpoints are fetched explicitly via a dedicated Phase 2+ model setup CLI that verifies URLs and SHA-256 checksums against `models/manifest.json`.
2. **Code License vs. Weight License vs. Training Data Provenance:**
   - Permissive source code (e.g., Apache-2.0) does **not** automatically clear pretrained weights for commercial SaaS deployment if those weights were trained on non-commercial datasets (such as Human3.6M, MPII, AI Challenger, or MPI-INF-3DHP).
   - Every checkpoint registered in `model_registry` must record:
     - `code_license`
     - `weight_license`
     - `training_datasets`
     - `commercial_clearance_status` (`cleared`, `requires_retraining`, `research_only`, `prohibited`)
3. **Checkpoint Integrity:** Unverified third-party mirrors or unhashed weights must never be executed in production or benchmark pipelines.
4. **Memory Management:** On constrained hardware (such as the baseline 8 GB RAM Apple M2 host), only one heavy model pipeline should reside in memory per worker task, and `release_resources()` must execute after inference completes.

## Directory Layout (Populated On-Demand in Phase 2+)

```text
models/
├── README.md
├── manifest.json          # Added in Phase 2 with verified URLs, SHA-256 hashes, & licenses
└── checkpoints/           # Git-ignored local weight cache
    ├── detectors/
    ├── pose2d/
    └── pose3d/
```

See [docs/model-research.md](../docs/model-research.md) for the complete Phase 1 evaluation of all candidate models and licensing gates.

