# AthletiQ AI — Sports Biomechanics & Movement Analysis Platform

**Understand Movement. Improve Performance.**  
*A Haverkie AI Product*

AthletiQ AI is a research-driven computer vision and biomechanics platform that extracts 2D and root-relative 3D human body landmarks from recorded sports videos, applies edge-preserving temporal smoothing, computes deterministic joint angles, movement phases, repetition counts, bilateral symmetry, technique observations, DTW session comparisons, optional Gemini summaries (`google-genai`), and downloadable branded PDF reports.

---

## Model Architecture & Production Pipeline

Before locking in the active pipeline, 2D and 3D pose architectures were audited for licensing and benchmarked locally on Apple M2 (`arm64`, 8 GB RAM) across downloaded real sports videos (`datasets/benchmark_clips/`):

- **Primary Production 2D Pose Detector:** **RTMPose-M (`rtmpose_m_coco`)** + **`YOLOX-tiny`** (`coco_17`, ONNX `CPUExecutionProvider`). Top-down multi-person athlete isolation (`12.83–17.76 FPS` locally, `0.8748–0.8934` mean keypoint confidence on clear squats), clean H36M-17 mapping compatibility, and zero single-person ROI drift.
- **Primary 3D Human Pose Lifter:** **PoseMamba-L (`posemamba_l`)** (`nankingjing/PoseMamba`, AAAI 2025, `h36m_17`, `root_relative_m`, PyTorch `mps`/`cpu` associative scan without CUDA extension lock-in). Achieves **`bone_length_cv_3d = 0.0278–0.0362`** (`2.38×–3.10×` tighter than MediaPipe Heavy) and **`jitter_3d = 0.004505–0.004858`** (`~9×–10×` smoother), while sequentially sharing 8 GB unified RAM (`723.7–1004.1 MB` peak RSS after releasing 2D weights). *Licensing note:* Repo & HF card tag `Apache-2.0`, while training config `PoseMamba_train_h36m_L.yaml` uses **Human3.6M (`H36M-SH`)**, so it is explicitly flagged `requires_dataset_review` in `ModelRegistry`.
- **Rollback & Benchmark Baselines:** **MediaPipe Pose Landmarker Heavy / Full** (`blazepose_33`, pure `Apache-2.0` code + weights) is removed from the active default inference path and retained strictly for rollback (`model_3d_key="mediapipe_heavy"`) and comparison benchmarking.
- **Rejected / Deferred:** `MoveNet Lightning/Thunder` (`27.08%` core missing rate on barbell squat); `VideoPose3D` (`CC BY-NC`, archived); `FMPose3D` (`NC` HF weights, GPU-heavy `N=40`), `RTMW-L`, `RTMW3D-L`, `MotionAGFormer`, `MotionBERT` (`research_only` non-commercial dataset restrictions).

---

## Platform Architecture & Repository Layout

- `backend/` — FastAPI async REST API, SQLAlchemy 2.x PostgreSQL 16 (29 tables via Alembic), Celery + Redis async pipeline, deterministic biomechanics & DTW engine, `PoseModelAdapter` abstraction, ReportLab PDF export, and `pytest` CV/E2E test suite.
- `frontend/` — React 18 + TypeScript + Tailwind CSS + Recharts + Three.js (`@react-three/fiber`) UI following Haverkie AI's Deep Navy (`#172554`), White (`#FFFFFF`), and Electric Blue (`#3B82F6`) palette.
- `datasets/` — Standardized benchmark clip manifest and real open-license sports test videos.
- `infrastructure/` & `docker-compose.yml` — Multi-service Dockerfiles and Nginx reverse proxy.
- `docs/` — Complete research, design, and operational documentation:
  - [Model Research & Licensing Matrix](docs/model-research.md)
  - [Dataset Licensing Audit](docs/dataset-licensing.md)
  - [Measured Benchmark Results](docs/benchmark-results.md)
  - [Production Model Selection Report](docs/model-selection-report.md)
  - [System Architecture](docs/architecture.md)
  - [Database Architecture (29 Tables)](docs/database-architecture.md)
  - [Biomechanics Methodology](docs/biomechanics-methodology.md)
  - [REST API Documentation](docs/api-documentation.md)
  - [Local Setup Guide](docs/setup-guide.md)
  - [Deployment Guide](docs/deployment-guide.md)

---

## Quick Verification Commands

```bash
# Backend CV + Biomechanics + RBAC + E2E Pipeline Tests
PYTHONPATH=backend backend/.venv/bin/pytest -v

# Frontend UI Unit Tests & Production Build
cd frontend && npm test && npm run build

# Docker Stack Configuration Check
docker compose config --quiet
```
