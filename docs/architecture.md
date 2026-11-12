# AthletiQ AI — System Architecture & Implementation Plan (Phase 1)

**Product:** AthletiQ AI (*Haverkie AI*) — *Understand Movement. Improve Performance.*  
**Phase:** 1 — Research & Architecture

---

## 1. Architectural Principles

1. **Research-Driven CV Foundation:** Models plug in behind a strict `PoseModelAdapter` contract so candidates can be benchmarked without changing pipeline, biomechanics, or UI logic.
2. **Strict Separation of Concerns:**
   - **Web API (`FastAPI`):** Auth, RBAC, workspace isolation, validation, presigned/authorized media streaming, job orchestration, analytics queries, PDF downloads. **Never runs CV inference inside HTTP handlers.**
   - **Background Workers (`Celery` + `Redis`):** FFmpeg decoding, person detection, 2D pose, temporal filtering, optional 3D estimation, biomechanics engine, annotated video rendering, PDF generation.
   - **Biomechanics Engine (`Python / NumPy / SciPy`):** Pure deterministic geometry & signal processing operating on persisted pose sequences. **Never delegates math or technique rule decisions to an LLM.**
   - **Optional AI Explanation Layer (`google-genai`):** Receives structured, traceable measurements + confidence summaries to produce human-readable coach narratives. Cannot modify measurements.
3. **Constrained-Hardware Friendly (8 GB RAM / CPU / Apple Silicon Baseline):**
   - No mandatory CUDA GPU to boot or analyze videos.
   - Only one inference pipeline resident per worker task (`MAX_CONCURRENT_MODEL_LOADS=1`); `release_resources()` runs deterministically in `finally` blocks.
   - Streaming frame decoding (`cv2` / `ffmpeg` pipe) rather than buffering raw uncompressed frames for entire videos in RAM.
   - Optional `RemoteInferenceAdapter` HTTP/gRPC interface documented for offloading heavy GPU-bound models (e.g., high-FPS FMPose3D / RTMW3D) when a GPU node is connected.
4. **Heavy Sequence Offloading:** Raw per-frame pose landmarks and annotated videos are persisted via `StorageBackend` (local filesystem in dev, S3-compatible object storage in prod); PostgreSQL stores metadata, summary metrics, phases, observations, and object keys.

---

## 2. Monorepo Structure

```text
athletiq-ai/
├── frontend/                  # React 18 + Vite + TypeScript + Tailwind + shadcn/ui
│   └── src/
│       ├── api/               # Typed HTTP & React Query clients
│       ├── components/        # Brand UI primitives (Navy #172554, White #FFFFFF, Electric Blue #3B82F6)
│       ├── layouts/           # Role-aware workspace shell & side navigation
│       ├── pages/             # Route-level pages (Overview, Workspace, Session Detail, Comparison, Research, Admin)
│       ├── viewers/
│       │   ├── video/         # Frame-accurate HTML5 video + scrub controller
│       │   ├── pose2d/        # Synchronized HTML5 Canvas 2D skeleton overlay
│       │   └── pose3d/        # React Three Fiber / Three.js interactive 3D skeleton viewer
│       ├── charts/            # Recharts joint-angle, symmetry, phase & consistency charts
│       ├── hooks/             # Synchronized timeline & playback state hooks
│       └── types/
├── backend/
│   ├── app/
│   │   ├── api/               # FastAPI routers (v1)
│   │   ├── core/              # Config, JWT security, RBAC dependencies, rate limiting, logging
│   │   ├── models/            # SQLAlchemy 2.x ORM models (27 entities)
│   │   ├── schemas/           # Pydantic v2 request/response schemas
│   │   ├── repositories/      # Workspace-scoped data access
│   │   ├── services/          # Auth, athlete, session, storage, report, audit services
│   │   ├── cv/
│   │   │   ├── decoding/      # FFmpeg metadata probe, orientation fix, chunked frame streaming
│   │   │   ├── detection/     # Person detector (RTMDet / YOLOX) + target athlete lock/tracking
│   │   │   ├── pose2d/        # Production 2D pose adapter + COCO/BlazePose schema normalization
│   │   │   ├── pose3d/        # Optional 3D pose adapter + explicit coordinate disclaimers
│   │   │   ├── tracking/      # Temporal filters (One Euro, Kalman, Savitzky-Golay, EMA)
│   │   │   ├── biomechanics/  # Vector joint angles, ROM, repetitions, symmetry, sport rule sets
│   │   │   ├── segmentation/  # Sport-specific deterministic phase detectors
│   │   │   ├── equipment/     # Isolated optional bat detection/tracking (Cricket)
│   │   │   └── comparison/    # DTW temporal alignment & documented similarity scoring
│   │   ├── research/
│   │   │   └── pose_benchmark/
│   │   │       ├── models/            # Model registry entries & manifest schema
│   │   │       ├── adapters/          # Common PoseModelAdapter + per-model wrappers
│   │   │       ├── datasets/          # Benchmark clip loader & ground-truth adapters
│   │   │       ├── evaluation/        # Accuracy, jitter, resource & failure evaluators
│   │   │       ├── metrics/           # PCK, OKS/AP, MPJPE, PA-MPJPE, RMS jitter, FPS
│   │   │       ├── visualisation/     # Annotated comparison frames & overlay renderers
│   │   │       ├── reports/           # Generated JSON/Markdown comparison outputs
│   │   │       └── benchmark_runner.py
│   │   ├── ai/                # Optional google-genai structured explanation service
│   │   ├── workers/           # Celery app configuration & lifecycle hooks
│   │   └── tasks/             # Async video processing & PDF report tasks
│   ├── migrations/            # Alembic migrations
│   └── tests/                 # CV unit/integration tests, API tests, RBAC tests
├── storage/                   # Git-ignored dev object storage (uploads, thumbnails, processed, reports)
├── models/                    # Checkpoint manifest & git-ignored cache
├── datasets/                  # Benchmark clip manifest & governance docs
├── docs/                      # Architecture, R&D, DB, biomechanics, guides
├── infrastructure/            # Dockerfiles & Nginx reverse proxy
├── docker-compose.yml
├── .env.example
└── .gitignore
```

---

## 3. Model Adapter & Benchmark Suite Design (Phase 2 Blueprint)

### 3.1 Common `PoseModelAdapter` Interface

Every 2D and 3D candidate model in `backend/app/research/pose_benchmark/adapters/` implements a uniform abstract interface so models can be swapped and benchmarked identically without altering calling code:

```python
class PoseModelAdapter(ABC):
    @abstractmethod
    def load_model(self, device: str = "cpu", **kwargs) -> None:
        """Load weights/session into memory on demand; record load latency."""

    @abstractmethod
    def preprocess(self, frame_bgr: np.ndarray, context: PreprocessContext | None = None) -> Any:
        """Resize, normalize, and optionally crop via target person bbox."""

    @abstractmethod
    def predict(self, model_input: Any) -> Any:
        """Execute raw model forward pass (single-frame or temporal window)."""

    @abstractmethod
    def postprocess(self, raw_output: Any, meta: FrameMeta) -> PoseFramePrediction:
        """Map coordinates back to original image pixels / normalized space + confidences."""

    @abstractmethod
    def get_keypoint_schema(self) -> KeypointSchema:
        """Return canonical joint names, parent/bone pairs, coordinate frame, and L/R pairs."""

    @abstractmethod
    def get_model_metadata(self) -> ModelMetadata:
        """Return name, version, repo, checkpoint hash, code/weight licenses, and hardware profile."""

    @abstractmethod
    def release_resources(self) -> None:
        """Explicitly release ONNX/PyTorch/MediaPipe sessions and reclaim memory."""
```

### 3.2 Standardized Output Schema (`PoseFramePrediction`)

- `frame_index: int`, `timestamp_ms: float`
- `track_id: int | None`, `bbox_xyxy: tuple[float, float, float, float] | None`
- `keypoints_2d: np.ndarray` (`[N, 2]` in original frame pixels AND `[N, 2]` normalized `[0, 1]`)
- `scores_2d: np.ndarray` (`[N]` confidence `[0, 1]`)
- `visibility: np.ndarray | None` (`[N]` when provided, e.g., MediaPipe)
- `keypoints_3d: np.ndarray | None` (`[N, 3]` strictly tagged with `coordinate_system`: `"root_relative_m"` | `"camera_relative"` | `"none"`)
- `inference_ms: float`

### 3.3 Model Registry Schema (`ModelMetadata`)

Tracks every candidate model with:
`model_name`, `variant`, `version`, `source_repo`, `checkpoint_url`, `checkpoint_sha256`, `code_license`, `weight_license`, `training_datasets`, `commercial_status`, `keypoint_schema_name`, `input_resolution`, `hardware_requirements`, `measured_benchmarks`, `selection_status` (`candidate`, `selected_primary`, `selected_fallback`, `research_only`, `rejected`).

### 3.4 Phase 2 Benchmark Methodology

1. **Test Suite:** Standardized multi-activity test clips (Squat sagittal & diagonal, Running sagittal, Cricket batting front/side) stored with known FPS, resolution, and frame counts.
2. **2D Metrics Measured Locally:**
   - Inference latency per frame (mean, p50, p95 ms) and end-to-end FPS (including person detection).
   - Cold model load time (ms) and peak process RSS memory (`tracemalloc` / `psutil`).
   - Mean & p10 keypoint confidence across active movement frames.
   - Missing landmark rate (`%` of joints falling below confidence threshold `0.3` per sport-critical joint).
   - Temporal jitter: root-mean-square second-order difference (acceleration jitter) of hip/knee/ankle/wrist trajectories normalized by person height.
   - Failure rate / crash stability across variable resolutions and camera angles.
3. **3D Metrics Measured Locally (Where Feasible on M2):**
   - Same latency, load time, peak RSS memory, and failure rate.
   - **2D Reprojection Consistency** (projecting predicted 3D skeleton back onto 2D image coordinates vs observed 2D landmarks).
   - **Bone-Length Temporal Variance:** Coefficient of variation of rigid segment lengths (femur, tibia, humerus) over a clip—an uncalibrated physical plausibility check (true bone lengths must remain near-constant across a movement!).
   - **Temporal 3D Jitter** and visual plausibility across Squat / Running / Cricket views.
4. **Honesty Guardrail:** Published COCO AP / PCK@0.2 / Human3.6M MPJPE metrics are never combined in the same table column as unannotated video proxy metrics; incompatible datasets and protocols are explicitly separated.

---

## 4. 6-Stage Computer Vision Pipeline & Job Lifecycle

### 4.1 Job State Machine (`processing_jobs`)

```text
Uploaded ─▶ Validating ─▶ Queued ─▶ Decoding ─▶ Person Detection ─▶ 2D Pose
   ─▶ Temporal Processing ─▶ 3D Pose (optional) ─▶ Biomechanics ─▶ Analytics ─▶ Completed
```
Failure & resilience paths:
- Any stage can transition cleanly to `Failed` (with structured `error_code`, `error_stage`, `error_message`) or `Cancelled` (checked between frame chunks).
- **Partial Completion Policy:** If `2D Pose + Biomechanics` succeed and optional `3D Pose` fails or is unsupported for the selected model/hardware, the job finishes as **`Partially Completed`** with `has_3d_pose=false` and a clear user notice—never discarding valid 2D analytics.

### 4.2 Stage-by-Stage Responsibilities

1. **Video Decoding (`cv/decoding`):**
   - Probe via `ffprobe`: duration, width, height, FPS (detect VFR vs CFR), codec, rotation metadata, file size.
   - Validate format (`mp4`, `mov`, `avi`, `webm`), max size, max duration, minimum resolution.
   - Generate JPEG thumbnail and normalize rotation/SAR via FFmpeg stream when needed; emit frames at configured `FRAME_SAMPLING_FPS` with exact millisecond timestamps.
2. **Person Detection & Target Athlete Selection (`cv/detection`):**
   - Run commercially cleared person detector (`RTMDet-nano` / `YOLOX-s`).
   - On single-person frames, auto-lock target with IoU/centroid tracking.
   - On multi-person scenes, detect candidate bounding boxes on an initial preview frame (or highest-centrality track) and require explicit coach confirmation (`target_person_bbox` / `target_track_id`) before analyzing the wrong athlete!
3. **2D Pose Estimation (`cv/pose2d`):**
   - Run selected production 2D pose adapter; store **both raw normalized coordinates (`0..1` + pixel scale)** and per-landmark confidence/visibility.
   - Retain original video frame dimensions for accurate 2D canvas overlay mapping.
4. **Temporal Tracking & Filtering (`cv/tracking`):**
   - Maintain track continuity across brief detector dropouts.
   - Apply configurable smoothing (**One Euro Filter** default for adaptive low-jitter + fast-transient preservation; **Kalman**, **Savitzky-Golay**, or **EMA** selectable in config).
   - Persist **both raw and smoothed** trajectories in pose sequence artifacts so analysts can inspect raw vs filtered curves.
5. **Optional 3D Pose Estimation (`cv/pose3d`):**
   - Isolated stage consuming 2D sequence or RGB frames via the configured 3D adapter.
   - Outputs explicitly tagged coordinate type (`root_relative_m` / `camera_relative_estimate`)—never mislabeled as calibrated world coordinates.
6. **Biomechanics & Segmentation (`cv/biomechanics` + `cv/segmentation`):**
   - Confidence-gated joint angles, ROM, angular velocity (only when FPS/timestamps are verified), repetition cycle detection, sport-specific movement phase boundaries, L/R symmetry diffs, and deterministic traceable rule observations.
   - Render optional annotated MP4 video (H.264 via FFmpeg for browser playback) and persist pose JSON/NPZ artifact + DB summaries.

---

## 5. Backend & Security Architecture

- **Framework:** FastAPI (async route handlers) + Pydantic v2 + SQLAlchemy 2.x (`asyncpg`) + Alembic.
- **Auth & RBAC:**
  - JWT access + refresh tokens, Argon2id/bcrypt password hashing (`passlib`/`pwdlib`).
  - Workspace-scoped RBAC with 4 system roles: **Admin**, **Coach**, **Athlete**, **Viewer**.
  - Every query enforces `workspace_id` ownership and role checks at dependency/repository boundaries.
  - Athletes can only view sessions linked to their own `athlete_profile` (and minor athletes require verified `guardian_consent_status = 'granted'` + retention tracking before upload/processing).
- **Secure File Handling:**
  - Random UUID storage keys (never trust client filenames), magic-byte MIME inspection (`python-magic` / `ffprobe`), path traversal prevention, size/duration caps, rate limiting on auth & upload endpoints, and audit logging (`audit_logs`) for uploads, deletions, report exports, role changes, and workspace setting edits.

---

## 6. Frontend Architecture & Brand Design System

- **Stack:** React 18, Vite, TypeScript, Tailwind CSS, shadcn/ui, React Router, TanStack Query, React Hook Form + Zod, Recharts, Three.js + `@react-three/fiber` + `@react-three/drei`, Lucide Icons.
- **Strict 3-Color Enterprise Identity:**
  - **Dominant:** Deep Navy (`#172554`) and Crisp White (`#FFFFFF`) with cool neutral slate surface hierarchy (`#F8FAFC`, `#F1F5F9`, `#E2E8F0`, `#0F172A`).
  - **Accent (Sparse High-Signal Only):** Electric Blue (`#3B82F6`) reserved exclusively for primary CTAs, active tabs/nav states, selected joints/segments, active chart series, and key measurement highlights. Zero rainbow gradients.
- **Synchronized Video Analysis Workspace:**
  - Single shared `useAnalysisPlaybackStore` (current frame index, timestamp ms, playing state, playback rate, selected joint ID, selected phase/rep) driving:
    1. Video Player (`<video>` with frame-step `+/- 1 frame` controls & speed selector)
    2. 2D Pose Canvas Overlay (aligned to intrinsic video aspect ratio; L/R color differentiation within brand palette, confidence opacity, joint click inspection)
    3. 3D Pose Viewer (Three.js + R3F OrbitControls, Front/Side/Rear/Free presets, ground grid & axes, clickable joints/segments, honest uncalibrated coordinate banner + graceful 2D-only fallback)
    4. Interactive Recharts Panel (cursor vertical line synced to current timestamp; clicking chart seeks video!)
- **Navigation Structure (Role-Adaptive):**
  - *Workspace:* Overview, Athletes, Sessions, Video Library
  - *Analysis:* New Analysis, Movement Analysis, 2D Pose Viewer, 3D Pose Viewer, Technique Comparison
  - *Performance:* Analytics, Progress Tracking, Reports
  - *Research:* Model Benchmarking, Model Registry, Dataset Information
  - *Administration:* Users, Roles, Settings, Integrations, Audit Logs

---

## 7. Proposed Phased Implementation Plan (Phases 2–9)

| Phase | Milestone | Key Deliverables & Verification Gate |
|---|---|---|
| **Phase 1 (Current)** | Research & Architecture | Environment audit, 2D/3D/detector research, dataset license audit, adapter/DB/biomechanics design (`docs/*`). **Gate:** Complete before downloading models or building UI. |
| **Phase 2** | Model Benchmarking | Python 3.12 env + `ffmpeg`; implement `PoseModelAdapter`, adapters for RTMPose-S/M/L (pure COCO), RTMW-M/L (research comparison), MediaPipe Lite/Full/Heavy, MoveNet Lightning/Thunder, and feasible 3D candidates (MediaPipe 3D world, MotionAGFormer-XS/S, FMPose3D/RTMW3D feasibility check); run standardized clip benchmarks; publish `docs/benchmark-results.md` & `docs/model-selection-report.md`. |
| **Phase 3** | Core Platform | PostgreSQL schema + Alembic migrations (27 tables), FastAPI auth/RBAC/workspace isolation, Athlete/Coach/Session CRUD, storage backend (`local`/`s3`), React + Tailwind + shadcn/ui shell. |
| **Phase 4** | Video Processing Pipeline | Multipart upload + FFmpeg probe/thumbnail/validation, Celery + Redis job pipeline, person detection + multi-person target selector, production 2D pose + temporal filter + annotated video output + persistence. |
| **Phase 5** | Biomechanics Engine | Vector angle math, confidence gating, Squat/Running/Cricket deterministic phase & repetition engines, symmetry & consistency metrics, rule-based observations, isolated Cricket bat tracker (optional). |
| **Phase 6** | 3D Pose & Viewers | Production/optional 3D adapter integration, 3D coordinate normalization, Three.js / R3F interactive 3D skeleton viewer + synchronized 2D canvas overlay + graceful partial-completion UI. |
| **Phase 7** | Frontend Analytics & Comparison | Dashboard metrics, video analysis workspace, Recharts synced analytics, DTW session/reference side-by-side comparison UI, Badminton & Jump/Landing modules. |
| **Phase 8** | AI Explanations & PDF Reports | Optional `google-genai` structured explanation service (read-only over measured metrics), branded PDF report generator with annotated frames & limitations disclosure. |
| **Phase 9** | Demo Mode, Testing & Docker | 5+ demo athletes, 3+ coaches, 15+ clearly labeled precomputed sample sessions + legally usable demo videos, full CV/backend/frontend test suites, complete 24-step acceptance test, `docker-compose.yml` & deployment docs. |

