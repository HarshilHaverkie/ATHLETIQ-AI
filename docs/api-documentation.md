# AthletiQ AI — REST API Documentation

**Base URL:** `/api/v1` (Interactive OpenAPI docs served at `/docs` and `/redoc`)

All workspace endpoints enforce JWT Bearer authentication (`Authorization: Bearer <access_token>`), workspace-level tenant isolation, and role-based access control (`admin`, `coach`, `athlete`, `viewer`).

---

## 1. Health & Authentication

- `GET /health` — Service readiness probe returning `{"status": "ok", "service": "athletiq-ai-api"}`.
- `POST /api/v1/auth/login` — Rate-limited login (`LoginRequest`: `email`, `password`) returning `access_token`, `refresh_token`, and active `user` workspace/role context.
- `POST /api/v1/auth/refresh` — Exchanges a valid `refresh_token` for a fresh access/refresh token pair.
- `GET /api/v1/auth/me` — Returns authenticated user profile, workspace, and role.

---

## 2. Athletes, Coaches, Sports & Activities

- `GET /api/v1/athletes` — Lists non-deleted athletes in the caller's workspace (`athlete` role is restricted to own linked profile).
- `POST /api/v1/athletes` *(admin, coach)* — Creates an athlete (`AthleteCreate`), recording `is_minor`, `guardian_name`, and `guardian_consent_status`.
- `GET /api/v1/athletes/{athlete_id}` — Returns single workspace-scoped athlete profile.
- `PATCH /api/v1/athletes/{athlete_id}` *(admin, coach)* — Updates athlete metadata or `guardian_consent_status`.
- `DELETE /api/v1/athletes/{athlete_id}` *(admin, coach)* — Soft-deletes athlete profile.
- `GET /api/v1/coaches` — Lists coaches in workspace.
- `GET /api/v1/sports` — Lists supported sports.
- `GET /api/v1/activities` — Lists active biomechanical analysis profiles (`squat`, `running`, `cricket_batting`, `badminton_overhead`, `jump_landing`) with recommended camera views and caveats.

---

## 3. Video Upload, Person Detection & Streaming

- `POST /api/v1/videos/upload` *(admin, coach; rate-limited)* — Accepts multipart video (`mp4`, `mov`, `avi`, `webm`), validates extension/size/duration against workspace limits, computes SHA-256 checksum, extracts preview thumbnail, and stores `VideoMetadata`.
- `GET /api/v1/videos` — Lists workspace videos with duration, resolution, FPS, codec, and warnings.
- `GET /api/v1/videos/{video_id}/detect-people` *(admin, coach)* — Runs `YOLOX-tiny` person detection on preview frame so coaches can verify or select target athlete bounding box when multiple people are present.
- `GET /api/v1/videos/{video_id}/stream?kind=original|annotated|thumbnail` — Supports HTTP `Range` byte streaming for browser video playback (`206 Partial Content`) plus annotated H.264 MP4 overlay and JPEG thumbnail delivery.
- `DELETE /api/v1/videos/{video_id}` *(admin, coach)* — Deletes storage artifacts and marks video soft-deleted.

---

## 4. Analysis Sessions & Pose Artifacts

- `POST /api/v1/sessions` *(admin, coach)* — Creates an `AnalysisSession` and `ProcessingJob`. Defaults to `model_2d_key="rtmpose_m_coco"` and `model_3d_key="posemamba_l"` (retaining `"mediapipe_heavy"` / `"mediapipe_full"` as rollback baselines). Enforces:
  - Verified guardian consent if `athlete.is_minor == true`.
  - Commercial model licensing gate on both `model_2d_key` and `model_3d_key` (`prohibited` and unflagged `research_only` models rejected unless explicitly permitted by config; `requires_dataset_review` permitted cleanly with audited metadata).
  - Enqueues pipeline on Celery/Redis worker (or FastAPI `BackgroundTasks` fallback in single-process environments).
- `GET /api/v1/sessions` — Filterable by `athlete_id`, `activity_slug`, and `status`.
- `GET /api/v1/sessions/{session_id}` — Full biomechanics session detail: processing job timings & peak memory, model versions, detected movement phases/reps, joint ROM curves, summary metrics, rule observations, AI explanations, and generated reports.
- `GET /api/v1/sessions/{session_id}/pose-2d` — Returns normalized `raw_2d_norm` + temporally filtered `smoothed_2d_norm` landmarks (`coco_17` by default), confidences, and skeleton edge topology.
- `GET /api/v1/sessions/{session_id}/pose-3d` — Returns root-relative 3D pose sequence (`h36m_17` from `posemamba_l`, or `blazepose_33` on rollback) with `coordinate_system="root_relative_m"`, `is_calibrated_world=false`, and metric limitation disclaimer.
- `POST /api/v1/sessions/{session_id}/cancel` *(admin, coach)* — Requests job cancellation.
- `POST /api/v1/sessions/{session_id}/retry` *(admin, coach)* — Retries processing on a video session.

---

## 5. Comparisons, Analytics, AI & PDF Reports

- `GET /api/v1/references` / `POST /api/v1/references` — Lists or creates reference movement benchmarks.
- `GET /api/v1/comparisons` / `POST /api/v1/comparisons` / `GET /api/v1/comparisons/{comparison_id}` — Runs multi-joint Dynamic Time Warping (DTW) alignment (`201 Created` on POST) returning Sakoe-Chiba warping path, similarity score (`0-100`), aligned MAE per joint, ROM deltas, and camera-angle mismatch warnings.
- `GET /api/v1/analytics/dashboard` — Live DB counts, activity breakdown, pipeline timings, performance trends, and recent sessions/athletes.
- `GET /api/v1/analytics/progress/{athlete_id}` — Multi-session longitudinal progression across sessions for a given athlete.
- `POST /api/v1/ai/explain` *(admin, coach, athlete)* — Generates a structured coaching explanation grounded strictly in verified session metrics (`google-genai` when configured, or deterministic grounded fallback).
- `GET /api/v1/ai/session/{session_id}` — Lists saved AI explanations for a session.
- `GET /api/v1/reports` / `POST /api/v1/reports/generate` / `GET /api/v1/reports/{report_id}/download` — Generates and serves branded Haverkie AI / AthletiQ AI PDF reports (`application/pdf`).

---

## 6. Model Research & Workspace Administration

- `GET /api/v1/research/models` — Model registry with provenance, licenses, commercial gates, and Phase 2 selection statuses.
- `GET /api/v1/research/benchmarks` — Measured Apple M2 local benchmark metrics from PostgreSQL and JSON reports plus 3D candidate assessments.
- `GET /api/v1/research/datasets` — Dataset commercial licensing governance table.
- `GET/POST /api/v1/admin/users`, `PATCH /api/v1/admin/users/{user_id}/role`, `GET /api/v1/admin/roles`, `GET/PATCH /api/v1/admin/settings`, `GET /api/v1/admin/audit-logs`, `GET /api/v1/admin/knowledge` — Admin-only workspace management and auditability.

