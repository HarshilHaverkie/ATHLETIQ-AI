# AthletiQ AI — PostgreSQL Database Architecture (Phase 1)

**Engine:** PostgreSQL 16 (with `UUID` primary keys, `JSONB` for flexible validated schemas, strict foreign keys, workspace isolation, and soft deletion on primary domain entities).  
**Design Rule:** Never store large multi-thousand-frame coordinate arrays directly inside ordinary relational rows. Frame-by-frame pose sequences live as structured compressed artifacts in object storage (`storage/processed/...` or S3) referenced by `pose_predictions.artifact_storage_key`, while `pose_landmarks` stores keyframe snapshots / sampled summary frames or optional indexed landmark aggregates for fast querying without database bloat.

---

## 1. Entity Relationship Overview (27 Core Entities)

```text
workspaces ──┬── workspace_members ── users ── roles ── role_permissions ── permissions
             ├── coaches ──┘
             ├── athletes (guardian consent & minor governance)
             ├── reference_movements
             ├── analysis_sessions ──┬── sports / activities
             │                       ├── uploaded_videos ── video_metadata
             │                       ├── processing_jobs
             │                       ├── pose_predictions ── pose_landmarks
             │                       ├── movement_phases
             │                       ├── joint_measurements
             │                       ├── movement_metrics
             │                       ├── technique_observations
             │                       ├── ai_explanations
             │                       └── reports
             ├── comparison_sessions (session_a vs session_b / reference)
             └── audit_logs

Global / Catalog Entities:
- sports, activities
- model_registry ── model_benchmarks
- knowledge_articles
```

---

## 2. Detailed Schema Specifications

### 2.1 Identity, Workspaces & RBAC

1. **`roles`**
   - `id` (UUID PK), `name` (`admin` | `coach` | `athlete` | `viewer`, unique), `description`, `is_system` (bool), `created_at`
2. **`permissions`**
   - `id` (UUID PK), `code` (unique, e.g., `session:write`, `athlete:manage`, `research:view`, `admin:settings`), `resource`, `action`, `description`
   - Join table `role_permissions` (`role_id` FK, `permission_id` FK, composite PK).
3. **`users`**
   - `id` (UUID PK), `email` (citext/varchar unique, indexed), `password_hash`, `full_name`, `is_active`, `is_verified`, `last_login_at`, `created_at`, `updated_at`, `deleted_at` (soft delete)
4. **`workspaces`**
   - `id` (UUID PK), `name`, `slug` (unique), `settings_json` (JSONB: max video size, max duration, default sampling FPS, retention days, demo mode flag), `created_at`, `updated_at`, `deleted_at`
5. **`workspace_members`**
   - `id` (UUID PK), `workspace_id` (FK → `workspaces`), `user_id` (FK → `users`), `role_id` (FK → `roles`), `invited_by` (FK → `users`, nullable), `status` (`active` | `invited` | `suspended`), `created_at`
   - Unique constraint: `(workspace_id, user_id)`

### 2.2 Athletes, Coaches & Sport Taxonomy

6. **`coaches`**
   - `id` (UUID PK), `workspace_id` (FK → `workspaces`, indexed), `user_id` (FK → `users`, unique within workspace), `specialties` (JSONB list), `credentials`, `bio`, `created_at`, `updated_at`, `deleted_at`
7. **`athletes`**
   - `id` (UUID PK), `workspace_id` (FK → `workspaces`, indexed), `user_id` (FK → `users`, nullable — linked if athlete has portal login), `primary_coach_id` (FK → `coaches`, nullable), `full_name`, `date_of_birth` (date, nullable), `is_minor` (bool), `guardian_name` (nullable), `guardian_consent_status` (`not_required` | `pending` | `granted` | `revoked`), `guardian_consent_recorded_at`, `dominant_side` (`left` | `right` | `ambidextrous` | `unknown`), `height_cm` (numeric nullable — optional reference), `primary_sport`, `notes`, `is_demo` (bool), `created_at`, `updated_at`, `deleted_at`
   - Constraint: If `is_minor = true`, video upload/analysis requires `guardian_consent_status = 'granted'`.
8. **`sports`**
   - `id` (UUID PK), `slug` (unique: `strength`, `track`, `cricket`, `badminton`, `athletics_jump`), `name`, `description`, `is_active`
9. **`activities`**
   - `id` (UUID PK), `sport_id` (FK → `sports`), `slug` (unique: `squat`, `running`, `cricket_batting`, `badminton_overhead`, `jump_landing`), `name`, `mvp_priority` (int), `config_json` (JSONB: supported camera angles, required landmarks, phase definitions, rule thresholds, known limitations), `is_active`

### 2.3 Video Ingestion & Background Processing

10. **`uploaded_videos`**
    - `id` (UUID PK), `workspace_id` (FK, indexed), `uploaded_by` (FK → `users`), `storage_backend` (`local` | `s3`), `storage_key` (unique, UUID-based — never client filename), `original_filename_sanitized`, `mime_type`, `sha256_checksum` (indexed), `thumbnail_storage_key` (nullable), `annotated_storage_key` (nullable), `retention_expires_at` (nullable), `is_demo` (bool), `created_at`, `deleted_at`
11. **`video_metadata`**
    - `id` (UUID PK), `uploaded_video_id` (FK → `uploaded_videos`, unique), `duration_seconds` (float), `width` (int), `height` (int), `fps` (float), `is_variable_fps` (bool), `frame_count_estimated` (int), `codec`, `container_format`, `file_size_bytes` (bigint), `orientation_degrees` (int), `quality_warnings` (JSONB list), `probed_at`
12. **`analysis_sessions`**
    - `id` (UUID PK), `workspace_id` (FK, indexed), `athlete_id` (FK → `athletes`, indexed), `coach_id` (FK → `coaches`, nullable), `activity_id` (FK → `activities`), `uploaded_video_id` (FK → `uploaded_videos`), `title`, `camera_angle` (`front` | `side` | `rear` | `diagonal` | `unknown`), `target_person_bbox` (JSONB nullable `[x1,y1,x2,y2]`), `status` (`uploaded` | `queued` | `processing` | `completed` | `partially_completed` | `failed` | `cancelled`), `analysis_quality` (`high` | `moderate` | `low` | `insufficient`), `quality_notes` (JSONB), `model_2d_id` (FK → `model_registry`, nullable), `model_3d_id` (FK → `model_registry`, nullable), `pipeline_config_snapshot` (JSONB — reproducibility snapshot!), `has_2d_pose` (bool), `has_3d_pose` (bool), `is_demo` (bool), `demo_label` (nullable, e.g. `"Precomputed Sample Analysis"`), `recorded_at`, `completed_at`, `created_at`, `updated_at`, `deleted_at`
    - Composite index: `(workspace_id, athlete_id, created_at DESC)` and `(workspace_id, status)`.
13. **`processing_jobs`**
    - `id` (UUID PK), `workspace_id` (FK, indexed), `session_id` (FK → `analysis_sessions`, indexed), `celery_task_id` (indexed), `stage` (`uploaded` | `validating` | `queued` | `decoding` | `person_detection` | `pose_2d` | `temporal_processing` | `pose_3d` | `biomechanics` | `analytics` | `completed` | `partially_completed` | `failed` | `cancelled`), `progress_pct` (int 0..100), `stage_timings_ms` (JSONB), `peak_memory_mb` (float nullable), `device_used`, `error_stage` (nullable), `error_message` (nullable), `retry_count` (int), `started_at`, `finished_at`, `created_at`, `updated_at`

### 2.4 Model Research, Registry & Pose Predictions

14. **`model_registry`**
    - `id` (UUID PK), `name`, `variant`, `task_type` (`person_detection` | `pose_2d` | `pose_3d` | `equipment_detection`), `version`, `source_repo`, `checkpoint_location`, `checkpoint_sha256`, `code_license`, `weight_license`, `commercial_status` (`cleared` | `research_only` | `prohibited`), `keypoint_schema`, `input_resolution`, `hardware_requirements` (JSONB), `selection_status` (`candidate` | `selected_primary` | `selected_fallback` | `research_only` | `rejected`), `notes`, `created_at`, `updated_at`
    - Unique constraint: `(name, variant, version)`.
15. **`model_benchmarks`**
    - `id` (UUID PK), `model_id` (FK → `model_registry`, indexed), `benchmark_suite_name`, `dataset_or_clip_name`, `is_published_reference` (bool — separates author-reported vs locally measured!), `hardware_profile`, `metrics_json` (JSONB: AP/PCK/MPJPE/PA-MPJPE, FPS, latency_ms, cold_load_ms, peak_ram_mb, jitter, missing_rate, failure_rate), `visualization_storage_key` (nullable), `measured_at`, `created_at`
16. **`pose_predictions`**
    - `id` (UUID PK), `session_id` (FK → `analysis_sessions`, indexed), `model_id` (FK → `model_registry`), `dimension` (`2d` | `3d`), `coordinate_system` (`image_pixel` | `image_normalized` | `root_relative_3d_m` | `camera_relative_3d_estimate`), `is_calibrated_world` (bool, default `false`), `keypoint_schema` (e.g., `coco_17`, `blazepose_33`, `h36m_17`), `frame_count` (int), `sampled_fps` (float), `temporal_filter_type` (`one_euro` | `kalman` | `savgol` | `ema` | `none`), `temporal_filter_params` (JSONB), `artifact_storage_key` (stores compressed raw + smoothed sequences), `mean_confidence` (float), `missing_landmark_pct` (float), `created_at`
17. **`pose_landmarks`** *(Optional keyframe/summary landmark slice table for fast keyframe inspection without loading entire JSON/NPZ blob; full sequence lives in `artifact_storage_key`)*
    - `id` (UUID PK), `pose_prediction_id` (FK → `pose_predictions`, indexed), `frame_index` (int), `timestamp_ms` (float), `is_keyframe` (bool), `raw_landmarks_json` (JSONB), `smoothed_landmarks_json` (JSONB), `mean_frame_confidence` (float)
    - Index: `(pose_prediction_id, frame_index)`.

### 2.5 Biomechanics, Observations & Comparisons

18. **`movement_phases`**
    - `id` (UUID PK), `session_id` (FK → `analysis_sessions`, indexed), `repetition_number` (int, nullable for continuous cyclic runs), `phase_name` (e.g., `descent`, `bottom`, `ascent`, `stance`, `foot_strike`, `backlift`, `contact`), `start_frame` (int), `end_frame` (int), `start_ms` (float), `end_ms` (float), `duration_ms` (float), `detection_confidence` (float)
    - Index: `(session_id, start_frame)`.
19. **`joint_measurements`**
    - `id` (UUID PK), `session_id` (FK → `analysis_sessions`, indexed), `joint_name` (e.g., `left_knee_flexion`, `right_knee_flexion`, `trunk_inclination`), `side` (`left` | `right` | `center`), `unit` (`degrees`), `coordinate_basis` (`2d_image_plane` | `3d_root_relative`), `min_value` (float), `max_value` (float), `mean_value` (float), `rom_value` (float), `min_frame` (int), `max_frame` (int), `valid_frame_pct` (float), `series_storage_key` (or compact downsampled JSONB curve for chart rendering), `created_at`
20. **`movement_metrics`**
    - `id` (UUID PK), `session_id` (FK → `analysis_sessions`, indexed), `metric_key` (e.g., `repetition_count`, `knee_rom_symmetry_diff_deg`, `cadence_spm_est`, `tempo_descent_ascent_ratio`), `label`, `value` (float), `unit`, `is_estimate` (bool), `confidence_level` (`high` | `moderate` | `low`), `trace_metadata_json` (JSONB: source landmarks, frame range, formula/limitation note), `created_at`
21. **`technique_observations`**
    - `id` (UUID PK), `session_id` (FK → `analysis_sessions`, indexed), `rule_id`, `category` (`alignment` | `depth` | `symmetry` | `tempo` | `stability` | `data_quality`), `severity` (`info` | `review` | `notable`), `title`, `description`, `measured_value` (float nullable), `reference_threshold` (float nullable), `unit` (nullable), `start_frame` (int nullable), `end_frame` (int nullable), `start_ms` (float nullable), `end_ms` (float nullable), `evidence_json` (JSONB — full traceability to landmark IDs & frames), `created_at`
22. **`reference_movements`**
    - `id` (UUID PK), `workspace_id` (FK, indexed), `activity_id` (FK → `activities`), `title`, `description`, `source_session_id` (FK → `analysis_sessions`, nullable), `camera_angle`, `reference_curves_storage_key`, `is_system_default` (bool), `created_by` (FK → `users`, nullable), `created_at`, `deleted_at`
23. **`comparison_sessions`**
    - `id` (UUID PK), `workspace_id` (FK, indexed), `primary_session_id` (FK → `analysis_sessions`), `reference_session_id` (FK → `analysis_sessions`, nullable), `reference_movement_id` (FK → `reference_movements`, nullable), `alignment_method` (`dtw` | `phase_normalized`), `similarity_score` (float nullable — explicitly labeled *Movement Similarity Score*, never athletic ability), `similarity_methodology_json` (JSONB: features, weights, normalization, missing-data policy, limitations), `alignment_artifact_storage_key`, `summary_diffs_json` (JSONB), `created_by` (FK → `users`), `created_at`

### 2.6 Reporting, Knowledge, AI Explanations & Audit Trail

24. **`reports`**
    - `id` (UUID PK), `workspace_id` (FK, indexed), `session_id` (FK → `analysis_sessions`, indexed), `comparison_id` (FK → `comparison_sessions`, nullable), `format` (`pdf`), `storage_key`, `file_size_bytes`, `include_ai_explanation` (bool), `generated_by` (FK → `users`), `generated_at`
25. **`knowledge_articles`**
    - `id` (UUID PK), `activity_id` (FK → `activities`, nullable), `slug` (unique), `title`, `category` (`biomechanics_guide` | `recording_guidelines` | `model_limitations`), `content_markdown`, `citations_json` (JSONB), `is_published` (bool), `updated_at`
26. **`ai_explanations`**
    - `id` (UUID PK), `workspace_id` (FK, indexed), `session_id` (FK → `analysis_sessions`, indexed), `prompt_type` (`session_summary` | `comparison_summary` | `coach_qa`), `provider` (`google-genai`), `model_id` (e.g. `gemini-2.5-flash`), `input_snapshot_json` (JSONB — exact structured measurements sent to Gemini), `user_question` (text nullable), `response_markdown` (text), `disclaimers_included` (bool), `created_by` (FK → `users`, nullable), `created_at`
27. **`audit_logs`**
    - `id` (UUID PK), `workspace_id` (FK, nullable for system events, indexed), `actor_user_id` (FK → `users`, nullable), `action` (e.g. `video.uploaded`, `session.analyzed`, `report.exported`, `role.changed`, `athlete.deleted`), `resource_type`, `resource_id`, `ip_address`, `user_agent`, `metadata_json` (JSONB), `created_at` (indexed DESC)
    - Index: `(workspace_id, created_at DESC)`.

