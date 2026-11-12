export type UserRole = 'admin' | 'coach' | 'athlete' | 'viewer'

export interface UserInfo {
  id: string
  email: string
  full_name: string
  role: UserRole
  workspace_id: string
  workspace_name: string
}

export interface Athlete {
  id: string
  full_name: string
  primary_sport: string
  dominant_side: string
  height_cm: number | null
  date_of_birth: string | null
  is_minor: boolean
  guardian_name: string | null
  guardian_consent_status: string
  notes: string
  is_demo: boolean
  created_at: string
}

export interface Activity {
  id: string
  slug: string
  name: string
  sport_slug: string
  sport_name: string
  mvp_priority: number
  config: Record<string, unknown>
}

export interface SessionSummary {
  id: string
  title: string
  athlete_id: string
  athlete_name: string
  activity_slug: string
  activity_name: string
  sport_name: string
  camera_angle: string
  status: string
  analysis_quality: string
  has_2d_pose: boolean
  has_3d_pose: boolean
  is_demo: boolean
  demo_label: string | null
  uploaded_video_id: string | null
  job_progress_pct: number
  job_stage: string
  recorded_at: string
  created_at: string
}

export interface MovementPhase {
  id: string
  repetition_number: number | null
  phase_name: string
  start_frame: number
  end_frame: number
  start_ms: number
  end_ms: number
  duration_ms: number
  detection_confidence: number
}

export interface JointMeasurement {
  id: string
  joint_name: string
  label: string
  side: string
  unit: string
  coordinate_basis: string
  min_value: number
  max_value: number
  mean_value: number
  rom_value: number
  min_frame: number
  max_frame: number
  valid_frame_pct: number
  series: (number | null)[]
}

export interface MovementMetric {
  id: string
  metric_key: string
  label: string
  value: number
  unit: string
  is_estimate: boolean
  confidence_level: string
  trace_metadata: Record<string, unknown>
}

export interface TechniqueObservation {
  id: string
  rule_id: string
  category: string
  severity: string
  title: string
  description: string
  measured_value: number | null
  reference_threshold: number | null
  unit: string | null
  start_frame: number | null
  end_frame: number | null
  evidence: Record<string, unknown>
}

export interface SessionDetail {
  id: string
  title: string
  camera_angle: string
  status: string
  analysis_quality: string
  quality_notes: string[]
  has_2d_pose: boolean
  has_3d_pose: boolean
  is_demo: boolean
  demo_label: string | null
  pipeline_config_snapshot: Record<string, unknown>
  recorded_at: string
  completed_at: string | null
  created_at: string
  athlete: { id: string; full_name: string; primary_sport: string } | null
  activity: { slug: string; name: string; sport_name: string; config: Record<string, unknown> } | null
  video: {
    id: string
    filename: string
    has_annotated: boolean
    has_thumbnail: boolean
    metadata: {
      duration_seconds: number
      width: number
      height: number
      fps: number
      codec: string
      quality_warnings: string[]
    } | null
  } | null
  job: {
    id: string
    stage: string
    progress_pct: number
    stage_timings_ms: Record<string, number>
    peak_memory_mb: number | null
    device_used: string
    error_stage: string | null
    error_message: string | null
  } | null
  models: {
    pose_2d: { key: string; name: string; variant: string; version: string } | null
    pose_3d: { key: string; name: string; variant: string; version: string } | null
  }
  phases: MovementPhase[]
  joint_measurements: JointMeasurement[]
  metrics: MovementMetric[]
  observations: TechniqueObservation[]
  ai_explanations: {
    id: string
    prompt_type: string
    model_id: string
    user_question: string | null
    response_markdown: string
    created_at: string
  }[]
  reports: {
    id: string
    format: string
    file_size_bytes: number
    generated_at: string
  }[]
}

export interface Pose2DArtifact {
  schema: string
  names: string[]
  edges: [number, number][]
  left_indices: number[]
  right_indices: number[]
  width: number
  height: number
  timestamps_ms: number[]
  raw_2d_norm: number[][][]
  smoothed_2d_norm: number[][][]
  scores: number[][]
  temporal_filter_type?: string
  coordinate_system?: string
}

export interface Pose3DArtifact {
  schema: string
  names: string[]
  edges: [number, number][]
  left_indices: number[]
  right_indices: number[]
  coordinate_system: string
  is_calibrated_world: boolean
  timestamps_ms: number[]
  raw_3d: number[][][]
  smoothed_3d: number[][][]
  disclaimer?: string
}

