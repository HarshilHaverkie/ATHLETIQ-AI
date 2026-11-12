"""Idempotent Demo & Reference Data Seeder for AthletiQ AI."""

from __future__ import annotations

import json
import math
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import SyncSessionLocal
from app.core.security import hash_password
from app.cv.biomechanics.engine import run_biomechanics_analysis
from app.cv.comparison.dtw import align_sessions_dtw
from app.models import (
    Activity,
    AIExplanation,
    AnalysisSession,
    Athlete,
    Coach,
    ComparisonSession,
    JointMeasurement,
    KnowledgeArticle,
    ModelBenchmark,
    ModelRegistry,
    MovementMetric,
    MovementPhase,
    Permission,
    PosePrediction,
    ReferenceMovement,
    Role,
    RolePermission,
    Sport,
    TechniqueObservation,
    User,
    Workspace,
    WorkspaceMember,
)
from app.research.pose_benchmark.models.registry import BLAZEPOSE_33_SCHEMA, build_candidate_registry
from app.services.storage import generate_storage_key, get_storage

SPORTS_DATA = [
    ("strength", "Strength & Conditioning", "Foundational compound movement mechanics and load symmetry."),
    ("track", "Running & Athletics", "Sagittal and frontal gait kinematics and cadence estimation."),
    ("cricket", "Cricket", "Batting stance, trigger, backlift, downswing, and follow-through analysis."),
    ("badminton", "Badminton", "Overhead stroke reach, trunk rotation, and split-step recovery."),
    ("athletics_jump", "Jump & Landing", "Vertical countermovement, take-off, flight, and landing flexion."),
]

ACTIVITIES_DATA = [
    ("squat", "strength", "Squat Analysis", 1, {
        "recommended_camera_angles": ["side", "front", "diagonal"],
        "required_landmarks": ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_shoulder", "right_shoulder"],
        "phases": ["standing", "descent", "bottom", "ascent", "return_to_standing"],
        "limitations": ["2D sagittal angles assume camera orthogonal to movement plane.", "Heel lift accuracy improves when foot landmarks are visible."],
    }),
    ("running", "track", "Running & Sprint Analysis", 2, {
        "recommended_camera_angles": ["side", "rear"],
        "required_landmarks": ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_elbow", "right_elbow"],
        "phases": ["foot_strike", "stance", "push_off", "swing"],
        "limitations": ["Cadence is an estimate above 20 FPS.", "Ground-contact time in milliseconds requires >= 60 FPS and is omitted otherwise."],
    }),
    ("cricket_batting", "cricket", "Cricket Batting Analysis", 3, {
        "recommended_camera_angles": ["front", "side", "diagonal"],
        "required_landmarks": ["nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_ankle", "right_ankle"],
        "phases": ["initial_stance", "trigger_movement", "backlift", "forward_backward_movement", "bat_downswing", "contact", "follow_through"],
        "limitations": ["Bat trajectory requires isolated equipment detector; body pose never fabricates bat angles."],
    }),
    ("badminton_overhead", "badminton", "Badminton Overhead Stroke", 4, {
        "recommended_camera_angles": ["side", "diagonal"],
        "required_landmarks": ["left_shoulder", "right_shoulder", "right_elbow", "right_wrist", "left_hip", "right_hip"],
        "phases": ["ready_position", "preparation_rotation", "overhead_extension", "follow_through", "recovery"],
        "limitations": ["Rapid shuttle impact speeds create motion blur below 60 FPS."],
    }),
    ("jump_landing", "athletics_jump", "Jump & Landing Analysis", 5, {
        "recommended_camera_angles": ["front", "side"],
        "required_landmarks": ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle"],
        "phases": ["preparation", "take_off", "flight", "landing", "recovery"],
        "limitations": ["Landing symmetry observations are kinematic measurements only, never injury predictions."],
    }),
]


def _synthetic_pose_sequence(
    activity_slug: str,
    n_frames: int = 90,
    fps: float = 30.0,
    depth_factor: float = 1.0,
    asymmetry_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate clean synthetic BlazePose-33 (2D + root-relative 3D) curves solely for precomputed demo sessions."""
    t = np.linspace(0.0, n_frames / fps, n_frames, dtype=np.float32)
    timestamps_ms = (t * 1000.0).astype(np.float32)
    coords_2d = np.zeros((n_frames, 33, 2), dtype=np.float32)
    coords_3d = np.zeros((n_frames, 33, 3), dtype=np.float32)
    scores = np.full((n_frames, 33), 0.92, dtype=np.float32)

    # Periodic phase curve depending on activity
    cycles = 3.0 if activity_slug in {"squat", "running"} else 1.0
    osc = 0.5 * (1.0 - np.cos(2.0 * math.pi * cycles * t / max(t[-1], 0.1)))  # 0..1..0

    for i in range(n_frames):
        p = float(osc[i]) * depth_factor
        hip_y = 0.50 + (0.14 * p if activity_slug in {"squat", "jump_landing"} else 0.02 * p)
        if activity_slug == "jump_landing":
            hip_y = 0.54 - 0.20 * float(np.sin(math.pi * i / max(n_frames - 1, 1)))
        shoulder_y = hip_y - 0.22
        head_y = shoulder_y - 0.09

        # Base skeleton (x, y) in normalized image frame
        hip_x = 0.48
        sh_x = hip_x - (0.045 * p if activity_slug == "squat" else 0.015)

        # Face / Head
        for fi in range(11):
            coords_2d[i, fi] = [sh_x - 0.01, head_y]
            coords_3d[i, fi] = [0.0, -0.62, 0.03]

        # Shoulders (11 L, 12 R)
        coords_2d[i, 11] = [sh_x - 0.04, shoulder_y]
        coords_2d[i, 12] = [sh_x + 0.04, shoulder_y]
        coords_3d[i, 11] = [-0.18, -0.45, 0.0]
        coords_3d[i, 12] = [0.18, -0.45, 0.0]

        # Arms / Elbows / Wrists
        arm_raise = p * 0.18 if activity_slug in {"cricket_batting", "badminton_overhead"} else 0.04 * p
        coords_2d[i, 13] = [sh_x - 0.07, shoulder_y + 0.08 - arm_raise * 0.5]
        coords_2d[i, 14] = [sh_x + 0.07, shoulder_y + 0.08 - arm_raise * 0.7]
        coords_2d[i, 15] = [sh_x - 0.09 - 0.06 * p, shoulder_y + 0.12 - arm_raise]
        coords_2d[i, 16] = [sh_x + 0.09 + 0.06 * p, shoulder_y + 0.12 - arm_raise * 1.2]
        for wi in (17, 19, 21):
            coords_2d[i, wi] = coords_2d[i, 15]
        for wi in (18, 20, 22):
            coords_2d[i, wi] = coords_2d[i, 16]

        coords_3d[i, 13] = [-0.26, -0.22 - arm_raise, 0.10]
        coords_3d[i, 14] = [0.26, -0.22 - arm_raise * 1.2, 0.12]
        coords_3d[i, 15] = [-0.24, -0.04 - arm_raise * 1.8, 0.25]
        coords_3d[i, 16] = [0.24, -0.04 - arm_raise * 2.0, 0.28]

        # Hips (23 L, 24 R)
        coords_2d[i, 23] = [hip_x - 0.03, hip_y]
        coords_2d[i, 24] = [hip_x + 0.03, hip_y]
        coords_3d[i, 23] = [-0.11, 0.0, 0.0]
        coords_3d[i, 24] = [0.11, 0.0, 0.0]

        # Knees (25 L, 26 R) & Ankles (27 L, 28 R)
        knee_fwd_l = 0.08 * p if activity_slug == "squat" else 0.09 * math.sin(2 * math.pi * cycles * i / n_frames)
        knee_fwd_r = 0.08 * (p + asymmetry_offset) if activity_slug == "squat" else -knee_fwd_l
        knee_y_l = 0.68 + 0.04 * p
        knee_y_r = 0.68 + 0.04 * (p + asymmetry_offset)

        coords_2d[i, 25] = [hip_x - 0.04 - knee_fwd_l, knee_y_l]
        coords_2d[i, 26] = [hip_x + 0.04 - knee_fwd_r, knee_y_r]
        coords_2d[i, 27] = [hip_x - 0.04, 0.86]
        coords_2d[i, 28] = [hip_x + 0.04 - (0.10 * math.sin(2 * math.pi * cycles * i / n_frames) if activity_slug == "running" else 0.0), 0.86]

        coords_3d[i, 25] = [-0.13, 0.36 - 0.08 * p, knee_fwd_l * 1.5]
        coords_3d[i, 26] = [0.13, 0.36 - 0.08 * (p + asymmetry_offset), knee_fwd_r * 1.5]
        coords_3d[i, 27] = [-0.13, 0.78, 0.0]
        coords_3d[i, 28] = [0.13, 0.78, -0.05]

        # Heels & Foot indices
        coords_2d[i, 29] = [coords_2d[i, 27, 0] + 0.015, 0.88]
        coords_2d[i, 30] = [coords_2d[i, 28, 0] + 0.015, 0.88]
        coords_2d[i, 31] = [coords_2d[i, 27, 0] - 0.04, 0.88]
        coords_2d[i, 32] = [coords_2d[i, 28, 0] - 0.04, 0.88]
        coords_3d[i, 29] = [-0.13, 0.82, -0.05]
        coords_3d[i, 30] = [0.13, 0.82, -0.05]
        coords_3d[i, 31] = [-0.13, 0.82, 0.14]
        coords_3d[i, 32] = [0.13, 0.82, 0.14]

    return coords_2d, coords_3d, scores, timestamps_ms


def seed_database(db: Session) -> dict[str, Any]:
    """Seed roles, permissions, workspaces, demo coaches/athletes, 15+ demo sessions, models & docs."""
    # 1. Roles & Permissions
    role_specs = {
        "admin": "Full workspace administration, user management, model & retention settings.",
        "coach": "Manage athletes, upload videos, run analysis, compare sessions, export reports.",
        "athlete": "View authorized personal sessions, progress trends, and shared PDF reports.",
        "viewer": "Read-only access to authorized workspace sessions and analytics.",
    }
    roles: dict[str, Role] = {}
    for rname, rdesc in role_specs.items():
        r = db.scalar(select(Role).where(Role.name == rname))
        if r is None:
            r = Role(name=rname, description=rdesc, is_system=True)
            db.add(r)
            db.flush()
        roles[rname] = r

    perm_codes = [
        ("workspace:read", "workspace", "read"),
        ("workspace:admin", "workspace", "admin"),
        ("athlete:read", "athlete", "read"),
        ("athlete:write", "athlete", "write"),
        ("session:read", "session", "read"),
        ("session:write", "session", "write"),
        ("report:export", "report", "export"),
        ("research:read", "research", "read"),
        ("audit:read", "audit", "read"),
    ]
    perms: dict[str, Permission] = {}
    for code, res, act in perm_codes:
        p = db.scalar(select(Permission).where(Permission.code == code))
        if p is None:
            p = Permission(code=code, resource=res, action=act, description=f"{act} {res}")
            db.add(p)
            db.flush()
        perms[code] = p

    role_perm_map = {
        "admin": list(perms.keys()),
        "coach": ["workspace:read", "athlete:read", "athlete:write", "session:read", "session:write", "report:export", "research:read"],
        "athlete": ["workspace:read", "session:read", "report:export"],
        "viewer": ["workspace:read", "athlete:read", "session:read", "research:read"],
    }
    for rname, pcodes in role_perm_map.items():
        for pc in pcodes:
            exists = db.scalar(
                select(RolePermission).where(
                    RolePermission.role_id == roles[rname].id,
                    RolePermission.permission_id == perms[pc].id,
                )
            )
            if not exists:
                db.add(RolePermission(role_id=roles[rname].id, permission_id=perms[pc].id))

    # 2. Primary Workspace & Secondary Isolation Test Workspace
    ws = db.scalar(select(Workspace).where(Workspace.slug == "haverkie-performance-lab"))
    if ws is None:
        ws = Workspace(
            name="Haverkie Performance Lab",
            slug="haverkie-performance-lab",
            settings_json={
                "max_video_size_mb": 250,
                "max_video_duration_seconds": 120,
                "frame_sampling_fps": 30,
                "processing_quality": "balanced",
                "demo_mode": True,
            },
        )
        db.add(ws)
        db.flush()

    ws_secondary = db.scalar(select(Workspace).where(Workspace.slug == "isolated-academy-beta"))
    if ws_secondary is None:
        ws_secondary = Workspace(
            name="Isolated Academy Beta",
            slug="isolated-academy-beta",
            settings_json={"max_video_size_mb": 100, "demo_mode": False},
        )
        db.add(ws_secondary)
        db.flush()

    # 3. Demo Users (Admin, 3 Coaches, Athlete, Viewer)
    demo_users_spec = [
        ("admin@athletiq.ai", "AthletiQ Admin", "AthletiQ2026!", "admin", ws),
        ("coach@athletiq.ai", "Coach Elena Vance", "AthletiQ2026!", "coach", ws),
        ("coach.maya@athletiq.ai", "Coach Maya Deshmukh", "AthletiQ2026!", "coach", ws),
        ("coach.arjun@athletiq.ai", "Coach Arjun Kapoor", "AthletiQ2026!", "coach", ws),
        ("athlete@athletiq.ai", "Liam Mercer (Athlete)", "AthletiQ2026!", "athlete", ws),
        ("viewer@athletiq.ai", "Performance Analyst Viewer", "AthletiQ2026!", "viewer", ws),
        ("other.coach@athletiq.ai", "External Academy Coach", "AthletiQ2026!", "coach", ws_secondary),
    ]
    users: dict[str, User] = {}
    for email, name, pw, rname, target_ws in demo_users_spec:
        u = db.scalar(select(User).where(User.email == email))
        if u is None:
            u = User(email=email, full_name=name, password_hash=hash_password(pw), is_active=True)
            db.add(u)
            db.flush()
        users[email] = u
        wm = db.scalar(
            select(WorkspaceMember).where(
                WorkspaceMember.workspace_id == target_ws.id,
                WorkspaceMember.user_id == u.id,
            )
        )
        if wm is None:
            db.add(
                WorkspaceMember(
                    workspace_id=target_ws.id,
                    user_id=u.id,
                    role_id=roles[rname].id,
                    status="active",
                )
            )

    # 4. Coaches (3+)
    coach_specs = [
        ("coach@athletiq.ai", "Coach Elena Vance", ["Squat Biomechanics", "Strength & Conditioning"], "CSCS, MSc Sports Biomechanics"),
        ("coach.maya@athletiq.ai", "Coach Maya Deshmukh", ["Sprint Mechanics", "Jump & Landing"], "UKA Level 4, PhD Kinematics"),
        ("coach.arjun@athletiq.ai", "Coach Arjun Kapoor", ["Cricket Batting", "Badminton Footwork"], "BCCI Level 3 Performance Coach"),
    ]
    coaches: list[Coach] = []
    for email, cname, specs, creds in coach_specs:
        c = db.scalar(select(Coach).where(Coach.workspace_id == ws.id, Coach.user_id == users[email].id))
        if c is None:
            c = Coach(
                workspace_id=ws.id,
                user_id=users[email].id,
                full_name=cname,
                specialties=specs,
                credentials=creds,
                bio=f"{cname} specializes in {', '.join(specs)}.",
                is_demo=True,
            )
            db.add(c)
            db.flush()
        coaches.append(c)

    # 5. Sports & Activities
    sports: dict[str, Sport] = {}
    for slug, name, desc in SPORTS_DATA:
        sp = db.scalar(select(Sport).where(Sport.slug == slug))
        if sp is None:
            sp = Sport(slug=slug, name=name, description=desc)
            db.add(sp)
            db.flush()
        sports[slug] = sp

    activities: dict[str, Activity] = {}
    for aslug, sslug, aname, prio, cfg in ACTIVITIES_DATA:
        act = db.scalar(select(Activity).where(Activity.slug == aslug))
        if act is None:
            act = Activity(sport_id=sports[sslug].id, slug=aslug, name=aname, mvp_priority=prio, config_json=cfg)
            db.add(act)
            db.flush()
        activities[aslug] = act

    # 6. Model Registry Entries
    registry = build_candidate_registry()
    reg_rows: dict[str, ModelRegistry] = {}
    for mkey, entry in registry.items():
        m = entry.metadata
        row = db.scalar(select(ModelRegistry).where(ModelRegistry.model_key == mkey))
        if row is None:
            row = ModelRegistry(
                model_key=m.model_id,
                name=m.name,
                variant=m.variant,
                task_type=m.task_type,
                version=m.version,
                source_repo=m.source_repo,
                checkpoint_location=m.checkpoint_location,
                checkpoint_sha256=m.checkpoint_sha256,
                code_license=m.code_license,
                weight_license=m.weight_license,
                commercial_status=m.commercial_status,
                keypoint_schema=m.keypoint_format,
                input_resolution=m.input_resolution,
                hardware_requirements={"summary": m.hardware_requirements},
                selection_status=m.selection_status,
                notes=m.notes,
            )
            db.add(row)
            db.flush()
        else:
            row.name = m.name
            row.variant = m.variant
            row.task_type = m.task_type
            row.version = m.version
            row.source_repo = m.source_repo
            row.checkpoint_location = m.checkpoint_location
            row.checkpoint_sha256 = m.checkpoint_sha256
            row.code_license = m.code_license
            row.weight_license = m.weight_license
            row.keypoint_schema = m.keypoint_format
            row.input_resolution = m.input_resolution
            row.hardware_requirements = {"summary": m.hardware_requirements}
            row.selection_status = m.selection_status
            row.commercial_status = m.commercial_status
            row.notes = m.notes
        reg_rows[mkey] = row

    # 6b. Persist measured Phase 2 Benchmarks into model_benchmarks
    summary_path = (
        Path(__file__).resolve().parents[1]
        / "research"
        / "pose_benchmark"
        / "reports"
        / "phase2"
        / "phase2_summary.json"
    )
    benchmarks_seeded = 0
    if summary_path.exists():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        for clip_name, clip_payload in summary_data.items():
            for res in clip_payload.get("results", []):
                mid = res.get("model_id")
                m_row = reg_rows.get(mid)
                if m_row is None:
                    continue
                exists_bm = db.scalar(
                    select(ModelBenchmark).where(
                        ModelBenchmark.model_id == m_row.id,
                        ModelBenchmark.benchmark_suite_name == "phase2_local_benchmark",
                        ModelBenchmark.dataset_or_clip_name == clip_name,
                    )
                )
                if exists_bm is None:
                    db.add(
                        ModelBenchmark(
                            model_id=m_row.id,
                            benchmark_suite_name="phase2_local_benchmark",
                            dataset_or_clip_name=clip_name,
                            is_published_reference=False,
                            hardware_profile="Apple M2 arm64 (CPU / 8GB Unified RAM)",
                            metrics_json=res,
                            visualization_storage_key=f"backend/app/research/pose_benchmark/reports/phase2/comparison_grid_{clip_name}.png",
                        )
                    )
                    benchmarks_seeded += 1

    # 7. Demo Athletes (6 fictional athletes)
    athlete_specs = [
        ("Liam Mercer", "Strength & Conditioning", "right", 178.5, coaches[0].id, users["athlete@athletiq.ai"].id, False, "not_required"),
        ("Priya Nair", "Cricket", "left", 166.0, coaches[2].id, None, False, "not_required"),
        ("Marcus Chen", "Track & Sprint", "right", 181.0, coaches[1].id, None, False, "not_required"),
        ("Sofia Rodriguez", "Badminton", "right", 169.5, coaches[2].id, None, False, "not_required"),
        ("Noah Okafor", "Jump & Athletics", "right", 184.0, coaches[1].id, None, False, "not_required"),
        ("Aanya Verma (Junior Academy)", "Cricket", "right", 159.0, coaches[2].id, None, True, "granted"),
    ]
    athletes: list[Athlete] = []
    for full_name, sport_name, dom, height_cm, coach_id, uid, is_minor, consent in athlete_specs:
        a = db.scalar(select(Athlete).where(Athlete.workspace_id == ws.id, Athlete.full_name == full_name))
        if a is None:
            a = Athlete(
                workspace_id=ws.id,
                user_id=uid,
                primary_coach_id=coach_id,
                full_name=full_name,
                is_minor=is_minor,
                guardian_name="Verified Parent/Guardian" if is_minor else None,
                guardian_consent_status=consent,
                guardian_consent_recorded_at=datetime.now(timezone.utc) if is_minor else None,
                dominant_side=dom,
                height_cm=height_cm,
                primary_sport=sport_name,
                notes="Demo athlete profile with precomputed sample movement sessions.",
                is_demo=True,
            )
            db.add(a)
            db.flush()
        athletes.append(a)

    # 8. Knowledge Articles
    articles = [
        ("squat-biomechanics-guide", "Squat Kinematics & Depth Measurement Guide", "biomechanics_guide", activities["squat"].id,
         "### Sagittal vs Frontal Squat Camera Setup\nPlace the camera perpendicular (side view) at hip height for knee/hip flexion and trunk inclination. Use a front view when reviewing bilateral symmetry.\n\n### Limitations\n2D planar angles assume camera alignment and do not replace force-plate kinetics."),
        ("recording-guidelines", "AthletiQ AI Video Recording Best Practices", "recording_guidelines", None,
         "### Recording Checklist\n1. Keep full body visible from head to shoes.\n2. Mount camera on a tripod to avoid pan/tilt distortion.\n3. Ensure bright, even lighting and minimal loose clothing occlusion.\n4. Use >= 30 FPS (60+ FPS for sprinting/cricket strokes)."),
        ("monocular-3d-limitations", "Understanding Monocular 3D Pose Estimates", "model_limitations", None,
         "### Root-Relative vs Calibrated World Coordinates\nMonocular 3D skeletons estimate joint geometry relative to the pelvis center without external camera calibration. Never interpret uncalibrated estimates as physical distances in centimeters or meters."),
    ]
    for slug, title, cat, act_id, md in articles:
        if db.scalar(select(KnowledgeArticle).where(KnowledgeArticle.slug == slug)) is None:
            db.add(
                KnowledgeArticle(
                    activity_id=act_id,
                    slug=slug,
                    title=title,
                    category=cat,
                    content_markdown=md,
                    citations_json=["AthletiQ AI Biomechanics Methodology v1.0"],
                )
            )

    # 9. Seed 16 Precomputed Sample Sessions (across Squat, Running, Cricket, Badminton, Jump)
    existing_demo_sessions = db.scalars(
        select(AnalysisSession).where(AnalysisSession.workspace_id == ws.id, AnalysisSession.is_demo.is_(True))
    ).all()
    if len(existing_demo_sessions) < 15:
        storage = get_storage()
        demo_plan = [
            # (athlete_idx, coach_idx, activity_slug, title, camera_angle, depth_factor, asym, days_ago)
            (0, 0, "squat", "Baseline Barbell Back Squat — Week 1", "side", 0.86, 0.04, 28),
            (0, 0, "squat", "Tempo Squat Progression — Week 3", "side", 0.96, 0.03, 14),
            (0, 0, "squat", "Pre-Competition Squat Check — Week 5", "side", 1.04, 0.02, 4),
            (2, 1, "squat", "Explosive Box Squat Screening", "diagonal", 0.88, 0.07, 19),
            (3, 2, "squat", "Split-Prep Goblet Squat Symmetry", "front", 0.94, 0.09, 11),
            (4, 1, "squat", "Countermovement Strength Squat", "side", 1.00, 0.03, 7),
            (2, 1, "running", "30m Acceleration Stride Check", "side", 1.00, 0.02, 22),
            (2, 1, "running", "Max Velocity Upright Mechanics", "side", 1.05, 0.02, 9),
            (0, 0, "running", "Conditioning Treadmill Cadence Check", "side", 0.92, 0.05, 16),
            (4, 1, "running", "Approach Run Rhythm Analysis", "side", 0.98, 0.04, 5),
            (1, 2, "cricket_batting", "Front-Foot Cover Drive Mechanics", "front", 1.00, 0.04, 18),
            (1, 2, "cricket_batting", "Backlift & Downswing Alignment", "side", 0.96, 0.03, 6),
            (5, 2, "cricket_batting", "Junior Academy Stance & Trigger Drill", "front", 0.90, 0.05, 3),
            (3, 2, "badminton_overhead", "Overhead Clear Reach & Rotation", "diagonal", 1.00, 0.04, 12),
            (3, 2, "badminton_overhead", "Smash Follow-Through Recovery", "diagonal", 1.04, 0.03, 2),
            (4, 1, "jump_landing", "Drop Jump Landing Flexion Check", "front", 0.98, 0.06, 8),
        ]

        created_sessions: list[AnalysisSession] = []
        now = datetime.now(timezone.utc)
        m2d_row = reg_rows.get("mediapipe_heavy")
        for a_idx, c_idx, aslug, title, angle, depth_f, asym, days_ago in demo_plan:
            coords_2d, coords_3d, scores, ts_ms = _synthetic_pose_sequence(
                aslug, n_frames=90, fps=30.0, depth_factor=depth_f, asymmetry_offset=asym
            )
            bio = run_biomechanics_analysis(
                activity_slug=aslug,
                camera_angle=angle,
                raw_coords_2d_norm=coords_2d,
                scores_2d=scores,
                timestamps_ms=ts_ms,
                schema=BLAZEPOSE_33_SCHEMA,
                coords_3d=coords_3d,
                coordinate_system_3d="root_relative_m",
            )

            p2_key = generate_storage_key("processed", str(ws.id), "json")
            storage.save_bytes(p2_key, json.dumps({
                "schema": "blazepose_33",
                "names": list(BLAZEPOSE_33_SCHEMA.names),
                "edges": [list(e) for e in BLAZEPOSE_33_SCHEMA.skeleton_edges],
                "left_indices": list(BLAZEPOSE_33_SCHEMA.left_indices),
                "right_indices": list(BLAZEPOSE_33_SCHEMA.right_indices),
                "width": 720,
                "height": 1280,
                "timestamps_ms": [round(float(v), 2) for v in ts_ms],
                "raw_2d_norm": np.round(coords_2d, 5).tolist(),
                "smoothed_2d_norm": np.round(bio["smoothed_2d_norm"], 5).tolist(),
                "scores": np.round(scores, 4).tolist(),
                "is_precomputed_demo": True,
            }).encode("utf-8"))

            p3_key = generate_storage_key("processed", str(ws.id), "json")
            storage.save_bytes(p3_key, json.dumps({
                "schema": "blazepose_33",
                "names": list(BLAZEPOSE_33_SCHEMA.names),
                "edges": [list(e) for e in BLAZEPOSE_33_SCHEMA.skeleton_edges],
                "left_indices": list(BLAZEPOSE_33_SCHEMA.left_indices),
                "right_indices": list(BLAZEPOSE_33_SCHEMA.right_indices),
                "coordinate_system": "root_relative_m",
                "is_calibrated_world": False,
                "timestamps_ms": [round(float(v), 2) for v in ts_ms],
                "raw_3d": np.round(coords_3d, 5).tolist(),
                "smoothed_3d": np.round(bio["smoothed_3d"], 5).tolist(),
                "is_precomputed_demo": True,
            }).encode("utf-8"))

            rec_time = now - timedelta(days=days_ago)
            sess = AnalysisSession(
                workspace_id=ws.id,
                athlete_id=athletes[a_idx].id,
                coach_id=coaches[c_idx].id,
                activity_id=activities[aslug].id,
                uploaded_video_id=None,
                title=title,
                camera_angle=angle,
                status="completed",
                analysis_quality=bio["analysis_quality"],
                quality_notes=["Precomputed Sample Analysis — deterministic biomechanics over synthetic reference kinematics."],
                model_2d_id=m2d_row.id if m2d_row else None,
                model_3d_id=m2d_row.id if m2d_row else None,
                pipeline_config_snapshot={"demo_precomputed": True, "temporal_filter": "one_euro"},
                has_2d_pose=True,
                has_3d_pose=True,
                is_demo=True,
                demo_label="Precomputed Sample Analysis",
                recorded_at=rec_time,
                completed_at=rec_time,
                created_at=rec_time,
            )
            db.add(sess)
            db.flush()
            created_sessions.append(sess)

            db.add(PosePrediction(
                session_id=sess.id, model_id=m2d_row.id if m2d_row else None, dimension="2d",
                coordinate_system="image_normalized", is_calibrated_world=False,
                keypoint_schema="blazepose_33", frame_count=90, sampled_fps=30.0,
                temporal_filter_type="one_euro", artifact_storage_key=p2_key,
                mean_confidence=bio["mean_confidence"], missing_landmark_pct=bio["missing_landmark_pct"],
            ))
            db.add(PosePrediction(
                session_id=sess.id, model_id=m2d_row.id if m2d_row else None, dimension="3d",
                coordinate_system="root_relative_m", is_calibrated_world=False,
                keypoint_schema="blazepose_33", frame_count=90, sampled_fps=30.0,
                temporal_filter_type="one_euro", artifact_storage_key=p3_key,
                mean_confidence=bio["mean_confidence"], missing_landmark_pct=bio["missing_landmark_pct"],
            ))
            for ph in bio["phases"]:
                db.add(MovementPhase(session_id=sess.id, **ph))
            for _, jdata in bio["angle_results"].items():
                db.add(JointMeasurement(
                    session_id=sess.id, joint_name=jdata["joint_name"], label=jdata["label"],
                    side=jdata["side"], unit=jdata["unit"], coordinate_basis=jdata["coordinate_basis"],
                    min_value=jdata["min_value"], max_value=jdata["max_value"], mean_value=jdata["mean_value"],
                    rom_value=jdata["rom_value"], min_frame=jdata["min_frame"], max_frame=jdata["max_frame"],
                    valid_frame_pct=jdata["valid_frame_pct"], series_json=jdata["series_deg"],
                ))
            for m in bio["metrics"]:
                db.add(MovementMetric(session_id=sess.id, **m))
            for obs in bio["observations"]:
                db.add(TechniqueObservation(session_id=sess.id, **obs))

        # Add Reference Movement & Demo Comparison between Liam's Week 1 and Week 5 Squat
        if len(created_sessions) >= 3:
            s1, s3 = created_sessions[0], created_sessions[2]
            ref = ReferenceMovement(
                workspace_id=ws.id,
                activity_id=activities["squat"].id,
                title="Reference Side-View Deep Squat Standard",
                description="Clean sagittal reference curve used for DTW movement alignment.",
                source_session_id=s3.id,
                camera_angle="side",
                is_system_default=True,
                created_by=users["coach@athletiq.ai"].id,
            )
            db.add(ref)
            db.flush()

            j1 = {j.joint_name: {"series_deg": j.series_json, "rom_value": j.rom_value} for j in db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == s1.id)).all()}
            j3 = {j.joint_name: {"series_deg": j.series_json, "rom_value": j.rom_value} for j in db.scalars(select(JointMeasurement).where(JointMeasurement.session_id == s3.id)).all()}
            dtw_res = align_sessions_dtw(j1, j3, camera_angle_a="side", camera_angle_b="side")
            db.add(ComparisonSession(
                workspace_id=ws.id,
                primary_session_id=s1.id,
                reference_session_id=s3.id,
                reference_movement_id=ref.id,
                alignment_method="dtw",
                similarity_score=dtw_res["similarity_score"],
                similarity_methodology_json=dtw_res["similarity_methodology"],
                summary_diffs_json={
                    "weighted_mae_deg": dtw_res["weighted_mae_deg"],
                    "per_joint_aligned_mae_deg": dtw_res["per_joint_aligned_mae_deg"],
                    "rom_diffs_deg": dtw_res["rom_diffs_deg"],
                    "warnings": dtw_res["warnings"],
                },
                created_by=users["coach@athletiq.ai"].id,
            ))

    db.commit()
    return {
        "workspace_id": str(ws.id),
        "athletes_seeded": len(athletes),
        "coaches_seeded": len(coaches),
    }


if __name__ == "__main__":
    with SyncSessionLocal() as session:
        summary = seed_database(session)
        print("Seeded AthletiQ AI demo data:", summary)
