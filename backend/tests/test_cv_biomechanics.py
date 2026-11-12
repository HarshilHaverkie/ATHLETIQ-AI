"""CV, pose adapter, temporal smoothing, and deterministic biomechanics tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app.cv.biomechanics.angles import (
    SQUAT_ANGLES,
    AngleDefinition,
    compute_joint_angles,
)
from app.cv.biomechanics.engine import run_biomechanics_analysis
from app.cv.biomechanics.symmetry import (
    compute_repetition_consistency,
    compute_symmetry_metrics,
)
from app.cv.comparison.dtw import align_sessions_dtw
from app.cv.decoding.ffmpeg_decoder import (
    generate_thumbnail,
    probe_video_metadata,
    stream_sampled_frames,
)
from app.cv.segmentation.phases import segment_squat_movements
from app.cv.tracking.temporal import TemporalFilterConfig, smooth_pose_sequence
from app.research.pose_benchmark.adapters.base import (
    KeypointSchema,
    PoseFramePrediction,
    PreprocessContext,
)
from app.research.pose_benchmark.adapters.mediapipe_adapter import MediaPipePoseAdapter
from app.research.pose_benchmark.adapters.rtmpose_adapter import RTMPoseAdapter
from app.research.pose_benchmark.models.registry import BLAZEPOSE_33_SCHEMA

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_SQUAT_VIDEO = REPO_ROOT / "datasets" / "benchmark_clips" / "squat_mathworks.mp4"


def _simple_squat_schema() -> KeypointSchema:
    return KeypointSchema(
        name="test_squat_8",
        num_keypoints=8,
        names=(
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ),
        skeleton_edges=((0, 2), (2, 4), (4, 6), (1, 3), (3, 5), (5, 7)),
        left_indices=(0, 2, 4, 6),
        right_indices=(1, 3, 5, 7),
        left_right_pairs=((0, 1), (2, 3), (4, 5), (6, 7)),
        supports_3d=False,
        coordinate_system_3d="none",
    )


def test_video_decoding_sampling_and_thumbnail(tmp_path: Path) -> None:
    assert REAL_SQUAT_VIDEO.exists(), f"Missing online test video: {REAL_SQUAT_VIDEO}"

    meta = probe_video_metadata(REAL_SQUAT_VIDEO)
    assert meta.width == 720
    assert meta.height == 1280
    assert meta.fps > 55.0
    assert meta.duration_seconds > 18.0

    sampled = []
    for idx, ts_ms, frame in stream_sampled_frames(REAL_SQUAT_VIDEO, sample_fps=10.0, max_width=480):
        sampled.append((idx, ts_ms, frame.shape))
        if len(sampled) >= 8:
            break

    assert len(sampled) == 8
    assert sampled[0][0] == 0
    assert sampled[-1][0] == 7
    # Timestamp strictly monotonically increasing and width resized <= 480
    for i in range(1, len(sampled)):
        assert sampled[i][1] > sampled[i - 1][1]
    assert sampled[0][2][1] <= 480

    thumb = generate_thumbnail(REAL_SQUAT_VIDEO, tmp_path / "thumb.jpg")
    assert thumb.exists()
    assert thumb.stat().st_size > 4000


def test_vector_joint_angle_accuracy_and_confidence_gating() -> None:
    schema = _simple_squat_schema()
    t_steps = 4
    coords = np.zeros((t_steps, 8, 2), dtype=np.float32)
    scores = np.ones((t_steps, 8), dtype=np.float32) * 0.95
    ts_ms = np.array([0.0, 33.3, 66.7, 100.0], dtype=np.float32)

    # Frame 0: right-angle knee (hip=(0.5,0.4), knee=(0.5,0.6), ankle=(0.7,0.6)) -> 90 deg
    # Frame 1: straight leg (hip=(0.5,0.3), knee=(0.5,0.6), ankle=(0.5,0.9)) -> 180 deg
    # Frame 2: 45-degree bend (hip=(0.5,0.4), knee=(0.5,0.6), ankle=(0.7,0.4)) -> 45 deg
    # Frame 3: low confidence at knee (score=0.10) -> must gate to None
    for side_offset in (0, 1):
        coords[0, 2 + side_offset] = [0.5, 0.4]
        coords[0, 4 + side_offset] = [0.5, 0.6]
        coords[0, 6 + side_offset] = [0.7, 0.6]

        coords[1, 2 + side_offset] = [0.5, 0.3]
        coords[1, 4 + side_offset] = [0.5, 0.6]
        coords[1, 6 + side_offset] = [0.5, 0.9]

        coords[2, 2 + side_offset] = [0.5, 0.4]
        coords[2, 4 + side_offset] = [0.5, 0.6]
        coords[2, 6 + side_offset] = [0.7, 0.4]

        coords[3, 2 + side_offset] = [0.5, 0.4]
        coords[3, 4 + side_offset] = [0.5, 0.6]
        coords[3, 6 + side_offset] = [0.7, 0.6]
        scores[3, 4 + side_offset] = 0.10

        # Upright shoulder directly above hip -> trunk inclination 0 deg
        coords[:, side_offset] = [0.5, 0.1]

    angle_defs = (
        AngleDefinition("left_knee_flexion", "Left Knee Angle", "left", "joint_3pt", ("left_hip", "left_knee", "left_ankle")),
        AngleDefinition("trunk_inclination", "Trunk Inclination", "center", "segment_vertical", ("left_hip", "right_hip", "left_shoulder", "right_shoulder")),
    )
    res = compute_joint_angles(coords, scores, ts_ms, schema, angle_defs, min_confidence=0.35)

    knee_series = res["left_knee_flexion"]["series_deg"]
    assert abs(knee_series[0] - 90.0) < 0.2
    assert abs(knee_series[1] - 180.0) < 0.2
    assert abs(knee_series[2] - 45.0) < 0.2
    assert knee_series[3] is None
    assert res["left_knee_flexion"]["valid_frame_pct"] == 75.0
    assert res["left_knee_flexion"]["rom_value"] == 135.0
    assert abs(res["trunk_inclination"]["mean_value"] - 0.0) < 0.5


def test_temporal_smoothing_reduces_jitter_and_preserves_raw() -> None:
    rng = np.random.default_rng(42)
    n = 60
    ts_ms = np.arange(n, dtype=np.float32) * 33.33
    clean = np.stack([np.sin(np.linspace(0, 2 * np.pi, n)) * 0.2 + 0.5, np.cos(np.linspace(0, 2 * np.pi, n)) * 0.1 + 0.5], axis=1)
    noisy = clean[:, None, :] + rng.normal(0.0, 0.015, size=(n, 4, 2)).astype(np.float32)
    raw_copy = noisy.copy()
    scores = np.full((n, 4), 0.9, dtype=np.float32)

    for ftype in ("one_euro", "kalman", "savgol"):
        smoothed = smooth_pose_sequence(noisy, scores, ts_ms, TemporalFilterConfig(filter_type=ftype))
        assert np.array_equal(noisy, raw_copy), "Raw coordinates must remain unmodified"
        raw_jitter = float(np.sqrt(np.mean(np.diff(noisy, n=2, axis=0) ** 2)))
        smooth_jitter = float(np.sqrt(np.mean(np.diff(smoothed, n=2, axis=0) ** 2)))
        assert smooth_jitter < raw_jitter, f"Expected {ftype} filter to reduce frame-to-frame jitter"


def test_squat_phase_segmentation_rep_counting_symmetry_and_dtw() -> None:
    schema = BLAZEPOSE_33_SCHEMA
    # Build two complete squat repetitions (90 frames at 30 FPS) + a tiny shallow wiggle at end
    n = 110
    fps = 30.0
    ts_ms = np.arange(n, dtype=np.float32) * (1000.0 / fps)

    def _make_knee_series(left_depth_deg: float, right_depth_deg: float) -> dict[str, dict]:
        angles = np.full(n, 172.0, dtype=np.float32)
        # Rep 1: frames 10..40, bottom at 25
        for f in range(10, 41):
            phase = 1.0 - abs(f - 25) / 15.0
            angles[f] = 172.0 - phase * (172.0 - left_depth_deg)
        # Rep 2: frames 50..80, bottom at 65
        for f in range(50, 81):
            phase = 1.0 - abs(f - 65) / 15.0
            angles[f] = 172.0 - phase * (172.0 - left_depth_deg)
        # Tiny 8-deg wiggle at 90..98 (must NOT be double-counted as a rep!)
        for f in range(90, 99):
            angles[f] = 164.0

        r_angles = np.where(
            angles < 160.0,
            angles + (right_depth_deg - left_depth_deg) * ((172.0 - angles) / max(172.0 - left_depth_deg, 1.0)),
            angles,
        )
        return {
            "left_knee_flexion": {
                "joint_name": "left_knee_flexion",
                "label": "Left Knee Angle",
                "min_value": float(np.min(angles)),
                "max_value": float(np.max(angles)),
                "mean_value": float(np.mean(angles)),
                "rom_value": float(np.max(angles) - np.min(angles)),
                "valid_frame_pct": 100.0,
                "series_deg": [float(v) for v in angles],
            },
            "right_knee_flexion": {
                "joint_name": "right_knee_flexion",
                "label": "Right Knee Angle",
                "min_value": float(np.min(r_angles)),
                "max_value": float(np.max(r_angles)),
                "mean_value": float(np.mean(r_angles)),
                "rom_value": float(np.max(r_angles) - np.min(r_angles)),
                "valid_frame_pct": 100.0,
                "series_deg": [float(v) for v in r_angles],
            },
            "left_hip_flexion": {
                "joint_name": "left_hip_flexion",
                "label": "Left Hip Angle",
                "min_value": 85.0,
                "max_value": 175.0,
                "mean_value": 135.0,
                "rom_value": 90.0,
                "valid_frame_pct": 100.0,
                "series_deg": [float(v) for v in angles],
            },
            "right_hip_flexion": {
                "joint_name": "right_hip_flexion",
                "label": "Right Hip Angle",
                "min_value": 85.0,
                "max_value": 175.0,
                "mean_value": 135.0,
                "rom_value": 90.0,
                "valid_frame_pct": 100.0,
                "series_deg": [float(v) for v in angles],
            },
            "trunk_inclination": {
                "joint_name": "trunk_inclination",
                "label": "Trunk Inclination",
                "min_value": 5.0,
                "max_value": 32.0,
                "mean_value": 18.0,
                "rom_value": 27.0,
                "valid_frame_pct": 100.0,
                "series_deg": [20.0] * n,
            },
        }

    angle_res = _make_knee_series(left_depth_deg=82.0, right_depth_deg=96.0)
    phases, reps = segment_squat_movements(angle_res, ts_ms)
    assert len(reps) == 2
    assert reps[0]["repetition_number"] == 1
    assert reps[1]["repetition_number"] == 2
    assert {p["phase_name"] for p in phases} >= {"descent", "bottom", "ascent"}

    consistency = compute_repetition_consistency(reps)
    assert consistency["consistency_computable"] is True
    assert consistency["rep_count"] == 2

    sym = compute_symmetry_metrics(angle_res)
    knee_sym = next(s for s in sym if s["joint_group"] == "knee_flexion")
    assert abs(knee_sym["rom_diff_deg"] - 14.0) < 0.5

    # DTW self-comparison and camera-angle mismatch warning check
    dtw_same = align_sessions_dtw(angle_res, angle_res, camera_angle_a="side", camera_angle_b="side")
    assert dtw_same["similarity_score"] == 100.0
    assert dtw_same["weighted_mae_deg"] == 0.0
    assert dtw_same["warnings"] == []

    dtw_mismatch = align_sessions_dtw(angle_res, angle_res, camera_angle_a="front", camera_angle_b="side")
    assert len(dtw_mismatch["warnings"]) == 1
    assert "Camera angle mismatch" in dtw_mismatch["warnings"][0]


def test_pose_model_adapter_contract_consistency() -> None:
    cap = cv2.VideoCapture(str(REAL_SQUAT_VIDEO))
    assert cap.isOpened()
    cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    # 1. Primary adapter: MediaPipe Heavy
    mp_adapter = MediaPipePoseAdapter("mediapipe_heavy", running_mode="IMAGE")
    try:
        mp_adapter.load_model(device="cpu")
        inp, fmeta = mp_adapter.preprocess(frame, PreprocessContext(frame_index=0, timestamp_ms=0.0))
        raw = mp_adapter.predict(inp)
        mp_pred: PoseFramePrediction = mp_adapter.postprocess(raw, fmeta)
        mp_schema = mp_adapter.get_keypoint_schema()
        assert mp_schema.name == "blazepose_33"
        assert mp_pred.detection_found is True
        assert mp_pred.keypoints_2d_px.shape == (33, 2)
        assert mp_pred.keypoints_2d_norm.shape == (33, 2)
        assert mp_pred.keypoints_3d is not None and mp_pred.keypoints_3d.shape == (33, 3)
        assert mp_pred.coordinate_system_3d == "root_relative_m"
    finally:
        mp_adapter.release_resources()

    # 2. Secondary adapter: RTMPose-M (sequential load after releasing MediaPipe to respect 8GB RAM limit)
    rtm_adapter = RTMPoseAdapter("rtmpose_m_coco")
    try:
        rtm_adapter.load_model(device="cpu")
        inp, fmeta = rtm_adapter.preprocess(frame, PreprocessContext(frame_index=0, timestamp_ms=0.0))
        raw = rtm_adapter.predict(inp)
        rtm_pred: PoseFramePrediction = rtm_adapter.postprocess(raw, fmeta)
        rtm_schema = rtm_adapter.get_keypoint_schema()
        assert rtm_schema.name == "coco_17"
        assert rtm_pred.detection_found is True
        assert rtm_pred.keypoints_2d_px.shape == (17, 2)
        assert rtm_pred.keypoints_2d_norm.shape == (17, 2)
        assert rtm_pred.keypoints_3d is None
        assert rtm_pred.coordinate_system_3d == "none"
    finally:
        rtm_adapter.release_resources()


def test_rtmpose_m_to_posemamba_l_lifting_and_consistency() -> None:
    import torch
    from app.research.pose_benchmark.adapters.posemamba_adapter import PoseMambaLAdapter
    from app.research.pose_benchmark.adapters.posemamba_model import selective_scan_torch

    # 1. Verify scan precision & zero-NaN behavior
    torch.manual_seed(7)
    us = torch.randn(1, 4 * 16, 80)
    dts = torch.randn(1, 4 * 16, 80) * 0.25
    As = -torch.exp(torch.randn(4 * 16, 8))
    Bs = torch.randn(1, 4, 8, 80) * 0.25
    Cs = torch.randn(1, 4, 8, 80) * 0.25
    Ds = torch.randn(4 * 16)
    scan_out = selective_scan_torch(us, dts, As, Bs, Cs, Ds, delta_softplus=True)
    assert scan_out.shape == (1, 64, 80)
    assert torch.isfinite(scan_out).all()

    # 2. Extract real 2D poses with RTMPose-M from squat_outdoor_front.mp4, release, then lift with PoseMamba-L
    front_squat = REPO_ROOT / "datasets" / "benchmark_clips" / "squat_outdoor_front.mp4"
    assert front_squat.exists()
    cap = cv2.VideoCapture(str(front_squat))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    for fidx in range(0, 240, 12):  # 20 frames across standing -> squat bottom -> standing
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, fr = cap.read()
        if ok and fr is not None:
            frames.append(fr)
    cap.release()
    assert len(frames) >= 15

    rtm = RTMPoseAdapter("rtmpose_m_coco")
    try:
        rtm.load_model("cpu")
        kps_px, scs = [], []
        for idx, fr in enumerate(frames):
            inp, fmeta = rtm.preprocess(fr, PreprocessContext(frame_index=idx, timestamp_ms=idx * 400.0))
            pred = rtm.postprocess(rtm.predict(inp), fmeta)
            kps_px.append(pred.keypoints_2d_px)
            scs.append(pred.scores_2d)
    finally:
        rtm.release_resources()

    kp_arr = np.stack(kps_px, axis=0)
    sc_arr = np.stack(scs, axis=0)

    pm = PoseMambaLAdapter(checkpoint_dir=REPO_ROOT / "models" / "checkpoints" / "pose3d")
    try:
        pm.load_model("auto")
        schema_3d = pm.get_keypoint_schema()
        assert schema_3d.name == "h36m_17"
        coords_3d, scores_h36m, inf_ms = pm.predict_sequence(
            kp_arr, sc_arr, width=w, height=h, source_schema="coco_17"
        )
        assert coords_3d.shape == (len(frames), 17, 3)
        assert scores_h36m.shape == (len(frames), 17)
        assert np.all(np.isfinite(coords_3d))
        assert inf_ms > 0.0
        # Pelvis (joint 0) is strictly root-centered at origin
        assert np.allclose(coords_3d[:, 0, :], 0.0, atol=1e-5)
        # Upright orientation: head (+y downward -> negative y) sits above ankles (positive y)
        assert float(np.mean(coords_3d[:, 10, 1])) < float(np.mean(coords_3d[:, 3, 1]))
        # Bone-length stability check across movement sequence
        bone_cvs = []
        for a, b in ((0, 1), (1, 2), (2, 3), (0, 4), (4, 5), (5, 6), (8, 11), (8, 14)):
            lens = np.linalg.norm(coords_3d[:, a] - coords_3d[:, b], axis=-1)
            bone_cvs.append(float(np.std(lens) / max(float(np.mean(lens)), 1e-6)))
        assert float(np.mean(bone_cvs)) < 0.08
    finally:
        pm.release_resources()
