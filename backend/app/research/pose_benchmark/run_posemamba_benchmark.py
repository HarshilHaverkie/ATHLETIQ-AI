"""Integrated RTMPose-M -> PoseMamba-L & MediaPipe Heavy rollback benchmark runner."""

from __future__ import annotations

import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from app.cv.biomechanics.angles import compute_joint_angles, get_activity_angle_defs
from app.cv.biomechanics.engine import run_biomechanics_analysis
from app.research.pose_benchmark.adapters.base import PoseFramePrediction, PreprocessContext
from app.research.pose_benchmark.adapters.mediapipe_adapter import MediaPipePoseAdapter
from app.research.pose_benchmark.adapters.posemamba_adapter import PoseMambaLAdapter
from app.research.pose_benchmark.adapters.rtmpose_adapter import RTMPoseAdapter
from app.research.pose_benchmark.benchmark_runner import benchmark_single_adapter, read_video_frames
from app.research.pose_benchmark.metrics.pose_metrics import compute_sequence_metrics
from app.research.pose_benchmark.models.registry import H36M_17_SCHEMA


def _rss_mb() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))


def _summarize_angles(angle_results: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for key, payload in angle_results.items():
        if key.startswith("_"):
            continue
        summary[key] = {
            "min_deg": float(payload.get("min_value", 0.0)),
            "max_deg": float(payload.get("max_value", 0.0)),
            "mean_deg": float(payload.get("mean_value", 0.0)),
            "rom_deg": float(payload.get("rom_value", 0.0)),
        }
    return summary


def benchmark_rtmpose_plus_posemamba(
    clip_name: str,
    clip_path: Path,
    checkpoint_dir: Path,
    out_dir: Path,
    max_frames: int,
    target_fps: float,
    camera_angle: str = "front",
) -> dict[str, Any]:
    frames, video_meta = read_video_frames(clip_path, max_frames=max_frames, target_fps=target_fps)
    rss_start = _rss_mb()

    # 1. Stage 2D: RTMPose-M (CPUExecutionProvider)
    rtm = RTMPoseAdapter("rtmpose_m_coco")
    rss_2d_peak = rss_start
    preds_2d: list[PoseFramePrediction] = []
    t2d_load0 = time.perf_counter()
    rtm.load_model("cpu")
    cold_2d_ms = (time.perf_counter() - t2d_load0) * 1000.0
    rss_2d_peak = max(rss_2d_peak, _rss_mb())

    try:
        for frame_idx, ts_ms, frame_bgr in frames:
            inp, fmeta = rtm.preprocess(frame_bgr, PreprocessContext(frame_index=frame_idx, timestamp_ms=ts_ms))
            raw_out = rtm.predict(inp)
            preds_2d.append(rtm.postprocess(raw_out, fmeta))
            rss_2d_peak = max(rss_2d_peak, _rss_mb())
    finally:
        rtm.release_resources()
        gc.collect()

    rss_after_2d_release = _rss_mb()

    rtm_metrics = compute_sequence_metrics(
        model_id="rtmpose_m_coco",
        clip_name=clip_name,
        predictions=preds_2d,
        schema=rtm.get_keypoint_schema(),
        cold_load_ms=cold_2d_ms,
        peak_rss_mb=rss_2d_peak,
    )

    kps_2d_px = np.stack([p.keypoints_2d_px for p in preds_2d], axis=0)
    kps_2d_norm = np.stack([p.keypoints_2d_norm for p in preds_2d], axis=0)
    scores_2d = np.stack([p.scores_2d for p in preds_2d], axis=0)
    timestamps_ms = np.array([p.timestamp_ms for p in preds_2d], dtype=np.float32)

    # 2. Stage 3D: PoseMamba-L (auto -> mps on Apple Silicon)
    pm = PoseMambaLAdapter(checkpoint_dir=checkpoint_dir, use_flip_tta=True)
    rss_3d_peak = _rss_mb()
    t3d_load0 = time.perf_counter()
    pm.load_model("auto")
    cold_3d_ms = (time.perf_counter() - t3d_load0) * 1000.0
    active_3d_device = pm.active_device
    rss_3d_peak = max(rss_3d_peak, _rss_mb())

    try:
        coords_3d, scores_3d, elapsed_3d_ms = pm.predict_sequence(
            keypoints_2d_px=kps_2d_px,
            scores_2d=scores_2d,
            width=int(video_meta["width"]),
            height=int(video_meta["height"]),
            source_schema="coco_17",
        )
        rss_3d_peak = max(rss_3d_peak, _rss_mb())
    finally:
        pm.release_resources()
        gc.collect()

    rss_after_3d_release = _rss_mb()

    per_frame_3d_ms = float(elapsed_3d_ms / max(len(frames), 1))
    preds_3d: list[PoseFramePrediction] = []
    for idx, p2 in enumerate(preds_2d):
        preds_3d.append(
            PoseFramePrediction(
                frame_index=p2.frame_index,
                timestamp_ms=p2.timestamp_ms,
                keypoints_2d_px=np.zeros((17, 2), dtype=np.float32),
                keypoints_2d_norm=np.zeros((17, 2), dtype=np.float32),
                scores_2d=scores_3d[idx],
                keypoints_3d=coords_3d[idx],
                coordinate_system_3d="root_relative_m",
                inference_ms=per_frame_3d_ms,
                detection_found=bool(p2.detection_found),
            )
        )

    pm_metrics = compute_sequence_metrics(
        model_id="posemamba_l",
        clip_name=clip_name,
        predictions=preds_3d,
        schema=H36M_17_SCHEMA,
        cold_load_ms=cold_3d_ms,
        peak_rss_mb=rss_3d_peak,
    )

    # 3. Full Biomechanics (2D angles + 3D smoothing + direct 3D H36M angles)
    bio = run_biomechanics_analysis(
        activity_slug="squat",
        camera_angle=camera_angle,
        raw_coords_2d_norm=kps_2d_norm,
        scores_2d=scores_2d,
        timestamps_ms=timestamps_ms,
        schema=rtm.get_keypoint_schema(),
        coords_3d=coords_3d,
        coordinate_system_3d="root_relative_m",
        scores_3d=scores_3d,
    )
    smoothed_3d = bio["smoothed_3d"]
    assert smoothed_3d is not None
    angles_3d = compute_joint_angles(
        coords=smoothed_3d,
        scores=scores_3d,
        timestamps_ms=timestamps_ms,
        schema=H36M_17_SCHEMA,
        angle_defs=get_activity_angle_defs("squat"),
        coordinate_basis="3d_root_relative",
    )

    # Compute smoothed 3D bone CV & 3D jitter to compare temporal smoothing effect
    raw_cv_3d = pm_metrics.bone_length_cv_3d
    smoothed_preds_3d = [
        PoseFramePrediction(
            frame_index=preds_3d[i].frame_index,
            timestamp_ms=preds_3d[i].timestamp_ms,
            keypoints_2d_px=preds_3d[i].keypoints_2d_px,
            keypoints_2d_norm=preds_3d[i].keypoints_2d_norm,
            scores_2d=preds_3d[i].scores_2d,
            keypoints_3d=smoothed_3d[i],
            coordinate_system_3d="root_relative_m",
            inference_ms=per_frame_3d_ms,
            detection_found=preds_3d[i].detection_found,
        )
        for i in range(len(preds_3d))
    ]
    pm_smoothed_metrics = compute_sequence_metrics(
        model_id="posemamba_l_smoothed",
        clip_name=clip_name,
        predictions=smoothed_preds_3d,
        schema=H36M_17_SCHEMA,
        cold_load_ms=cold_3d_ms,
        peak_rss_mb=rss_3d_peak,
    )

    # Save 3D prediction NPZ for reproducibility
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pred_dir / f"posemamba_l_{clip_name}.npz",
        timestamps_ms=timestamps_ms,
        coords_3d_raw=coords_3d,
        coords_3d_smoothed=smoothed_3d,
        scores_3d=scores_3d,
    )

    return {
        "video_meta": video_meta,
        "rtmpose_m_metrics": rtm_metrics.to_dict(),
        "posemamba_l_metrics": pm_metrics.to_dict(),
        "posemamba_details": {
            "active_device": active_3d_device,
            "flip_tta": True,
            "sequence_elapsed_ms": round(elapsed_3d_ms, 2),
            "per_frame_amortized_ms": round(per_frame_3d_ms, 2),
            "effective_fps": round(pm_metrics.effective_fps, 2),
            "raw_bone_length_cv_3d": raw_cv_3d,
            "smoothed_bone_length_cv_3d": pm_smoothed_metrics.bone_length_cv_3d,
            "raw_jitter_3d": pm_metrics.jitter_3d,
            "smoothed_jitter_3d": pm_smoothed_metrics.jitter_3d,
        },
        "memory_mb": {
            "rss_start_mb": round(rss_start, 2),
            "rss_peak_2d_mb": round(rss_2d_peak, 2),
            "rss_after_2d_release_mb": round(rss_after_2d_release, 2),
            "rss_peak_3d_mb": round(rss_3d_peak, 2),
            "rss_after_3d_release_mb": round(rss_after_3d_release, 2),
        },
        "biomechanics": {
            "analysis_quality": bio["analysis_quality"],
            "mean_confidence_2d": bio["mean_confidence"],
            "missing_landmark_pct_2d": bio["missing_landmark_pct"],
            "repetitions_detected": len(bio["repetitions"]),
            "angles_2d_summary": _summarize_angles(bio["angle_results"]),
            "angles_3d_summary": _summarize_angles(angles_3d),
            "symmetry": bio["symmetry"],
        },
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[4]
    clips_dir = repo_root / "datasets" / "benchmark_clips"
    ckpt_dir = repo_root / "models" / "checkpoints" / "pose3d"
    out_dir = repo_root / "backend" / "app" / "research" / "pose_benchmark" / "reports" / "phase2"
    out_dir.mkdir(parents=True, exist_ok=True)

    clip_specs = [
        ("squat_mathworks", clips_dir / "squat_mathworks.mp4", 60, 20.0, "diagonal_front"),
        ("squat_wikimedia", clips_dir / "squat_wikimedia.webm", 60, 20.0, "diagonal_rear"),
        ("squat_outdoor_front", clips_dir / "squat_outdoor_front.mp4", 120, 15.0, "front"),
    ]

    summary_path = out_dir / "phase2_summary.json"
    phase2_summary: dict[str, Any] = {}
    if summary_path.exists():
        phase2_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    posemamba_report: dict[str, Any] = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "clips": {},
    }

    for clip_name, clip_path, max_frames, target_fps, angle in clip_specs:
        if not clip_path.exists():
            raise FileNotFoundError(f"Missing clip: {clip_path}")
        print(f"=== Running RTMPose-M -> PoseMamba-L benchmark on {clip_name} ===")
        clip_res = benchmark_rtmpose_plus_posemamba(
            clip_name=clip_name,
            clip_path=clip_path,
            checkpoint_dir=ckpt_dir,
            out_dir=out_dir,
            max_frames=max_frames,
            target_fps=target_fps,
            camera_angle=angle,
        )
        # Also evaluate mediapipe_heavy rollback on squat_outdoor_front for apples-to-apples 3D comparison
        rollback_metrics: dict[str, Any] | None = None
        if clip_name == "squat_outdoor_front":
            frames, _ = read_video_frames(clip_path, max_frames=max_frames, target_fps=target_fps)
            mp_adapter = MediaPipePoseAdapter("mediapipe_heavy")
            mp_m, _ = benchmark_single_adapter(mp_adapter, frames, clip_name, out_dir, device="cpu")
            rollback_metrics = mp_m.to_dict()
            clip_res["mediapipe_heavy_rollback_metrics"] = rollback_metrics

        posemamba_report["clips"][clip_name] = clip_res

        # Upsert measured posemamba_l (and squat_outdoor_front results) cleanly into phase2_summary.json
        entry = phase2_summary.get(clip_name, {"video_meta": clip_res["video_meta"], "results": [], "comparison_grid_path": None})
        entry["video_meta"] = clip_res["video_meta"]
        existing_by_id = {r["model_id"]: r for r in entry.get("results", [])}
        existing_by_id["rtmpose_m_coco"] = clip_res["rtmpose_m_metrics"]
        existing_by_id["posemamba_l"] = clip_res["posemamba_l_metrics"]
        if rollback_metrics is not None:
            existing_by_id["mediapipe_heavy"] = rollback_metrics
        entry["results"] = list(existing_by_id.values())
        phase2_summary[clip_name] = entry

        pm_d = clip_res["posemamba_details"]
        rtm_m = clip_res["rtmpose_m_metrics"]
        print(
            f"  [RTMPose-M] {rtm_m['mean_inference_ms']:.2f} ms/frame ({rtm_m['effective_fps']:.2f} FPS) | "
            f"conf={rtm_m['mean_keypoint_confidence']:.4f} | rss={rtm_m['peak_rss_mb']:.1f} MB"
        )
        print(
            f"  [PoseMamba-L ({pm_d['active_device']})] seq={pm_d['sequence_elapsed_ms']:.1f} ms "
            f"({pm_d['per_frame_amortized_ms']:.2f} ms/frame, {pm_d['effective_fps']:.2f} FPS) | "
            f"bone_cv={pm_d['raw_bone_length_cv_3d']} -> smoothed={pm_d['smoothed_bone_length_cv_3d']} | "
            f"jitter_3d={pm_d['raw_jitter_3d']} -> smoothed={pm_d['smoothed_jitter_3d']} | "
            f"rss_peak_3d={clip_res['memory_mb']['rss_peak_3d_mb']:.1f} MB"
        )
        print(f"  [Biomech 2D angles] {clip_res['biomechanics']['angles_2d_summary']}")
        print(f"  [Biomech 3D angles] {clip_res['biomechanics']['angles_3d_summary']}")

    (out_dir / "posemamba_3d_benchmark.json").write_text(
        json.dumps(posemamba_report, indent=2), encoding="utf-8"
    )
    summary_path.write_text(json.dumps(phase2_summary, indent=2), encoding="utf-8")
    print("Saved:", out_dir / "posemamba_3d_benchmark.json")
    print("Updated:", summary_path)


if __name__ == "__main__":
    main()

