"""Benchmark runner orchestrating standardized video pose evaluation."""

from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil

from app.research.pose_benchmark.adapters.base import PoseFramePrediction, PoseModelAdapter, PreprocessContext
from app.research.pose_benchmark.adapters.mediapipe_adapter import MediaPipePoseAdapter
from app.research.pose_benchmark.adapters.movenet_adapter import MoveNetAdapter
from app.research.pose_benchmark.adapters.pose3d_adapters import assess_3d_candidates_on_host
from app.research.pose_benchmark.adapters.rtmpose_adapter import RTMPoseAdapter
from app.research.pose_benchmark.metrics.pose_metrics import BenchmarkMetrics, compute_sequence_metrics
from app.research.pose_benchmark.models.registry import build_candidate_registry
from app.research.pose_benchmark.visualisation.overlay import draw_pose_overlay, save_comparison_grid


def _process_rss_mb() -> float:
    return float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))


def read_video_frames(
    video_path: Path, max_frames: int = 120, target_fps: float | None = None
) -> tuple[list[tuple[int, float, np.ndarray]], dict[str, Any]]:
    """Stream video frames up to max_frames without loading uncompressed video into RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    step = 1
    if target_fps and src_fps > target_fps:
        step = max(1, int(round(src_fps / target_fps)))

    frames: list[tuple[int, float, np.ndarray]] = []
    idx = 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            ts_ms = (idx / max(src_fps, 1.0)) * 1000.0
            frames.append((idx, ts_ms, frame))
        idx += 1
    cap.release()

    meta = {
        "video_path": str(video_path),
        "width": width,
        "height": height,
        "source_fps": round(src_fps, 2),
        "total_frames_reported": total_frames,
        "frames_sampled": len(frames),
        "frame_step": step,
    }
    return frames, meta


def benchmark_single_adapter(
    adapter: PoseModelAdapter,
    frames: list[tuple[int, float, np.ndarray]],
    clip_name: str,
    output_dir: Path,
    device: str = "cpu",
) -> tuple[BenchmarkMetrics, np.ndarray | None]:
    """Execute full load -> infer -> measure -> save -> release cycle for one model."""
    meta = adapter.get_model_metadata()
    schema = adapter.get_keypoint_schema()
    rss_before = _process_rss_mb()
    peak_rss = rss_before

    try:
        t_load0 = time.perf_counter()
        adapter.load_model(device=device)
        cold_load_ms = (time.perf_counter() - t_load0) * 1000.0
        peak_rss = max(peak_rss, _process_rss_mb())

        predictions: list[PoseFramePrediction] = []
        vis_panel: np.ndarray | None = None
        vis_idx = len(frames) // 2

        for pos, (frame_idx, ts_ms, frame_bgr) in enumerate(frames):
            ctx = PreprocessContext(frame_index=frame_idx, timestamp_ms=ts_ms)
            model_inp, fmeta = adapter.preprocess(frame_bgr, ctx)
            raw_out = adapter.predict(model_inp)
            pred = adapter.postprocess(raw_out, fmeta)
            predictions.append(pred)
            peak_rss = max(peak_rss, _process_rss_mb())

            if pos == vis_idx:
                vis_panel = draw_pose_overlay(
                    frame_bgr, pred, schema, label=f"{meta.name} {meta.variant}"
                )

        metrics = compute_sequence_metrics(
            model_id=meta.model_id,
            clip_name=clip_name,
            predictions=predictions,
            schema=schema,
            cold_load_ms=cold_load_ms,
            peak_rss_mb=peak_rss,
        )

        # Save prediction artifact summary
        pred_dir = output_dir / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            pred_dir / f"{meta.model_id}_{clip_name}.npz",
            frame_indices=np.array([p.frame_index for p in predictions], dtype=np.int32),
            timestamps_ms=np.array([p.timestamp_ms for p in predictions], dtype=np.float32),
            keypoints_2d_px=np.stack([p.keypoints_2d_px for p in predictions], axis=0),
            scores_2d=np.stack([p.scores_2d for p in predictions], axis=0),
        )
        return metrics, vis_panel
    except Exception as exc:
        return (
            BenchmarkMetrics(
                model_id=meta.model_id,
                clip_name=clip_name,
                frames_processed=0,
                detection_success_rate=0.0,
                cold_load_ms=0.0,
                mean_inference_ms=0.0,
                p50_inference_ms=0.0,
                p95_inference_ms=0.0,
                effective_fps=0.0,
                peak_rss_mb=peak_rss,
                mean_keypoint_confidence=0.0,
                p10_keypoint_confidence=0.0,
                missing_landmark_pct=100.0,
                core_joint_missing_pct=100.0,
                normalized_rms_jitter_2d=0.0,
                supports_3d=schema.supports_3d,
                error=f"{type(exc).__name__}: {exc}",
            ),
            None,
        )
    finally:
        adapter.release_resources()


def run_benchmark_suite(
    video_path: Path,
    clip_name: str,
    output_dir: Path,
    max_frames: int = 120,
    target_fps: float | None = 30.0,
    include_research_models: bool = True,
) -> dict[str, Any]:
    """Run all runnable 2D & 3D pose candidates sequentially on a standardized clip."""
    frames, video_meta = read_video_frames(
        video_path, max_frames=max_frames, target_fps=target_fps
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    adapters: list[PoseModelAdapter] = [
        RTMPoseAdapter("rtmpose_s_coco"),
        RTMPoseAdapter("rtmpose_m_coco"),
        RTMPoseAdapter("rtmpose_l_coco"),
        MediaPipePoseAdapter("mediapipe_lite"),
        MediaPipePoseAdapter("mediapipe_full"),
        MediaPipePoseAdapter("mediapipe_heavy"),
        MoveNetAdapter("movenet_lightning"),
        MoveNetAdapter("movenet_thunder"),
    ]
    if include_research_models:
        adapters.append(RTMPoseAdapter("rtmw_l_wholebody"))

    results: list[dict[str, Any]] = []
    panels: list[np.ndarray] = []

    for adapter in adapters:
        m, panel = benchmark_single_adapter(adapter, frames, clip_name, output_dir, device="cpu")
        results.append(m.to_dict())
        if panel is not None:
            panels.append(panel)
            cv2.imwrite(str(output_dir / f"overlay_{m.model_id}_{clip_name}.png"), panel)

    grid_path: str | None = None
    if panels:
        grid = save_comparison_grid(
            panels, output_dir / f"comparison_grid_{clip_name}.png", cols=3
        )
        grid_path = str(grid)

    assessments_3d = [a.to_dict() for a in assess_3d_candidates_on_host(allow_non_commercial=False)]
    registry_dump = {k: v.to_dict() for k, v in build_candidate_registry().items()}

    report = {
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "video_meta": video_meta,
        "results": results,
        "assessments_3d": assessments_3d,
        "comparison_grid_path": grid_path,
        "registry": registry_dump,
    }

    report_path = output_dir / f"benchmark_report_{clip_name}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
