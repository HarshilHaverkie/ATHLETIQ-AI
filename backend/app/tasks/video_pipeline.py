"""Background video analysis pipeline executing all CV and biomechanics stages."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
from sqlalchemy import delete, select

from app.core.config import get_settings
from app.core.database import SyncSessionLocal
from app.cv.biomechanics.engine import run_biomechanics_analysis
from app.cv.decoding.ffmpeg_decoder import (
    generate_thumbnail,
    probe_video_metadata,
    stream_sampled_frames,
    transcode_to_h264_mp4,
)
from app.cv.pose2d.service import create_pose2d_adapter
from app.cv.pose3d.service import estimate_3d_pose_sequence
from app.cv.tracking.temporal import TemporalFilterConfig
from app.models import (
    Activity,
    AnalysisSession,
    JointMeasurement,
    ModelRegistry,
    MovementMetric,
    MovementPhase,
    PoseLandmark,
    PosePrediction,
    ProcessingJob,
    TechniqueObservation,
    UploadedVideo,
    VideoMetadata,
)
from app.research.pose_benchmark.adapters.base import PreprocessContext
from app.research.pose_benchmark.visualisation.overlay import draw_pose_overlay
from app.services.storage import generate_storage_key, get_storage
from app.workers.celery_app import celery_app


def _rss_mb() -> float:
    return round(float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)), 2)


def _update_job_stage(
    db,
    job: ProcessingJob,
    session: AnalysisSession,
    stage: str,
    progress: int,
    stage_timings: dict[str, float] | None = None,
    peak_mem: float | None = None,
) -> None:
    db.refresh(job)
    if job.cancel_requested:
        raise InterruptedError("Job cancelled by user")
    job.stage = stage
    job.progress_pct = progress
    if stage_timings is not None:
        job.stage_timings_ms = dict(stage_timings)
    if peak_mem is not None:
        job.peak_memory_mb = max(job.peak_memory_mb or 0.0, peak_mem)
    if stage not in {"completed", "partially_completed", "failed", "cancelled"}:
        session.status = "processing"
    db.commit()


def process_analysis_session_sync(
    session_id_str: str,
    job_id_str: str,
) -> dict[str, Any]:
    """Execute full video analysis pipeline synchronously inside worker or background thread."""
    settings = get_settings()
    storage = get_storage()
    session_id = uuid.UUID(session_id_str)
    job_id = uuid.UUID(job_id_str)

    stage_timings: dict[str, float] = {}
    peak_mem = _rss_mb()
    current_stage = "validating"
    adapter_2d = None

    with SyncSessionLocal() as db:
        job = db.scalar(select(ProcessingJob).where(ProcessingJob.id == job_id))
        session = db.scalar(select(AnalysisSession).where(AnalysisSession.id == session_id))
        if job is None or session is None:
            return {"status": "failed", "error": "Session or job missing"}

        video = db.scalar(
            select(UploadedVideo).where(UploadedVideo.id == session.uploaded_video_id)
        )
        activity = db.scalar(select(Activity).where(Activity.id == session.activity_id))
        if video is None or activity is None:
            job.stage = "failed"
            job.error_stage = "validating"
            job.error_message = "Uploaded video or activity missing"
            session.status = "failed"
            db.commit()
            return {"status": "failed", "error": job.error_message}

        job.started_at = datetime.now(timezone.utc)
        job.device_used = settings.PROCESSING_DEVICE
        db.commit()

        try:
            # Stage 1: Validating & Metadata Probe
            t0 = time.perf_counter()
            _update_job_stage(db, job, session, "validating", 8, stage_timings, peak_mem)
            local_video_path = storage.resolve_local_path(video.storage_key)
            probed = probe_video_metadata(local_video_path)

            existing_meta = db.scalar(
                select(VideoMetadata).where(VideoMetadata.uploaded_video_id == video.id)
            )
            if existing_meta is None:
                db.add(
                    VideoMetadata(
                        uploaded_video_id=video.id,
                        duration_seconds=probed.duration_seconds,
                        width=probed.width,
                        height=probed.height,
                        fps=probed.fps,
                        is_variable_fps=probed.is_variable_fps,
                        frame_count_estimated=probed.frame_count_estimated,
                        codec=probed.codec,
                        container_format=probed.container_format,
                        file_size_bytes=probed.file_size_bytes,
                        orientation_degrees=probed.orientation_degrees,
                        quality_warnings=probed.quality_warnings,
                    )
                )
            if not video.thumbnail_storage_key:
                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
                    thumb_tmp = Path(tf.name)
                try:
                    generate_thumbnail(local_video_path, thumb_tmp)
                    thumb_key = generate_storage_key(
                        "thumbnails", str(session.workspace_id), "jpg"
                    )
                    storage.save_file(thumb_key, thumb_tmp)
                    video.thumbnail_storage_key = thumb_key
                finally:
                    if thumb_tmp.exists():
                        thumb_tmp.unlink()
            stage_timings["validating"] = round((time.perf_counter() - t0) * 1000.0, 1)

            # Stage 2: Decoding (chunked sampling)
            t0 = time.perf_counter()
            current_stage = "decoding"
            _update_job_stage(db, job, session, "decoding", 18, stage_timings, peak_mem)
            cfg_snapshot = session.pipeline_config_snapshot or {}
            sample_fps = float(cfg_snapshot.get("sample_fps", settings.FRAME_SAMPLING_FPS))
            max_width = int(cfg_snapshot.get("max_width", settings.INFERENCE_MAX_WIDTH))

            sampled_frames = list(
                stream_sampled_frames(local_video_path, sample_fps=sample_fps, max_width=max_width)
            )
            if not sampled_frames:
                raise ValueError("Decoded 0 frames from video")
            stage_timings["decoding"] = round((time.perf_counter() - t0) * 1000.0, 1)
            peak_mem = max(peak_mem, _rss_mb())

            # Stage 3: Person Detection & Target Lock
            t0 = time.perf_counter()
            current_stage = "person_detection"
            _update_job_stage(db, job, session, "person_detection", 28, stage_timings, peak_mem)
            target_bbox = (
                tuple(float(v) for v in session.target_person_bbox)
                if session.target_person_bbox and len(session.target_person_bbox) == 4
                else None
            )
            stage_timings["person_detection"] = round((time.perf_counter() - t0) * 1000.0, 1)

            # Stage 4: 2D Pose Estimation (model loaded on demand, released immediately after)
            t0 = time.perf_counter()
            current_stage = "pose_2d"
            _update_job_stage(db, job, session, "pose_2d", 42, stage_timings, peak_mem)
            model_2d_key = str(cfg_snapshot.get("model_2d_key") or settings.DEFAULT_2D_POSE_MODEL)
            adapter_2d = create_pose2d_adapter(model_2d_key)
            adapter_2d.load_model(device=settings.PROCESSING_DEVICE)
            schema_2d = adapter_2d.get_keypoint_schema()

            preds_2d = []
            prev_bbox = target_bbox
            for idx, ts_ms, frame_bgr in sampled_frames:
                if idx % 15 == 0:
                    db.refresh(job)
                    if job.cancel_requested:
                        raise InterruptedError("Job cancelled by user")
                ctx = PreprocessContext(
                    target_bbox_xyxy=prev_bbox,
                    track_id=1,
                    frame_index=idx,
                    timestamp_ms=ts_ms,
                )
                inp, fmeta = adapter_2d.preprocess(frame_bgr, ctx)
                raw_out = adapter_2d.predict(inp)
                pred = adapter_2d.postprocess(raw_out, fmeta)
                if pred.bbox_xyxy is not None:
                    prev_bbox = pred.bbox_xyxy
                preds_2d.append(pred)
                peak_mem = max(peak_mem, _rss_mb())

            adapter_2d.release_resources()
            adapter_2d = None
            stage_timings["pose_2d"] = round((time.perf_counter() - t0) * 1000.0, 1)

            n_frames = len(preds_2d)
            timestamps_ms = np.array([p.timestamp_ms for p in preds_2d], dtype=np.float32)
            raw_2d_norm = np.stack([p.keypoints_2d_norm for p in preds_2d], axis=0)
            raw_2d_px = np.stack([p.keypoints_2d_px for p in preds_2d], axis=0)
            scores_2d = np.stack([p.scores_2d for p in preds_2d], axis=0)
            frame_h, frame_w = sampled_frames[0][2].shape[:2]

            model_3d_key = cfg_snapshot.get("model_3d_key") or settings.DEFAULT_3D_POSE_MODEL
            existing_3d_tuple = None
            if (
                str(model_3d_key).startswith("mediapipe")
                and schema_2d.supports_3d
                and all(p.keypoints_3d is not None for p in preds_2d)
            ):
                existing_3d_tuple = (
                    np.stack([p.keypoints_3d for p in preds_2d if p.keypoints_3d is not None], axis=0),
                    schema_2d,
                )

            # Stage 5: Temporal Processing & Stage 6: 2D-to-3D Pose Estimation (PoseMamba-L)
            t0 = time.perf_counter()
            current_stage = "temporal_processing"
            _update_job_stage(db, job, session, "temporal_processing", 58, stage_timings, peak_mem)
            filter_type = str(cfg_snapshot.get("temporal_filter", "one_euro"))
            filter_cfg = TemporalFilterConfig(filter_type=filter_type)  # type: ignore[arg-type]
            stage_timings["temporal_processing"] = round((time.perf_counter() - t0) * 1000.0, 1)

            t0 = time.perf_counter()
            current_stage = "pose_3d"
            _update_job_stage(db, job, session, "pose_3d", 68, stage_timings, peak_mem)
            res_3d = estimate_3d_pose_sequence(
                model_key=str(model_3d_key) if model_3d_key else None,
                frames_bgr=sampled_frames,
                keypoints_2d_px=raw_2d_px,
                scores_2d=scores_2d,
                frame_width=frame_w,
                frame_height=frame_h,
                source_schema_name=schema_2d.name,
                existing_3d_from_2d=existing_3d_tuple,
            )
            stage_timings["pose_3d"] = round((time.perf_counter() - t0) * 1000.0, 1)
            peak_mem = max(peak_mem, _rss_mb())

            # Stage 7: Biomechanics Engine
            t0 = time.perf_counter()
            current_stage = "biomechanics"
            _update_job_stage(db, job, session, "biomechanics", 78, stage_timings, peak_mem)
            bio = run_biomechanics_analysis(
                activity_slug=activity.slug,
                camera_angle=session.camera_angle,
                raw_coords_2d_norm=raw_2d_norm,
                scores_2d=scores_2d,
                timestamps_ms=timestamps_ms,
                schema=schema_2d,
                filter_config=filter_cfg,
                coords_3d=res_3d.keypoints_3d if res_3d.available else None,
                coordinate_system_3d=res_3d.coordinate_system if res_3d.available else "none",
                scores_3d=res_3d.scores_3d if res_3d.available else None,
            )
            stage_timings["biomechanics"] = round((time.perf_counter() - t0) * 1000.0, 1)

            # Stage 8: Analytics & Annotated Video Persistence
            t0 = time.perf_counter()
            current_stage = "analytics"
            _update_job_stage(db, job, session, "analytics", 90, stage_timings, peak_mem)

            smoothed_2d_norm = bio["smoothed_2d_norm"]
            smoothed_2d_px = smoothed_2d_norm.copy()
            smoothed_2d_px[:, :, 0] *= float(frame_w)
            smoothed_2d_px[:, :, 1] *= float(frame_h)

            # Save pose sequence artifact JSON into object storage (keeping raw & smoothed separate!)
            pose_2d_artifact = {
                "schema": schema_2d.name,
                "names": list(schema_2d.names),
                "edges": [list(e) for e in schema_2d.skeleton_edges],
                "left_indices": list(schema_2d.left_indices),
                "right_indices": list(schema_2d.right_indices),
                "width": frame_w,
                "height": frame_h,
                "timestamps_ms": [round(float(v), 2) for v in timestamps_ms],
                "raw_2d_norm": np.round(raw_2d_norm, 5).tolist(),
                "smoothed_2d_norm": np.round(smoothed_2d_norm, 5).tolist(),
                "scores": np.round(scores_2d, 4).tolist(),
            }
            pose_2d_key = generate_storage_key("processed", str(session.workspace_id), "json")
            storage.save_bytes(pose_2d_key, json.dumps(pose_2d_artifact).encode("utf-8"))

            # Render annotated H.264 MP4 video for side-by-side / export viewing
            with tempfile.TemporaryDirectory() as tmpd:
                raw_out_mp4 = Path(tmpd) / "raw_annotated.mp4"
                h264_out_mp4 = Path(tmpd) / "annotated_h264.mp4"
                eff_fps = (
                    float(n_frames / max((timestamps_ms[-1] - timestamps_ms[0]) / 1000.0, 0.1))
                    if n_frames >= 2
                    else min(probed.fps, sample_fps)
                )
                writer = cv2.VideoWriter(
                    str(raw_out_mp4),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    max(eff_fps, 5.0),
                    (frame_w, frame_h),
                )
                for idx_f, (_, _, frame_bgr) in enumerate(sampled_frames):
                    pred_vis = preds_2d[idx_f]
                    pred_vis.keypoints_2d_px = smoothed_2d_px[idx_f]
                    overlaid = draw_pose_overlay(
                        frame_bgr, pred_vis, schema_2d, label=f"AthletiQ AI ({model_2d_key})"
                    )
                    writer.write(overlaid)
                writer.release()
                try:
                    transcode_to_h264_mp4(raw_out_mp4, h264_out_mp4)
                    ann_key = generate_storage_key("processed", str(session.workspace_id), "mp4")
                    storage.save_file(ann_key, h264_out_mp4)
                    video.annotated_storage_key = ann_key
                except Exception:
                    # Fallback if H.264 transcode fails; raw 2D canvas overlay still works cleanly
                    pass

            # Clear prior predictions on re-run
            for tbl in (MovementPhase, JointMeasurement, MovementMetric, TechniqueObservation, PosePrediction):
                db.execute(delete(tbl).where(tbl.session_id == session.id))
            db.flush()

            m2d_row = db.scalar(select(ModelRegistry).where(ModelRegistry.model_key == model_2d_key))
            m3d_row = (
                db.scalar(select(ModelRegistry).where(ModelRegistry.model_key == res_3d.model_key))
                if res_3d.model_key
                else None
            )

            pred_2d_row = PosePrediction(
                session_id=session.id,
                model_id=m2d_row.id if m2d_row else None,
                dimension="2d",
                coordinate_system="image_normalized",
                is_calibrated_world=False,
                keypoint_schema=schema_2d.name,
                frame_count=n_frames,
                sampled_fps=round(sample_fps, 2),
                temporal_filter_type=filter_type,
                temporal_filter_params={"min_cutoff": filter_cfg.min_cutoff, "beta": filter_cfg.beta},
                artifact_storage_key=pose_2d_key,
                mean_confidence=bio["mean_confidence"],
                missing_landmark_pct=bio["missing_landmark_pct"],
            )
            db.add(pred_2d_row)
            db.flush()

            # Store sampled keyframe snapshots in pose_landmarks (every ~10th frame)
            stride = max(1, n_frames // 20)
            for kf_idx in range(0, n_frames, stride):
                db.add(
                    PoseLandmark(
                        pose_prediction_id=pred_2d_row.id,
                        frame_index=kf_idx,
                        timestamp_ms=float(timestamps_ms[kf_idx]),
                        is_keyframe=True,
                        raw_landmarks_json=np.round(raw_2d_norm[kf_idx], 4).tolist(),
                        smoothed_landmarks_json=np.round(smoothed_2d_norm[kf_idx], 4).tolist(),
                        mean_frame_confidence=round(float(np.mean(scores_2d[kf_idx])), 4),
                    )
                )

            # Optional 3D artifact
            if res_3d.available and bio["smoothed_3d"] is not None and res_3d.schema is not None:
                s3d = res_3d.schema
                pose_3d_artifact = {
                    "schema": s3d.name,
                    "names": list(s3d.names),
                    "edges": [list(e) for e in s3d.skeleton_edges],
                    "left_indices": list(s3d.left_indices),
                    "right_indices": list(s3d.right_indices),
                    "coordinate_system": res_3d.coordinate_system,
                    "is_calibrated_world": False,
                    "timestamps_ms": [round(float(v), 2) for v in timestamps_ms],
                    "raw_3d": np.round(res_3d.keypoints_3d, 5).tolist(),
                    "smoothed_3d": np.round(bio["smoothed_3d"], 5).tolist(),
                }
                pose_3d_key = generate_storage_key("processed", str(session.workspace_id), "json")
                storage.save_bytes(pose_3d_key, json.dumps(pose_3d_artifact).encode("utf-8"))
                db.add(
                    PosePrediction(
                        session_id=session.id,
                        model_id=m3d_row.id if m3d_row else None,
                        dimension="3d",
                        coordinate_system=res_3d.coordinate_system,
                        is_calibrated_world=False,
                        keypoint_schema=s3d.name,
                        frame_count=n_frames,
                        sampled_fps=round(sample_fps, 2),
                        temporal_filter_type=filter_type,
                        temporal_filter_params={"min_cutoff": filter_cfg.min_cutoff, "beta": filter_cfg.beta},
                        artifact_storage_key=pose_3d_key,
                        mean_confidence=bio["mean_confidence"],
                        missing_landmark_pct=bio["missing_landmark_pct"],
                    )
                )

            for ph in bio["phases"]:
                db.add(MovementPhase(session_id=session.id, **ph))

            for jkey, jdata in bio["angle_results"].items():
                db.add(
                    JointMeasurement(
                        session_id=session.id,
                        joint_name=jdata["joint_name"],
                        label=jdata["label"],
                        side=jdata["side"],
                        unit=jdata["unit"],
                        coordinate_basis=jdata["coordinate_basis"],
                        min_value=jdata["min_value"],
                        max_value=jdata["max_value"],
                        mean_value=jdata["mean_value"],
                        rom_value=jdata["rom_value"],
                        min_frame=jdata["min_frame"],
                        max_frame=jdata["max_frame"],
                        valid_frame_pct=jdata["valid_frame_pct"],
                        series_json=jdata["series_deg"],
                    )
                )

            for m in bio["metrics"]:
                db.add(MovementMetric(session_id=session.id, **m))

            for obs in bio["observations"]:
                db.add(TechniqueObservation(session_id=session.id, **obs))

            stage_timings["analytics"] = round((time.perf_counter() - t0) * 1000.0, 1)

            final_status = "completed"
            quality_notes = list(probed.quality_warnings)
            if settings.ENABLE_3D_POSE and not res_3d.available:
                final_status = "partially_completed"
                if res_3d.error_message:
                    quality_notes.append(res_3d.error_message)

            session.model_2d_id = m2d_row.id if m2d_row else None
            session.model_3d_id = m3d_row.id if (m3d_row and res_3d.available) else None
            session.has_2d_pose = True
            session.has_3d_pose = bool(res_3d.available)
            session.analysis_quality = bio["analysis_quality"]
            session.quality_notes = quality_notes
            session.status = final_status
            session.completed_at = datetime.now(timezone.utc)

            job.stage = final_status
            job.progress_pct = 100
            job.stage_timings_ms = stage_timings
            job.peak_memory_mb = peak_mem
            job.finished_at = datetime.now(timezone.utc)
            db.commit()

            return {
                "status": final_status,
                "session_id": str(session.id),
                "frames": n_frames,
                "has_3d": res_3d.available,
            }

        except InterruptedError:
            job.stage = "cancelled"
            session.status = "cancelled"
            job.finished_at = datetime.now(timezone.utc)
            db.commit()
            return {"status": "cancelled", "session_id": str(session.id)}
        except Exception as exc:
            job.stage = "failed"
            job.error_stage = current_stage
            job.error_message = f"{type(exc).__name__}: {exc}"
            session.status = "failed"
            job.finished_at = datetime.now(timezone.utc)
            db.commit()
            return {"status": "failed", "error": job.error_message}
        finally:
            if adapter_2d is not None:
                adapter_2d.release_resources()


@celery_app.task(name="athletiq.process_analysis_session")
def process_analysis_session_task(session_id: str, job_id: str) -> dict[str, Any]:
    return process_analysis_session_sync(session_id, job_id)

