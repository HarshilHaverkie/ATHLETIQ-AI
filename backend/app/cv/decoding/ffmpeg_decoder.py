"""FFmpeg & OpenCV video probing, validation, thumbnailing, streaming decode, and encoding."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def get_ffmpeg_executable() -> str:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("No ffmpeg executable found on host or via imageio-ffmpeg") from exc


def get_ffprobe_executable() -> str | None:
    return shutil.which("ffprobe")


@dataclass
class ProbedVideoMeta:
    duration_seconds: float
    width: int
    height: int
    fps: float
    is_variable_fps: bool
    frame_count_estimated: int
    codec: str
    container_format: str
    file_size_bytes: int
    orientation_degrees: int
    quality_warnings: list[str]


def probe_video_metadata(video_path: Path) -> ProbedVideoMeta:
    """Inspect video metadata using ffprobe when available, falling back cleanly to OpenCV."""
    size_bytes = int(video_path.stat().st_size)
    ffprobe_bin = get_ffprobe_executable()
    warnings: list[str] = []

    width = height = orientation = frame_count = 0
    fps = 0.0
    duration = 0.0
    codec = "unknown"
    container = video_path.suffix.lstrip(".").lower() or "unknown"
    is_vfr = False

    if ffprobe_bin:
        cmd = [
            ffprobe_bin,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            data = json.loads(res.stdout)
            vstreams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
            if vstreams:
                vs = vstreams[0]
                width = int(vs.get("width") or 0)
                height = int(vs.get("height") or 0)
                codec = str(vs.get("codec_name") or "unknown")
                duration = float(vs.get("duration") or data.get("format", {}).get("duration") or 0.0)
                r_fps = _parse_rate(vs.get("r_frame_rate"))
                avg_fps = _parse_rate(vs.get("avg_frame_rate"))
                fps = avg_fps or r_fps or 30.0
                if r_fps and avg_fps and abs(r_fps - avg_fps) > 1.5:
                    is_vfr = True
                    warnings.append("Variable frame rate detected; timestamps will be normalized.")
                for sd in vs.get("side_data_list", []):
                    if "rotation" in sd:
                        orientation = int(sd["rotation"])
                nb = vs.get("nb_frames")
                if nb and str(nb).isdigit():
                    frame_count = int(nb)

    # Verify actual decodability with OpenCV
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Uploaded file could not be decoded as a valid video stream.")
    cv_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    cv_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cv_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cv_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    ok, first_frame = cap.read()
    cap.release()
    if not ok or first_frame is None:
        raise ValueError("Video stream contains no decodable frames.")

    width = width or cv_w
    height = height or cv_h
    fps = fps or (cv_fps if cv_fps > 0 else 30.0)
    frame_count = frame_count or cv_frames or int(round(duration * fps))
    if duration <= 0.0 and frame_count > 0 and fps > 0:
        duration = frame_count / fps

    # Quality guidelines checks
    if width < 320 or height < 240:
        warnings.append(f"Low resolution ({width}x{height}); landmark precision may suffer.")
    if fps < 20.0:
        warnings.append(f"Low frame rate ({fps:.1f} FPS); fast-motion and cadence precision are limited.")
    if duration < 1.0:
        warnings.append("Clip duration under 1 second may not capture a complete movement cycle.")
    # Check brightness on sample first frame
    mean_luma = float(np.mean(cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)))
    if mean_luma < 40.0:
        warnings.append("Dark lighting detected; ensure athlete joints are clearly lit.")

    return ProbedVideoMeta(
        duration_seconds=round(duration, 2),
        width=width,
        height=height,
        fps=round(fps, 2),
        is_variable_fps=is_vfr,
        frame_count_estimated=max(frame_count, 1),
        codec=codec,
        container_format=container,
        file_size_bytes=size_bytes,
        orientation_degrees=orientation,
        quality_warnings=warnings,
    )


def _parse_rate(rate_str: str | None) -> float | None:
    if not rate_str or "/" not in str(rate_str):
        return None
    num, den = str(rate_str).split("/", 1)
    try:
        n, d = float(num), float(den)
        return n / d if d > 0 else None
    except ValueError:
        return None


def generate_thumbnail(video_path: Path, output_jpg: Path, max_width: int = 640) -> Path:
    """Extract a crisp representative thumbnail frame without loading full video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Cannot open video for thumbnail extraction")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    target_idx = min(max(total // 4, 0), max(total - 1, 0))
    if target_idx > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError("Failed to read thumbnail frame")

    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, int(round(h * scale))))
    output_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return output_jpg


def stream_sampled_frames(
    video_path: Path,
    sample_fps: float = 30.0,
    max_width: int = 1280,
) -> Generator[tuple[int, float, np.ndarray], None, None]:
    """Yield (sampled_index, timestamp_ms, frame_bgr) sequentially without buffering entire video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    step = max(1, int(round(src_fps / max(sample_fps, 1.0)))) if src_fps > sample_fps else 1

    raw_idx = 0
    sampled_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if raw_idx % step == 0:
                h, w = frame.shape[:2]
                if max_width > 0 and w > max_width:
                    scale = max_width / w
                    frame = cv2.resize(frame, (max_width, int(round(h * scale))))
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ts_ms = pos_ms if pos_ms > 0.0 or raw_idx == 0 else (raw_idx / max(src_fps, 1.0)) * 1000.0
                yield sampled_idx, ts_ms, frame
                sampled_idx += 1
            raw_idx += 1
    finally:
        cap.release()


def transcode_to_h264_mp4(raw_video_path: Path, output_mp4: Path) -> Path:
    """Transcode OpenCV-written mp4v or webm/ogv video into browser-friendly H.264 MP4."""
    ffmpeg = get_ffmpeg_executable()
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(raw_video_path),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not output_mp4.exists():
        raise RuntimeError(f"FFmpeg H.264 transcode failed: {res.stderr[-400:]}")
    return output_mp4


def extract_first_frame_rgb_preview(video_path: Path) -> tuple[np.ndarray, int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total > 10:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(10, total // 5))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError("Cannot read preview frame")
    h, w = frame.shape[:2]
    return frame, w, h

