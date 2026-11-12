"""Video upload, metadata validation, HTTP Range streaming, and person detection endpoints."""

from __future__ import annotations

import mimetypes
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.database import get_db
from app.core.rate_limit import limit_upload_requests
from app.core.rbac import AuthContext, get_current_auth, record_audit_log, require_roles
from app.cv.decoding.ffmpeg_decoder import generate_thumbnail, probe_video_metadata
from app.cv.detection.person_detector import detect_people_in_preview
from app.models import UploadedVideo, VideoMetadata
from app.services.storage import (
    generate_storage_key,
    get_storage,
    sanitize_filename,
    sha256_file,
)

router = APIRouter(prefix="/videos", tags=["Videos"])


@router.post("/upload", status_code=status.HTTP_201_CREATED, dependencies=[Depends(limit_upload_requests)])
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    settings = get_settings()
    storage = get_storage()

    orig_name = sanitize_filename(file.filename or "video.mp4")
    ext = Path(orig_name).suffix.lower().lstrip(".")
    if ext not in settings.allowed_extensions_set:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video extension '.{ext}'. Allowed: {sorted(settings.allowed_extensions_set)}",
        )

    ws_settings = auth.workspace.settings_json or {}
    max_mb = int(ws_settings.get("max_video_size_mb", settings.MAX_VIDEO_SIZE_MB))
    max_dur = int(ws_settings.get("max_video_duration_seconds", settings.MAX_VIDEO_DURATION_SECONDS))
    max_bytes = max_mb * 1024 * 1024

    with tempfile.NamedTemporaryFile(suffix=f".{ext}", delete=False) as tf:
        tmp_path = Path(tf.name)
        total_bytes = 0
        try:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Video exceeds workspace max size ({max_mb} MB).",
                    )
                tf.write(chunk)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    try:
        if total_bytes == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty")

        probed = probe_video_metadata(tmp_path)
        if probed.duration_seconds > max_dur:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Video duration ({probed.duration_seconds}s) exceeds max allowed ({max_dur}s).",
            )

        storage_key = generate_storage_key("uploads", str(auth.workspace.id), ext)
        storage.save_file(storage_key, tmp_path)
        digest = sha256_file(tmp_path)

        # Generate preview thumbnail immediately
        thumb_key: str | None = None
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf_thumb:
            thumb_tmp = Path(tf_thumb.name)
        try:
            generate_thumbnail(tmp_path, thumb_tmp)
            thumb_key = generate_storage_key("thumbnails", str(auth.workspace.id), "jpg")
            storage.save_file(thumb_key, thumb_tmp)
        finally:
            thumb_tmp.unlink(missing_ok=True)

        mime = file.content_type or mimetypes.guess_type(orig_name)[0] or "video/mp4"
        video = UploadedVideo(
            workspace_id=auth.workspace.id,
            uploaded_by=auth.user.id,
            storage_backend=settings.STORAGE_BACKEND,
            storage_key=storage_key,
            original_filename_sanitized=orig_name,
            mime_type=mime,
            sha256_checksum=digest,
            thumbnail_storage_key=thumb_key,
            retention_expires_at=datetime.now(timezone.utc) + timedelta(days=90),
            is_demo=False,
        )
        db.add(video)
        await db.flush()

        meta = VideoMetadata(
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
        db.add(meta)
        await record_audit_log(
            db,
            workspace_id=auth.workspace.id,
            actor_user_id=auth.user.id,
            action="video.uploaded",
            resource_type="uploaded_video",
            resource_id=str(video.id),
            metadata={"filename": orig_name, "bytes": total_bytes, "duration_s": probed.duration_seconds},
            request=request,
        )
        await db.commit()

        return {
            "id": str(video.id),
            "filename": video.original_filename_sanitized,
            "mime_type": video.mime_type,
            "has_thumbnail": bool(video.thumbnail_storage_key),
            "metadata": {
                "duration_seconds": meta.duration_seconds,
                "width": meta.width,
                "height": meta.height,
                "fps": meta.fps,
                "is_variable_fps": meta.is_variable_fps,
                "codec": meta.codec,
                "file_size_bytes": meta.file_size_bytes,
                "orientation_degrees": meta.orientation_degrees,
                "quality_warnings": meta.quality_warnings,
            },
        }
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    finally:
        tmp_path.unlink(missing_ok=True)


@router.get("")
async def list_videos(
    auth: AuthContext = Depends(get_current_auth), db: AsyncSession = Depends(get_db)
) -> list[dict[str, Any]]:
    videos = (
        await db.scalars(
            select(UploadedVideo)
            .where(UploadedVideo.workspace_id == auth.workspace.id, UploadedVideo.deleted_at.is_(None))
            .order_by(UploadedVideo.created_at.desc())
        )
    ).all()
    metas = {
        m.uploaded_video_id: m
        for m in (
            await db.scalars(
                select(VideoMetadata).where(
                    VideoMetadata.uploaded_video_id.in_([v.id for v in videos] or [uuid.uuid4()])
                )
            )
        ).all()
    }
    return [
        {
            "id": str(v.id),
            "filename": v.original_filename_sanitized,
            "mime_type": v.mime_type,
            "has_thumbnail": bool(v.thumbnail_storage_key),
            "has_annotated": bool(v.annotated_storage_key),
            "created_at": v.created_at.isoformat(),
            "metadata": {
                "duration_seconds": metas[v.id].duration_seconds,
                "width": metas[v.id].width,
                "height": metas[v.id].height,
                "fps": metas[v.id].fps,
                "codec": metas[v.id].codec,
                "file_size_bytes": metas[v.id].file_size_bytes,
                "quality_warnings": metas[v.id].quality_warnings,
            }
            if v.id in metas
            else None,
        }
        for v in videos
    ]


@router.get("/{video_id}/detect-people")
async def preview_detect_people(
    video_id: uuid.UUID,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    video = await db.scalar(
        select(UploadedVideo).where(
            UploadedVideo.id == video_id,
            UploadedVideo.workspace_id == auth.workspace.id,
            UploadedVideo.deleted_at.is_(None),
        )
    )
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")
    path = get_storage().resolve_local_path(video.storage_key)
    return detect_people_in_preview(path)


@router.get("/{video_id}/stream")
async def stream_video(
    video_id: uuid.UUID,
    request: Request,
    kind: str = Query(default="original", pattern="^(original|annotated|thumbnail)$"),
    auth: AuthContext = Depends(get_current_auth),
    db: AsyncSession = Depends(get_db),
) -> Response:
    video = await db.scalar(
        select(UploadedVideo).where(
            UploadedVideo.id == video_id,
            UploadedVideo.workspace_id == auth.workspace.id,
            UploadedVideo.deleted_at.is_(None),
        )
    )
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")

    if kind == "thumbnail":
        if not video.thumbnail_storage_key:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thumbnail unavailable")
        data = get_storage().read_bytes(video.thumbnail_storage_key)
        return Response(content=data, media_type="image/jpeg")

    key = video.annotated_storage_key if kind == "annotated" else video.storage_key
    if not key:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Annotated video unavailable")
    path = get_storage().resolve_local_path(key)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media object missing")

    media_type = "video/mp4" if kind == "annotated" else (video.mime_type or "video/mp4")
    file_size = path.stat().st_size
    range_header = request.headers.get("range")
    if range_header and range_header.startswith("bytes="):
        parts = range_header.replace("bytes=", "").split("-")
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if len(parts) > 1 and parts[1] else min(start + 1024 * 1024 - 1, file_size - 1)
        end = min(end, file_size - 1)
        length = max(0, end - start + 1)

        def iter_range():
            with path.open("rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    yield chunk

        return StreamingResponse(
            iter_range(),
            status_code=206,
            media_type=media_type,
            headers={
                "Content-Range": f"bytes {start}-{end}/{file_size}",
                "Accept-Ranges": "bytes",
                "Content-Length": str(length),
            },
        )

    def iter_full():
        with path.open("rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                yield chunk

    return StreamingResponse(
        iter_full(),
        media_type=media_type,
        headers={"Accept-Ranges": "bytes", "Content-Length": str(file_size)},
    )


@router.delete("/{video_id}")
async def delete_video(
    video_id: uuid.UUID,
    request: Request,
    auth: AuthContext = Depends(require_roles("admin", "coach")),
    db: AsyncSession = Depends(get_db),
) -> dict[str, str]:
    video = await db.scalar(
        select(UploadedVideo).where(
            UploadedVideo.id == video_id,
            UploadedVideo.workspace_id == auth.workspace.id,
            UploadedVideo.deleted_at.is_(None),
        )
    )
    if video is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Video not found")

    storage = get_storage()
    for key in (video.storage_key, video.thumbnail_storage_key, video.annotated_storage_key):
        if key:
            try:
                storage.delete(key)
            except Exception:
                pass
    video.deleted_at = datetime.now(timezone.utc)
    await record_audit_log(
        db,
        workspace_id=auth.workspace.id,
        actor_user_id=auth.user.id,
        action="video.deleted",
        resource_type="uploaded_video",
        resource_id=str(video.id),
        request=request,
    )
    await db.commit()
    return {"status": "deleted"}

