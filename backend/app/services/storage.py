"""Secure storage abstraction (Local filesystem in dev, S3-compatible in prod)."""

from __future__ import annotations

import hashlib
import re
import uuid
from abc import ABC, abstractmethod
from pathlib import Path

from app.core.config import get_settings

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_filename(filename: str) -> str:
    base = Path(filename or "upload.mp4").name
    cleaned = _SAFE_FILENAME_RE.sub("_", base).strip("._")
    return (cleaned or "upload.mp4")[:180]


def generate_storage_key(category: str, workspace_id: str, extension: str) -> str:
    ext = extension.lower().lstrip(".") or "bin"
    return f"{category}/{workspace_id}/{uuid.uuid4().hex}.{ext}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class StorageBackend(ABC):
    @abstractmethod
    def save_bytes(self, storage_key: str, data: bytes) -> Path | None:
        """Persist bytes under storage_key."""

    @abstractmethod
    def save_file(self, storage_key: str, source_path: Path) -> Path | None:
        """Persist a local file under storage_key."""

    @abstractmethod
    def resolve_local_path(self, storage_key: str) -> Path:
        """Resolve local filesystem path (downloading from S3 cache if needed)."""

    @abstractmethod
    def read_bytes(self, storage_key: str) -> bytes:
        """Read entire object bytes (small artifacts like JSON/PDF/PNG)."""

    @abstractmethod
    def delete(self, storage_key: str) -> None:
        """Remove stored object."""


class LocalStorageBackend(StorageBackend):
    """Local disk object store rooted at LOCAL_STORAGE_ROOT with path-traversal protection."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, storage_key: str) -> Path:
        candidate = (self.root / storage_key).resolve()
        if not str(candidate).startswith(str(self.root)):
            raise ValueError("Invalid storage key path traversal attempt")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    def save_bytes(self, storage_key: str, data: bytes) -> Path:
        target = self._safe_path(storage_key)
        target.write_bytes(data)
        return target

    def save_file(self, storage_key: str, source_path: Path) -> Path:
        target = self._safe_path(storage_key)
        if source_path.resolve() != target:
            with source_path.open("rb") as src, target.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
        return target

    def resolve_local_path(self, storage_key: str) -> Path:
        return self._safe_path(storage_key)

    def read_bytes(self, storage_key: str) -> bytes:
        return self._safe_path(storage_key).read_bytes()

    def delete(self, storage_key: str) -> None:
        p = self._safe_path(storage_key)
        if p.exists():
            p.unlink()


class S3StorageBackend(StorageBackend):
    """S3-compatible object storage backend with local scratch cache for CV processing."""

    def __init__(self) -> None:
        import boto3

        settings = get_settings()
        self.bucket = settings.S3_BUCKET_NAME
        self.cache = LocalStorageBackend(settings.storage_root_path / "_s3_cache")
        self.client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL or None,
            aws_access_key_id=settings.S3_ACCESS_KEY_ID or None,
            aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY or None,
            region_name=settings.S3_REGION,
        )

    def save_bytes(self, storage_key: str, data: bytes) -> Path:
        self.client.put_object(Bucket=self.bucket, Key=storage_key, Body=data)
        return self.cache.save_bytes(storage_key, data)

    def save_file(self, storage_key: str, source_path: Path) -> Path:
        self.client.upload_file(str(source_path), self.bucket, storage_key)
        return self.cache.save_file(storage_key, source_path)

    def resolve_local_path(self, storage_key: str) -> Path:
        local = self.cache.resolve_local_path(storage_key)
        if not local.exists():
            self.client.download_file(self.bucket, storage_key, str(local))
        return local

    def read_bytes(self, storage_key: str) -> bytes:
        return self.resolve_local_path(storage_key).read_bytes()

    def delete(self, storage_key: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=storage_key)
        self.cache.delete(storage_key)


def get_storage() -> StorageBackend:
    settings = get_settings()
    if settings.STORAGE_BACKEND.lower() == "s3":
        return S3StorageBackend()
    return LocalStorageBackend(settings.storage_root_path)

