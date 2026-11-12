"""Application settings loaded from environment variables (never overwriting .env)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "AthletiQ AI"
    APP_ENV: str = "development"
    DEBUG: bool = True
    API_V1_PREFIX: str = "/api/v1"
    CORS_ORIGINS: str = "http://localhost:5178,http://127.0.0.1:5178,http://localhost:5173"

    JWT_SECRET_KEY: str = "athletiq-dev-secret-change-in-production-64-chars-minimum-key"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    DATABASE_URL: str = "postgresql+asyncpg://athletiq:athletiq_dev@127.0.0.1:5438/athletiq_ai"
    DATABASE_SYNC_URL: str = "postgresql+psycopg://athletiq:athletiq_dev@127.0.0.1:5438/athletiq_ai"

    REDIS_URL: str = "redis://127.0.0.1:6379/3"
    CELERY_BROKER_URL: str = "redis://127.0.0.1:6379/4"
    CELERY_RESULT_BACKEND: str = "redis://127.0.0.1:6379/5"

    STORAGE_BACKEND: str = "local"
    LOCAL_STORAGE_ROOT: str = "./storage"
    S3_ENDPOINT_URL: str = ""
    S3_BUCKET_NAME: str = "athletiq-media"
    S3_ACCESS_KEY_ID: str = ""
    S3_SECRET_ACCESS_KEY: str = ""
    S3_REGION: str = "us-east-1"

    DEFAULT_PERSON_DETECTOR: str = "yolox-tiny"
    DEFAULT_2D_POSE_MODEL: str = "rtmpose_m_coco"
    DEFAULT_3D_POSE_MODEL: str = "posemamba_l"
    ENABLE_3D_POSE: bool = True
    ALLOW_NON_COMMERCIAL_RESEARCH_MODELS: bool = False

    MODEL_CHECKPOINT_DIR: str = "./models/checkpoints"
    MODEL_MANIFEST_PATH: str = "./models/manifest.json"

    PROCESSING_DEVICE: str = "cpu"
    POSE3D_DEVICE: str = "auto"
    POSEMAMBA_FLIP_TTA: bool = True
    ONNX_EXECUTION_PROVIDERS: str = "CPUExecutionProvider"
    ENABLE_GPU_ACCELERATION: bool = False
    REMOTE_INFERENCE_URL: str = ""
    MAX_CONCURRENT_MODEL_LOADS: int = 1
    RELEASE_MODEL_AFTER_JOB: bool = True

    FRAME_SAMPLING_FPS: int = 30
    INFERENCE_MAX_WIDTH: int = 1280
    MAX_VIDEO_SIZE_MB: int = 250
    MAX_VIDEO_DURATION_SECONDS: int = 120
    ALLOWED_VIDEO_EXTENSIONS: str = "mp4,mov,avi,webm"
    PROCESSING_QUALITY_PROFILE: str = "balanced"

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL_ID: str = "gemini-2.5-flash"
    ENABLE_AI_EXPLANATIONS: bool = False

    DEMO_MODE: bool = True

    @property
    def storage_root_path(self) -> Path:
        return Path(self.LOCAL_STORAGE_ROOT).resolve()

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {e.strip().lower().lstrip(".") for e in self.ALLOWED_VIDEO_EXTENSIONS.split(",") if e.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
