# AthletiQ AI — Deployment Guide

## Architecture Overview

AthletiQ AI deploys cleanly as five cooperating services defined in `docker-compose.yml`:

1. `postgres` — PostgreSQL 16 relational persistence (29 schema tables managed by Alembic).
2. `redis` — Celery broker + result store + short-lived cache.
3. `backend` — FastAPI REST + HTTP Range video streaming API (`uvicorn app.main:app --port 8008`).
4. `worker` — Isolated Celery video processing & biomechanics worker (`--concurrency=1` for predictable memory envelope).
5. `frontend` — Production Vite React bundle served by Nginx reverse proxy forwarding `/api/*` and `/health` to `backend:8008`.

---

## 1. Containerized Deployment (Docker Compose)

1. Configure `.env` (see `.env.example`):
   - Set a 64+ character random `JWT_SECRET_KEY`.
   - Set `POSTGRES_PASSWORD`.
   - Set `STORAGE_BACKEND=s3` with S3/MinIO credentials (`S3_ENDPOINT_URL`, `S3_BUCKET_NAME`, `S3_ACCESS_KEY_ID`, `S3_SECRET_ACCESS_KEY`) or keep `STORAGE_BACKEND=local` backed by a persistent volume.
   - Optionally set `GEMINI_API_KEY` and `ENABLE_AI_EXPLANATIONS=true` if AI coaching summaries should call Google Gemini (`google-genai`).

2. Build and start the stack:

```bash
docker compose build
docker compose up -d postgres redis
docker compose run --rm backend bash -c "cd /app/backend && alembic upgrade head && python -m app.services.seed_demo"
docker compose up -d
```

3. Verify service health:

```bash
curl http://127.0.0.1:${ATHLETIQ_WEB_PORT:-8088}/health
```

---

## 2. Production Security & Compute Considerations

- **License Gate Enforcement:** Keep `ALLOW_NON_COMMERCIAL_RESEARCH_MODELS=false` in production SaaS deployments so H36M / Cocktail14-trained models remain locked to `research_only`.
- **Minor Privacy Compliance:** Do not bypass guardian consent verification before processing minor athlete videos (`athlete.is_minor && guardian_consent_status != 'granted'`).
- **GPU Scaling / Remote Inference:** When deploying GPU worker nodes (`CUDA`), set `PROCESSING_DEVICE=cuda`, `ONNX_EXECUTION_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider`, or route inference calls to `REMOTE_INFERENCE_URL` without modifying FastAPI web nodes.
- **Data Retention:** Original uploads store `retention_expires_at` (90 days default) and checksums (`sha256_checksum`) enabling lifecycle cleanup jobs against S3 or local storage.

