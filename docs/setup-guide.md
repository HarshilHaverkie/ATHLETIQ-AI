# AthletiQ AI — Local Development Setup Guide

## Prerequisites

- **Python 3.12+** (tested on Apple Silicon `arm64` Python `3.12.6`)
- **Node.js 20+** and **npm 10+**
- **PostgreSQL 16** (local or Docker)
- **Redis 7/8** (local or Docker)
- **FFmpeg** (automatically bundled via `imageio-ffmpeg` fallback if system `ffmpeg` is not on PATH)

---

## 1. Environment Configuration

Copy the environment template without overwriting any existing secrets:

```bash
cp .env.example .env
```

Adjust database/Redis ports in `.env` if your machine already uses standard ports (for example, isolated dev ports `5438` for PostgreSQL, `6379` Redis DBs `3/4/5`, API port `8008`, frontend Vite port `5178`).

---

## 2. Backend Setup

```bash
python3.12 -m venv backend/.venv
backend/.venv/bin/pip install --upgrade pip
backend/.venv/bin/pip install -r backend/requirements.txt
```

Run database migrations and idempotent demo seeding:

```bash
cd backend
PYTHONPATH=. .venv/bin/alembic upgrade head
PYTHONPATH=. .venv/bin/python -m app.services.seed_demo
cd ..
```

### Start API Server & Celery Worker

In terminal 1 (API server):

```bash
PYTHONPATH=backend backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8008
```

In terminal 2 (Background CV worker):

```bash
PYTHONPATH=backend backend/.venv/bin/celery -A app.workers.celery_app worker --loglevel=info --concurrency=1
```

> `--concurrency=1` and `MAX_CONCURRENT_MODEL_LOADS=1` ensure single-model-at-a-time execution on 8 GB unified memory hosts.

---

## 3. Frontend Setup

```bash
cd frontend
npm ci
npm run dev
```

Visit `http://localhost:5178` (configured in `frontend/vite.config.ts` to proxy `/api` to `http://127.0.0.1:8008`).

### Seeded Demo Credentials

| Role | Email | Password |
|---|---|---|
| Coach | `coach@athletiq.ai` | `AthletiQ2026!` |
| Admin | `admin@athletiq.ai` | `AthletiQ2026!` |
| Athlete | `athlete@athletiq.ai` | `AthletiQ2026!` |
| Viewer | `viewer@athletiq.ai` | `AthletiQ2026!` |
| Isolated Tenant Coach | `other.coach@athletiq.ai` | `AthletiQ2026!` |

---

## 4. Verification Suites

Run backend CV, biomechanics, RBAC, isolation, and E2E tests:

```bash
PYTHONPATH=backend backend/.venv/bin/pytest -v
```

Run frontend component tests and production TypeScript + Vite bundle check:

```bash
cd frontend && npm test && npm run build
```

