"""FastAPI application entrypoint for AthletiQ AI (Haverkie AI)."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import admin, ai, analytics, athletes, auth, comparisons, reports, research, sessions, videos
from app.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title="AthletiQ AI API",
    description="AI-Powered Sports Biomechanics & Performance Analysis Platform (Haverkie AI)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "athletiq-ai-api"}


prefix = settings.API_V1_PREFIX
app.include_router(auth.router, prefix=prefix)
app.include_router(athletes.router, prefix=prefix)
app.include_router(videos.router, prefix=prefix)
app.include_router(sessions.router, prefix=prefix)
app.include_router(comparisons.router, prefix=prefix)
app.include_router(analytics.router, prefix=prefix)
app.include_router(reports.router, prefix=prefix)
app.include_router(ai.router, prefix=prefix)
app.include_router(research.router, prefix=prefix)
app.include_router(admin.router, prefix=prefix)

