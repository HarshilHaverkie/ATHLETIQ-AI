"""Lightweight sliding-window rate limiter for auth and upload routes."""

from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """In-memory per-IP/route rate limiter safe for single-host and test suites."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        dq = self._buckets[key]
        cutoff = now - self.window_seconds
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= self.max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please wait before retrying.",
            )
        dq.append(now)


auth_rate_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)
upload_rate_limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60)


def limit_auth_requests(request: Request) -> None:
    host = request.client.host if request.client else "unknown"
    auth_rate_limiter.check(f"auth:{host}")


def limit_upload_requests(request: Request) -> None:
    host = request.client.host if request.client else "unknown"
    upload_rate_limiter.check(f"upload:{host}")

