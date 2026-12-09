"""API key authentication (optional via env var) and upload guardrails."""

from __future__ import annotations

import hmac
import os
from typing import Optional

from fastapi import Header, HTTPException, status


def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    """Enforce `X-API-Key` header if `MV_VERIFIER_API_KEY` is configured in environment."""
    expected = os.environ.get("MV_VERIFIER_API_KEY")
    if not expected:
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


def validate_upload_size(payload_bytes: int, max_mb: float = 20.0) -> None:
    """Reject oversized image uploads cleanly with HTTP 413."""
    limit = int(max_mb * 1024 * 1024)
    if payload_bytes > limit:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Uploaded file exceeds {max_mb:.1f} MB limit.",
        )
