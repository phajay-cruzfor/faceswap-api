"""Authenticated low-latency live face-swap sessions.

Protocol
--------
1. POST /v1/live-sessions with JSON ``{"reference_image": "<base64>"}``.
2. Send the returned short-lived bearer token to
   WS /v1/live-sessions/{session_id}/stream?token=<jwt>.
3. Send binary JPEG/WebP camera frames. Receive binary JPEG frames.
4. Close the socket or DELETE the session when finished.

The route intentionally uses the already-loaded InsightFace analyser and
inswapper_128 model from ``face_swap_service``. It does not load a second
model per connection and it serializes inference to protect limited VRAM.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from PIL import Image, UnidentifiedImageError
from starlette.websockets import WebSocketState

from app.config import DEFAULT_MODEL
from app.services.face_swap_service import process

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/live-sessions", tags=["live-sessions"])


def _int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        return max(minimum, min(maximum, int(os.getenv(name, str(default)))))
    except ValueError:
        return default


SESSION_TTL_SECONDS = _int_env("LIVE_SESSION_TTL_SECONDS", 300, 30, 900)
MAX_FRAME_BYTES = _int_env("LIVE_MAX_FRAME_BYTES", 2_000_000, 64_000, 8_000_000)
MAX_REFERENCE_BYTES = _int_env("LIVE_MAX_REFERENCE_BYTES", 8_000_000, 64_000, 16_000_000)
MAX_WIDTH = _int_env("LIVE_MAX_FRAME_WIDTH", 1280, 320, 3840)
MAX_HEIGHT = _int_env("LIVE_MAX_FRAME_HEIGHT", 1280, 320, 3840)
MAX_SESSIONS = _int_env("LIVE_MAX_SESSIONS", 4, 1, 32)
GPU_CONCURRENCY = asyncio.Semaphore(1)


@dataclass
class LiveSession:
    session_id: str
    reference: Image.Image
    model: str
    expires_at: float
    owner_subject: str
    frame_count: int = 0


_SESSIONS: dict[str, LiveSession] = {}
_SESSIONS_LOCK = asyncio.Lock()


def _shared_secret() -> bytes:
    value = os.getenv("REACTOR_SHARED_SECRET", "").strip()
    if len(value) < 32:
        raise HTTPException(status_code=503, detail="Live gateway authentication is not configured")
    return value.encode()


def _b64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _verify_jwt(token: str, origin: str | None = None) -> dict[str, Any]:
    """Verify the HS256 grant issued by the web control plane.

    A small stdlib verifier avoids adding another JWT dependency to the GPU
    image environment. The issuer/audience match the web app's reactorAccess.ts.
    """
    try:
        header_part, payload_part, signature_part = token.split(".")
        header = json.loads(_b64url_decode(header_part))
        payload = json.loads(_b64url_decode(payload_part))
        if header.get("alg") != "HS256" or header.get("typ") not in (None, "JWT"):
            raise ValueError("unsupported JWT")
        signed = f"{header_part}.{payload_part}".encode()
        expected = hmac.new(_shared_secret(), signed, hashlib.sha256).digest()
        if not hmac.compare_digest(expected, _b64url_decode(signature_part)):
            raise ValueError("invalid signature")
        now = time.time()
        if payload.get("iss") != "liveswap-reactor":
            raise ValueError("invalid issuer")
        if payload.get("aud") != "reactor-gateway":
            raise ValueError("invalid audience")
        if float(payload.get("exp", 0)) <= now:
            raise ValueError("expired token")
        if "nbf" in payload and float(payload["nbf"]) > now + 15:
            raise ValueError("not yet valid")
        if payload.get("kind") != "reactor-session":
            raise ValueError("invalid grant kind")
        if origin and payload.get("allowedOrigin") not in (None, origin):
            raise ValueError("origin is not allowed")
        if payload.get("modelId", DEFAULT_MODEL) != DEFAULT_MODEL:
            raise ValueError("unsupported model")
        return payload
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, binascii.Error) as exc:
        raise ValueError("invalid live-session token") from exc


def _origin_from_headers(headers: list[tuple[bytes, bytes]]) -> str | None:
    for key, value in headers:
        if key.lower() == b"origin":
            return value.decode("latin-1")
    return None


def _strip_data_url(value: str) -> str:
    return value.split(",", 1)[1] if value.startswith("data:") and "," in value else value


def _decode_image(raw: bytes, label: str, limit: int) -> Image.Image:
    if not raw or len(raw) > limit:
        raise ValueError(f"{label} is empty or exceeds the configured size limit")
    try:
        with Image.open(__import__("io").BytesIO(raw)) as image:
            image.load()
            if image.width > MAX_WIDTH or image.height > MAX_HEIGHT:
                raise ValueError(f"{label} dimensions exceed the configured limit")
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"{label} is not a supported JPEG/PNG/WebP image") from exc


def _encode_jpeg(image: Image.Image) -> bytes:
    import io

    output = io.BytesIO()
    image.save(output, format="JPEG", quality=85, optimize=True)
    return output.getvalue()


def _process_frame(session: LiveSession, raw: bytes) -> bytes:
    target = _decode_image(raw, "frame", MAX_FRAME_BYTES)
    # process() is synchronous and GPU-bound. The caller runs it in a worker
    # thread while GPU_CONCURRENCY prevents concurrent VRAM pressure.
    result = process(
        session.reference,
        target,
        source_indexes="-1",
        target_indexes="-1",
        min_face_size=0.0,
        face_swapper_model=session.model,
        face_swapper_resolution=None,
        face_swapper_weight=1.0,
        face_mask_blur=0.3,
        face_mask_padding="0,0,0,0",
        face_selector_mode="one",
        face_selector_order="best-worst",
    )
    return _encode_jpeg(result)


async def _get_session(session_id: str) -> LiveSession | None:
    async with _SESSIONS_LOCK:
        session = _SESSIONS.get(session_id)
        if session and session.expires_at <= time.time():
            _SESSIONS.pop(session_id, None)
            return None
        return session


async def _delete_session(session_id: str) -> None:
    async with _SESSIONS_LOCK:
        _SESSIONS.pop(session_id, None)


def _bearer_from_request(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Bearer live-session token required")
    return header[7:].strip()


@router.post("", status_code=201)
async def create_live_session(request: Request) -> dict[str, Any]:
    """Create an in-memory session after validating the web-issued JWT."""
    token = _bearer_from_request(request)
    try:
        claims = _verify_jwt(token, request.headers.get("origin"))
    except (HTTPException, ValueError) as exc:
        if isinstance(exc, HTTPException):
            raise exc
        raise HTTPException(status_code=401, detail="Invalid or expired live-session token") from exc

    body = await request.json()
    encoded = body.get("reference_image") if isinstance(body, dict) else None
    if not isinstance(encoded, str):
        raise HTTPException(status_code=422, detail="reference_image must be a base64 image")
    try:
        reference = _decode_image(base64.b64decode(_strip_data_url(encoded), validate=True), "reference image", MAX_REFERENCE_BYTES)
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    async with _SESSIONS_LOCK:
        if len(_SESSIONS) >= MAX_SESSIONS:
            raise HTTPException(status_code=429, detail="Live gateway is at capacity")
        session_id = uuid.uuid4().hex
        session = LiveSession(
            session_id=session_id,
            reference=reference,
            model=claims.get("modelId", DEFAULT_MODEL),
            expires_at=time.time() + min(SESSION_TTL_SECONDS, int(claims.get("maxSessionDuration", SESSION_TTL_SECONDS))),
            owner_subject=str(claims.get("sub", "unknown")),
        )
        _SESSIONS[session_id] = session

    return {
        "session_id": session_id,
        "model": session.model,
        "expires_at": datetime.fromtimestamp(session.expires_at, tz=timezone.utc).isoformat(),
        "stream_path": f"/v1/live-sessions/{session_id}/stream",
        "max_frame_bytes": MAX_FRAME_BYTES,
    }


@router.delete("/{session_id}", status_code=204)
async def delete_live_session(session_id: str, request: Request) -> None:
    token = _bearer_from_request(request)
    try:
        claims = _verify_jwt(token, request.headers.get("origin"))
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired live-session token") from exc
    session = await _get_session(session_id)
    if not session or session.owner_subject != str(claims.get("sub", "")):
        raise HTTPException(status_code=404, detail="Live session not found")
    await _delete_session(session_id)


@router.websocket("/{session_id}/stream")
async def stream_live_session(websocket: WebSocket, session_id: str) -> None:
    """Receive binary camera frames and return transformed JPEG frames."""
    origin = _origin_from_headers(websocket.scope.get("headers", []))
    token = websocket.query_params.get("token")
    if not token:
        authorization = websocket.headers.get("authorization", "")
        token = authorization[7:].strip() if authorization.lower().startswith("bearer ") else ""
    try:
        claims = _verify_jwt(token, origin)
    except (ValueError, HTTPException):
        await websocket.close(code=1008, reason="Invalid or expired live-session token")
        return

    session = await _get_session(session_id)
    if not session or session.owner_subject != str(claims.get("sub", "")):
        await websocket.close(code=1008, reason="Live session not found or expired")
        return

    await websocket.accept()
    logger.info("Live session connected: %s", session_id)
    try:
        while websocket.client_state == WebSocketState.CONNECTED:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            raw = message.get("bytes")
            if raw is None:
                # Text control messages are intentionally limited to ping/close.
                text = message.get("text", "")
                if text == "ping":
                    await websocket.send_text("pong")
                continue
            if len(raw) > MAX_FRAME_BYTES:
                await websocket.close(code=1009, reason="Frame exceeds configured size limit")
                break
            session = await _get_session(session_id)
            if not session:
                await websocket.close(code=1008, reason="Live session expired")
                break
            try:
                async with GPU_CONCURRENCY:
                    output = await asyncio.to_thread(_process_frame, session, raw)
                session.frame_count += 1
                await websocket.send_bytes(output)
            except ValueError as exc:
                await websocket.send_json({"type": "error", "code": "invalid_frame", "message": str(exc)})
            except Exception:
                logger.exception("Live frame processing failed for session %s", session_id)
                await websocket.send_json({"type": "error", "code": "processing_failed", "message": "Frame processing failed"})
    except WebSocketDisconnect:
        pass
    finally:
        await _delete_session(session_id)
        logger.info("Live session closed: %s", session_id)
