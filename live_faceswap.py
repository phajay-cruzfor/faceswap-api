"""Standalone live face-swap server using InsightFace InSwapper.

Run:
    GATEWAY_TOKEN=change-me MODEL_PATH=/models/inswapper_128.onnx \
    python live_faceswap.py

Endpoints:
    GET  /health
    POST /session
    WS   /session/{session_id}/stream?token=<token>
    DELETE /session/{session_id}

POST /session JSON body:
    {"reference_image": "<base64 JPEG/PNG/WebP>"}

WebSocket protocol:
    Send binary JPEG/PNG/WebP camera frames.
    Receive binary JPEG transformed frames.

The browser sends one frame only after receiving the previous output. This
keeps latency bounded on modest GPUs. GATEWAY_TOKEN is for local/private use;
the existing web control plane may instead send its HS256 JWT using
REACTOR_SHARED_SECRET.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import hmac
import io
import json
import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("live_faceswap")

MODEL_PATH = os.getenv("MODEL_PATH", "./inswapper_128.onnx")
GATEWAY_TOKEN = os.getenv("GATEWAY_TOKEN", "").strip()
JWT_SECRET = os.getenv("REACTOR_SHARED_SECRET", "").strip()
ALLOWED_ORIGINS = [x.strip() for x in os.getenv("LIVE_ALLOWED_ORIGINS", "").split(",") if x.strip()]
MAX_FRAME_BYTES = int(os.getenv("MAX_FRAME_BYTES", "2000000"))
MAX_REFERENCE_BYTES = int(os.getenv("MAX_REFERENCE_BYTES", "8000000"))
MAX_SESSIONS = int(os.getenv("MAX_SESSIONS", "4"))
SESSION_SECONDS = int(os.getenv("SESSION_SECONDS", "300"))
MAX_EDGE = int(os.getenv("MAX_EDGE", "1280"))

app = FastAPI(title="Open FaceSwap Live", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

GPU_LOCK = asyncio.Lock()
ANALYSER: Any = None
SWAPPER: Any = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Session:
    reference: np.ndarray
    source_face: Any
    expires_at: float
    subject: str


SESSIONS: dict[str, Session] = {}
SESSIONS_LOCK = asyncio.Lock()


def decode_urlsafe(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def verify_token(token: str, origin: str | None = None) -> str:
    """Accept a local bearer token or the web app's HS256 session JWT."""
    if GATEWAY_TOKEN and hmac.compare_digest(token, GATEWAY_TOKEN):
        return "local-token"
    if not JWT_SECRET or len(JWT_SECRET) < 32:
        raise ValueError("invalid token")
    try:
        header_part, payload_part, signature_part = token.split(".")
        header = json.loads(decode_urlsafe(header_part))
        payload = json.loads(decode_urlsafe(payload_part))
        if header.get("alg") != "HS256":
            raise ValueError("algorithm")
        expected = hmac.new(JWT_SECRET.encode(), f"{header_part}.{payload_part}".encode(), hashlib.sha256).digest()
        if not hmac.compare_digest(expected, decode_urlsafe(signature_part)):
            raise ValueError("signature")
        now = time.time()
        if payload.get("iss") != "liveswap-reactor" or payload.get("aud") != "reactor-gateway":
            raise ValueError("claims")
        if float(payload.get("exp", 0)) <= now:
            raise ValueError("expired")
        if payload.get("kind") != "reactor-session" or payload.get("modelId") != "inswapper_128":
            raise ValueError("model")
        if origin and payload.get("allowedOrigin") not in (None, origin):
            raise ValueError("origin")
        return str(payload.get("sub", "jwt"))
    except (ValueError, KeyError, TypeError, json.JSONDecodeError, binascii.Error) as exc:
        raise ValueError("invalid token") from exc


def token_from_request(request: Request) -> str:
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Bearer token required")
    return header[7:].strip()


def read_image(raw: bytes, label: str, limit: int) -> np.ndarray:
    if not raw or len(raw) > limit:
        raise ValueError(f"{label} is empty or too large")
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            if image.width > MAX_EDGE or image.height > MAX_EDGE:
                image.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
            rgb = np.asarray(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"{label} is not a valid JPEG, PNG, or WebP image") from exc


def encode_jpeg(frame: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise ValueError("could not encode transformed frame")
    return encoded.tobytes()


def largest_face(faces: list[Any]) -> Any | None:
    if not faces:
        return None
    return max(faces, key=lambda face: float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1])))


def swap_frame(session: Session, raw: bytes) -> bytes:
    frame = read_image(raw, "frame", MAX_FRAME_BYTES)
    target_face = largest_face(ANALYSER.get(frame))
    if target_face is None:
        raise ValueError("no face found in camera frame")
    output = SWAPPER.get(frame, target_face, session.source_face, paste_back=True)
    return encode_jpeg(output)


@app.on_event("startup")
async def load_models() -> None:
    global ANALYSER, SWAPPER
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"MODEL_PATH does not exist: {MODEL_PATH}")
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if DEVICE == "cuda" else ["CPUExecutionProvider"]
    import insightface

    log.info("Loading InsightFace on %s", DEVICE)
    ANALYSER = insightface.app.FaceAnalysis(name="buffalo_l", providers=providers)
    ANALYSER.prepare(ctx_id=0 if DEVICE == "cuda" else -1, det_size=(640, 640))
    SWAPPER = insightface.model_zoo.get_model(MODEL_PATH, providers=providers)
    log.info("Loaded inswapper_128 from %s", MODEL_PATH)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {"ok": ANALYSER is not None and SWAPPER is not None, "device": DEVICE, "model": "inswapper_128"}


@app.post("/session", status_code=201)
async def create_session(request: Request) -> dict[str, Any]:
    try:
        subject = verify_token(token_from_request(request), request.headers.get("origin"))
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc
    body = await request.json()
    encoded = body.get("reference_image") if isinstance(body, dict) else None
    if not isinstance(encoded, str):
        raise HTTPException(status_code=422, detail="reference_image is required")
    try:
        if "," in encoded and encoded.startswith("data:"):
            encoded = encoded.split(",", 1)[1]
        reference = read_image(base64.b64decode(encoded, validate=True), "reference image", MAX_REFERENCE_BYTES)
        source_face = largest_face(ANALYSER.get(reference))
        if source_face is None:
            raise ValueError("no face found in reference image")
    except (ValueError, binascii.Error) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    async with SESSIONS_LOCK:
        if len(SESSIONS) >= MAX_SESSIONS:
            raise HTTPException(status_code=429, detail="GPU gateway is at capacity")
        session_id = uuid.uuid4().hex
        SESSIONS[session_id] = Session(reference, source_face, time.time() + SESSION_SECONDS, subject)
    return {"session_id": session_id, "model": "inswapper_128", "expires_at": datetime.fromtimestamp(SESSIONS[session_id].expires_at, timezone.utc).isoformat()}


@app.delete("/session/{session_id}", status_code=204)
async def delete_session(session_id: str, request: Request) -> None:
    try:
        subject = verify_token(token_from_request(request), request.headers.get("origin"))
    except ValueError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc
    async with SESSIONS_LOCK:
        session = SESSIONS.get(session_id)
        if not session or session.subject != subject:
            raise HTTPException(status_code=404, detail="Session not found")
        SESSIONS.pop(session_id, None)


@app.websocket("/session/{session_id}/stream")
async def stream_session(websocket: WebSocket, session_id: str) -> None:
    token = websocket.query_params.get("token", "")
    origin = websocket.headers.get("origin")
    try:
        subject = verify_token(token, origin)
    except ValueError:
        await websocket.close(code=1008, reason="Invalid or expired token")
        return
    async with SESSIONS_LOCK:
        session = SESSIONS.get(session_id)
    if not session or session.subject != subject or session.expires_at <= time.time():
        await websocket.close(code=1008, reason="Session not found or expired")
        return
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            raw = message.get("bytes")
            if raw is None:
                if message.get("text") == "ping":
                    await websocket.send_text("pong")
                continue
            if len(raw) > MAX_FRAME_BYTES:
                await websocket.close(code=1009, reason="Frame too large")
                break
            if session.expires_at <= time.time():
                await websocket.close(code=1008, reason="Session expired")
                break
            try:
                async with GPU_LOCK:
                    output = await asyncio.to_thread(swap_frame, session, raw)
                await websocket.send_bytes(output)
            except ValueError as exc:
                await websocket.send_json({"type": "error", "message": str(exc)})
            except Exception:
                log.exception("Face swap frame failed")
                await websocket.send_json({"type": "error", "message": "Face swap processing failed"})
    except WebSocketDisconnect:
        pass
    finally:
        async with SESSIONS_LOCK:
            SESSIONS.pop(session_id, None)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8090")))
