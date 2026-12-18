# Live face-swap sessions

The fork exposes a dedicated authenticated streaming route backed by the already-loaded InsightFace `buffalo_l` analyser and `inswapper_128` model.

## Configuration

Copy `.env.example` to `.env`, replace the model path and placeholders, then load it before starting the server:

```bash
cp .env.example .env
set -a; source .env; set +a
nvidia-smi
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python live_faceswap.py
```

The main settings are:

```bash
export REACTOR_SHARED_SECRET='use-a-random-32-character-or-longer-secret'
export LIVE_SESSION_TTL_SECONDS=300
export LIVE_MAX_FRAME_BYTES=2000000
export LIVE_MAX_SESSIONS=4
```

Do not put `REACTOR_SHARED_SECRET` in browser code, an APK, a public repository, or a tunnel URL.

## Protocol

The web control plane issues a short-lived HS256 JWT with these claims:

- `iss`: `liveswap-reactor`
- `aud`: `reactor-gateway`
- `kind`: `reactor-session`
- `modelId`: `inswapper_128`
- `allowedOrigin`: the browser origin
- `maxSessionDuration`: bounded session duration

Create an in-memory session by sending the portrait as base64:

```bash
curl -X POST http://127.0.0.1:8090/v1/live-sessions \
  -H "Authorization: Bearer $SESSION_TOKEN" \
  -H "Origin: https://your-web-origin.example" \
  -H 'Content-Type: application/json' \
  --data '{"reference_image":"<base64-jpeg-or-data-url>"}'
```

The response contains `session_id` and `stream_path`. Open:

```text
ws://127.0.0.1:8090/v1/live-sessions/{session_id}/stream?token={SESSION_TOKEN}
```

Browser WebSocket clients cannot set an `Authorization` header, so the short-lived token is carried in the query string. Always use `wss://` through a TLS-terminating gateway outside localhost.

Send binary JPEG, PNG, or WebP camera frames. Each binary message receives one binary JPEG response. Text `ping` receives `pong`; processing failures return a JSON error message without exposing a traceback.

Delete the session when finished:

```bash
curl -X DELETE http://127.0.0.1:8090/v1/live-sessions/{session_id} \
  -H "Authorization: Bearer $SESSION_TOKEN" \
  -H "Origin: https://your-web-origin.example"
```

## Runtime behavior

- Reference portraits and session metadata remain in memory.
- Frames are decoded and dimension-checked before inference.
- GPU inference is serialized with a semaphore to protect an 8 GB GPU.
- Expired sessions are removed on access and on WebSocket close.
- The server returns generic public errors and logs detailed exceptions server-side.
- This route is not a queue: send the next frame only after receiving the previous output to avoid latency buildup.
