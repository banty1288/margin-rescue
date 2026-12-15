"""Experimental canary proxy. A failed canary call falls back to the model the client asked for.

It forwards the client's own API key and stores none. State is per process: run one worker.
"""
import hashlib
import json
import os
import random
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from marginrescue.core.fingerprint import fingerprint_trace
from marginrescue.proxy.loop_monitor import find_loop

UPSTREAM_BASE = os.getenv("UPSTREAM_BASE", "https://api.openai.com/v1").rstrip("/")
UPSTREAM_TIMEOUT_S = float(os.getenv("UPSTREAM_TIMEOUT_S", "600"))
ROUTES_PATH = Path(os.getenv("APPROVED_ROUTES_FILE", "approved_routes.example.yaml"))
LOOP_THRESHOLD = int(os.getenv("LOOP_IDENTICAL_THRESHOLD", "4"))

_DROP_REQUEST = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding",
                 "x-rescue-mode", "x-session-id"}
_DROP_RESPONSE = {"content-length", "content-encoding", "transfer-encoding", "connection"}

METRICS: dict[str, int] = defaultdict(int)
CANARY_STATS: dict[str, dict[str, Any]] = defaultdict(
    lambda: {"ok": 0, "err": 0, "recent": deque(maxlen=50), "rolled_back": False})
_ROUTES_CACHE: dict[tuple[str, float], dict[str, Any]] = {}


def _load_routes() -> dict[str, Any]:
    if not ROUTES_PATH.exists():
        return {}
    key = (str(ROUTES_PATH), ROUTES_PATH.stat().st_mtime)
    if key not in _ROUTES_CACHE:
        parsed = yaml.safe_load(ROUTES_PATH.read_text(encoding="utf-8-sig")) or {}
        _ROUTES_CACHE.clear()
        _ROUTES_CACHE[key] = parsed.get("routes") or {}
    return _ROUTES_CACHE[key]


def _pick_target(fp: str, orig_model: str, session_id: Optional[str]) -> str:
    rule = _load_routes().get(fp)
    if not rule or CANARY_STATS[fp]["rolled_back"]:
        return orig_model
    if session_id:  # keep one conversation on one model
        bucket = int(hashlib.sha256(f"{fp}:{session_id}".encode()).hexdigest()[:8], 16) / 0x100000000
    else:
        bucket = random.random()
    return rule["target_model"] if bucket < float(rule.get("canary_pct", 0.0)) else orig_model


def _record_canary_outcome(fp: str, ok: bool, max_err: float = 0.05) -> None:
    st = CANARY_STATS[fp]
    st["ok" if ok else "err"] += 1
    st["recent"].append(ok)
    recent = list(st["recent"])
    too_many = len(recent) >= 20 and recent.count(False) / len(recent) > max_err
    all_failing = len(recent) >= 5 and not any(recent[-5:])
    if not st["rolled_back"] and (too_many or all_failing):
        st["rolled_back"] = True
        METRICS["canary_rollbacks_total"] += 1


@asynccontextmanager
async def lifespan(application: FastAPI):
    async with httpx.AsyncClient(timeout=UPSTREAM_TIMEOUT_S) as client:
        application.state.client = client
        yield


app = FastAPI(title="MarginRescue Canary Proxy (experimental)", lifespan=lifespan)


def _request_headers(request: Request) -> dict[str, str]:
    return {k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST}


def _response_headers(resp: httpx.Response) -> dict[str, str]:
    return {k: v for k, v in resp.headers.items() if k.lower() not in _DROP_RESPONSE}


async def _send(method: str, path: str, headers: dict[str, str], content: bytes) -> httpx.Response:
    client: httpx.AsyncClient = app.state.client
    req = client.build_request(method, f"{UPSTREAM_BASE}/{path}", headers=headers, content=content)
    return await client.send(req, stream=True)


def _stream(resp: httpx.Response, on_done: Optional[Callable[[bool], None]] = None) -> StreamingResponse:
    async def body():
        ok = True
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        except httpx.HTTPError:
            ok = False
            METRICS["upstream_stream_errors_total"] += 1
            raise
        finally:
            await resp.aclose()
            if on_done:
                on_done(ok)

    return StreamingResponse(body(), status_code=resp.status_code, headers=_response_headers(resp))


async def _forward(method: str, path: str, headers: dict[str, str], content: bytes) -> Response:
    """Relay status, headers and body unchanged, including errors and retry-after."""
    try:
        return _stream(await _send(method, path, headers, content))
    except httpx.TimeoutException:
        return JSONResponse({"error": {"message": "Upstream timed out"}}, status_code=504)
    except httpx.HTTPError:
        return JSONResponse({"error": {"message": "Could not reach upstream"}}, status_code=502)


async def _try_canary(headers: dict[str, str], content: bytes, stream: bool) -> Optional[httpx.Response]:
    """A usable response, or None so the caller falls back."""
    try:
        resp = await _send("POST", "chat/completions", headers, content)
        if resp.status_code >= 400:
            await resp.aclose()
            return None
        if not stream:
            await resp.aread()
        return resp
    except httpx.HTTPError:
        return None


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    raw = await request.body()
    try:
        body = json.loads(raw)
        orig_model = body["model"]
    except (ValueError, KeyError, TypeError):
        return JSONResponse({"error": {"message": "Body must be JSON with a model"}}, status_code=400)
    headers = _request_headers(request)
    target, fp = orig_model, ""

    try:  # our own logic must never break a request
        messages = body.get("messages") or []
        if find_loop(messages, LOOP_THRESHOLD)[0]:
            METRICS["loop_alerts_total"] += 1
        if request.headers.get("x-rescue-mode") == "canary":
            fp = fingerprint_trace(messages, body.get("tools") or [], body.get("response_format"))
            target = _pick_target(fp, orig_model, request.headers.get("x-session-id"))
    except Exception:
        METRICS["fail_open_triggers_total"] += 1
        target = orig_model

    if target == orig_model:
        return await _forward("POST", "chat/completions", headers, raw)

    METRICS["canary_requests_total"] += 1
    stream = bool(body.get("stream"))
    resp = await _try_canary(headers, json.dumps({**body, "model": target}).encode(), stream)
    if resp is not None:
        if stream:
            return _stream(resp, lambda ok: _record_canary_outcome(fp, ok))
        _record_canary_outcome(fp, True)
        return Response(resp.content, status_code=resp.status_code, headers=_response_headers(resp))

    METRICS["canary_fallbacks_total"] += 1
    primary = await _forward("POST", "chat/completions", headers, raw)
    if primary.status_code < 400:  # if both fail, the request itself was the problem
        _record_canary_outcome(fp, False)
    return primary


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "DELETE"])
async def passthrough(path: str, request: Request):
    """Embeddings, models, responses and so on go straight through."""
    if ".." in path.split("/"):
        return JSONResponse({"error": {"message": "Not found"}}, status_code=404)
    if request.url.query:
        path = f"{path}?{request.url.query}"
    return await _forward(request.method, path, _request_headers(request), await request.body())


@app.get("/health")
def health():
    return {"status": "ok", "routes": len(_load_routes())}


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    return "\n".join(f"marginrescue_{k} {v}" for k, v in sorted(METRICS.items())) + "\n"
