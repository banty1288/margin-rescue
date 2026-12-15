import httpx
import pytest
from fastapi.testclient import TestClient
from conftest import reply

from marginrescue.core.fingerprint import fingerprint_trace
from marginrescue.proxy import gateway

MESSAGES = [{"role": "user", "content": "hi"}]
BODY = {"model": "gpt-6.2-astra", "messages": MESSAGES}
CANARY = {"x-rescue-mode": "canary"}
FP = fingerprint_trace(MESSAGES, [], None)


@pytest.fixture
def route(tmp_path, monkeypatch):
    routes = tmp_path / "routes.yaml"
    routes.write_text(f"routes:\n  '{FP}':\n    target_model: cheap-model\n    canary_pct: 1.0\n")
    monkeypatch.setattr(gateway, "ROUTES_PATH", routes)
    gateway.CANARY_STATS.clear()


def canary_breaks(how):
    """The canary model misbehaves; the original model works."""
    def handler(request):
        if b"cheap-model" not in request.content:
            return reply("primary answer")
        if how == "timeout":
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(how, json={"error": "nope"})
    return handler


def test_fails_open_when_our_code_breaks(upstream, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("bug")

    monkeypatch.setattr(gateway, "find_loop", broken)
    upstream(lambda r: reply("ok"))
    with TestClient(gateway.app) as client:
        assert client.post("/v1/chat/completions", json=BODY).status_code == 200


@pytest.mark.parametrize("how", [404, 500, "timeout"])
@pytest.mark.parametrize("stream", [False, True])
def test_canary_failure_falls_back_and_rolls_back(upstream, route, how, stream):
    upstream(canary_breaks(how))
    with TestClient(gateway.app) as client:
        for _ in range(10):
            r = client.post("/v1/chat/completions", json={**BODY, "stream": stream}, headers=CANARY)
            assert r.status_code == 200
    assert gateway.CANARY_STATS[FP]["rolled_back"]
    assert gateway.CANARY_STATS[FP]["err"] == 5  # no more canary calls after rollback


def test_rollback_uses_a_recent_window():
    gateway.CANARY_STATS.clear()
    for _ in range(10_000):
        gateway._record_canary_outcome("x", True)
    for _ in range(3):
        gateway._record_canary_outcome("x", False)
    assert gateway.CANARY_STATS["x"]["rolled_back"]


@pytest.mark.parametrize("stream", [False, True])
def test_upstream_errors_and_headers_reach_the_client(upstream, stream):
    upstream(lambda r: httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "30"}))
    with TestClient(gateway.app) as client:
        r = client.post("/v1/chat/completions", json={**BODY, "stream": stream})
    assert r.status_code == 429 and r.headers["retry-after"] == "30"


def test_body_is_unchanged_and_other_paths_pass_through(upstream):
    seen = []

    def handler(request):
        seen.append((request.url.path, request.content))
        return httpx.Response(200, json={"ok": True})

    upstream(handler)
    with TestClient(gateway.app) as client:
        client.post("/v1/chat/completions", content=b'{"model":"m","stream":true,"messages":[]}')
        assert client.get("/v1/models").status_code == 200
    assert seen[0] == ("/v1/chat/completions", b'{"model":"m","stream":true,"messages":[]}')
    assert seen[1][0] == "/v1/models"
