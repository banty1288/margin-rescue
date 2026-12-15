import json

import httpx
import pytest

from marginrescue.core import providers

RealClient = httpx.AsyncClient


@pytest.fixture
def upstream(monkeypatch):
    """Fake every outgoing model call: upstream(handler)."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("STORAGE_MODE", raising=False)
    monkeypatch.setattr(providers, "BACKOFF_S", 0)

    def install(handler):
        def make(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            return RealClient(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", make)

    return install


def reply(content=None, tool_calls=None):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": content, "tool_calls": tool_calls}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
    })


def trace_rows(n, output, **extra):
    return [{"id": f"t{i}", "model": "gpt-6.2-astra",
             "messages": [{"role": "system", "content": "You answer support questions."},
                          {"role": "user", "content": f"question {i}"}],
             "response": {"choices": [{"message": {"content": output}}],
                          "usage": {"prompt_tokens": 800, "completion_tokens": 100}}, **extra}
            for i in range(n)]


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path
