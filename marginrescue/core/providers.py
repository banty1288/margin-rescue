"""Where each provider's requests go. The allowlist is enforced against this table."""
import asyncio
import os
from typing import Any

import httpx

_PROVIDERS = {
    "openai": ("OPENAI_BASE_URL", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "google": ("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "anthropic": ("ANTHROPIC_BASE_URL", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"),
}
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
BACKOFF_S = 1.0


def endpoint_for(model: str, rates: dict[str, Any], allowlist: set[str]) -> tuple[str, str]:
    """Return (base_url, api_key) for a model, or raise if it is not allowed."""
    info = rates.get("models", {}).get(model)
    if not info:
        raise ValueError(f"Model '{model}' is missing from the rates file")
    provider = info.get("provider")
    if provider not in allowlist:
        raise ValueError(f"Blocked: provider '{provider}' is not in --allowlist {sorted(allowlist)}")
    if provider not in _PROVIDERS:
        raise ValueError(f"No endpoint configured for provider '{provider}'")
    base_env, default, key_env = _PROVIDERS[provider]
    base, key = os.getenv(base_env), os.getenv(key_env)
    if provider == "openai":  # variable names used by the first version
        base = base or os.getenv("UPSTREAM_BASE")
        key = key or os.getenv("UPSTREAM_API_KEY")
    if not key:
        raise ValueError(f"Set {key_env} before calling {model}")
    return (base or default).rstrip("/"), key


async def post_with_retry(
    client: httpx.AsyncClient, url: str, key: str, payload: dict[str, Any], attempts: int = 3
) -> httpx.Response:
    """Retry rate limits, server errors and network errors so they are not read as bad answers."""
    for i in range(attempts):
        last = i == attempts - 1
        try:
            r = await client.post(url, json=payload, headers={"Authorization": f"Bearer {key}"})
        except httpx.TransportError:
            if last:
                raise
            await asyncio.sleep(BACKOFF_S * 2**i)
            continue
        if r.status_code not in _RETRY_STATUS or last:
            return r
        try:
            delay = min(float(r.headers.get("retry-after", "")), 60.0)
        except ValueError:
            delay = BACKOFF_S * 2**i
        await asyncio.sleep(delay)
    raise AssertionError("unreachable")
