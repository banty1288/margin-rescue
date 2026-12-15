import hashlib
import json
import re
from datetime import date
from pathlib import Path
from typing import Any, Optional

# Values that change on every call and must not split one workflow into many.
VOLATILE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    r"|\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?\b"
    r"|\b(?:req|call|trace)[_-][A-Za-z0-9]{4,}\b"
)


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def fingerprint_trace(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    response_format: Optional[dict[str, Any]] = None,
) -> str:
    """Identify a workflow by its full instructions, full tool schemas and output format."""
    instructions = [
        VOLATILE.sub("#", json.dumps(m.get("content"), sort_keys=True))
        for m in messages
        if m.get("role") in ("system", "developer")
    ]
    tool_defs = sorted((t.get("function", t) for t in tools), key=lambda f: str(f.get("name", "")))
    return digest({"instructions": instructions, "tools": tool_defs, "fmt": response_format or {}})[:16]


def load_rates(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def calc_effective_cost(
    rates: dict[str, Any],
    model: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
) -> Optional[float]:
    """Cost in USD, or None when the model has no price (never silently $0)."""
    m = rates.get("models", {}).get(model)
    if not m:
        return None
    tier = m.get("long_context")
    if tier and input_tokens > tier["above_input_tokens"]:
        m = {**m, **tier}
    uncached = max(0, input_tokens - cached_tokens)
    gross = (
        uncached * m["input_per_1m"]
        + cached_tokens * m.get("cached_input_per_1m", m["input_per_1m"])
        + output_tokens * m["output_per_1m"]
    ) / 1_000_000.0
    discount = float(rates.get("global_enterprise_discount_pct", 0.0)) / 100.0
    return gross * (1.0 - discount)


def calc_usage_cost(rates: dict[str, Any], model: str, usage: Any) -> Optional[float]:
    """Cost from a provider usage object, or None when billable token counts are missing."""
    if not isinstance(usage, dict):
        return None

    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0
           for value in (prompt, completion)):
        return None

    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens", 0) if isinstance(details, dict) else 0
    if isinstance(cached, bool) or not isinstance(cached, int) or cached < 0:
        return None
    return calc_effective_cost(rates, model, prompt, min(cached, prompt), completion)


def expired_rates(rates: dict[str, Any], models: set[str], today: Optional[str] = None) -> list[str]:
    today = today or date.today().isoformat()
    return sorted(m for m in models if rates.get("models", {}).get(m, {}).get("valid_until", "9999") < today)
