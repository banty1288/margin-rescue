"""Alert-only loop detection from the message history, so no Redis or session ID is needed."""
import json
from collections import Counter
from typing import Any

from marginrescue.core.fingerprint import VOLATILE


def _canonical(arguments: Any) -> str:
    try:
        return json.dumps(json.loads(arguments), sort_keys=True)
    except (TypeError, ValueError):
        return str(arguments)


def find_loop(messages: list[dict[str, Any]], threshold: int = 4) -> tuple[bool, str]:
    """Same tool, same arguments and same result `threshold` times since the last user message.

    Call IDs are ignored because they change on every turn.
    """
    start = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1) + 1
    recent = messages[start:]
    results = {
        m.get("tool_call_id"): VOLATILE.sub("#", str(m.get("content")))
        for m in recent if m.get("role") == "tool"
    }
    seen: Counter = Counter()
    for m in recent:
        for tc in m.get("tool_calls") or []:
            if tc.get("id") in results:
                fn = tc.get("function") or {}
                seen[(fn.get("name"), _canonical(fn.get("arguments")), results[tc.get("id")])] += 1
    if seen:
        (name, _, _), count = seen.most_common(1)[0]
        if count >= threshold:
            return True, f"{name} repeated {count} times"
    return False, "no_loop"
