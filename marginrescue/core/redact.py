"""Pattern-based PII redaction. It does not catch names or postal addresses."""
import json
import re
from collections import defaultdict
from typing import Any

_PATTERNS = [
    ("SECRET", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}|\bBearer\s+[A-Za-z0-9._~+/-]{8,}=*")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("CARD", re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")),
    ("AADHAAR", re.compile(r"(?<!\d)(?:\d{4}[ -]\d{4}[ -]\d{4}|[2-9]\d{11})(?!\d)")),
    (
        "PHONE",
        re.compile(
            r"(?<![\d+])(?:\+?91[-. ]?|0)?[6-9]\d{4}[-. ]?\d{5}(?!\d)"
            r"|(?<![\d+])\+\d{1,3}[-. ]?(?:\d[-. ]?){6,11}\d(?!\d)"
            r"|(?<!\d)\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}(?!\d)"
        ),
    ),
]


class Redactor:
    """The same value gets the same numbered placeholder, so swapped values are still detected."""

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], str] = {}
        self._count: dict[str, int] = defaultdict(int)

    def _token(self, label: str, value: str) -> str:
        if (label, value) not in self._seen:
            self._count[label] += 1
            self._seen[(label, value)] = f"[{label}_{self._count[label]}]"
        return self._seen[(label, value)]

    def text(self, s: str) -> str:
        for label, pattern in _PATTERNS:
            s = pattern.sub(lambda m, label=label: self._token(label, m.group()), s)
        return s

    def value(self, v: Any) -> Any:
        """Redact inside parsed structures so JSON never gets corrupted."""
        if isinstance(v, str):
            stripped = v.strip()
            if stripped and stripped[0] in "{[":
                try:
                    parsed = json.loads(stripped)
                except ValueError:
                    pass
                else:
                    cleaned = self.value(parsed)
                    return v if cleaned == parsed else json.dumps(cleaned, ensure_ascii=False)
            return self.text(v)
        if isinstance(v, list):
            return [self.value(x) for x in v]
        if isinstance(v, dict):
            return {k: self.value(x) for k, x in v.items()}
        if isinstance(v, int) and not isinstance(v, bool):
            cleaned = self.text(str(v))
            return v if cleaned == str(v) else cleaned
        return v


def redact_text(text: str) -> str:
    return Redactor().text(text)


def redact_trace(trace: Any) -> Any:
    """Redact user data. Tool and response schemas are code, so they are left alone."""
    r = Redactor()
    return trace.model_copy(
        update={
            "session_id": r.text(trace.session_id) if trace.session_id else trace.session_id,
            "messages": r.value(trace.messages),
            "output_text": r.value(trace.output_text),
            "output_tool_calls": r.value(trace.output_tool_calls),
        }
    )
