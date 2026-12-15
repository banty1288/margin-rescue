import json
import os
import sqlite3
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from marginrescue.core.fingerprint import digest, fingerprint_trace
from marginrescue.core.redact import redact_trace

PARAM_KEYS = (
    "temperature", "top_p", "tool_choice", "parallel_tool_calls", "max_tokens", "max_completion_tokens",
    "reasoning_effort", "verbosity", "seed", "stop", "presence_penalty", "frequency_penalty",
)


class NormalizedTrace(BaseModel):
    trace_id: str
    session_id: Optional[str] = None
    model: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = Field(default_factory=list)
    response_format: Optional[dict[str, Any]] = None
    params: dict[str, Any] = Field(default_factory=dict)
    output_text: Optional[str] = None
    output_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    fingerprint: str = ""

    @property
    def request_hash(self) -> str:
        return digest([self.messages, self.tools, self.response_format, self.params])


def _dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _first_int(source: dict[str, Any], *keys: str) -> int:
    for k in keys:
        if source.get(k) is not None:
            return int(source[k])
    return 0


def _usage(row: dict[str, Any], resp: dict[str, Any]) -> tuple[int, int, int]:
    u = _dict(resp.get("usage") or row.get("usage") or row.get("usageDetails"))
    if not u:  # flat exports keep token counts on the row itself
        u = {k: row.get(k) for k in ("prompt_tokens", "completion_tokens")}
    if u.get("cache_read_input_tokens") is not None:
        # Anthropic counts cached tokens separately from input_tokens.
        cached = int(u["cache_read_input_tokens"])
        prompt = _first_int(u, "input_tokens") + cached + int(u.get("cache_creation_input_tokens") or 0)
    else:
        cached = int(_dict(u.get("prompt_tokens_details")).get("cached_tokens") or u.get("cached_tokens") or 0)
        prompt = _first_int(u, "prompt_tokens", "input_tokens", "input")
    return prompt, min(cached, prompt), _first_int(u, "completion_tokens", "output_tokens", "output")


def _parse_row(row: dict[str, Any], trace_id: str) -> NormalizedTrace:
    req = _dict(row.get("input"))
    messages = row.get("messages") or req.get("messages")
    if not messages:
        raw = row.get("input")
        if isinstance(raw, list):
            messages = raw
        elif isinstance(raw, str):
            messages = [{"role": "user", "content": raw}]
    if not messages or not all(isinstance(m, dict) and "role" in m for m in messages):
        raise ValueError("no chat messages found")

    resp = _dict(row.get("response"))
    out = row.get("output")
    if resp.get("choices"):
        msg = _dict(resp["choices"][0].get("message"))
    elif isinstance(out, dict):
        if out.get("choices"):
            msg = _dict(out["choices"][0].get("message"))
        elif "content" in out or "tool_calls" in out:
            msg = out
        else:
            msg = {"content": json.dumps(out)}
    else:
        msg = {"content": out if isinstance(out, str) else None}

    tools = row.get("tools") or req.get("tools") or []
    resp_fmt = row.get("response_format") or req.get("response_format")
    params_src = {**_dict(row.get("modelParameters") or row.get("model_parameters")), **req, **row}
    prompt, cached, completion = _usage(row, resp)
    session = row.get("session_id") or row.get("sessionId") or _dict(row.get("metadata")).get("session_id")

    return NormalizedTrace(
        trace_id=trace_id,
        session_id=str(session) if session else None,
        model=row.get("model") or resp.get("model") or req.get("model") or "unknown",
        messages=messages,
        tools=tools,
        response_format=resp_fmt,
        params={k: params_src[k] for k in PARAM_KEYS if params_src.get(k) is not None},
        output_text=msg.get("content"),
        output_tool_calls=msg.get("tool_calls") or [],
        input_tokens=prompt,
        cached_input_tokens=cached,
        output_tokens=completion,
        fingerprint=fingerprint_trace(messages, tools, resp_fmt),
    )


def parse_jsonl(path: Path, skipped: Optional[list[str]] = None) -> list[NormalizedTrace]:
    """One bad line is reported and skipped; it does not stop the import."""
    traces: list[NormalizedTrace] = []
    seen: dict[str, int] = defaultdict(int)
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = digest(row)[:24]
            seen[key] += 1
            # A content-based id means importing the same file twice adds nothing.
            trace_id = str(row.get("id") or row.get("trace_id") or f"{key}-{seen[key]}")
            traces.append(_parse_row(row, trace_id))
        except Exception as e:
            message = f"line {number}: {str(e)[:120]}"
            if skipped is None:
                warnings.warn(message)
            else:
                skipped.append(message)
    return traces


def storage_mode() -> str:
    mode = os.getenv("STORAGE_MODE", "local").strip() or "local"
    if mode == "vpc_encrypted_audit":
        warnings.warn("STORAGE_MODE=vpc_encrypted_audit never encrypted anything; using 'local'.")
        return "local"
    return mode


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS traces (
        trace_id TEXT PRIMARY KEY, fingerprint TEXT, model TEXT,
        payload_json TEXT, input_tokens INT, cached_tokens INT,
        output_tokens INT, created_at REAL)""",
    """CREATE TABLE IF NOT EXISTS eval_results (
        fingerprint TEXT, target_model TEXT, request_hash TEXT, trace_id TEXT,
        verdict TEXT, reason TEXT, method TEXT, judge_model TEXT,
        cand_cost_usd REAL, judge_cost_usd REAL, orig_cost_usd REAL,
        reference TEXT, candidate TEXT, created_at REAL,
        PRIMARY KEY (fingerprint, target_model, request_hash))""",
    """CREATE TABLE IF NOT EXISTS calibration (
        judge_model TEXT PRIMARY KEY, n_bad INT, false_pass INT, n_good INT, false_fail INT,
        false_pass_upper REAL, created_at REAL)""",
)


def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    old = [r[1] for r in conn.execute("PRAGMA table_info(eval_results)")]
    if old and "request_hash" not in old:
        conn.close()
        raise ValueError(f"{db_path} was made by the old version. Delete it and run inspect again.")
    for statement in _SCHEMA:
        conn.execute(statement)
    # After the TTL, raw text is erased. Verdicts and token counts (which you paid for) are kept.
    cutoff = time.time() - float(os.getenv("TRACE_TTL_HOURS", "72")) * 3600
    conn.execute("UPDATE traces SET payload_json = '' WHERE created_at < ?", (cutoff,))
    conn.execute("UPDATE eval_results SET reference = '', candidate = '' WHERE created_at < ?", (cutoff,))
    conn.commit()
    return conn


def save_traces(conn: sqlite3.Connection, traces: list[NormalizedTrace], redact: bool = True) -> None:
    now = time.time()
    meta_only = storage_mode() == "metadata_only"
    rows = []
    for t in traces:
        payload = "" if meta_only else (redact_trace(t) if redact else t).model_dump_json()
        rows.append((t.trace_id, t.fingerprint, t.model, payload,
                     t.input_tokens, t.cached_input_tokens, t.output_tokens, now))
    conn.executemany("INSERT OR REPLACE INTO traces VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    conn.commit()


def load_traces(conn: sqlite3.Connection) -> list[NormalizedTrace]:
    """Rows without stored text still load (empty messages) so cost reports keep working."""
    out = []
    query = "SELECT trace_id, fingerprint, model, payload_json, input_tokens, cached_tokens, output_tokens FROM traces"
    for trace_id, fp, model, payload, prompt, cached, completion in conn.execute(query):
        if payload:
            out.append(NormalizedTrace.model_validate_json(payload))
        else:
            out.append(NormalizedTrace(
                trace_id=trace_id, fingerprint=fp, model=model, messages=[],
                input_tokens=prompt, cached_input_tokens=cached, output_tokens=completion,
            ))
    return out
