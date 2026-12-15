import asyncio
import json
import time
from typing import Any, Callable, Optional

import httpx

from marginrescue.core.fingerprint import calc_effective_cost, calc_usage_cost
from marginrescue.core.ingest import NormalizedTrace, storage_mode
from marginrescue.core.providers import endpoint_for, post_with_retry
from marginrescue.core.redact import redact_text, redact_trace
from marginrescue.evaluators.deterministic import evaluate_deterministic
from marginrescue.evaluators.judge import judge_model_name, run_judge

# These mean the candidate cannot serve the request. Other errors say nothing about quality.
_REJECTED = {400, 413, 422}
_VERDICT = {True: "pass", False: "fail", None: "unjudged"}


class Budget:
    """Shared across targets. Can be exceeded only by the calls already in flight."""

    def __init__(self, limit_usd: float) -> None:
        self.limit = limit_usd
        self.spent = 0.0
        self.usage_unknown = False

    @property
    def exhausted(self) -> bool:
        return self.usage_unknown or self.spent >= self.limit

    def account(self, cost_usd: Optional[float]) -> None:
        if cost_usd is None:
            self.usage_unknown = True
        else:
            self.spent += cost_usd


async def replay_batch(
    traces: list[NormalizedTrace],
    target_model: str,
    rates: dict[str, Any],
    allowlist: set[str],
    max_cost_usd: float,
    redact_pii: bool = True,
    use_judge_for_freetext: bool = False,
    rules: Optional[dict[str, Any]] = None,
    drop_params: frozenset[str] = frozenset(),
    on_result: Optional[Callable[[dict[str, Any]], None]] = None,
    budget: Optional[Budget] = None,
) -> list[dict[str, Any]]:
    base_url, api_key = endpoint_for(target_model, rates, allowlist)
    if use_judge_for_freetext and judge_model_name() != target_model:
        endpoint_for(judge_model_name(), rates, allowlist)  # fail before spending anything
    budget = budget or Budget(max_cost_usd)
    keep_text = storage_mode() != "metadata_only"
    sem = asyncio.Semaphore(5)
    results: list[dict[str, Any]] = []

    async with httpx.AsyncClient(timeout=120.0) as client:

        async def run_one(stored: NormalizedTrace) -> None:
            async with sem:
                if budget.exhausted:
                    return
                t = redact_trace(stored) if redact_pii else stored
                reference = json.dumps(t.output_tool_calls) if t.output_tool_calls else (t.output_text or "")
                row: dict[str, Any] = {
                    "fingerprint": stored.fingerprint, "target_model": target_model,
                    "request_hash": stored.request_hash, "trace_id": stored.trace_id,
                    "verdict": "error", "reason": "", "method": "deterministic", "judge_model": "",
                    "cand_cost_usd": 0.0, "judge_cost_usd": 0.0,
                    "orig_cost_usd": calc_effective_cost(
                        rates, t.model, t.input_tokens, t.cached_input_tokens, t.output_tokens),
                    "reference": reference if keep_text else "", "candidate": "", "created_at": time.time(),
                }
                params = {k: v for k, v in t.params.items() if k not in drop_params}
                payload: dict[str, Any] = {**params, "model": target_model, "messages": t.messages}
                if t.tools:
                    payload["tools"] = t.tools
                if t.response_format:
                    payload["response_format"] = t.response_format

                try:
                    r = await post_with_retry(client, f"{base_url}/chat/completions", api_key, payload)
                    if r.status_code != 200:
                        row["verdict"] = "fail" if r.status_code in _REJECTED else "error"
                        row["reason"] = f"http_{r.status_code}"
                        row["candidate"] = redact_text(r.text[:400]) if keep_text else ""
                    else:
                        data = r.json()
                        usage = data.get("usage")
                        row["cand_cost_usd"] = calc_usage_cost(rates, target_model, usage)
                        budget.account(row["cand_cost_usd"])
                        msg = data["choices"][0]["message"]
                        text = msg.get("content") or ""
                        calls = msg.get("tool_calls") or []
                        if keep_text:
                            row["candidate"] = redact_text(json.dumps(calls) if calls else text)
                        passed, reason = evaluate_deterministic(
                            t.output_text, t.output_tool_calls, t.response_format, text, calls, rules)
                        if passed is None and reason == "free_text_needs_judge" and use_judge_for_freetext:
                            row["method"], row["judge_model"] = "judge", judge_model_name()
                            passed, reason, cost = await run_judge(
                                client, t.messages, t.output_text or "", text, target_model, rates, allowlist)
                            row["judge_cost_usd"] = cost
                            budget.account(cost)
                        row["verdict"], row["reason"] = _VERDICT[passed], reason
                except Exception as e:  # one bad request must not lose the whole batch
                    row["verdict"], row["reason"] = "error", f"{type(e).__name__}: {str(e)[:80]}"

                results.append(row)
                if on_result:
                    on_result(row)  # saved immediately, so an interrupted run keeps paid results

        await asyncio.gather(*(run_one(t) for t in traces))
    return results
