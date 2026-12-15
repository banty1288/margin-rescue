"""One test for each problem found in review."""
import asyncio
import json
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner
from conftest import reply, trace_rows, write_jsonl

from marginrescue import cli
from marginrescue.core.fingerprint import fingerprint_trace, load_rates
from marginrescue.core.ingest import init_db, load_traces, parse_jsonl, save_traces
from marginrescue.core.redact import redact_text
from marginrescue.evaluators.deterministic import evaluate_deterministic
from marginrescue.evaluators.judge import run_judge
from marginrescue.evaluators.replay import replay_batch
from marginrescue.proxy.loop_monitor import find_loop

ROOT = Path(__file__).resolve().parents[1]
RATES = ROOT / "rates.example.json"


def run(*args):
    result = CliRunner().invoke(cli.app, [str(a) for a in args])
    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    return result.output


def audit(tmp_path, n, output, replays=1, flags=()):
    db, out = tmp_path / "a.db", tmp_path / "a.json"
    data = write_jsonl(tmp_path / "in.jsonl", trace_rows(n, output))
    run("inspect", "--input", data, "--db", db, "--rates-file", RATES)
    for _ in range(replays):
        run("replay", "--targets", "gpt-6-luna", "--db", db, "--rates-file", RATES, *flags)
    run("report", "--db", db, "--rates-file", RATES, "--out-json", out, "--out-html", tmp_path / "a.html")
    return json.loads(out.read_text())


def test_unjudged_garbage_is_not_approved(upstream, tmp_path):
    upstream(lambda r: reply("I cannot help with that."))
    cluster = audit(tmp_path, 385, "Your refund was approved.")["clusters"][0]
    assert cluster["gate_status"] == "UNJUDGED_OUTPUTS" and cluster["passes"] == 0


def test_good_candidate_passes_with_savings(upstream, tmp_path):
    upstream(lambda r: reply('{"a": 1}'))
    result = audit(tmp_path, 385, '{"a": 1}')
    assert result["clusters"][0]["gate_status"] == "ELIGIBLE_FOR_CANARY"
    assert result["eligible_savings_usd"] > 0


def test_missing_provider_usage_is_not_counted_as_free(upstream, tmp_path):
    upstream(lambda r: httpx.Response(200, json={
        "choices": [{"message": {"content": '{"a": 1}'}}],
    }))
    result = audit(tmp_path, 10, '{"a": 1}')
    cluster = result["clusters"][0]
    assert cluster["estimated_savings_usd"] is None
    assert cluster["eval_spend_usd"] is None


def test_rerunning_does_not_inflate_the_sample(upstream, tmp_path):
    calls = []
    upstream(lambda r: calls.append(1) or reply('{"a": 1}'))
    cluster = audit(tmp_path, 100, '{"a": 1}', replays=4)["clusters"][0]
    assert cluster["total"] == 100 and cluster["gate_status"] == "SAMPLE_INSUFFICIENT"
    assert len(calls) == 100  # finished requests are not paid for twice


def test_judged_results_need_a_calibrated_judge(upstream, tmp_path):
    def handler(request):
        body = json.loads(request.content)
        if body["model"] != "gpt-6.2-astra":
            return reply("Refund approved.")
        material = json.loads(body["messages"][1]["content"])
        assert material["conversation"][0]["role"] == "system"  # judge sees the instructions
        return reply(json.dumps({"pass": material["candidate_answer"] != "wrong", "reason": "r"}))

    upstream(handler)
    result = audit(tmp_path, 385, "Your refund was approved.", flags=["--judge-freetext"])
    assert result["clusters"][0]["gate_status"] == "JUDGE_NOT_CALIBRATED"

    labels = write_jsonl(tmp_path / "l.jsonl", [
        {"messages": [{"role": "system", "content": "s"}], "reference": "r",
         "candidate": "wrong", "human_pass": False}] * 80)
    db, out = tmp_path / "a.db", tmp_path / "b.json"
    run("calibrate", "--labels", labels, "--db", db, "--rates-file", RATES)
    run("report", "--db", db, "--rates-file", RATES, "--out-json", out, "--out-html", tmp_path / "b.html")
    assert json.loads(out.read_text())["clusters"][0]["gate_status"] == "ELIGIBLE_FOR_CANARY"


def test_values_are_compared():
    assert evaluate_deterministic('{"total": 1450}', [], None, '{"total": 0}', [])[0] is False
    call = lambda a: [{"function": {"name": "transfer", "arguments": json.dumps(a)}}]
    original = call({"amount": 100, "to": "A"})
    for bad in [{"amount": 999999, "to": "A"}, {"amount": 100, "to": "B"},
                {"amount": 100, "to": "A", "force": True}]:
        assert evaluate_deterministic(None, original, None, None, call(bad))[0] is False
    assert evaluate_deterministic("text", [], None, None, original)[0] is False


def test_judge_string_false_is_not_a_pass(upstream):
    upstream(lambda r: reply('{"pass": "false", "reason": "wrong"}'))

    async def go():
        async with httpx.AsyncClient() as client:
            return await run_judge(client, [], "a", "b", "gpt-6-luna", load_rates(RATES), {"openai"})

    assert asyncio.run(go())[0] is None


def test_anthropic_judge_uses_supported_strict_json_schema(upstream, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("JUDGE_MODEL", "claude-sonnet-5-5")
    requests = []

    def handler(request):
        body = json.loads(request.content)
        requests.append((request.url.host, body["response_format"]))
        return reply('{"pass": true, "reason": "same"}')

    upstream(handler)

    async def go():
        async with httpx.AsyncClient() as client:
            return await run_judge(
                client, [{"role": "user", "content": "hi"}], "answer", "answer",
                "gpt-6-luna", load_rates(RATES), {"openai", "anthropic"})

    passed, _, cost = asyncio.run(go())
    assert passed is True and cost is not None
    assert requests[0][1]["type"] == "json_schema"
    assert requests[0][1]["json_schema"]["strict"] is True


def test_allowlist_controls_where_data_goes(upstream, monkeypatch, tmp_path):
    hosts = []
    upstream(lambda r: hosts.append(r.url.host) or reply("x"))
    monkeypatch.setenv("GEMINI_API_KEY", "g")
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
    traces = parse_jsonl(write_jsonl(tmp_path / "g.jsonl", trace_rows(1, "x")))
    asyncio.run(replay_batch(traces, "gemini-3.1-flash-lite", load_rates(RATES), {"google"}, 1.0))
    assert hosts == ["generativelanguage.googleapis.com"]
    with pytest.raises(ValueError, match="allowlist"):
        asyncio.run(replay_batch(traces, "gemini-3.1-flash-lite", load_rates(RATES), {"openai"}, 1.0))


def test_one_bad_request_does_not_lose_the_batch(upstream, tmp_path):
    def handler(request):
        if b"question 3" in request.content:
            raise httpx.ReadTimeout("slow", request=request)
        return reply("x")

    upstream(handler)
    traces = parse_jsonl(write_jsonl(tmp_path / "t.jsonl", trace_rows(10, "x")))
    rows = asyncio.run(replay_batch(traces, "gpt-6-luna", load_rates(RATES), {"openai"}, 1.0))
    assert sorted(r["verdict"] for r in rows) == ["error"] + ["pass"] * 9


def test_awkward_input_loads(tmp_path, monkeypatch):
    monkeypatch.delenv("STORAGE_MODE", raising=False)
    rows = trace_rows(1, '{"phone": 9876543210}', tools=[{"type": "function", "function": {
        "name": "f", "parameters": {"properties": {"n": {"maximum": 2147483647}}}}}])
    rows[0]["response"]["usage"]["prompt_tokens_details"] = None
    path = write_jsonl(tmp_path / "w.jsonl", rows)
    path.write_text(path.read_text() + "\nnot json\n")
    skipped = []
    conn = init_db(tmp_path / "w.db")
    save_traces(conn, parse_jsonl(path, skipped))
    (trace,) = load_traces(conn)
    assert len(skipped) == 1
    assert trace.tools[0]["function"]["parameters"]["properties"]["n"]["maximum"] == 2147483647
    assert "9876543210" not in trace.output_text


def test_reimporting_adds_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("STORAGE_MODE", raising=False)
    rows = trace_rows(3, "x")
    for r in rows:
        del r["id"]
    path = write_jsonl(tmp_path / "n.jsonl", rows)
    conn = init_db(tmp_path / "n.db")
    save_traces(conn, parse_jsonl(path))
    save_traces(conn, parse_jsonl(path))
    assert len(load_traces(conn)) == 3


@pytest.mark.parametrize("value", [
    "+91 98765 43210", "98765-43210", "1234-5678-9012", "234567890123",
    "4111 1111 1111 1111", "a.b@example.com", "ABCDE1234F"])
def test_redaction(value):
    assert value not in redact_text(f"value: {value}.")


def test_developer_prompts_make_separate_workflows():
    f = lambda s: fingerprint_trace([{"role": "developer", "content": s}], [])
    assert f("Extract invoices") != f("Approve loans")


def test_metadata_only_keeps_cost_report(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_MODE", "metadata_only")
    conn = init_db(tmp_path / "m.db")
    save_traces(conn, parse_jsonl(write_jsonl(tmp_path / "m.jsonl", trace_rows(5, "secret text"))))
    traces = load_traces(conn)
    assert len(traces) == 5 and traces[0].input_tokens == 800 and traces[0].messages == []


def test_ttl_erases_text_but_keeps_paid_results(upstream, tmp_path):
    upstream(lambda r: reply('{"a": 1}'))
    audit(tmp_path, 3, '{"a": 1}')
    conn = init_db(tmp_path / "a.db")
    conn.execute("UPDATE traces SET created_at = 0")
    conn.execute("UPDATE eval_results SET created_at = 0")
    conn.commit()
    conn = init_db(tmp_path / "a.db")
    assert conn.execute("SELECT COUNT(*), MAX(reference) FROM eval_results").fetchone() == (3, "")
    assert all(t.messages == [] for t in load_traces(conn))


def test_real_agent_loop_is_detected():
    messages = [{"role": "user", "content": "run query"}]
    for i in range(4):
        messages += [
            {"role": "assistant", "tool_calls": [{"id": f"call_{i}", "type": "function",
             "function": {"name": "query_sql", "arguments": '{"q":"SELEC 1"}'}}]},
            {"role": "tool", "tool_call_id": f"call_{i}", "content": f"syntax error req_abc{i}"},
        ]
    assert find_loop(messages)[0]
    assert not find_loop(messages + [{"role": "user", "content": "try again"}])[0]
