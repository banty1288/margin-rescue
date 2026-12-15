from pathlib import Path

from marginrescue.core.fingerprint import calc_effective_cost, fingerprint_trace, load_rates
from marginrescue.evaluators.deterministic import evaluate_deterministic
from marginrescue.evaluators.stats import gate_status


def test_wilson_rejects_50_and_accepts_385():
    status_50, lb_50 = gate_status(50, 50)
    assert status_50 == "SAMPLE_INSUFFICIENT"
    assert lb_50 < 0.95

    status_385, lb_385 = gate_status(385, 385)
    assert status_385 == "ELIGIBLE_FOR_CANARY"
    assert lb_385 >= 0.99


def test_gate_blocks_incomplete_evidence():
    assert gate_status(385, 385, errors=1)[0] == "INCOMPLETE_ERRORS"
    assert gate_status(385, 385, unjudged=1)[0] == "UNJUDGED_OUTPUTS"
    assert gate_status(385, 385, judge_uncalibrated=True)[0] == "JUDGE_NOT_CALIBRATED"
    assert gate_status(370, 385)[0] == "FAILED_PARITY_GATE"


def test_deterministic_json_validator():
    fmt = {"type": "json_object"}
    ok, _ = evaluate_deterministic('{"a": 1, "b": "x"}', [], fmt, '{"a": 1.0, "b": "x"}', [])
    assert ok
    fail, reason = evaluate_deterministic('{"a": 1, "b": "x"}', [], fmt, '{"a": 1}', [])
    assert fail is False and "missing_keys" in reason


def test_rules_ignore_named_fields():
    rules = {"ignore": ["items.*.note"]}
    a = '{"items": [{"id": 1, "note": "a"}]}'
    b = '{"items": [{"id": 1, "note": "b"}]}'
    assert evaluate_deterministic(a, [], None, b, [], rules)[0] is True
    assert evaluate_deterministic(a, [], None, b, [])[0] is False


def test_fingerprint_ignores_dates_but_not_instructions():
    f = lambda s: fingerprint_trace([{"role": "system", "content": s}], [])
    assert f("Today is 2026-12-15. Extract JSON") == f("Today is 2026-12-16. Extract JSON")
    preamble = "x" * 500
    assert f(preamble + "extract") != f(preamble + "approve")


def test_unpriced_models_are_not_free_and_long_context_costs_more():
    rates = {"models": {"m": {"input_per_1m": 0.1, "output_per_1m": 0.5, "long_context": {
        "above_input_tokens": 100_000, "input_per_1m": 0.5, "output_per_1m": 2.5}}}}
    assert calc_effective_cost(rates, "unknown", 1, 0, 1) is None
    assert calc_effective_cost(rates, "m", 200_000, 0, 0) == 0.1


def test_published_openai_long_context_rate_is_applied():
    rates = load_rates(Path(__file__).resolve().parents[1] / "rates.example.json")
    cost = calc_effective_cost(rates, "gpt-6-luna", 272_001, 0, 100_000)
    assert cost is not None and abs(cost - 0.1294002) < 1e-12
