"""Value-level comparison. True = pass, False = fail, None = cannot be decided here."""
import json
from typing import Any, Optional

import jsonschema

_INVALID = object()


def _loads(text: Optional[str]) -> Any:
    try:
        return json.loads(text) if text else _INVALID
    except ValueError:
        return _INVALID


def _tool_call(tc: dict[str, Any]) -> tuple[str, Any]:
    fn = tc.get("function", tc)
    raw = fn.get("arguments")
    args = json.loads(raw or "{}") if isinstance(raw, str) else (raw or {})
    return fn.get("name", ""), args


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _diff(a: Any, b: Any, path: str, rules: dict[str, Any]) -> Optional[str]:
    """Why a and b differ, or None when they match."""
    ignored = set(rules.get("ignore") or [])
    if path in ignored:
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            child = f"{path}.{key}" if path else key
            if child in ignored:
                continue
            if key not in b:
                return f"missing_keys:{child}"
            if key not in a:
                return f"extra_keys:{child}"
            why = _diff(a[key], b[key], child, rules)
            if why:
                return why
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"length_mismatch:{path or '$'}"
        for x, y in zip(a, b):
            why = _diff(x, y, f"{path}.*" if path else "*", rules)
            if why:
                return why
        return None
    if _is_number(a) and _is_number(b):
        if abs(a - b) <= float(rules.get("numeric_tolerance") or 0):
            return None
    elif type(a) is type(b):
        if (a.strip() == b.strip()) if isinstance(a, str) else a == b:
            return None
    return f"value_mismatch:{path or '$'}"


def evaluate_deterministic(
    orig_text: Optional[str],
    orig_tools: list[dict[str, Any]],
    orig_fmt: Optional[dict[str, Any]],
    cand_text: Optional[str],
    cand_tools: list[dict[str, Any]],
    rules: Optional[dict[str, Any]] = None,
) -> tuple[Optional[bool], str]:
    rules = rules or {}
    if orig_tools or cand_tools:
        if len(orig_tools) != len(cand_tools):
            return False, f"tool_count_mismatch:{len(orig_tools)}!={len(cand_tools)}"
        for o_tc, c_tc in zip(orig_tools, cand_tools):
            try:
                (o_name, o_args), (c_name, c_args) = _tool_call(o_tc), _tool_call(c_tc)
            except ValueError:
                return False, "invalid_tool_args_json"
            if o_name != c_name:
                return False, f"tool_name_mismatch:{o_name}!={c_name}"
            why = _diff(o_args, c_args, o_name, rules)
            if why:
                return False, f"tool_arg_{why}"
        return True, "tool_call_match"

    if not cand_text or not cand_text.strip():
        return False, "empty_output"

    fmt = orig_fmt or {}
    schema = (fmt.get("json_schema") or {}).get("schema")
    orig_json = _loads(orig_text)

    if fmt.get("type") in ("json_object", "json_schema") or isinstance(orig_json, (dict, list)):
        cand_json = _loads(cand_text)
        if cand_json is _INVALID:
            return False, "invalid_json_output"
        if schema:
            try:
                jsonschema.validate(instance=cand_json, schema=schema)
            except jsonschema.ValidationError as e:
                return False, f"jsonschema_failed:{e.message[:60]}"
            except jsonschema.SchemaError:
                return None, "invalid_schema_in_trace"
        if orig_json is _INVALID:
            return None, "no_reference"
        why = _diff(orig_json, cand_json, "", rules)
        return (False, why) if why else (True, "json_parity_pass")

    if not orig_text:
        return None, "no_reference"
    if " ".join(orig_text.split()) == " ".join(cand_text.split()):
        return True, "exact_match"
    return None, "free_text_needs_judge"
