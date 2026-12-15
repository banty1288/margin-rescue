import asyncio
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

import httpx
import typer
import yaml

from marginrescue.core.fingerprint import calc_effective_cost, expired_rates, load_rates
from marginrescue.core.ingest import init_db, load_traces, parse_jsonl, save_traces
from marginrescue.core.redact import Redactor
from marginrescue.evaluators.judge import JudgeError, judge_model_name, run_judge
from marginrescue.evaluators.replay import Budget, replay_batch
from marginrescue.evaluators.stats import gate_status, wilson_upper_bound
from marginrescue.proxy.loop_monitor import find_loop
from marginrescue.reports.html_generator import write_html_report

app = typer.Typer(help="MarginRescue: test cheaper models on your own traffic before switching.")

DB = typer.Option(Path("marginrescue.db"))
RATES = typer.Option(Path("rates.example.json"))


def _fail(message: Any) -> None:
    typer.echo(f"Error: {message}", err=True)
    raise typer.Exit(1)


def _open(db: Path):
    try:
        return init_db(db)
    except ValueError as e:
        _fail(e)


def _baseline(traces, rates) -> dict[str, dict[str, Any]]:
    info: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "cost": 0.0, "models": set(), "unpriced": 0})
    for t in traces:
        b = info[t.fingerprint]
        b["count"] += 1
        b["models"].add(t.model)
        cost = calc_effective_cost(rates, t.model, t.input_tokens, t.cached_input_tokens, t.output_tokens)
        if cost is None:
            b["unpriced"] += 1
        else:
            b["cost"] += cost
    return info


def _warn_rates(traces, rates) -> None:
    models = {t.model for t in traces}
    missing = sorted(m for m in models if m not in rates.get("models", {}))
    if missing:
        typer.echo(f"WARNING: no price for {missing}; their spend is NOT counted.", err=True)
    old = expired_rates(rates, models)
    if old:
        typer.echo(f"WARNING: prices for {old} are past valid_until; update the rates file.", err=True)


@app.command()
def inspect(
    input: Path = typer.Option(..., help="JSONL trace export (see README)"),
    rates_file: Path = RATES,
    db: Path = DB,
    redact_pii: bool = typer.Option(True, help="Redact before storing"),
):
    """Import traces and show where the money goes."""
    skipped: list[str] = []
    traces = parse_jsonl(input, skipped)
    for line in skipped[:10]:
        typer.echo(f"WARNING: skipped {line}", err=True)
    if not traces:
        _fail("no usable traces in the input file")
    rates = load_rates(rates_file)
    save_traces(_open(db), traces, redact=redact_pii)
    _warn_rates(traces, rates)

    clusters = _baseline(traces, rates)
    typer.echo(f"Read {len(traces)} traces ({len(skipped)} skipped) in {len(clusters)} workflows -> {db}")
    for fp, info in sorted(clusters.items(), key=lambda x: x[1]["cost"], reverse=True):
        typer.echo(f"  {fp} | traces={info['count']} | spend=${info['cost']:.4f} | models={sorted(info['models'])}")
    loops = sum(1 for t in traces if find_loop(t.messages)[0])
    if loops:
        typer.echo(f"Loop alerts: {loops} traces repeat the same tool call and result 4+ times")


@app.command()
def replay(
    targets: str = typer.Option(..., help="Comma-separated candidate model IDs"),
    allowlist: str = typer.Option("openai", help="Providers that may receive your data"),
    rates_file: Path = RATES,
    db: Path = DB,
    max_cost_usd: float = typer.Option(5.0, help="Total for this run, all targets"),
    limit_per_cluster: int = typer.Option(400),
    redact_pii: bool = typer.Option(True),
    judge_freetext: bool = typer.Option(False, help="Grade free text with JUDGE_MODEL"),
    rules: Optional[Path] = typer.Option(None, help="YAML file of comparison rules"),
    drop_params: str = typer.Option("", help="Request settings not to send, e.g. temperature,top_p"),
    seed: int = typer.Option(7, help="Sampling seed"),
    force: bool = typer.Option(False, help="Redo requests that already have a verdict"),
):
    """Send a random sample of each workflow to a candidate model. Safe to re-run."""
    conn = _open(db)
    rates = load_rates(rates_file)
    allowed = {a.strip() for a in allowlist.split(",") if a.strip()}
    rule_set = (yaml.safe_load(rules.read_text(encoding="utf-8-sig")) or {}) if rules else {}

    traces = [t for t in load_traces(conn) if t.messages]
    if not traces:
        _fail("no stored message text (metadata_only mode, or past TRACE_TTL_HOURS). Run inspect again.")
    usable = [t for t in traces if t.output_text or t.output_tool_calls]
    if len(usable) < len(traces):
        typer.echo(f"Skipping {len(traces) - len(usable)} traces with no recorded output to compare against.")

    # Only distinct requests count as evidence.
    clusters: dict[str, dict[str, Any]] = defaultdict(dict)
    for t in sorted(usable, key=lambda t: t.trace_id):
        clusters[t.fingerprint].setdefault(t.request_hash, t)
    rng = random.Random(seed)
    sampled = []
    for fp in sorted(clusters):
        unique = list(clusters[fp].values())
        rng.shuffle(unique)
        sampled += unique[:limit_per_cluster]

    def save(row: dict[str, Any]) -> None:
        columns = ", ".join(row)
        marks = ", ".join(f":{c}" for c in row)
        conn.execute(f"INSERT OR REPLACE INTO eval_results ({columns}) VALUES ({marks})", row)
        conn.commit()

    budget = Budget(max_cost_usd)
    for target in [m.strip() for m in targets.split(",") if m.strip()]:
        done = set() if force else set(conn.execute(
            "SELECT fingerprint, request_hash FROM eval_results "
            "WHERE target_model = ? AND verdict IN ('pass', 'fail')", (target,)))
        todo = [t for t in sampled if (t.fingerprint, t.request_hash) not in done]
        try:
            rows = asyncio.run(replay_batch(
                todo, target, rates, allowed, max_cost_usd, redact_pii, judge_freetext, rule_set,
                frozenset(p.strip() for p in drop_params.split(",") if p.strip()), save, budget))
        except ValueError as e:
            _fail(e)
        counts = Counter(r["verdict"] for r in rows)
        typer.echo(f"{target}: {len(rows)} replayed, {len(sampled) - len(todo)} already done, "
                   f"{len(todo) - len(rows)} skipped (budget) | {dict(counts)}")
    typer.echo(f"Spent about ${budget.spent:.4f}")
    if budget.usage_unknown:
        typer.echo("Budget stopped replay: the provider omitted token usage, so later calls were skipped.", err=True)


@app.command()
def report(
    db: Path = DB,
    rates_file: Path = RATES,
    min_samples: int = typer.Option(385),
    min_lower_bound: float = typer.Option(0.99),
    max_false_pass: float = typer.Option(0.05, help="Highest acceptable judge false-pass bound"),
    out_json: Path = typer.Option(Path("audit_report.json")),
    out_html: Path = typer.Option(Path("audit_report.html")),
):
    """Apply the statistical gate and write the report."""
    conn = _open(db)
    rates = load_rates(rates_file)
    traces = load_traces(conn)
    _warn_rates(traces, rates)
    base = _baseline(traces, rates)
    baseline = [
        {"fingerprint": fp, "models": ", ".join(sorted(d["models"])), "count": d["count"],
         "cost": d["cost"], "unpriced_traces": d["unpriced"]}
        for fp, d in sorted(base.items(), key=lambda x: x[1]["cost"], reverse=True)
    ]
    trusted = {j for (j,) in conn.execute(
        "SELECT judge_model FROM calibration WHERE false_pass_upper <= ?", (max_false_pass,))}

    groups: dict[tuple[str, str], list] = defaultdict(list)
    for row in conn.execute(
        "SELECT fingerprint, target_model, verdict, method, judge_model, cand_cost_usd, "
        "judge_cost_usd, orig_cost_usd FROM eval_results"
    ):
        groups[(row[0], row[1])].append(row[2:])

    summary = []
    best: dict[str, float] = {}
    for (fp, target), rows in sorted(groups.items()):
        counts = Counter(r[0] for r in rows)
        passes, total = counts["pass"], counts["pass"] + counts["fail"]
        status, lb = gate_status(
            passes, total, min_lower_bound, min_samples,
            errors=counts["error"], unjudged=counts["unjudged"],
            judge_uncalibrated=any(r[1] == "judge" and r[2] not in trusted for r in rows))
        judged = [r for r in rows if r[0] in ("pass", "fail")]
        priced = [r for r in judged if r[3] is not None and r[5] is not None]
        orig, cand = sum(r[5] for r in priced), sum(r[3] for r in priced)
        savings_pct = (1 - cand / orig) if orig > 0 and len(priced) == len(judged) else None
        cluster_cost = base[fp]["cost"] if fp in base else 0.0
        savings = None if savings_pct is None else cluster_cost * savings_pct
        if status == "ELIGIBLE_FOR_CANARY" and savings and savings > best.get(fp, 0.0):
            best[fp] = savings
        summary.append({
            "fingerprint": fp, "target_model": target, "passes": passes, "total": total,
            "unjudged": counts["unjudged"], "errors": counts["error"],
            "wilson_95_lower_bound": round(lb, 4), "gate_status": status,
            "baseline_cluster_usd": round(cluster_cost, 6),
            "estimated_savings_pct": None if savings_pct is None else round(100 * savings_pct, 1),
            "estimated_savings_usd": None if savings is None else round(savings, 6),
            "eval_spend_usd": (
                None if any(r[3] is None or r[4] is None for r in rows)
                else round(sum((r[3] or 0) + (r[4] or 0) for r in rows), 6)
            ),
        })

    eligible = sum(best.values())
    diffs = conn.execute(
        "SELECT fingerprint, target_model, verdict, reason, substr(reference, 1, 600), substr(candidate, 1, 600) "
        "FROM eval_results ORDER BY verdict = 'pass', created_at DESC LIMIT 50").fetchall()
    result = {"eligible_savings_usd": round(eligible, 6), "baseline": baseline, "clusters": summary}
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_html_report(out_html, baseline, summary, diffs, eligible)
    typer.echo(json.dumps({**result, "html_report": str(out_html)}, indent=2))


@app.command("export-labels")
def export_labels(
    db: Path = DB,
    out: Path = typer.Option(Path("labels.jsonl")),
    limit: int = typer.Option(150),
):
    """Write replayed pairs for a person to mark, to measure the judge."""
    conn = _open(db)
    traces = {t.trace_id: t for t in load_traces(conn) if t.messages}
    lines = []
    rows = conn.execute(
        "SELECT trace_id, reference, candidate FROM eval_results "
        "WHERE candidate != '' AND reference != '' AND verdict != 'error' ORDER BY random()")
    for trace_id, reference, candidate in rows:
        if trace_id in traces and len(lines) < limit:
            lines.append(json.dumps({"messages": traces[trace_id].messages, "reference": reference,
                                     "candidate": candidate, "human_pass": None}, ensure_ascii=False))
    out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    typer.echo(f"Wrote {len(lines)} pairs to {out}. Set human_pass to true or false on each line.")


@app.command()
def calibrate(
    labels: Path = typer.Option(..., help="JSONL with human_pass filled in"),
    allowlist: str = typer.Option("openai"),
    rates_file: Path = RATES,
    db: Path = DB,
    max_cost_usd: float = typer.Option(5.0),
):
    """Measure how often the judge passes an answer a person rejected."""
    conn = _open(db)
    rates = load_rates(rates_file)
    allowed = {a.strip() for a in allowlist.split(",") if a.strip()}
    items = [json.loads(x) for x in labels.read_text(encoding="utf-8-sig").splitlines() if x.strip()]
    items = [i for i in items if isinstance(i.get("human_pass"), bool)]
    if not items:
        _fail("no lines have human_pass set to true or false")

    async def grade_all() -> list[tuple[bool, Optional[bool]]]:
        budget, sem, out = Budget(max_cost_usd), asyncio.Semaphore(5), []
        async with httpx.AsyncClient(timeout=120.0) as client:
            async def grade(item: dict[str, Any]) -> None:
                async with sem:
                    if budget.exhausted:
                        return
                    r = Redactor()
                    try:
                        flag, _, cost = await run_judge(
                            client, r.value(item["messages"]), r.value(item["reference"]),
                            r.value(item["candidate"]), "", rates, allowed)
                    except (JudgeError, httpx.HTTPError) as e:
                        typer.echo(f"WARNING: {e}", err=True)
                        return
                    budget.spent += cost
                    out.append((item["human_pass"], flag))
            await asyncio.gather(*(grade(i) for i in items))
        return out

    try:
        graded = asyncio.run(grade_all())
    except ValueError as e:
        _fail(e)
    bad = [flag for human, flag in graded if not human]
    good = [flag for human, flag in graded if human]
    false_pass = sum(1 for f in bad if f is True)
    false_fail = sum(1 for f in good if f is not True)
    upper = wilson_upper_bound(false_pass, len(bad))
    conn.execute("INSERT OR REPLACE INTO calibration VALUES (?, ?, ?, ?, ?, ?, ?)",
                 (judge_model_name(), len(bad), false_pass, len(good), false_fail, upper, time.time()))
    conn.commit()
    typer.echo(f"Judge {judge_model_name()} on {len(graded)} labelled pairs")
    typer.echo(f"  passed bad answers: {false_pass}/{len(bad)} (95% upper bound {upper:.1%})")
    typer.echo(f"  failed good answers: {false_fail}/{len(good)}")
    typer.echo("  The default 5% limit needs at least 73 rejected examples with no false passes.")


if __name__ == "__main__":
    app()
