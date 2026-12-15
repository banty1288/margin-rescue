import html
from pathlib import Path
from typing import Any


def _usd(v: Any) -> str:
    return "n/a" if v is None else f"${v:,.4f}"


def write_html_report(
    out_path: Path,
    baseline: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    diffs: list[tuple],
    eligible_savings: float,
) -> None:
    e = lambda s: html.escape(str(s))
    total = sum(b["cost"] for b in baseline)
    unpriced = sum(b["unpriced_traces"] for b in baseline)
    base_html = "".join(
        f"<tr><td><code>{e(b['fingerprint'])}</code></td><td>{e(b['models'])}</td>"
        f"<td>{b['count']}</td><td>{_usd(b['cost'])}</td></tr>"
        for b in baseline
    )
    rows_html = "".join(
        f"<tr><td><code>{e(r['fingerprint'])}</code></td><td>{e(r['target_model'])}</td>"
        f"<td>{r['passes']}/{r['total']}</td><td>{r['unjudged']}</td><td>{r['errors']}</td>"
        f"<td>{r['wilson_95_lower_bound']:.4f}</td><td><b>{e(r['gate_status'])}</b></td>"
        f"<td>{_usd(r['estimated_savings_usd'])}</td><td>{_usd(r['eval_spend_usd'])}</td></tr>"
        for r in summary
    )
    diffs_html = "".join(
        f"<div class='diff'><b>{e(fp)} &rarr; {e(tm)} ({e(v).upper()}: {e(why)})</b>"
        f"<div class='cols'><pre>{e(ref)}</pre><pre>{e(cand)}</pre></div></div>"
        for fp, tm, v, why, ref, cand in diffs
        if ref or cand
    )
    warning = (
        f"<p class='warn'>{unpriced} traces use a model with no price, so their spend is not counted.</p>"
        if unpriced else ""
    )
    doc = f"""<!doctype html><html><head><meta charset='utf-8'><title>MarginRescue Audit</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem}}
table{{width:100%;border-collapse:collapse;margin-bottom:2rem}}th,td{{border:1px solid #ddd;padding:8px;text-align:left}}
.diff{{border:1px solid #ddd;padding:10px;margin-bottom:12px;border-radius:6px}}.warn{{color:#a40000}}
.head{{font-size:1.4rem}}.cols{{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
pre{{background:#f7f7f7;padding:8px;white-space:pre-wrap;margin:0}}</style></head>
<body><h1>MarginRescue Audit Report</h1>
<p class='head'>Savings available from workflows that passed: <b>{_usd(eligible_savings)}</b>
of {_usd(total)} priced spend in this trace export.</p>{warning}
<h2>1. Workflows</h2>
<table><thead><tr><th>Fingerprint</th><th>Models used</th><th>Traces</th><th>Spend</th></tr></thead>
<tbody>{base_html or '<tr><td colspan="4">No traces yet.</td></tr>'}</tbody></table>
<h2>2. Replay results (Wilson 95% lower bound)</h2>
<table><thead><tr><th>Fingerprint</th><th>Candidate</th><th>Passed</th><th>Unjudged</th><th>Errors</th>
<th>Lower bound</th><th>Gate</th><th>Est. savings</th><th>Test cost</th></tr></thead>
<tbody>{rows_html or '<tr><td colspan="9">Run replay first.</td></tr>'}</tbody></table>
<p>Savings are estimated from replayed samples and count only if the gate passes. Verdicts compare with your
current model's answer, so they measure agreement, not absolute correctness.</p>
<h2>3. Side by side (failures first)</h2>{diffs_html or '<p>Nothing to show.</p>'}
</body></html>"""
    out_path.write_text(doc, encoding="utf-8")
