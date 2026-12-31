"""Self-contained HTML, with no scripts or external assets."""

from html import escape


def render(report):
    title = escape(report["symbol"]) + " vs " + escape(report["benchmark"])
    scenarios = report["scenarios"]
    periods = scenarios[0]["windows"]
    count = len(periods)
    overlap = (
        "Overlapping windows share observations. Do not compound these returns."
        if report["step"] < report["window"]
        else "Each window starts with fresh capital."
    )
    cards = "".join(
        f"""<section><b>{s["cost_bps"]:g} bps per trade</b><strong>{s["outperforming"]} / {count}</strong> windows beat the benchmark<p>Worst drawdown &nbsp; {s["worst_drawdown_pct"]:.2f}%</p></section>"""
        for s in scenarios
    )
    cols = "".join(f"<th>{s['cost_bps']:g} bps</th>" for s in scenarios)
    rows = []
    for i, w in reversed(list(enumerate(periods))):
        cells = ""
        for scenario in scenarios:
            result = scenario["windows"][i]
            excess = result["excess_return_pct"]
            cells += f"""<td>{result["net_return_pct"]:+.2f}%<small class="{"up" if excess > 0 else "down"}">{excess:+.2f} pp</small></td>"""
        rows.append(
            f"""<tr><td>{w["start"]} &ndash; {w["end"]}</td><td>{w["round_trips"]}</td><td>{w["benchmark_return_pct"]:+.2f}%</td>{cells}</tr>"""
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} | Strategy Foundry</title>
<style>
*{{box-sizing:border-box}}body{{background:#f5f6f3;color:#162a30;margin:0;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}}
main{{max-width:1100px;margin:auto;padding:5vw 4vw}}header{{font:700 13px monospace;letter-spacing:2px;border-bottom:2px solid;padding-bottom:16px}}
h1{{font-size:clamp(34px,6vw,62px);letter-spacing:-.05em;margin:28px 0 0}}p{{color:#46585c;margin:.4rem 0 1rem}}
article{{display:grid;grid-template-columns:repeat(auto-fit,minmax(215px,1fr));gap:12px;margin:30px 0}}
section{{background:#16323d;color:white;padding:20px;border-radius:10px}}section p{{color:#cde0e5;font-size:14px;margin:9px 0 0}}strong{{display:block;color:#8cede0;font-size:34px;margin-top:14px}}
div{{overflow:auto}}table{{width:100%;border-collapse:collapse;background:white;text-align:right;white-space:nowrap}}th,td{{padding:12px;border-bottom:1px solid #dce3de}}th{{background:#dfeae6}}th:first-child,td:first-child{{text-align:left}}small{{display:block}}.up{{color:#006554}}.down{{color:#984023}}tr:hover{{background:#f0f7f6}}
@media print{{div{{overflow:visible}}th,td{{padding:4px}}tr{{break-inside:avoid}}}}
</style><main><header>STRATEGY FOUNDRY &nbsp; / &nbsp; OFFLINE RESEARCH</header>
<h1>{title}</h1><p>{report["lookback"]}-session momentum &nbsp; · &nbsp; {report["window"]}-session windows &nbsp; · &nbsp; {report["step"]}-session step</p>
<article>{cards}</article><h2>Returns after costs</h2>
<p>Each cost column shows the strategy return and its difference from buy and hold in percentage points (pp). Newest window first.</p>
<div><table><thead><tr><th>Trading dates</th><th>Round trips</th><th>Benchmark</th>{cols}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>
<h2>Method</h2><p>Signals use adjusted closing prices. Orders fill at the next close. Each window starts in cash, uses earlier closes for warmup and exits at its final close. Fees apply to each entry and exit. The benchmark has no fees.</p>
<p>{overlap} This historical comparison uses one fixed rule. It does not select parameters or forecast future returns.</p></main></html>"""
