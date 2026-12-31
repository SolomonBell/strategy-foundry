"""Self-contained printable study report. No scripts or external resources."""

from html import escape


def fmt(x):
    return "—" if x is None else f"{x:,.2f}"


def table(headers, rows):
    head = "".join(f"<th>{escape(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
        for row in rows
    )
    return (
        f"<div><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )


def plot(r):
    lines = [r["curves"][key] for key in ("Benchmark", "Walk-forward")]
    lo = min(map(min, lines))
    hi = max(map(max, lines))
    span = max(0.01, hi - lo)

    def y(v):
        return 190 - 170 * (v - lo) / span

    content = ""
    for i in range(5):
        v = lo + i * span / 4
        content += f'<text x="0" y="{y(v) + 4}">${v * 10000:,.0f}</text><path d="M65 {y(v)}H780" stroke="#d6e2e0"/>'
    for series, color in zip(lines, ["#ac701c", "#00796c"]):
        points = " ".join(
            f"{65 + 715 * i / (len(series) - 1):.2f},{y(v):.2f}"
            for i, v in enumerate(series)
        )
        content += f'<polyline fill="none" stroke="{color}" stroke-width="1.5" points="{points}"/>'
    return f'<svg viewBox="0 0 780 220" role="img" aria-label="Walk-forward and benchmark growth">{content}<text x="65" y="215">{escape(r["dates"][0])}</text><text x="780" y="215" text-anchor="end">{escape(r["dates"][-1])}</text></svg>'


def render(r):
    s = r["settings"]
    a = next(x for x in r["ranking"] if x["name"] == "Walk-forward")
    d = r["diagnostics"]
    m = r["scenarios"]
    revision = r.get("revision", {})
    title = escape(revision.get("name", "Portfolio study"))
    basket = escape(", ".join(s["symbols"]))
    many = len(s["symbols"]) > 12
    universe = f"{len(s['symbols'])} assets" if many else basket
    appendix = f"<h2>Universe</h2><p>{basket}</p>" if many else ""
    mark = escape(revision.get("created", "")[:10])
    flags = escape(". ".join(d["flags"]) or "No preset deterioration flags")
    cards = "".join(
        f"<section>{k}<b>{fmt(v)}{unit}</b></section>"
        for k, v, unit in [
            ("Total return", a["total_pct"], "%"),
            ("Excess return", a["excess_pp"], " pp"),
            ("Max drawdown", a["drawdown_pct"], "%"),
            ("Sharpe", a["sharpe"], ""),
        ]
    )
    ranks = table(
        ["Rule", "Total %", "CAGR %", "Vol %", "Max DD %", "Sharpe", "Adj. p"],
        [
            [
                x["name"],
                *[
                    fmt(x[k])
                    for k in (
                        "total_pct",
                        "cagr_pct",
                        "volatility_pct",
                        "drawdown_pct",
                        "sharpe",
                    )
                ],
                "—" if x["adjusted_p"] is None else f"{x['adjusted_p']:.4f}",
            ]
            for x in r["ranking"]
        ],
    )
    windows = table(
        ["Start", "End", "Selection", "Train Sharpe", "Test Sharpe", "Net %"],
        [
            [
                f["start"],
                f["end"],
                f["name"],
                fmt(f["train_metrics"]["sharpe"]),
                fmt(f["test_metrics"]["sharpe"]),
                fmt(f["test_metrics"]["total_pct"]),
            ]
            for f in r["folds"]
        ],
    )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} · Strategy Foundry</title>
<style>
*{{box-sizing:border-box}}body{{font:15px/1.5 system-ui,sans-serif;color:#142f38;margin:auto;max-width:960px;padding:4%;font-variant-numeric:tabular-nums}}header{{border-bottom:2px solid #00796c;letter-spacing:2px;font: bold 12px monospace;padding-bottom:14px}}h1{{font-size:34px;margin:24px 0 0;overflow-wrap:anywhere}}h2{{font-size:19px;margin:24px 0 6px}}p{{color:#435963;margin:4px 0 10px;overflow-wrap:anywhere}}article{{display:flex;flex-wrap:wrap;margin:24px 0;gap:12px}}section{{flex:1;min-width:124px;background:#eff5f3;padding:12px}}b{{display:block;font-size:22px}}svg{{width:100%;font:11px sans-serif;fill:#536970}}div{{overflow:auto}}table{{font-size:12px;border-collapse:collapse;width:100%;text-align:right}}th,td{{padding:7px;border-bottom:1px solid #d3dfdc}}th{{background:#eff5f3}}th:first-child,td:first-child{{text-align:left}}aside{{padding:13px;border-left:3px solid #ac701c;background:#fcf7ed;margin:16px 0}}
@page{{size:A4;margin:14mm}}@media print{{body{{font-size:11px;padding:0}}div{{overflow:visible}}table{{font-size:10px}}td,th{{padding:4px}}tr,svg,article{{break-inside:avoid}}h2{{break-after:avoid}}.next{{break-before:page}}}}
</style><header>STRATEGY FOUNDRY &nbsp; / &nbsp; RESEARCH REPORT &nbsp; {mark}</header>
<h1>{title}</h1><p>Revision {revision.get("version", "—")} · {universe} · Benchmark {escape(s["benchmark"])} · {len(r["folds"])} test windows</p>
<article>{cards}</article><h2>Growth indexed to $10,000 after costs</h2><p>Forward tests from {escape(r["dates"][0])} through {escape(r["dates"][-1])}. The index is rebased for comparison. Liquidity uses the capital per window shown below.</p><p><span style="color:#00796c">● Walk-forward</span> &nbsp; <span style="color:#ac701c">● Benchmark</span></p>{plot(r)}
<aside>{flags}. Median training minus test Sharpe was {fmt(d["median_sharpe_drop"])}.</aside>
<h2>Resampled outcomes</h2><p>Across {m["paths"]:,} paired {m.get("horizon", 252)}-session paths, the 5th, 50th and 95th percentile returns were {", ".join(fmt(v) + "%" for v in m["return_pct"])}. Loss frequency was {fmt(m["loss_pct"])}%. These historical scenarios use {m.get("block", 21)}-session blocks and seed {m["seed"]}.</p>
<h2>Study design</h2><p>Requested {escape(s["start"])} through {escape(s["end"])}. Train for {s["train"]} sessions and test for {s["test"]}. Rebalance every {s["rebalance"]} sessions, with up to {s["holdings"]} positions. Each block resets to cash. The benchmark skips the same boundary returns. Excluded {r["unused"]} trailing sessions.</p>
<p>One-way commission {s["cost"]} bps, full spread {s["spread"]} bps, impact coefficient {s["impact"]} bps. Capital {fmt(s["capital"])} USD per block. Zero capital means flat costs only. Maximum observed order share of average daily volume {fmt(a["peak_participation_pct"])}%.</p>
<h2 class="next">Comparison across forward tests</h2>{ranks}<p>One-sided paired block bootstrap of mean daily log excess return, {d["repetitions"]} resamples, Bonferroni adjustment across {d["tests"]} rows. Repeated studies and strategy selection can still bias results.</p>
<h2>Training decisions</h2>{windows}{appendix}
<p>Simulated results use historical adjusted prices and fractional fills. Current tickers can introduce survivorship bias. Pairs assume 3% annual borrow without margin calls. Real fills, taxes and future returns may differ.</p></html>"""
