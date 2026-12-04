#!/usr/bin/env python3
"""HTML report generator for FX option portfolio runs.

Reads a standard output directory produced by run_backtest.py (or the
frozen/robust Testing runners) and writes a single self-contained,
interactive HTML page:

    summary.json              -> strategy comparison table + KPI cards
    weights_alpha_*.csv       -> interactive stacked-area allocation explorer
    lambda_samples/*.csv      -> latest dependency matrix (table)
    cum_pnl.png / pnl_hist.png / lambda_heatmap.png -> embedded charts

Usage:
    python3 report_html.py --out-dir outputs_fxopt_alpha_sweep_long \\
                           --out outputs_fxopt_alpha_sweep_long/report.html
    python3 report_html.py --out-dir outputs_fxopt_real

The page is "fancy" by default: Platinum White-Gold theme (matches the deck),
responsive cards, Chart.js interactive charts via CDN, and the static PNG
charts embedded as base64 so the page still shows the core figures offline.
"""

import argparse
import base64
import json
import os
import re
import sys

# --------------------------------------------------------------------------
# palette (Platinum White-Gold, same as the presentation deck)
BLACK = "#0A0A0A"
BLUE = "#0070F3"
GOLD = "#D4AF37"
GRAY = "#8D99AE"
LIGHT = "#F5F5F5"
WHITE = "#FFFFFF"

SERIES_COLORS = [
    "#0070F3", "#D4AF37", "#0A0A0A", "#8D99AE", "#00B4D8", "#90E0EF",
    "#005FCC", "#B8972E", "#525252", "#66AFFF", "#E8C860", "#2E2E2E",
    "#003F80", "#9A7E26", "#737373", "#C2DFFF", "#404040", "#F5DC8A",
]


def _esc(s):
    """Escape text for safe embedding in HTML."""
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _fmt(v, nd=2):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "-"
    if abs(f) >= 1000:
        return f"{f:,.0f}"
    return f"{f:.{nd}f}"


def _img_data_uri(path):
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    ext = os.path.splitext(path)[1].lstrip(".").lower() or "png"
    return f"data:image/{ext};base64,{b64}"


# --------------------------------------------------------------------------
def _load_summary(out_dir, summary_name="summary.json"):
    path = os.path.join(out_dir, summary_name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _load_weights(out_dir):
    """Return {strategy_label: {dates, options, rows}} from weights_*.csv.

    Accepts both the alpha sweep naming (weights_alpha_2.0.csv -> "alpha=2")
    and model naming (weights_mean-CVaR.csv -> "mean-CVaR").
    """
    import pandas as pd

    out = {}
    for name in sorted(os.listdir(out_dir)):
        m = re.match(r"weights_alpha_([\d.]+)\.csv$", name)
        if m:
            label = f"alpha={float(m.group(1)):g}"
        else:
            m2 = re.match(r"weights_([\w\-]+)\.csv$", name)
            if not m2 or m2.group(1).lower().startswith("alpha"):
                continue
            label = m2.group(1)
        try:
            df = pd.read_csv(os.path.join(out_dir, name), index_col=0)
        except Exception:
            continue
        df.index = [str(d) for d in df.index]
        out[label] = {
            "dates": df.index.tolist(),
            "options": df.columns.tolist(),
            "rows": df.values.tolist(),
        }
    return out


def _load_lambdas(out_dir):
    """Return latest lambda matrix + date from lambda_samples/*.csv."""
    import pandas as pd

    lam_dir = os.path.join(out_dir, "lambda_samples")
    if not os.path.isdir(lam_dir):
        return None, None
    files = sorted(os.listdir(lam_dir))
    if not files:
        return None, None
    path = os.path.join(lam_dir, files[-1])
    try:
        df = pd.read_csv(path, index_col=0)
        date = os.path.splitext(os.path.basename(path))[0].replace("lambda_", "")
        return df, date
    except Exception:
        return None, None


def _metric(rows, strategy, key):
    for r in rows:
        if r.get("strategy") == strategy:
            return r.get(key)
    return None


def _best_strategy(rows, key, prefer_alpha=True):
    """Pick the strategy with the max value of key; prefers alpha= over EWP."""
    best, best_v = None, None
    for r in rows:
        s = r.get("strategy")
        v = r.get(key)
        if s is None or v is None:
            continue
        if prefer_alpha and not str(s).startswith("alpha="):
            continue
        if best_v is None or v > best_v:
            best, best_v = s, v
    return best, best_v

CSS = """
:root { --black:#0A0A0A; --blue:#0070F3; --gold:#D4AF37; --gray:#8D99AE; --light:#F5F5F5; --white:#FFFFFF; }
* { box-sizing:border-box; margin:0; padding:0; }
body { font-family:'Inter','Segoe UI',Arial,sans-serif; background:var(--white); color:var(--black); line-height:1.5; }
h1,h2,h3 { font-family:'Space Grotesk','Inter',sans-serif; letter-spacing:-0.02em; }
.hero { background:var(--black); color:var(--white); padding:3rem 2rem 2.4rem; }
.hero .kicker { color:var(--gold); font-weight:700; letter-spacing:.18em; font-size:.78rem; text-transform:uppercase; }
.hero h1 { font-size:clamp(1.7rem,4vw,2.9rem); margin:.45rem 0 .3rem; }
.hero .sub { color:#C9CDD8; max-width:46rem; }
.hero .meta { margin-top:1rem; font-size:.82rem; color:#C9CDD8; display:flex; flex-wrap:wrap; gap:.4rem 1.4rem; }
.hero .meta b { color:var(--white); }
.wrap { max-width:1180px; margin:0 auto; padding:0 1.2rem; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:1rem; margin-top:-1.6rem; padding-bottom:1.4rem; position:relative; z-index:2; }
.card { background:var(--white); border:1px solid #E5E5E5; border-radius:14px; padding:1rem 1.1rem; box-shadow:0 6px 18px rgba(10,10,10,.06); }
.kpi-label { font-size:.72rem; font-weight:700; letter-spacing:.08em; text-transform:uppercase; color:var(--gray); }
.kpi-value { font-size:1.7rem; font-weight:800; font-family:'Space Grotesk',sans-serif; margin:.15rem 0 .1rem; }
.kpi-meta { font-size:.9rem; font-weight:600; }
.kpi-note { font-size:.76rem; color:var(--gray); margin-top:.25rem; }
section { padding:1.8rem 0 .5rem; }
.section-title { font-size:1.4rem; font-weight:700; margin-bottom:.2rem; display:flex; align-items:center; gap:.6rem; }
.section-title::before { content:''; width:7px; height:26px; background:var(--gold); border-radius:4px; }
.section-sub { color:var(--gray); font-size:.9rem; margin-bottom:1rem; }
.table-scroll { overflow-x:auto; border-radius:12px; border:1px solid #E5E5E5; }
table.data-table { width:100%; border-collapse:collapse; font-size:.82rem; min-width:820px; }
.data-table th { background:var(--black); color:var(--white); padding:.55rem .6rem; text-align:right; font-weight:600; }
.data-table th:first-child { text-align:left; }
.data-table td { padding:.5rem .6rem; text-align:right; border-top:1px solid #F0F0F0; }
.data-table td:first-child { text-align:left; font-weight:600; }
.data-table tr:hover td { background:var(--light); }
.data-table .row-best-sharpe td { background:#F0F7FF; }
.data-table .row-best-dd td { background:#FFFDF5; }
.data-table .row-rep td { box-shadow:inset 3px 0 0 var(--gold); }
.chart-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:1rem; }
.chart-card canvas { max-height:260px; }
.alpha-btns { display:flex; flex-wrap:wrap; gap:.45rem; margin-bottom:.9rem; }
.alpha-btn { border:1px solid #E5E5E5; background:var(--white); color:var(--black); border-radius:999px; padding:.35rem .85rem; font-size:.82rem; font-weight:600; cursor:pointer; }
.alpha-btn.active { background:var(--black); color:var(--white); border-color:var(--black); }
.alpha-btn.active::after { content:' ●'; color:var(--gold); }
.figures { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:1rem; }
.figure-card { border:1px solid #E5E5E5; border-radius:14px; padding:.9rem; background:var(--white); }
.figure-title { font-weight:700; font-size:.95rem; margin-bottom:.5rem; }
.figure-card img { width:100%; height:auto; border-radius:8px; }
.lam-table { border-collapse:collapse; font-size:.68rem; }
.lam-table th, .lam-table td { padding:.3rem .35rem; text-align:center; border:1px solid #EEE; }
.lam-table td.lam-high { background:#D4AF37; color:#0A0A0A; font-weight:700; }
.lam-table td.lam-med { background:#FFF3C4; }
.lam-table .lam-label { font-weight:600; text-align:left; }
.alloc-grid { display:grid; grid-template-columns:1.4fr 1fr; gap:1rem; }
@media (max-width:860px){ .alloc-grid { grid-template-columns:1fr; } }
footer { margin-top:2rem; padding:1.4rem 0 2.4rem; border-top:1px solid #E5E5E5; color:var(--gray); font-size:.8rem; }
.badge-pill { display:inline-block; background:var(--light); border:1px solid #E5E5E5; border-radius:999px; padding:.15rem .7rem; font-size:.75rem; font-weight:600; margin-right:.4rem; }
"""


def _selection_html(out_dir):
    """Render a 'Model selection' card from decision.json + validation_metrics.csv (if present)."""
    dec_path = os.path.join(out_dir, "decision.json")
    if not os.path.exists(dec_path):
        return ""
    try:
        with open(dec_path) as f:
            dec = json.load(f)
    except Exception:
        return ""
    winner = _esc(dec.get("winner", "?"))
    reason = _esc(dec.get("reason", ""))
    criterion = _esc(dec.get("criterion", ""))
    decision = _esc(dec.get("decision", ""))
    jk = dec.get("jackknife", {})
    jk_note = _esc(jk.get("note", ""))
    jk_flip = _esc("flips" if jk.get("winner_flips") else "stable")

    rows = ""
    val_path = os.path.join(out_dir, "validation_metrics.csv")
    if os.path.exists(val_path):
        try:
            import pandas as pd
            vdf = pd.read_csv(val_path)
            rows += "<tr><th>Model</th><th>n</th><th>CVaR5 %</th><th>95% CI</th><th>MaxDD %</th><th>Sharpe</th></tr>"
            for _, r in vdf.iterrows():
                rows += (
                    f"<tr><td>{_esc(r['model'])}</td><td>{r['n']}</td>"
                    f"<td>{_esc(_fmt(r['cvar5_pct']))}</td>"
                    f"<td>[{_esc(_fmt(r['cvar5_lo_pct']))}, {_esc(_fmt(r['cvar5_hi_pct']))}]</td>"
                    f"<td>{_esc(_fmt(r['max_dd_pct']))}</td>"
                    f"<td>{_esc(_fmt(r['sharpe']))}</td></tr>")
            rows = "<table class='data-table'><tbody>" + rows + "</tbody></table>"
        except Exception:
            rows = ""
    return (
        "<section>"
        "<div class='section-title'>Model selection — winner: " + winner + "</div>"
        "<div class='section-sub'>" + reason + "</div>"
        "<div class='card' style='margin-bottom:.9rem'>"
        "<span class='badge-pill'>decision: " + decision + "</span>"
        "<span class='badge-pill'>criterion: " + criterion + "</span>"
        "<span class='badge-pill'>jackknife: " + jk_flip + "</span>"
        "<div style='margin-top:.4rem;font-size:.82rem;color:#8D99AE'>" + jk_note +
        " · selection used the validation window only; the test window was never used to choose the model.</div>"
        "</div>"
        + rows +
        "</section>"
    )


def _build_body(out_dir, summary_rows, weights, lam_df, lam_date, pngs, title):
    strategies = [r.get("strategy") for r in summary_rows]

    best_sharpe_s, best_sharpe_v = _best_strategy(summary_rows, "annualized_sharpe")
    best_dd_s, best_dd_v = _best_strategy(summary_rows, "max_drawdown_pct")
    a0_dd = _metric(summary_rows, "alpha=0", "max_drawdown_pct")
    ew_avg = _metric(summary_rows, "EWP", "avg_monthly_return_pct")
    ewu_avg = _metric(summary_rows, "EWPu", "avg_monthly_return_pct")

    kpis = [
        ("Best Sharpe", best_sharpe_s,
         f"{best_sharpe_v:.2f}" if best_sharpe_v is not None else "-",
         "highest annualised Sharpe among α portfolios"),
        ("Best max drawdown", best_dd_s,
         f"{best_dd_v:.1f}%" if best_dd_v is not None else "-",
         "least negative worst-case drawdown"),
        ("α=0 lottery", "alpha=0",
         f"{a0_dd:.1f}%" if a0_dd is not None else "-",
         "concentrated max-E[R] risk — the problem we fix"),
        ("EWP benchmark", "EWP",
         f"{ew_avg:.2f}%/mo" if ew_avg is not None else "-",
         f"equal-weight options · EWPu spot = {ewu_avg:.3f}%/mo"
         if ewu_avg is not None else "equal-weight options"),
    ]
    kpi_cards = "\n".join(
        f"""
        <div class="card kpi">
          <div class="kpi-label">{_esc(k)}</div>
          <div class="kpi-value">{_esc(v)}</div>
          <div class="kpi-meta">{_esc(s)}</div>
          <div class="kpi-note">{_esc(n)}</div>
        </div>"""
        for k, s, v, n in kpis
    )

    metric_meta = [
        ("avg_monthly_return_pct", "Avg mo %"),
        ("total_return_pct", "Total ret %"),
        ("annualized_sharpe", "Sharpe"),
        ("max_drawdown_pct", "MaxDD %"),
        ("crra", "CRRA(1.5)"),
        ("skewness", "Skew"),
        ("kurtosis", "Kurt"),
        ("mass_at_minus100_pct", "−100% mass"),
        ("cvar5_pct", "CVaR5 %"),
        ("vol_annual_pct", "Vol %"),
        ("eff_num_positions", "Eff pos"),
        ("hhi", "HHI"),
    ]
    header_cells = "<th>Strategy</th>" + "".join(f"<th>{_esc(h)}</th>" for _, h in metric_meta)
    body_rows = []
    for r in summary_rows:
        s = r.get("strategy")
        cls = ""
        if s == best_sharpe_s:
            cls += " row-best-sharpe"
        if s == best_dd_s:
            cls += " row-best-dd"
        if str(s) == "alpha=2":
            cls += " row-rep"
        cells = f"<td class='strategy-cell'>{_esc(s)}</td>"
        for key, _ in metric_meta:
            v = r.get(key)
            nd = 3 if key == "hhi" else (1 if key == "eff_num_positions" else 2)
            cells += f"<td>{_esc(_fmt(v, nd))}</td>"
        body_rows.append(f"<tr class='{cls.strip()}'>{cells}</tr>")
    strategy_table = (
        f"<table class='data-table'><thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )

    alphas = []
    for r in summary_rows:
        s = str(r.get("strategy"))
        if s.startswith("alpha="):
            try:
                alphas.append(float(s.split("=")[1]))
            except ValueError:
                pass
    alpha_metrics = {m: [] for m in
                     ["avg_monthly_return_pct", "max_drawdown_pct", "annualized_sharpe"]}
    for a in alphas:
        s = f"alpha={a:g}"
        for m in alpha_metrics:
            alpha_metrics[m].append(_metric(summary_rows, s, m))

    weight_keys = sorted(weights.keys(),
                         key=lambda k: (float(k.split("=")[1])
                                        if k.startswith("alpha=") else 1e18, k))
    default_alpha = "alpha=2" if "alpha=2" in weight_keys else (
        weight_keys[0] if weight_keys else None)

    lambda_html = ""
    if lam_df is not None:
        labels = [str(c) for c in lam_df.columns]
        head = "<tr><th></th>" + "".join(f"<th>{_esc(c)}</th>" for c in labels) + "</tr>"
        body = ""
        for i, c in enumerate(labels):
            row = "<tr>" + f"<td class='lam-label'>{_esc(c)}</td>"
            for j in range(len(labels)):
                try:
                    v = float(lam_df.iloc[i, j])
                except (TypeError, ValueError):
                    v = 0.0
                cell_cls = "lam-high" if v >= 1.5 else ("lam-med" if v >= 1.1 else "")
                row += f"<td class='{cell_cls}'>{v:.2f}</td>"
            body += row + "</tr>"
        lambda_html = (
            f"<div class='section-sub'>Latest dependency matrix Λ "
            f"(<code>{_esc(lam_date)}</code>) — Λ_ij = P(both pay)/P(i)P(j)</div>"
            f"<div class='table-scroll'><table class='lam-table'>{head}{body}</table></div>"
        )

    png_blocks = ""
    if pngs.get("cum_pnl"):
        png_blocks += (
            "<div class='figure-card'><div class='figure-title'>Cumulative P&L on $10k virtual cash</div>"
            f"<img src='{pngs['cum_pnl']}' alt='cumulative P&L'/></div>")
    if pngs.get("pnl_hist"):
        png_blocks += (
            "<div class='figure-card'><div class='figure-title'>Monthly portfolio return distribution</div>"
            f"<img src='{pngs['pnl_hist']}' alt='monthly return distribution'/></div>")
    if pngs.get("lambda_heatmap"):
        png_blocks += (
            "<div class='figure-card'><div class='figure-title'>Dependency matrix heatmap (last rebalance)</div>"
            f"<img src='{pngs['lambda_heatmap']}' alt='lambda heatmap'/></div>")

    return {
        "title": title,
        "source_dir": out_dir,
        "n_strategies": len(strategies),
        "kpi_cards": kpi_cards,
        "strategy_table": strategy_table,
        "selection_html": _selection_html(out_dir),
        "lambda_html": lambda_html,
        "png_blocks": png_blocks,
        "weight_keys_json": json.dumps(weight_keys),
        "default_alpha": default_alpha,
        "series_colors_json": json.dumps(SERIES_COLORS),
        "alpha_chart_json": json.dumps({
            "alphas": alphas,
            "avg": alpha_metrics["avg_monthly_return_pct"],
            "maxdd": alpha_metrics["max_drawdown_pct"],
            "sharpe": alpha_metrics["annualized_sharpe"],
        }),
        "weights_json": json.dumps(weights),
    }

JS = """
(function () {
  var D = window.REPORT;
  if (typeof Chart === 'undefined') {
    document.querySelectorAll('canvas').forEach(function (c) { c.outerHTML = '<div class="section-sub">Chart.js failed to load (offline?) — static figures below still work.</div>'; });
    return;
  }
  Chart.defaults.font.family = "'Inter','Segoe UI',Arial,sans-serif";
  Chart.defaults.color = '#525252';

  function baseOpts(extra) {
    var o = {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { grid: { display: false } }, y: { grid: { color: '#E5E5E5' } } }
    };
    Object.assign(o, extra || {});
    return o;
  }

  // 1) max drawdown vs alpha
  new Chart(document.getElementById('chartMaxdd'), {
    type: 'bar',
    data: { labels: D.alphaChart.alphas.map(function (a) { return '\\u03B1=' + a; }),
      datasets: [{ data: D.alphaChart.maxdd,
        backgroundColor: D.alphaChart.maxdd.map(function (v, i) { return i === 0 ? '#D4AF37' : '#0070F3'; }),
        borderRadius: 4 }] },
    options: baseOpts({ plugins: { legend: { display: false }, title: { display: true, text: 'Max drawdown % vs \\u03B1', font: { weight: '700', size: 13 } } },
      scales: { y: { grid: { color: '#E5E5E5' }, ticks: { callback: function (v) { return v + '%'; } } } } })
  });

  // 2) Sharpe vs alpha
  new Chart(document.getElementById('chartSharpe'), {
    type: 'bar',
    data: { labels: D.alphaChart.alphas.map(function (a) { return '\\u03B1=' + a; }),
      datasets: [{ data: D.alphaChart.sharpe, backgroundColor: '#0A0A0A', borderRadius: 4 }] },
    options: baseOpts({ plugins: { title: { display: true, text: 'Annualised Sharpe vs \\u03B1', font: { weight: '700', size: 13 } } } })
  });

  // 3) avg monthly return vs alpha
  new Chart(document.getElementById('chartAvg'), {
    type: 'line',
    data: { labels: D.alphaChart.alphas.map(function (a) { return '\\u03B1=' + a; }),
      datasets: [{ data: D.alphaChart.avg, borderColor: '#0070F3', backgroundColor: 'rgba(0,112,243,0.12)',
        fill: true, tension: 0.25, pointBackgroundColor: '#0A0A0A', borderWidth: 2 }] },
    options: baseOpts({ plugins: { title: { display: true, text: 'Avg monthly return % vs \\u03B1', font: { weight: '700', size: 13 } } } })
  });

  // 4) weights explorer
  var weightKeys = D.weightKeys;
  var currentAlpha = D.defaultAlpha || weightKeys[0];
  var chartWeights = null;
  var chartAlloc = null;
  var seriesColors = D.seriesColors;

  function allocDatasets(alphaKey) {
    var w = D.weights[alphaKey];
    if (!w) return [];
    return w.options.map(function (opt, i) {
      return { label: opt, data: w.rows.map(function (r) { return r[i]; }),
        borderWidth: 0, fill: true, backgroundColor: seriesColors[i % seriesColors.length] };
    });
  }

  function renderWeights() {
    var w = D.weights[currentAlpha];
    if (!w) { return; }
    var labels = w.dates;
    var datasets = allocDatasets(currentAlpha);
    if (chartWeights) chartWeights.destroy();
    chartWeights = new Chart(document.getElementById('chartWeights'), {
      type: 'line',
      data: { labels: labels, datasets: datasets },
      options: baseOpts({
        plugins: { legend: { display: true, position: 'bottom', labels: { boxWidth: 10, font: { size: 9 } } },
          title: { display: true, text: 'Allocation weights over time — ' + currentAlpha, font: { weight: '700', size: 13 } } },
        scales: { y: { stacked: true, max: 1, ticks: { callback: function (v) { return (v * 100) + '%'; } }, grid: { color: '#E5E5E5' } },
          x: { stacked: true, ticks: { maxTicksLimit: 8 }, grid: { display: false } } }
      })
    });
    // latest allocation (right panel)
    var last = w.rows[w.rows.length - 1];
    if (chartAlloc) chartAlloc.destroy();
    chartAlloc = new Chart(document.getElementById('chartAlloc'), {
      type: 'bar',
      data: { labels: w.options,
        datasets: [{ data: last, backgroundColor: seriesColors.slice(0, w.options.length) }] },
      options: baseOpts({
        indexAxis: 'y',
        plugins: { legend: { display: false }, title: { display: true, text: 'Latest allocation — ' + w.dates[w.dates.length - 1], font: { weight: '700', size: 12 } } },
        scales: { x: { stacked: false, max: 0.3, ticks: { callback: function (v) { return (v * 100) + '%'; } }, grid: { color: '#E5E5E5' } }, y: { grid: { display: false }, ticks: { font: { size: 8 } } } }
      })
    });
  }

  function renderButtons() {
    var holder = document.getElementById('alphaBtns');
    weightKeys.forEach(function (k) {
      var b = document.createElement('button');
      b.className = 'alpha-btn' + (k === currentAlpha ? ' active' : '');
      b.textContent = k;
      b.onclick = function () {
        currentAlpha = k;
        Array.prototype.forEach.call(holder.children, function (x) { x.classList.remove('active'); });
        b.classList.add('active');
        renderWeights();
      };
      holder.appendChild(b);
    });
  }

  renderButtons();
  renderWeights();
})();
"""


def generate_report(out_dir, out_path=None, summary_name="summary.json", title=None):
    """Build the HTML report from a standard output directory. Returns the path."""
    summary_rows = _load_summary(out_dir, summary_name)
    if summary_rows is None:
        raise FileNotFoundError(f"no {summary_name} in {out_dir}")
    weights = _load_weights(out_dir)
    lam_df, lam_date = _load_lambdas(out_dir)

    pngs = {}
    for key, name in [("cum_pnl", "cum_pnl.png"), ("pnl_hist", "pnl_hist.png"),
                      ("lambda_heatmap", "lambda_heatmap.png")]:
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            try:
                pngs[key] = _img_data_uri(p)
            except Exception:
                pngs[key] = None

    if title is None:
        title = os.path.basename(os.path.normpath(out_dir)).replace("_", " ").title()

    b = _build_body(out_dir, summary_rows, weights, lam_df, lam_date, pngs, title)

    payload = json.dumps({
        "weightKeys": json.loads(b["weight_keys_json"]),
        "defaultAlpha": b["default_alpha"],
        "seriesColors": json.loads(b["series_colors_json"]),
        "alphaChart": json.loads(b["alpha_chart_json"]),
        "weights": json.loads(b["weights_json"]),
    })

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(b['title'])} — FX Option Portfolio Report</title>
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&family=Space+Grotesk:wght@500;700&display=swap" rel="stylesheet"/>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>{CSS}</style>
</head>
<body>
<header class="hero">
  <div class="wrap">
    <div class="kicker">FX Option Portfolio · Risk-Management Study</div>
    <h1>{_esc(b['title'])}</h1>
    <div class="sub">Dependency-aware allocation with the Λ penalty (α·w′Λw) and robust optimisation — generated straight from the backtest outputs.</div>
    <div class="meta">
      <span>Source: <b>{_esc(b['source_dir'])}</b></span>
      <span>Strategies: <b>{b['n_strategies']}</b></span>
      <span>Generated: <b>{__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}</b></span>
    </div>
  </div>
</header>

<div class="wrap">
  <div class="kpi-grid">{b['kpi_cards']}</div>

  <section>
    <div class="section-title">Strategy comparison</div>
    <div class="section-sub">Rows highlighted: <span class="badge-pill">blue = best Sharpe</span><span class="badge-pill">gold edge = α=2 representative</span><span class="badge-pill">cream = best maxDD</span></div>
    <div class="table-scroll">{b['strategy_table']}</div>
  </section>

  {b['selection_html']}

  <section>
    <div class="section-title">α sweep</div>
    <div class="section-sub">How the penalty α trades return against tail risk.</div>
    <div class="chart-grid">
      <div class="card chart-card"><canvas id="chartMaxdd"></canvas></div>
      <div class="card chart-card"><canvas id="chartSharpe"></canvas></div>
      <div class="card chart-card"><canvas id="chartAvg"></canvas></div>
    </div>
  </section>

  <section>
    <div class="section-title">Optimal allocation explorer</div>
    <div class="section-sub">Pick a strategy to see its weight evolution and latest allocation.</div>
    <div id="alphaBtns" class="alpha-btns"></div>
    <div class="alloc-grid">
      <div class="card"><canvas id="chartWeights" style="height:340px"></canvas></div>
      <div class="card"><canvas id="chartAlloc" style="height:340px"></canvas></div>
    </div>
  </section>

  <section>{b['lambda_html']}</section>

  <section>
    <div class="section-title">Figures</div>
    <div class="section-sub">Static charts embedded from the run outputs.</div>
    <div class="figures">{b['png_blocks']}</div>
  </section>

  <footer>
    <div class="wrap">
      Caveats: smile is flat (RR/BF zeroed), forwards CIP-approximated, single USD rf, no transaction costs.
      Sleeve-level moments are dominated by a few jackpot months — treat point estimates as descriptive.
      Generated by <code>fxopt/report_html.py</code>.
    </div>
  </footer>
</div>
<script id="report-data" type="application/json">{payload}</script>
<script>window.REPORT = JSON.parse(document.getElementById('report-data').textContent);</script>
<script>{JS}</script>
</body>
</html>
"""
    if out_path is None:
        out_path = os.path.join(out_dir, "report.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True, help="output directory with summary.json etc.")
    ap.add_argument("--out", default=None, help="output html path (default <out-dir>/report.html)")
    ap.add_argument("--summary", default="summary.json", help="summary file name (default summary.json)")
    ap.add_argument("--title", default=None, help="optional page title")
    args = ap.parse_args()
    path = generate_report(args.out_dir, args.out, args.summary, args.title)
    print(f"report written: {path}")


if __name__ == "__main__":
    main()


