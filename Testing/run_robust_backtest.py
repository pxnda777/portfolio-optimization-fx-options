#!/usr/bin/env python3
"""Robust-optimisation variant of the frozen-window out-of-sample test.

Idea (per user request): swap the optimiser for a ROBUST one.

Formulation - robust mean-variance on expected-return uncertainty
(classic robust portfolio optimisation, e.g. Goldfarb & Iyengar 2003):

    min_w   -w'mu + kappa * ||w||_2 + alpha * w'Lambda*w
    s.t.    w'1 = 1,  0 <= w <= ub

The ||w||_2 term is the exact robust counterpart of assuming the true
expected returns live in the ellipsoid
    mu in { mu_hat + xi : ||xi||_2 <= kappa }.
So kappa is the safety margin against estimation error in E[R].
kappa = 0 recovers the baseline optimiser exactly (sanity check).

Everything else is identical to Testing/run_frozen_backtest.py:
    - estimation on FIXED 2020-01-01 .. 2024-12-31,
    - out-of-sample 2025-01-01 .. 2026-10-09 (23 monthly rebalances),
    - same alpha grid, EWP / EWPu benchmarks.
fxopt/ sources are NOT modified; the optimiser is injected by patching
backtest.optimize_weights in-process.

Artifacts written to Testing/:
    summary_robust.json                  metrics per (alpha, kappa) strategy
    comparison_robust_vs_baseline.csv    robust vs kappa=0 same-alpha (long)
    error_bars_robust.csv                bootstrap 95% CIs per strategy
    robust_metrics_by_kappa.csv          compact alpha x kappa pivot (maxDD, avg, Sharpe, eff_n)
    cum_pnl_robust_alpha2.png            cumulative P&L at alpha=2 across kappa
    maxdd_vs_kappa.png                   max drawdown vs kappa, one line per alpha
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FXOPT = os.path.join(PROJECT, "fxopt")
TESTING = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FXOPT)
sys.path.insert(0, TESTING)

import backtest as bt_module  # noqa: E402
from loader import clean_vols, load_data  # noqa: E402
from run_frozen_backtest import (  # noqa: E402
    FrozenWindowBacktest, DATA_DIR, PAIRS, EST_START, EST_END,
    TEST_START, TEST_END, ALPHAS, CAPITAL, INVEST_FRACTION, UB,
    summarize_rows, bootstrap_cis,
)

KAPPAS = [0.0, 0.1, 0.3, 1.0, 3.0]
OUT_DIR = TESTING


def robust_optimize_weights(mu, Lambda, alpha, ub=0.25, kappa=0.0,
                            w0=None, maxiter=2000):
    """Box-constrained convex QP + robust norm penalty on w."""
    n = len(mu)
    mu = np.asarray(mu, dtype=float)
    Lambda = np.asarray(Lambda, dtype=float)
    if w0 is None:
        w0 = np.full(n, 1.0 / n)

    def obj(w):
        return -mu @ w + alpha * (w @ Lambda @ w) + kappa * np.linalg.norm(w, 2)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, ub)] * n
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": maxiter, "ftol": 1e-12})
    if not res.success:
        # fallback: slightly relaxed restart (same as baseline optimiser)
        res = minimize(obj, w0 + 1e-6 * np.random.default_rng(0).standard_normal(n),
                       method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": maxiter, "ftol": 1e-10})
    w = np.clip(res.x, 0.0, None)
    s = w.sum()
    if s <= 0:
        s = 1.0
    return w / s


def strategy_label(a, k):
    return f"alpha={a:g},kappa={k:g}"


def main():
    data, rf = load_data(DATA_DIR, PAIRS)
    data = clean_vols(data)

    results = {}          # kappa -> engine result dict
    for k in KAPPAS:
        bt_module.optimize_weights = (
            lambda mu, Lam, a, ub=UB, _k=k:
            robust_optimize_weights(mu, Lam, a, ub=ub, kappa=_k)
        )
        bt = FrozenWindowBacktest(
            data, rf, PAIRS, scenario="mixed",
            window_days=int(252 * 8), maturity_days=21, rebalance_days=21,
            capital=CAPITAL, invest_fraction=INVEST_FRACTION,
            alphas=ALPHAS, ub=UB,
            test_start=TEST_START, test_end=TEST_END,
            est_start=EST_START, est_end=EST_END,
        )
        res = bt.run()
        results[k] = res
        meta = res["_meta"]
        print(f"[robust] kappa={k:g} periods: {meta['dates'][0].date()} -> "
              f"{meta['dates'][-1].date()} ({len(meta['dates'])})")

    # ---- sanity: kappa=0 must reproduce the stored frozen baseline --------
    maxdiff = None
    frozen_path = os.path.join(TESTING, "summary_frozen.json")
    if os.path.exists(frozen_path):
        with open(frozen_path) as f:
            frozen_rows = json.load(f)
        frozen_map = {r["strategy"]: r for r in frozen_rows}
        base_rows = summarize_rows(results[0.0])
        maxdiff = 0.0
        for r in base_rows:
            fr = frozen_map.get(r["strategy"])
            if fr is None:
                continue
            for kk in ("avg_monthly_return_pct", "max_drawdown_pct",
                       "annualized_sharpe", "eff_num_positions"):
                maxdiff = max(maxdiff, abs(r.get(kk, 0.0) - fr.get(kk, 0.0)))
        print(f"[sanity] kappa=0 vs summary_frozen.json max metric diff: {maxdiff:.2e} "
              f"({'OK' if maxdiff < 1e-9 else 'CHECK'})")
    else:
        print("[warn] summary_frozen.json not found — kappa=0 sanity check skipped")

    # ---- summary_robust.json ----------------------------------------------
    robust_rows = []
    for k in KAPPAS:
        for a in ALPHAS:
            s = results[k].get(a)
            if s is None:
                continue
            row = {"strategy": strategy_label(a, k)}
            row.update({kk: v for kk, v in s.items() if kk != "n_periods"})
            robust_rows.append(row)
    # benchmarks (parameter-free, kappa-independent): take from kappa=0
    for r in summarize_rows(results[0.0]):
        if r["strategy"] in ("EWP", "EWPu"):
            robust_rows.append(r)
    with open(os.path.join(OUT_DIR, "summary_robust.json"), "w") as f:
        json.dump(robust_rows, f, indent=2, default=str)

    # ---- comparison vs baseline (kappa=0, same alpha) ---------------------
    comp = []
    metric_keys = [k for k in robust_rows[0].keys() if k != "strategy"]
    for k in KAPPAS:
        if k == 0.0:
            continue
        for a in ALPHAS:
            r = results[k][a]
            base = results[0.0][a]
            for mk in metric_keys:
                fv = r.get(mk, np.nan)
                bv = base.get(mk, np.nan)
                delta = ""
                if isinstance(fv, (int, float)) and isinstance(bv, (int, float)):
                    delta = fv - bv
                comp.append({"strategy": strategy_label(a, k), "alpha": a,
                             "kappa": k, "metric": mk,
                             "robust": fv, "baseline": bv, "delta": delta})
    pd.DataFrame(comp).to_csv(
        os.path.join(OUT_DIR, "comparison_robust_vs_baseline.csv"), index=False)

    # ---- error bars (bootstrap 95% CIs) per strategy ----------------------
    eb_rows = []
    for k in KAPPAS:
        meta = results[k]["_meta"]
        for a in ALPHAS:
            lab = strategy_label(a, k)
            c = bootstrap_cis(np.array(meta["returns"][a]), CAPITAL, INVEST_FRACTION)
            eb_rows.append({
                "strategy": lab, "n": len(meta["dates"]),
                "mean_mo_pct": c["mean_pct"][0], "mean_lo_pct": c["mean_pct"][1],
                "mean_hi_pct": c["mean_pct"][2],
                "sharpe": c["sharpe"][0], "sharpe_lo": c["sharpe"][1],
                "sharpe_hi": c["sharpe"][2],
                "skew": c["skew"][0], "skew_lo": c["skew"][1], "skew_hi": c["skew"][2],
                "maxDD_pct": c["maxDD_pct"][0], "maxDD_lo_pct": c["maxDD_pct"][1],
                "maxDD_hi_pct": c["maxDD_pct"][2],
            })
    pd.DataFrame(eb_rows).to_csv(os.path.join(OUT_DIR, "error_bars_robust.csv"),
                                 index=False)

    # ---- compact alpha x kappa pivot --------------------------------------
    pivot_rows = []
    for a in ALPHAS:
        row = {"alpha": a}
        for k in KAPPAS:
            key = strategy_label(a, k)
            for r in robust_rows:
                if r["strategy"] == key:
                    row[f"maxDD_k{k:g}"] = r["max_drawdown_pct"]
                    row[f"avg_k{k:g}"] = r["avg_monthly_return_pct"]
                    row[f"sharpe_k{k:g}"] = r["annualized_sharpe"]
                    row[f"effn_k{k:g}"] = r["eff_num_positions"]
        pivot_rows.append(row)
    pd.DataFrame(pivot_rows).to_csv(
        os.path.join(OUT_DIR, "robust_metrics_by_kappa.csv"), index=False)

    # ---- plots ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        idx = pd.DatetimeIndex(results[0.0]["_meta"]["dates"])
        inv = CAPITAL * INVEST_FRACTION

        # 1) cumulative P&L at alpha=2 across kappa
        plt.figure(figsize=(10, 5.5))
        for k in KAPPAS:
            cum = np.cumsum(inv * np.array(results[k]["_meta"]["returns"][2]))
            plt.plot(idx, cum, label=f"kappa={k:g}")
        plt.plot(idx, np.cumsum(inv * np.array(results[0.0]["_meta"]["ew_returns"])),
                 "--", color="gray", label="EWP")
        plt.axhline(0, color="k", lw=0.5)
        plt.title("Cumulative P&L on $10k virtual cash — robust E[R] (alpha=2)")
        plt.xlabel("monthly expiry date")
        plt.ylabel("cumulative P&L ($)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "cum_pnl_robust_alpha2.png"), dpi=110)
        plt.close()

        # 2) max drawdown vs kappa, one line per alpha
        plt.figure(figsize=(9, 6))
        for a in ALPHAS:
            dds = []
            for k in KAPPAS:
                key = strategy_label(a, k)
                for r in robust_rows:
                    if r["strategy"] == key:
                        dds.append(r["max_drawdown_pct"])
            plt.plot(KAPPAS, dds, marker="o", label=f"alpha={a:g}")
        plt.xlabel("kappa (robustness margin on E[R])")
        plt.ylabel("max drawdown (%)")
        plt.title("Max drawdown vs kappa — frozen 2020-2024 params, OOS 2025-2026")
        plt.legend(fontsize=7, ncol=2)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "maxdd_vs_kappa.png"), dpi=110)
        plt.close()
    except Exception as e:
        print(f"[warn] plotting skipped: {e}")

    # ---- console table (focus subset of alphas) ---------------------------
    print("\n=== ROBUST OPTIMISATION: maxDD % (rows alpha, cols kappa) ===")
    print("alpha\\kappa" + "".join(f"{k:>9.1f}" for k in KAPPAS))
    for a in ALPHAS:
        dds = []
        for k in KAPPAS:
            key = strategy_label(a, k)
            for r in robust_rows:
                if r["strategy"] == key:
                    dds.append(r["max_drawdown_pct"])
        print(f"{a:>6.1f}" + "".join(f"{d:>9.1f}" for d in dds))
    print("\nArtifacts written to", OUT_DIR)


if __name__ == "__main__":
    main()
