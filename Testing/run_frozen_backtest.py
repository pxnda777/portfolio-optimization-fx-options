#!/usr/bin/env python3
"""Frozen-window out-of-sample test (Testing/ folder).

Design (per user request):
    - Build the statistical parameters (dependency matrix Lambda, historical
      payout expectations E[payoff]) ONCE on a FIXED estimation window
      [2020-01-01, 2024-12-31].
    - Trade out-of-sample on 2025-01-01 -> 2026-11-13 (23 monthly rebalances,
      same period as the "short window" in FX_Option_Risk_Management_Report.md).
    - Prices/strikes are always marked-to-market at the rebalance date, so
      E[R] = E[payoff]/price - 1 moves only through price (no look-ahead).
    - Same alpha grid as the report (0, 0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50)
      so the comparison vs the rolling-window short run is apples-to-apples.

Artifacts written to Testing/:
    summary_frozen.json             metrics per strategy (same schema as outputs)
    comparison_vs_rolling_short.csv frozen vs on-disk rolling short sweep (long)
    error_bars_frozen.csv           bootstrap 95% CIs on 23 months (wide bars)
    monthly_returns_frozen.csv      per-month returns, frozen (f_*) & rolling (r_*)
    weights_alpha_*.csv             frozen weight time series
    cum_pnl_frozen.png              cumulative P&L on $10k virtual cash (frozen)
    pnl_hist_compare.png            monthly-return distributions frozen vs rolling

Sanity checks:
    - n_periods == 23
    - EWP / EWPu (parameter-free) match the on-disk rolling short sweep exactly.
    - fxopt/ source files are NOT modified (this script only imports them).
"""

import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FXOPT = os.path.join(PROJECT, "fxopt")
sys.path.insert(0, FXOPT)

from backtest import FxOptionBacktest, TRADING_DAYS_PER_YEAR  # noqa: E402
from loader import aligned_returns, clean_vols, load_data  # noqa: E402
from copulas import COPULAS, pseudo_obs, select_copula  # noqa: E402
from dependency import build_lambda, make_psd  # noqa: E402
from fx_pricing import smile_nodes, price_option  # noqa: E402

PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD"]
DATA_DIR = os.path.join(FXOPT, "data", "fx_real")
ROLLING_SUMMARY = os.path.join(PROJECT, "outputs_fxopt_alpha_sweep", "summary.json")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

EST_START = "2020-01-01"
EST_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2026-11-13"
ALPHAS = [0, 0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50]
WINDOW_YEARS = 8.0  # used only for the rolling reference run
CAPITAL = 10000.0
INVEST_FRACTION = 1.0 / 12.0
UB = 0.25
BOOT_SEED = 12345
N_BOOT = 3000


class FrozenWindowBacktest(FxOptionBacktest):
    """Same engine, but Lambda / E[payoff] estimated on a FIXED window.

    Every rebalance re-uses the same [est_start, est_end] history for the
    empirical CDFs, copula fits and expected payouts; only spot/vol prices are
    read at the rebalance date t.
    """

    def __init__(self, *args, est_start=None, est_end=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.est_start = pd.Timestamp(est_start) if est_start else None
        self.est_end = pd.Timestamp(est_end) if est_end else None

    def _estimate(self, t, spot_now):
        """Copy of FxOptionBacktest._estimate with a fixed estimation window.

        Differences from the base implementation:
          - estimation returns are taken on [est_start, est_end] instead of the
            trailing `window_days` ending at t;
          - the window does not grow/shrink with t.
        Everything else (prices at t, strikes, payouts, Lambda, mu) is identical.
        """
        window_start = self.est_start
        window_end = self.est_end
        rets = aligned_returns(self.data, self.pairs, self.maturity_days,
                               start=window_start, end=window_end)
        if len(rets) < 100:
            raise RuntimeError(f"Too few window observations at {t}: {len(rets)}")

        # empirical CDF of k-day returns per pair
        cdfs = {p: np.sort(rets[p].values) for p in self.pairs}

        def cdf_at(pair, x):
            s = cdfs[pair]
            val = np.searchsorted(s, x, side="right") / len(s)
            # paper's remark: cap percentiles so Lambda entries don't diverge
            return float(np.clip(val, 1e-4, 0.9999))

        # fit copulas on aligned k-day returns (semi-parametric MLE + L2 select)
        pair_idx = {p: i for i, p in enumerate(self.pairs)}
        copulas = {}
        for i in range(len(self.pairs)):
            for j in range(i + 1, len(self.pairs)):
                pi_, pj_ = self.pairs[i], self.pairs[j]
                u, v = pseudo_obs(rets[pi_].values, rets[pj_].values)
                name, theta, dist = select_copula(u, v)
                copulas[(i, j)] = (
                    lambda uu, vv, _name=name, _theta=theta: COPULAS[_name][0](uu, vv, _theta)
                )

        # per-option strikes, u values, prices, expected payouts
        option_rows = []
        fwd = {}
        nodes = {}
        for p in self.pairs:
            dfp = self.data[p]
            s_now = dfp.loc[t, "spot"]
            f_fwd = dfp.loc[t, "fwd1m"]
            atm = dfp.loc[t, "atm"]; rr25 = dfp.loc[t, "rr25"]; bf25 = dfp.loc[t, "bf25"]
            rr10 = dfp.loc[t, "rr10"]; bf10 = dfp.loc[t, "bf10"]
            T = self.maturity_days / TRADING_DAYS_PER_YEAR
            fwd[p] = f_fwd
            nodes[p] = smile_nodes(f_fwd, T, atm, rr25, bf25, rr10, bf10)
            spot_now[p] = s_now

        rets_pairs = {p: rets[p].values for p in self.pairs}
        for spec in self.specs:
            p = spec["pair"]
            s_now = spot_now[p]
            T = self.maturity_days / TRADING_DAYS_PER_YEAR
            F = fwd[p]
            kind = spec["kind"]
            if kind == "strangle":
                kl = s_now * spec["rel_low"]
                kh = s_now * spec["rel_high"]
                ul = cdf_at(p, spec["rel_low"] - 1.0)
                uh = cdf_at(p, spec["rel_high"] - 1.0)
                u = [ul, uh]
                price = price_option(F, kl, T, nodes[p], False) + \
                        price_option(F, kh, T, nodes[p], True)
                # E[payoff] over historical k-day returns
                r = rets_pairs[p]
                exp_pay = np.mean(np.maximum(s_now * (1 + r) - kh, 0.0) +
                                  np.maximum(kl - s_now * (1 + r), 0.0))
            elif kind == "call":
                k = s_now * spec["rel"]
                u = [cdf_at(p, spec["rel"] - 1.0)]
                price = price_option(F, k, T, nodes[p], True)
                exp_pay = np.mean(np.maximum(s_now * (1 + rets_pairs[p]) - k, 0.0))
            else:  # put
                k = s_now * spec["rel"]
                u = [cdf_at(p, spec["rel"] - 1.0)]
                price = price_option(F, k, T, nodes[p], False)
                exp_pay = np.mean(np.maximum(k - s_now * (1 + rets_pairs[p]), 0.0))
            if price <= 0:
                price = 1e-12
            exp_ret = exp_pay / price - 1.0
            option_rows.append(dict(
                pair=p, kind=kind, u=u,
                payout_prob=(1.0 - u[0]) if kind == "call"
                else (u[0] if kind == "put" else 1.0 - u[1] + u[0]),
                price=price, exp_ret=exp_ret,
                strike_lo=(s_now * spec["rel_low"]) if kind == "strangle" else
                (s_now * spec["rel"]),
                strike_hi=(s_now * spec["rel_high"]) if kind == "strangle" else None,
            ))

        Lambda, p_out = build_lambda(option_rows, copulas, pair_idx)
        Lambda, eig_orig = make_psd(Lambda)
        mu = np.array([o["exp_ret"] for o in option_rows])
        prices = np.array([o["price"] for o in option_rows])
        return Lambda, mu, prices, option_rows, eig_orig


def strategy_label(key):
    if isinstance(key, str):
        return key
    return f"alpha={key:g}"


def summarize_rows(res):
    """Flatten engine results into the same row schema as run_backtest."""
    rows = []
    for key in res["_meta"]["alphas"] + ["EWP", "EWPu"]:
        s = res.get(key)
        if not s:
            continue
        row = {"strategy": strategy_label(key)}
        row.update({k: v for k, v in s.items() if k != "n_periods"})
        rows.append(row)
    return rows


def bootstrap_cis(r, capital, invfrac, n_boot=N_BOOT, seed=BOOT_SEED):
    """Bootstrap 95% CIs for mean, Sharpe, skew and max DD of monthly returns."""
    rng = np.random.default_rng(seed)
    n = len(r)
    if n == 0:
        return {}
    boot = rng.choice(np.asarray(r, float), size=(n_boot, n), replace=True)

    def _skew(x):
        sd = x.std(ddof=1)
        return float(np.mean(((x - x.mean()) / sd) ** 3)) if sd > 0 else 0.0

    def _maxdd(x):
        invest = capital * invfrac
        cum = np.cumsum(invest * x)
        nav = capital + cum
        peak = np.maximum.accumulate(nav)
        return float((nav / peak - 1.0).min())

    means = boot.mean(axis=1)
    sds = boot.std(axis=1, ddof=1)
    # Sharpe of a resample is undefined when sd ~ 0 (e.g. all -100% months).
    # Treat sd below a small floor as exactly 0 -> Sharpe 0, and cap the
    # display range at +/-50 so the (very wide) interval stays interpretable.
    with np.errstate(divide="ignore", invalid="ignore"):
        sharps = np.where(sds > 1e-10, means / sds * np.sqrt(12.0), 0.0)
    sharps = np.clip(sharps, -50.0, 50.0)
    skews = np.array([_skew(b) for b in boot])
    maxdds = np.array([_maxdd(b) for b in boot])

    def ci(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        return float(lo), float(hi)

    return {
        "mean_pct": (float(means.mean() * 100.0),) + tuple(v * 100.0 for v in ci(means)),
        "sharpe": (float(sharps.mean()),) + ci(sharps),
        "skew": (float(skews.mean()),) + ci(skews),
        "maxDD_pct": (float(maxdds.mean() * 100.0),) + tuple(v * 100.0 for v in ci(maxdds)),
    }

def main():
    data, rf = load_data(DATA_DIR, PAIRS)
    data = clean_vols(data)

    # --- frozen run -------------------------------------------------------
    bt = FrozenWindowBacktest(
        data, rf, PAIRS, scenario="mixed",
        window_days=int(252 * WINDOW_YEARS),
        maturity_days=21, rebalance_days=21,
        capital=CAPITAL, invest_fraction=INVEST_FRACTION,
        alphas=ALPHAS, ub=UB,
        test_start=TEST_START, test_end=TEST_END,
        est_start=EST_START, est_end=EST_END,
    )
    res = bt.run()
    meta = res["_meta"]
    dates = meta["dates"]
    n_periods = len(dates)
    print(f"[frozen] periods: {dates[0].date()} -> {dates[-1].date()} ({n_periods})")

    # --- rolling reference run (in-memory, sanity only) -------------------
    bt_r = FxOptionBacktest(
        data, rf, PAIRS, scenario="mixed",
        window_days=int(252 * WINDOW_YEARS),
        maturity_days=21, rebalance_days=21,
        capital=CAPITAL, invest_fraction=INVEST_FRACTION,
        alphas=ALPHAS, ub=UB,
        test_start=TEST_START, test_end=TEST_END,
    )
    res_r = bt_r.run()
    meta_r = res_r["_meta"]
    print(f"[rolling] periods: {meta_r['dates'][0].date()} -> "
          f"{meta_r['dates'][-1].date()} ({len(meta_r['dates'])})")

    # --- sanity: EWP/EWPu frozen vs rolling (must match exactly) ----------
    for k, (farr, rarr) in [
        ("EWP", (meta["ew_returns"], meta_r["ew_returns"])),
        ("EWPu", (meta["uw_returns"], meta_r["uw_returns"])),
    ]:
        same = np.allclose(np.array(farr), np.array(rarr))
        a, b = res[k], res_r[k]
        print(f"[sanity] {k}: frozen==rolling -> {same} "
              f"({a['avg_monthly_return_pct']:.3f}% vs "
              f"{b['avg_monthly_return_pct']:.3f}%)")

    # --- summary_frozen.json ----------------------------------------------
    frozen_rows = summarize_rows(res)
    with open(os.path.join(OUT_DIR, "summary_frozen.json"), "w") as f:
        json.dump(frozen_rows, f, indent=2, default=str)

    # --- comparison vs on-disk rolling short sweep ------------------------
    rolling_rows = None
    if os.path.exists(ROLLING_SUMMARY):
        with open(ROLLING_SUMMARY) as f:
            rolling_rows = json.load(f)
    else:
        print("[warn] rolling sweep summary not found — comparison_vs_rolling_short.csv skipped")
    rolling_map = {r["strategy"]: r for r in (rolling_rows or [])}
    metric_keys = [k for k in frozen_rows[0].keys() if k != "strategy"]
    comp = []
    for r in frozen_rows:
        s = r["strategy"]
        rr = rolling_map.get(s, {})
        for k in metric_keys:
            fv = r.get(k, np.nan)
            rv = rr.get(k, np.nan)
            delta = ""
            if isinstance(fv, (int, float)) and isinstance(rv, (int, float)):
                delta = fv - rv
            comp.append({"strategy": s, "metric": k,
                         "frozen": fv, "rolling_short": rv, "delta": delta})
    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(os.path.join(OUT_DIR, "comparison_vs_rolling_short.csv"),
                   index=False)

    # --- error bars (bootstrap CIs) on the frozen run ---------------------
    eb_rows = []
    for a in ALPHAS:
        lab = strategy_label(a)
        r = np.array(meta["returns"][a])
        c = bootstrap_cis(r, CAPITAL, INVEST_FRACTION)
        eb_rows.append({
            "strategy": lab, "n": n_periods,
            "mean_mo_pct": c["mean_pct"][0], "mean_lo_pct": c["mean_pct"][1],
            "mean_hi_pct": c["mean_pct"][2],
            "sharpe": c["sharpe"][0], "sharpe_lo": c["sharpe"][1], "sharpe_hi": c["sharpe"][2],
            "skew": c["skew"][0], "skew_lo": c["skew"][1], "skew_hi": c["skew"][2],
            "maxDD_pct": c["maxDD_pct"][0], "maxDD_lo_pct": c["maxDD_pct"][1],
            "maxDD_hi_pct": c["maxDD_pct"][2],
        })
    eb_df = pd.DataFrame(eb_rows)
    eb_df.to_csv(os.path.join(OUT_DIR, "error_bars_frozen.csv"), index=False)

    # --- monthly returns (frozen f_* and rolling r_*), long format --------
    idx = pd.DatetimeIndex(dates)
    mdf = pd.DataFrame(index=idx)
    for a in ALPHAS:
        mdf[f"f_{strategy_label(a)}"] = np.array(meta["returns"][a])
        mdf[f"r_{strategy_label(a)}"] = np.array(meta_r["returns"][a])
    mdf["f_EWP"] = np.array(meta["ew_returns"])
    mdf["r_EWP"] = np.array(meta_r["ew_returns"])
    mdf["f_EWPu"] = np.array(meta["uw_returns"])
    mdf["r_EWPu"] = np.array(meta_r["uw_returns"])
    mdf.index.name = "date"
    mdf.to_csv(os.path.join(OUT_DIR, "monthly_returns_frozen.csv"))

    # --- weight time series (frozen) --------------------------------------
    for a in ALPHAS:
        wt = meta["weights"][a]
        dfw = pd.DataFrame(wt, index=idx, columns=meta["labels"])
        dfw.to_csv(os.path.join(OUT_DIR, f"weights_alpha_{float(a):.1f}.csv"))

    # --- plots ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        inv = CAPITAL * INVEST_FRACTION
        # 1) cumulative P&L on the $10k virtual cash (frozen)
        plt.figure(figsize=(10, 5.5))
        for a in ALPHAS:
            cum = np.cumsum(inv * np.array(meta["returns"][a]))
            plt.plot(idx, cum, label=f"alpha={a}")
        plt.plot(idx, np.cumsum(inv * np.array(meta["ew_returns"])), "--",
                 color="gray", label="EWP (options)")
        plt.plot(idx, np.cumsum(inv * np.array(meta["uw_returns"])), ":",
                 color="black", label="EWPu (spot)")
        plt.axhline(0, color="k", lw=0.5)
        plt.title("Cumulative P&L on $10,000 virtual cash — frozen 2020-2024 params, "
                  "2025-2026 OOS")
        plt.xlabel("monthly expiry date")
        plt.ylabel("cumulative P&L ($)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "cum_pnl_frozen.png"), dpi=110)
        plt.close()

        # 2) monthly-return distributions: frozen vs rolling (wide bars view)
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        bins = np.linspace(-1.1, 1.5, 50)
        for ax, a in zip(axes.ravel(), [0, 2, 10, "EWP"]):
            rf_ = np.array(meta["returns"][a]) if a != "EWP" else np.array(meta["ew_returns"])
            rr_ = np.array(meta_r["returns"][a]) if a != "EWP" else np.array(meta_r["ew_returns"])
            ax.hist(rf_, bins=bins, alpha=0.5, label=f"frozen α={a}", density=True)
            ax.hist(rr_, bins=bins, histtype="step", lw=1.8,
                    label=f"rolling α={a}", density=True)
            ax.set_title(f"monthly return distribution — α={a}")
            ax.set_xlabel("monthly return")
            ax.set_ylabel("density")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        fig.suptitle("Frozen (2020-2024 params) vs rolling (8y) — 2025-2026 OOS, 23 months")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(OUT_DIR, "pnl_hist_compare.png"), dpi=110)
        plt.close()
    except Exception as e:  # plots are best-effort
        print(f"[warn] plotting skipped: {e}")

    # --- console table -----------------------------------------------------
    header = ["strategy", "n", "avg_mo%", "total_ret%", "sharpe", "crra",
              "skew", "kurt", "mass-100%", "cvar5%", "maxDD%", "eff_n"]
    print("\n=== FROZEN 2020-2024 -> OOS 2025-2026 ===")
    print("{:<10}{:>5}{:>9}{:>11}{:>8}{:>9}{:>7}{:>8}{:>10}{:>8}{:>9}{:>6}".format(*header))
    for r in frozen_rows:
        s = r
        print("{:<10}{:>5}{:>9.2f}{:>11.1f}{:>8.2f}{:>9.3f}{:>7.2f}{:>8.2f}"
              "{:>10.1f}{:>8.2f}{:>9.1f}{:>6.1f}".format(
                  s["strategy"], n_periods, s["avg_monthly_return_pct"],
                  s["total_return_pct"], s["annualized_sharpe"], s["crra"],
                  s["skewness"], s["kurtosis"], s["mass_at_minus100_pct"],
                  s["cvar5_pct"], s["max_drawdown_pct"], s["eff_num_positions"]))

    print(f"\nArtifacts written to {OUT_DIR}")


if __name__ == "__main__":
    main()
