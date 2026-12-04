"""Runner: paper-faithful FX option portfolio backtest.

Usage:
    python3 run_backtest.py --mode synthetic [--out-dir ...] [--scenario mixed]
    python3 run_backtest.py --mode real --data-dir path/to/csvs [--out-dir ...]

Synthetic mode first generates CSVs in the Bloomberg/Excel format, then runs
the same pipeline that will consume the user's real data.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from backtest import FxOptionBacktest
from loader import clean_vols, load_data

PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--scenario", default="mixed",
                    choices=["mixed", "calls", "calls10", "puts"])
    ap.add_argument("--alphas", default="0,2,5,10")
    ap.add_argument("--window-years", type=float, default=8.0)
    ap.add_argument("--maturity-days", type=int, default=21)
    ap.add_argument("--rebalance-days", type=int, default=21)
    ap.add_argument("--capital", type=float, default=10000.0)
    ap.add_argument("--invest-fraction", type=float, default=1.0 / 12.0)
    ap.add_argument("--ub", type=float, default=0.25)
    ap.add_argument("--test-start", default="2025-01-01")
    ap.add_argument("--test-end", default="2026-11-13")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    base = os.path.dirname(os.path.abspath(__file__))
    if args.mode == "synthetic":
        from synthetic import write_csvs
        data_dir = args.data_dir or os.path.join(base, "data", "fx_synthetic")
        write_csvs(data_dir, seed=args.seed)
    else:
        data_dir = args.data_dir
        if not data_dir:
            print("--data-dir required for --mode real", file=sys.stderr)
            sys.exit(2)
    out_dir = args.out_dir or os.path.join(base, "..", "..", "outputs", "fxopt")
    os.makedirs(out_dir, exist_ok=True)

    data, rf = load_data(data_dir, PAIRS)
    data = clean_vols(data)
    alphas = [float(x) for x in args.alphas.split(",")]

    bt = FxOptionBacktest(
        data, rf, PAIRS, scenario=args.scenario,
        window_days=int(252 * args.window_years),
        maturity_days=args.maturity_days, rebalance_days=args.rebalance_days,
        capital=args.capital, invest_fraction=args.invest_fraction,
        alphas=alphas, ub=args.ub,
        test_start=args.test_start, test_end=args.test_end,
    )
    res = bt.run()

    meta = res["_meta"]
    print(f"\n=== FX option portfolio backtest | scenario={args.scenario} | "
          f"window={args.window_years:.0f}y | ub={args.ub:.2f} | "
          f"periods={meta['dates'][0].date()} -> {meta['dates'][-1].date()} "
          f"({len(meta['dates'])} months) ===\n")

    header = ["strategy", "n", "avg_mo%", "total_ret%", "sharpe", "crra",
              "skew", "kurt", "mass-100%", "cvar5%", "maxDD%", "eff_n"]
    print("{:<10}{:>5}{:>9}{:>11}{:>8}{:>9}{:>7}{:>8}{:>10}{:>8}{:>9}{:>6}".format(*header))
    for key in alphas + ["EWP", "EWPu"]:
        s = res.get(key)
        if not s:
            continue
        name = f"alpha={key:g}" if isinstance(key, float) else key
        print("{:<10}{:>5}{:>9.2f}{:>11.1f}{:>8.2f}{:>9.3f}{:>7.2f}{:>8.2f}"
              "{:>10.1f}{:>8.2f}{:>9.1f}{:>6.1f}".format(
                  name, s["n_periods"], s["avg_monthly_return_pct"],
                  s["total_return_pct"], s["annualized_sharpe"], s["crra"],
                  s["skewness"], s["kurtosis"], s["mass_at_minus100_pct"],
                  s["cvar5_pct"], s["max_drawdown_pct"], s["eff_num_positions"]))

    # ---- artifacts --------------------------------------------------------
    dates = meta["dates"]
    labels = meta["labels"]
    alphas_list = [a for a in alphas]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        have_plots = True
    except Exception:
        have_plots = False

    inv = args.capital * args.invest_fraction

    if have_plots:
        # 1) cumulative P&L on the $10,000 virtual cash
        plt.figure(figsize=(10, 5.5))
        dt = pd.DatetimeIndex(dates)
        for a in alphas_list:
            cum = np.cumsum(inv * meta["returns"][a])
            plt.plot(dt, cum, label=f"alpha={a}")
        plt.plot(dt, np.cumsum(inv * meta["ew_returns"]), "--", color="gray",
                 label="EWP (options)")
        plt.plot(dt, np.cumsum(inv * meta["uw_returns"]), ":", color="black",
                 label="EWPu (spot)")
        plt.axhline(0, color="k", lw=0.5)
        plt.title(f"Cumulative P&L on ${args.capital:,.0f} virtual cash "
                  f"({meta['scenario']})")
        plt.xlabel("monthly expiry date")
        plt.ylabel("cumulative P&L ($)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "cum_pnl.png"), dpi=110)
        plt.close()

        # 2) monthly P&L histograms
        plt.figure(figsize=(10, 5.5))
        bins = np.linspace(-1.1, 1.5, 60)
        for a in alphas_list:
            plt.hist(meta["returns"][a], bins=bins, alpha=0.35,
                     label=f"alpha={a}", density=True)
        plt.hist(meta["ew_returns"], bins=bins, histtype="step", color="gray",
                 lw=1.8, label="EWP", density=True)
        plt.title("Monthly portfolio return distribution (1.0 = 100%)")
        plt.xlabel("monthly return")
        plt.ylabel("density")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pnl_hist.png"), dpi=110)
        plt.close()

        # 3) dependency matrix heatmap (last month)
        last_t = list(meta["lambda_samples"].keys())[-1]
        Lam = meta["lambda_samples"][last_t]
        fig, ax = plt.subplots(figsize=(9.5, 8))
        im = ax.imshow(Lam, cmap="viridis")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticklabels(labels, fontsize=7)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{Lam[i, j]:.2f}", ha="center", va="center",
                        fontsize=5.5, color="white")
        plt.colorbar(im, ax=ax, label="Lambda_ij")
        ax.set_title(f"Dependency matrix Lambda ({last_t.date()})")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "lambda_heatmap.png"), dpi=110)
        plt.close()

        # 4) weight allocation (alpha=2 as representative)
        a_show = alphas_list[1] if len(alphas_list) > 1 else alphas_list[0]
        wt = meta["weights"][a_show]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.stackplot(dt, wt.T, labels=labels)
        ax.set_title(f"Optimal weights over time (alpha={a_show})")
        ax.set_xlabel("monthly rebalance date")
        ax.set_ylabel("weight")
        ax.legend(loc="upper right", fontsize=6, ncol=2)
        ax.set_ylim(0, 1)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"weights_alpha_{a_show}.png"), dpi=110)
        plt.close()

    # persist weight paths + lambda samples + summary json
    summary_rows = []
    for key in alphas + ["EWP", "EWPu"]:
        if key not in res:
            continue
        name = f"alpha={key:g}" if isinstance(key, float) else key
        row = {"strategy": name}
        row.update({k: v for k, v in res[key].items() if k != "n_periods"})
        summary_rows.append(row)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=2, default=str)

    # save one sample Lambda per year as CSV
    lam_dir = os.path.join(out_dir, "lambda_samples")
    os.makedirs(lam_dir, exist_ok=True)
    for t, Lam in meta["lambda_samples"].items():
        pd.DataFrame(Lam, index=labels, columns=labels).to_csv(
            os.path.join(lam_dir, f"lambda_{t.date()}.csv"))

    # save weight time series
    for a in alphas_list:
        wt = meta["weights"][a]
        dfw = pd.DataFrame(wt, index=pd.DatetimeIndex(dates), columns=labels)
        dfw.to_csv(os.path.join(out_dir, f"weights_alpha_{a}.csv"))

    print(f"\nArtifacts written to {out_dir}")
    print("  summary.json, weights_alpha_*.csv, lambda_samples/lambda_*.csv")

    # HTML report (optional convenience stage; never breaks the run)
    try:
        from report_html import generate_report
        html_path = generate_report(out_dir)
        print(f"  report.html written ({os.path.basename(html_path)})")
    except Exception as e:
        print(f"[warn] html report skipped: {e}")


if __name__ == "__main__":
    main()
