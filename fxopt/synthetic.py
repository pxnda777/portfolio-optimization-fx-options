"""Synthetic FX data generator in the exact Bloomberg/Excel CSV format.

Purpose: end-to-end smoke test of the pipeline before real data arrives.
Spot paths come from correlated Gaussian daily returns; vol surfaces (ATM/RR/BF)
follow mean-reverting processes with a few stress episodes; forwards embed a
per-pair carry. Writes data/fx_synthetic/{PAIR}.csv and rf.csv.
"""

import os

import numpy as np
import pandas as pd

PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD"]

S0 = {"EURUSD": 1.10, "USDJPY": 140.0, "GBPUSD": 1.25,
      "USDCHF": 0.90, "AUDUSD": 0.65, "USDCAD": 1.35}

ANN_VOL = {"EURUSD": 0.075, "USDJPY": 0.085, "GBPUSD": 0.085,
           "USDCHF": 0.075, "AUDUSD": 0.105, "USDCAD": 0.075}

CARRY = {"EURUSD": 0.015, "USDJPY": 0.030, "GBPUSD": 0.010,
         "USDCHF": 0.010, "AUDUSD": -0.020, "USDCAD": -0.025}  # annualised


def generate(start="2013-01-01", end="2026-11-13", seed=42,
             stress_dates=("2020-03-01", "2020-04-15")):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)

    # correlated daily return shocks (Gaussian copula; some negative correlations)
    n_p = len(PAIRS)
    corr = np.array([
        [1.00, 0.35, 0.45, -0.30, 0.40, 0.25],
        [0.35, 1.00, 0.25, -0.55, 0.30, 0.45],
        [0.45, 0.25, 1.00, -0.45, 0.35, 0.20],
        [-0.30, -0.55, -0.45, 1.00, -0.25, -0.35],
        [0.40, 0.30, 0.35, -0.25, 1.00, 0.30],
        [0.25, 0.45, 0.20, -0.35, 0.30, 1.00],
    ])
    L = np.linalg.cholesky(corr)
    z = rng.standard_normal((n, n_p)) @ L.T
    dt = 1.0 / 252.0
    rets = np.zeros((n, n_p))
    for i, p in enumerate(PAIRS):
        rets[:, i] = ANN_VOL[p] * np.sqrt(dt) * z[:, i]

    # add a couple of vol spikes / crash episodes so OTM puts sometimes pay out
    spike = (dates >= pd.Timestamp("2020-02-20")) & (dates <= pd.Timestamp("2020-04-10"))
    rets[spike] += rng.standard_normal((int(spike.sum()), n_p)) * 0.007

    spots = {}
    for i, p in enumerate(PAIRS):
        spots[p] = pd.Series(S0[p] * np.exp(np.cumsum(rets[:, i])), index=dates)

    # vol processes: mean-reverting ATM + RR/BF
    atm = pd.DataFrame(index=dates, columns=PAIRS, dtype=float)
    rr25 = pd.DataFrame(index=dates, columns=PAIRS, dtype=float)
    bf25 = pd.DataFrame(index=dates, columns=PAIRS, dtype=float)
    rr10 = pd.DataFrame(index=dates, columns=PAIRS, dtype=float)
    bf10 = pd.DataFrame(index=dates, columns=PAIRS, dtype=float)
    for i, p in enumerate(PAIRS):
        base = ANN_VOL[p]
        x = np.zeros(n)
        x[0] = base
        for t in range(1, n):
            x[t] = x[t - 1] + 0.03 * (base - x[t - 1]) + 0.004 * rng.standard_normal()
            x[t] = max(x[t], 0.02)
        x[spike] = x[spike] * 1.35
        atm[p] = x
        rr25[p] = 0.0010 + 0.0015 * rng.standard_normal(n)
        bf25[p] = 0.0008 + 0.0004 * rng.standard_normal(n)
        rr10[p] = 2.0 * rr25[p] + 0.0005 * rng.standard_normal(n)
        bf10[p] = 1.5 * bf25[p] + 0.0003 * rng.standard_normal(n)

    # forwards embed carry
    fwd1m = pd.DataFrame(index=dates, columns=PAIRS, dtype=float)
    for p in PAIRS:
        fwd1m[p] = spots[p] * np.exp(CARRY[p] / 12.0)

    return dates, spots, atm, rr25, bf25, rr10, bf10, fwd1m


def write_csvs(out_dir, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    dates, spots, atm, rr25, bf25, rr10, bf10, fwd1m = generate(seed=seed)
    for p in PAIRS:
        df = pd.DataFrame({
            "date": dates.strftime("%Y-%m-%d"),
            "spot": spots[p].values,
            "fwd1m": fwd1m[p].values,
            "atm": atm[p].values,
            "rr25": rr25[p].values,
            "bf25": bf25[p].values,
            "rr10": rr10[p].values,
            "bf10": bf10[p].values,
        })
        df.to_csv(os.path.join(out_dir, f"{p}.csv"), index=False)
    rf = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"),
                       "rf": 0.045 + 0.005 * np.sin(np.arange(len(dates)) / 100.0)})
    rf.to_csv(os.path.join(out_dir, "rf.csv"), index=False)
    return out_dir


if __name__ == "__main__":
    import sys
    write_csvs(sys.argv[1] if len(sys.argv) > 1 else "data/fx_synthetic")
    print("synthetic data written")
