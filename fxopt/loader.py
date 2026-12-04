"""Data loader for Bloomberg/Excel CSVs.

Expected format (one CSV per pair, date as YYYY-MM-DD, vols in decimal):

    date,spot,fwd1m,atm,rr25,bf25,rr10,bf10
    2015-01-02,1.2095,1.2112,0.0750,0.0015,0.0020,0.0040,0.0035

plus rf.csv:

    date,rf
    2015-01-02,0.0450

rf is the annualised 1M risk-free rate in decimal (used for the Sharpe ratio
and CRRA; discounting in option prices is disabled for v1).
"""

import os

import numpy as np
import pandas as pd

VOL_COLS = ["atm", "rr25", "bf25", "rr10", "bf10"]


def load_pair_csv(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    for c in ["spot", "fwd1m"] + VOL_COLS:
        if c not in df.columns:
            raise ValueError(f"Missing column {c!r} in {path}")
    return df


def load_data(data_dir, pairs):
    """Return dict pair -> DataFrame, plus rf DataFrame."""
    out = {}
    for p in pairs:
        path = os.path.join(data_dir, f"{p}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        out[p] = load_pair_csv(path)
    rf_path = os.path.join(data_dir, "rf.csv")
    rf = None
    if os.path.exists(rf_path):
        rf = pd.read_csv(rf_path)
        rf["date"] = pd.to_datetime(rf["date"])
        rf = rf.sort_values("date").set_index("date")
    return out, rf


def clean_vols(data, max_ffill=10):
    """Forward-fill missing vol quotes with a max gap in business days."""
    for p, df in data.items():
        for c in VOL_COLS:
            df[c] = df[c].ffill(limit=max_ffill)
    return data


def kday_returns(spot, k):
    """k-business-day simple returns (used for the 1-month horizon)."""
    r = spot / spot.shift(k) - 1.0
    return r.dropna()


def aligned_returns(data, pairs, k, start=None, end=None):
    """DataFrame of aligned k-day returns per pair over [start, end]."""
    cols = {}
    for p in pairs:
        r = kday_returns(data[p]["spot"], k)
        if start is not None:
            r = r[r.index >= start]
        if end is not None:
            r = r[r.index <= end]
        cols[p] = r
    return pd.DataFrame(cols).dropna()


def empirical_cdf(series, x):
    """F(x) = fraction of observations <= x."""
    series = np.asarray(series, dtype=float)
    x = np.asarray(x, dtype=float)
    return (series[None, :] <= x[:, None]).mean(axis=1)
