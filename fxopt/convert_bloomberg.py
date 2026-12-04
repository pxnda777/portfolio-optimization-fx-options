"""Convert Bloomberg Excel exports (FX1.xlsx / FX2.xlsx style) into the
fxopt real-data format expected by loader.py:

    data/fx_real/{PAIR}.csv  -> date,spot,fwd1m,atm,rr25,bf25,rr10,bf10
    data/fx_real/rf.csv      -> date,rf

Handles both export layouts seen in the project so far:
  FX1: every column i with a header label has its date column at i-1
  FX2: same rule (labels on value columns, date to the left, empty spacers)

Unit handling:
  - vols (ATM/RR/BF) and rf arrive in PERCENT -> divide by 100
  - fwd1m is approximated by covered interest parity with the USD rf:
        fwd1m = spot * exp(rf_annual * T),  T = 21/252 business years
    (Bloomberg rejected the F1M forward tickers; for 1M options this is
     within ~0.1-0.5% of the true forward and irrelevant for the
     risk-management analysis.)
  - missing RR/BF are set to 0 -> flat vol smile.

Usage:
    python3 convert_bloomberg.py --inputs FX1.xlsx FX2.xlsx \
        [--out data/fx_real] [--maturity-days 21]
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD"]
TRADING_DAYS_PER_YEAR = 252.0
VOL_COLS = ["atm", "rr25", "bf25", "rr10", "bf10"]


# --------------------------------------------------------------------------
def parse_export(path):
    """Return list of (label, series_index, value_series, date_series).

    Reads raw with header=None: row 0 holds labels on the VALUE columns,
    and the DATE for value column i sits in column i-1 (spacers have NaN
    headers). Series are returned as pandas Series indexed by parsed dates.
    """
    raw = pd.read_excel(path, header=None)
    labels = raw.iloc[0].fillna("").astype(str).tolist()
    out = []
    for i, lab in enumerate(labels):
        lab = lab.strip()
        if not lab:
            continue
        vals = pd.to_numeric(raw.iloc[1:, i], errors="coerce")
        dates = _parse_dates(raw.iloc[1:, i - 1] if i > 0 else raw.iloc[1:, i])
        s = pd.Series(vals.values, index=pd.DatetimeIndex(dates), name=lab)
        s = s[~s.index.isna()]
        s = s.sort_index()
        out.append((lab, i, s))
    return out


def _parse_dates(col):
    """Robust date parsing: handles real datetimes and epoch-ns/ms numerics."""
    d = pd.to_datetime(col, errors="coerce")
    if d.notna().any() and d.dropna().min().year > 1990:
        return d
    # numeric timestamps (e.g. ns since epoch)
    try:
        num = pd.to_numeric(col, errors="coerce").astype("float64")
        if num.notna().any():
            if num.dropna().max() > 1e15:      # nanoseconds
                return pd.to_datetime(num, unit="ns", errors="coerce")
            if num.dropna().max() > 1e11:      # microseconds
                return pd.to_datetime(num, unit="us", errors="coerce")
            if num.dropna().max() > 1e8:       # milliseconds
                return pd.to_datetime(num, unit="ms", errors="coerce")
            if num.dropna().max() > 1e4:       # excel serial
                return pd.to_datetime(num, unit="D", origin="1899-12-30",
                                      errors="coerce")
    except Exception:
        pass
    return d


# --------------------------------------------------------------------------
_FIELD_RULES = [
    (re.compile(r"^(EURUSD|USDJPY|GBPUSD|USDCHF|AUDUSD|USDCAD)\s*Curncy$", re.I),
     "spot"),
    (re.compile(r"V1M", re.I), "atm"),
    (re.compile(r"25DRR", re.I), "rr25"),
    (re.compile(r"25DBF", re.I), "bf25"),
    (re.compile(r"10DRR", re.I), "rr10"),
    (re.compile(r"10DBF", re.I), "bf10"),
    (re.compile(r"spot", re.I), "spot"),
    (re.compile(r"ATM", re.I), "atm"),
    (re.compile(r"risk-free", re.I), "rf"),
    (re.compile(r"^rf$", re.I), "rf"),
]


def classify(label):
    """Return (pair_or_None, field) for a label, or (None, None)."""
    for pat, field in _FIELD_RULES:
        m = pat.search(label)
        if m:
            if field == "rf":
                return None, "rf"
            pair = m.group(1) if m.lastindex else None
            if pair is None:
                pm = re.match(r"^(EURUSD|USDJPY|GBPUSD|USDCHF|AUDUSD|USDCAD)",
                              label, re.I)
                pair = pm.group(1).upper() if pm else None
            return (pair.upper() if pair else None), field
    return None, None


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="Bloomberg export .xlsx files")
    ap.add_argument("--out", default=None)
    ap.add_argument("--maturity-days", type=int, default=21)
    args = ap.parse_args()

    base = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out or os.path.join(base, "data", "fx_real")
    os.makedirs(out_dir, exist_ok=True)
    T = args.maturity_days / TRADING_DAYS_PER_YEAR

    # collect per-pair series dict {pair: {field: Series}}
    pairs_data = {p: {} for p in PAIRS}
    rf_series = None
    n_series = 0
    for path in args.inputs:
        for lab, idx, s in parse_export(path):
            pair, field = classify(lab)
            if pair and field:
                n_series += 1
                if field in pairs_data[pair]:
                    print(f"  [warn] duplicate {pair}.{field} from {lab} "
                          f"({path}); keeping first")
                    continue
                pairs_data[pair][field] = s
            elif field == "rf":
                if rf_series is None:
                    rf_series = s
                else:
                    print(f"  [warn] multiple rf series; keeping first")
    print(f"parsed {n_series} series from {len(args.inputs)} file(s)")

    # rf as decimal (percent -> decimal)
    if rf_series is None:
        print("  [warn] no rf series found; using 0")
        rf_series = pd.Series(0.0, index=sorted(
            set().union(*(s.index for s in
                          sum((list(pd.values()) for pd in pairs_data.values()), [])))))
    else:
        rf_series = rf_series / 100.0
    rf_series = rf_series[~rf_series.index.duplicated(keep="first")].sort_index()

    missing_any = False
    for p in PAIRS:
        d = pairs_data[p]
        missing = [f for f in ["spot", "atm"] if f not in d]
        if missing:
            print(f"  [skip] {p}: missing {missing} - cannot build CSV")
            missing_any = True
            continue
        # align on union of dates
        idx = sorted(set().union(*(d[f].index for f in d)))
        idx = pd.DatetimeIndex(idx)
        spot = d["spot"].reindex(idx).ffill()
        atm = d["atm"].reindex(idx).ffill() / 100.0      # percent -> decimal
        rf_re = rf_series.reindex(idx, method="ffill")
        rf_re = rf_re.fillna(0.0)
        fwd = spot * np.exp(rf_re * T)                    # CIP approximation
        frame = pd.DataFrame({"spot": spot, "fwd1m": fwd, "atm": atm})
        rrbf = {c: d[c].reindex(idx).ffill() / 100.0 for c in
                ["rr25", "bf25", "rr10", "bf10"] if c in d}
        # Bloomberg's standalone 25D/10D RR/BF tickers can all resolve to the
        # SAME series (seen in FX1: 4 identical columns). Such duplicates are
        # invalid -> zero them (flat smile).
        if len(rrbf) == 4:
            base = rrbf["rr25"].values
            identical = all(np.allclose(base, v.values, rtol=1e-9, atol=1e-12)
                            for v in rrbf.values())
            if identical:
                print(f"  [info] {p}: RR/BF columns are identical -> zeroing "
                      f"(flat smile)")
                rrbf = {}
        for c in ["rr25", "bf25", "rr10", "bf10"]:
            frame[c] = rrbf.get(c, pd.Series(0.0, index=idx))
        frame = frame.dropna(subset=["spot", "atm"])
        out = pd.DataFrame({
            "date": frame.index.strftime("%Y-%m-%d"),
            "spot": frame["spot"].values,
            "fwd1m": frame["fwd1m"].values,
            "atm": frame["atm"].values,
            "rr25": frame["rr25"].values,
            "bf25": frame["bf25"].values,
            "rr10": frame["rr10"].values,
            "bf10": frame["bf10"].values,
        })
        out.to_csv(os.path.join(out_dir, f"{p}.csv"), index=False)
        print(f"  wrote {p}.csv: {len(out)} rows "
              f"({out['date'].iloc[0]} -> {out['date'].iloc[-1]})")

    rfo = pd.DataFrame({"date": rf_series.index.strftime("%Y-%m-%d"),
                        "rf": rf_series.values})
    rfo.to_csv(os.path.join(out_dir, "rf.csv"), index=False)
    print(f"  wrote rf.csv: {len(rfo)} rows "
          f"({rfo['date'].iloc[0]} -> {rfo['date'].iloc[-1]})")

    if missing_any:
        sys.exit(2)


if __name__ == "__main__":
    main()
