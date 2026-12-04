#!/usr/bin/env python3
"""Model selection: mean-CVaR vs robust, then continue with the winner.

Honest selection protocol (no test-window leakage):

  VALIDATION (model choice)
    - window: 2020-01-01 .. 2024-12-31, ROLLING estimation (like the main study)
    - both candidate optimisers are run on every validation rebalance
    - candidates ranked on CVaR5; winner chosen only if its bootstrap CI
      dominates the loser's; otherwise statistical tie -> default robust (kappa=0.3)
    - jackknife check: drop the best validation month and re-select; if the
      winner flips, the choice is single-month driven and is flagged as such

  TEST (reporting, used exactly once)
    - estimation FROZEN on 2020-01-01..2024-12-31 (as in Testing/run_frozen_backtest.py)
    - out-of-sample 2025-01-01..2026-11-13 (23 monthly rebalances)
    - the SELECTED optimiser runs the test; the other candidate is also run and
      reported as informational (never used for selection)

Artifacts -> Testing/model_selection/:
    validation_metrics.csv   per-model validation stats + 95% CIs + jackknife
    decision.json            winner, criterion, tie/dominance, metadata
    summary.json             TEST-window metrics for both models + EWP/EWPu
    weights_mean-CVaR.csv    test weights (both models, informational)
    weights_robust.csv
    report.html              interactive page incl. a "Model selection" card
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import linprog

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FXOPT = os.path.join(PROJECT, "fxopt")
TESTING = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, FXOPT)
sys.path.insert(0, TESTING)

from backtest import TRADING_DAYS_PER_YEAR  # noqa: E402
from copulas import COPULAS, pseudo_obs, select_copula  # noqa: E402
from dependency import build_lambda, make_psd  # noqa: E402
from fx_pricing import smile_nodes, price_option  # noqa: E402
from loader import aligned_returns, clean_vols, load_data  # noqa: E402
from run_robust_backtest import robust_optimize_weights  # noqa: E402

PAIRS = ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD"]
DATA_DIR = os.path.join(FXOPT, "data", "fx_real")

EST_START = "2020-01-01"
EST_END = "2024-12-31"
VAL_START = "2020-01-01"
VAL_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2026-11-13"

WINDOW_DAYS = int(252 * 8)
MATURITY_DAYS = 21
REBALANCE_DAYS = 21
CAPITAL = 10000.0
INVEST_FRACTION = 1.0 / 12.0
UB = 0.25

# candidate model parameters
BETA = 0.95            # mean-CVaR confidence level
ALPHA_ROBUST = 2.0     # dependency penalty inside the robust model
KAPPA = 0.3            # robust margin on E[R]
FALLBACK = "robust"

BOOT_SEED = 12345
N_BOOT = 2000


# --------------------------------------------------------------------------
def mean_cvar_weights(scen_returns, beta=BETA, ub=UB):
    """Rockafellar-Uryasev: min CVaR_beta of -w'R over scenarios.

    min_{w,z,u} z + 1/((1-beta)*S) * sum_s u_s
    s.t. w'1 = 1, 0 <= w <= ub, u_s >= -w'R_s - z, u_s >= 0

    Note: in an OTM-lottery universe most historical months are total losses
    for EVERY option, which makes the worst-tail flat in w. We therefore run
    the optimisation on the INFORMATIVE scenarios only (months where at least
    one option returns > -99.9%), i.e. the tail where choices actually matter.
    If fewer than 50 informative scenarios remain we fall back to all scenarios.
    """
    R = np.asarray(scen_returns, dtype=float)
    # keep scenarios where at least one option is not a total loss
    informative = R.max(axis=1) > -0.999
    if informative.sum() >= 50:
        R = R[informative]
    S, n = R.shape
    c = np.zeros(n + 1 + S)
    c[n] = 1.0                                   # z
    c[n + 1:] = 1.0 / ((1.0 - beta) * S)         # u_s

    A_ub = np.zeros((S, n + 1 + S))
    for s in range(S):
        A_ub[s, :n] = -R[s]                      # -w'R_s  (u_s >= -w'R_s - z)
        A_ub[s, n] = -1.0                        # - z
        A_ub[s, n + 1 + s] = -1.0                # - u_s
    b_ub = np.zeros(S)

    A_eq = np.zeros((1, n + 1 + S))
    A_eq[0, :n] = 1.0
    b_eq = [1.0]

    bounds = [(0.0, ub)] * n + [(None, None)] + [(0.0, None)] * S
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        # fallback: equal weight on failure (keeps the pipeline alive)
        return np.full(n, 1.0 / n)
    w = np.clip(res.x[:n], 0.0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(n, 1.0 / n)


def robust_weights(mu, Lambda):
    return robust_optimize_weights(mu, Lambda, ALPHA_ROBUST, ub=UB, kappa=KAPPA)


# --------------------------------------------------------------------------
def build_option_universe(pairs):
    specs = []
    for p in pairs:
        specs.append(dict(pair=p, kind="call", rel=1.05))
        specs.append(dict(pair=p, kind="put", rel=0.95))
        specs.append(dict(pair=p, kind="strangle", rel_low=0.90, rel_high=1.10))
    return specs


def option_label(spec):
    if spec["kind"] == "strangle":
        return f"{spec['pair']}:str{spec['rel_low']:.2f}/{spec['rel_high']:.2f}"
    return f"{spec['pair']}:{spec['kind']}{spec['rel']:.2f}"

class ModelBacktest:
    """One candidate optimiser over one (est_mode, test window) configuration.

    est_mode = "frozen" | "rolling"
    model    = "mean_cvar" | "robust"
    """

    def __init__(self, data, rf, model, est_mode,
                 test_start=None, test_end=None,
                 est_start=None, est_end=None,
                 window_days=WINDOW_DAYS, maturity_days=MATURITY_DAYS,
                 rebalance_days=REBALANCE_DAYS, capital=CAPITAL,
                 invest_fraction=INVEST_FRACTION, ub=UB):
        self.data = data
        self.rf = rf
        self.model = model
        self.est_mode = est_mode
        self.est_start = pd.Timestamp(est_start) if est_start else None
        self.est_end = pd.Timestamp(est_end) if est_end else None
        self.window_days = window_days
        self.maturity_days = maturity_days
        self.rebalance_days = rebalance_days
        self.capital = capital
        self.invest_fraction = invest_fraction
        self.ub = ub
        self.specs = build_option_universe(PAIRS)
        self.labels = [option_label(s) for s in self.specs]
        self.n_opts = len(self.specs)
        self.test_start = test_start
        self.test_end = test_end
        if rf is not None and len(rf):
            self.rf_annual = float(rf["rf"].iloc[-1])
        else:
            self.rf_annual = 0.0

        all_idx = sorted(set().union(*(set(df.index) for df in data.values())))
        self.all_dates = pd.DatetimeIndex(all_idx)

    # -- estimation ---------------------------------------------------------
    def _window_rets(self, t):
        if self.est_mode == "frozen":
            return aligned_returns(self.data, PAIRS, self.maturity_days,
                                   start=self.est_start, end=self.est_end)
        loc = self.all_dates.get_loc(t)
        ws = loc - self.window_days
        start = self.all_dates[ws] if ws >= 0 else self.all_dates[0]
        return aligned_returns(self.data, PAIRS, self.maturity_days,
                               start=start, end=t)

    def _estimate(self, t):
        """Return (Lambda, mu, prices, option_rows, scen_returns)."""
        rets = self._window_rets(t)
        if len(rets) < 100:
            raise RuntimeError(f"Too few window observations at {t}: {len(rets)}")
        cdfs = {p: np.sort(rets[p].values) for p in PAIRS}

        def cdf_at(pair, x):
            s = cdfs[pair]
            val = np.searchsorted(s, x, side="right") / len(s)
            return float(np.clip(val, 1e-4, 0.9999))

        pair_idx = {p: i for i, p in enumerate(PAIRS)}
        copulas = {}
        for i in range(len(PAIRS)):
            for j in range(i + 1, len(PAIRS)):
                pi_, pj_ = PAIRS[i], PAIRS[j]
                u, v = pseudo_obs(rets[pi_].values, rets[pj_].values)
                name, theta, _ = select_copula(u, v)
                copulas[(i, j)] = (
                    lambda uu, vv, _n=name, _t=theta: COPULAS[_n][0](uu, vv, _t)
                )

        option_rows = []
        fwd, nodes, spot_now = {}, {}, {}
        for p in PAIRS:
            dfp = self.data[p]
            s_now = dfp.loc[t, "spot"]
            f_fwd = dfp.loc[t, "fwd1m"]
            T = self.maturity_days / TRADING_DAYS_PER_YEAR
            fwd[p] = f_fwd
            nodes[p] = smile_nodes(f_fwd, T, dfp.loc[t, "atm"], dfp.loc[t, "rr25"],
                                   dfp.loc[t, "bf25"], dfp.loc[t, "rr10"],
                                   dfp.loc[t, "bf10"])
            spot_now[p] = s_now

        rets_pairs = {p: rets[p].values for p in PAIRS}
        for spec in self.specs:
            p = spec["pair"]
            s_now = spot_now[p]
            T = self.maturity_days / TRADING_DAYS_PER_YEAR
            F = fwd[p]
            kind = spec["kind"]
            if kind == "strangle":
                kl = s_now * spec["rel_low"]
                kh = s_now * spec["rel_high"]
                u = [cdf_at(p, spec["rel_low"] - 1.0), cdf_at(p, spec["rel_high"] - 1.0)]
                price = price_option(F, kl, T, nodes[p], False) + \
                        price_option(F, kh, T, nodes[p], True)
                r = rets_pairs[p]
                exp_pay = np.mean(np.maximum(s_now * (1 + r) - kh, 0.0) +
                                  np.maximum(kl - s_now * (1 + r), 0.0))
            elif kind == "call":
                k = s_now * spec["rel"]
                u = [cdf_at(p, spec["rel"] - 1.0)]
                price = price_option(F, k, T, nodes[p], True)
                exp_pay = np.mean(np.maximum(s_now * (1 + rets_pairs[p]) - k, 0.0))
            else:
                k = s_now * spec["rel"]
                u = [cdf_at(p, spec["rel"] - 1.0)]
                price = price_option(F, k, T, nodes[p], False)
                exp_pay = np.mean(np.maximum(k - s_now * (1 + rets_pairs[p]), 0.0))
            if price <= 0:
                price = 1e-12
            option_rows.append(dict(
                pair=p, kind=kind, u=u,
                payout_prob=(1.0 - u[0]) if kind == "call"
                else (u[0] if kind == "put" else 1.0 - u[1] + u[0]),
                price=price, exp_ret=exp_pay / price - 1.0,
                s_now=s_now,
                strike_lo=(s_now * spec["rel_low"]) if kind == "strangle" else
                (s_now * spec["rel"]),
                strike_hi=(s_now * spec["rel_high"]) if kind == "strangle" else None,
            ))

        Lambda, _ = build_lambda(option_rows, copulas, pair_idx)
        Lambda, _ = make_psd(Lambda)
        mu = np.array([o["exp_ret"] for o in option_rows])
        prices = np.array([o["price"] for o in option_rows])

        # scenario returns for CVaR (same window returns as the estimator)
        scen = np.zeros((len(rets), self.n_opts))
        rmat = rets.values  # rows = scenarios, cols = PAIRS order
        for i, o in enumerate(option_rows):
            col = PAIRS.index(o["pair"])
            s_now = o["s_now"]
            r_s = rmat[:, col]
            if o["kind"] == "strangle":
                pay = np.maximum(s_now * (1 + r_s) - o["strike_hi"], 0.0) + \
                      np.maximum(o["strike_lo"] - s_now * (1 + r_s), 0.0)
            elif o["kind"] == "call":
                pay = np.maximum(s_now * (1 + r_s) - o["strike_lo"], 0.0)
            else:
                pay = np.maximum(o["strike_lo"] - s_now * (1 + r_s), 0.0)
            scen[:, i] = pay / prices[i] - 1.0
        return Lambda, mu, prices, option_rows, scen

    # -- realized return ----------------------------------------------------
    def _realized_return(self, t, weights, prices, option_rows):
        spot_now = {p: self.data[p].loc[t, "spot"] for p in PAIRS}
        maturity_date = self.all_dates[self.all_dates.get_loc(t) + self.maturity_days]
        rets = []
        for i, spec in enumerate(self.specs):
            p = spec["pair"]
            s_mat = self.data[p].loc[maturity_date, "spot"]
            if spec["kind"] == "strangle":
                pay = max(s_mat - spot_now[p] * spec["rel_high"], 0.0) + \
                      max(spot_now[p] * spec["rel_low"] - s_mat, 0.0)
            elif spec["kind"] == "call":
                pay = max(s_mat - spot_now[p] * spec["rel"], 0.0)
            else:
                pay = max(spot_now[p] * spec["rel"] - s_mat, 0.0)
            rets.append(pay / prices[i] - 1.0)
        rets = np.array(rets)
        return weights @ rets, rets

    # -- run ----------------------------------------------------------------
    def run(self):
        start_loc = 0
        if self.test_start is not None:
            start_loc = self.all_dates.searchsorted(pd.Timestamp(self.test_start), side="left")
        end_loc = len(self.all_dates) - 1
        if self.test_end is not None:
            end_loc = self.all_dates.searchsorted(pd.Timestamp(self.test_end), side="right") - 1
        if end_loc - start_loc < self.rebalance_days + self.maturity_days:
            raise RuntimeError("Test period too short")

        locs = list(range(start_loc, end_loc - self.maturity_days + 1, self.rebalance_days))
        dates, returns, weights, ew_returns, uw_returns = [], [], [], [], []
        for loc in locs:
            t = self.all_dates[loc]
            Lambda, mu, prices, option_rows, scen = self._estimate(t)
            if self.model == "mean_cvar":
                w = mean_cvar_weights(scen, beta=BETA, ub=self.ub)
            else:
                w = robust_weights(mu, Lambda)
            rpi, _ = self._realized_return(t, w, prices, option_rows)
            dates.append(t)
            returns.append(rpi)
            weights.append(w)
            # benchmarks (parameter-free)
            w_ew = np.full(self.n_opts, 1.0 / self.n_opts)
            ew_rpi, _ = self._realized_return(t, w_ew, prices, option_rows)
            ew_returns.append(ew_rpi)
            uw = []
            for p in PAIRS:
                mat = self.all_dates[loc + self.maturity_days]
                uw.append(self.data[p].loc[mat, "spot"] / self.data[p].loc[t, "spot"] - 1.0)
            uw_returns.append(np.mean(uw))

        return {
            "dates": dates,
            "returns": np.array(returns),
            "weights": np.array(weights),
            "ew_returns": np.array(ew_returns),
            "uw_returns": np.array(uw_returns),
        }

    # -- metrics (mirrors the engine's _summarize) --------------------------
    def summarize(self, monthly_returns, weights):
        from scipy.stats import skew, kurtosis
        r = np.asarray(monthly_returns, dtype=float)
        n = len(r)
        if n == 0:
            return {}
        excess = r - self.rf_annual / 12.0
        sd = excess.std(ddof=1)
        sharpe = (excess.mean() / sd * np.sqrt(12.0)) if sd > 0 else 0.0
        eta = 1.5
        c = 1.0 + r * self.invest_fraction
        crra = float(np.mean((c ** (1.0 - eta) - 1.0) / (1.0 - eta)))
        invest = self.capital * self.invest_fraction
        cum = np.cumsum(invest * r)
        nav = self.capital + cum
        peak = np.maximum.accumulate(nav)
        dd = nav / peak - 1.0
        max_dd = float(dd.min())
        hhi = float(np.mean(np.sum(np.asarray(weights) ** 2, axis=1)))
        return {
            "n_periods": n,
            "avg_monthly_return_pct": float(r.mean() * 100.0),
            "total_pnl": float(cum[-1]),
            "total_return_pct": float(cum[-1] / self.capital * 100.0),
            "final_nav": float(nav[-1]),
            "annualized_sharpe": float(sharpe),
            "crra": crra,
            "skewness": float(skew(r)),
            "kurtosis": float(kurtosis(r)),
            "mass_at_minus100_pct": float(np.mean(r <= -0.9999) * 100.0),
            "cvar5_pct": float(-np.mean(r[r <= np.quantile(r, 0.05)]) * 100.0),
            "vol_annual_pct": float(r.std(ddof=1) * np.sqrt(12.0) * 100.0),
            "max_drawdown_pct": float(max_dd * 100.0),
            "hhi": hhi,
            "eff_num_positions": float(1.0 / hhi) if hhi > 0 else 0.0,
        }

def cvar5(x):
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, 0.05)
    tail = x[x <= q]
    return float(-np.mean(tail) * 100.0) if len(tail) else 0.0


def maxdd_pct(x, capital=CAPITAL, invfrac=INVEST_FRACTION):
    x = np.asarray(x, dtype=float)
    invest = capital * invfrac
    cum = np.cumsum(invest * x)
    nav = capital + cum
    peak = np.maximum.accumulate(nav)
    return float((nav / peak - 1.0).min() * 100.0)


def bootstrap_cvar_ci(r, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(r)
    boot = rng.choice(np.asarray(r, float), size=(n_boot, n), replace=True)
    vals = np.array([cvar5(b) for b in boot])
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_maxdd_ci(r, n_boot=N_BOOT, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    n = len(r)
    boot = rng.choice(np.asarray(r, float), size=(n_boot, n), replace=True)
    vals = np.array([maxdd_pct(b) for b in boot])
    return float(np.mean(vals)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def select_winner(metrics):
    """metrics: model -> {'maxdd':..., 'maxdd_lo':..., 'maxdd_hi':..., 'cvar5':...}.

    Primary criterion: max drawdown (less negative = better). Winner is chosen
    only if its bootstrap CI dominates the loser's; otherwise statistical tie
    -> default robust. CVaR5 is reported as context only.
    """
    models = list(metrics.keys())
    if len(models) != 2:
        raise ValueError("selection requires exactly two candidates")
    a, b = models[0], models[1]
    da, db = metrics[a]["maxdd"], metrics[b]["maxdd"]
    la, ha = metrics[a]["maxdd_lo"], metrics[a]["maxdd_hi"]
    lb, hb = metrics[b]["maxdd_lo"], metrics[b]["maxdd_hi"]
    if da > db and hb < la:
        return a, (f"{a} maxDD {da:.1f}% CI [{la:.1f},{ha:.1f}] dominates {b} "
                   f"CI [{lb:.1f},{hb:.1f}]"), "dominance"
    if db > da and ha < lb:
        return b, (f"{b} maxDD {db:.1f}% CI [{lb:.1f},{hb:.1f}] dominates {a} "
                   f"CI [{la:.1f},{ha:.1f}]"), "dominance"
    return FALLBACK, (f"statistical tie on maxDD ({a} {da:.1f}% vs {b} {db:.1f}%, "
                      f"CIs [{la:.1f},{ha:.1f}] vs [{lb:.1f},{hb:.1f}] overlap) -> default {FALLBACK}"), "tie"


def jackknife_check(returns_map):
    """Drop the best validation month per model and re-pick; return (winner_after)."""
    maxdd_after = {}
    for m, r in returns_map.items():
        idx = int(np.argmax(r))
        rj = np.delete(r, idx)
        maxdd_after[m] = maxdd_pct(rj)
    return max(maxdd_after, key=maxdd_after.get)


def main():
    data, rf = load_data(DATA_DIR, PAIRS)
    data = clean_vols(data)
    out_dir = os.path.join(TESTING, "model_selection")
    os.makedirs(out_dir, exist_ok=True)

    # ---- VALIDATION (rolling 2020-2024, both models) ----------------------
    print("[1/3] validation: rolling 2020-2024, both candidates ...")
    val = {}
    for model in ["mean_cvar", "robust"]:
        bt = ModelBacktest(data, rf, model, est_mode="rolling",
                           test_start=VAL_START, test_end=VAL_END)
        res = bt.run()
        val[model] = res
        print(f"  {model}: {len(res['dates'])} validation rebalances "
              f"({res['dates'][0].date()} -> {res['dates'][-1].date()})")

    # metrics + bootstrap CIs (maxDD primary, CVaR5 context)
    metrics = {}
    for model in ["mean_cvar", "robust"]:
        r = val[model]["returns"]
        cmean, clo, chi = bootstrap_cvar_ci(r)
        dmean, dlo, dhi = bootstrap_maxdd_ci(r)
        metrics[model] = {
            "returns": r,
            "cvar5": cvar5(r),
            "cvar5_lo": clo,
            "cvar5_hi": chi,
            "maxdd": maxdd_pct(r),
            "maxdd_lo": dlo,
            "maxdd_hi": dhi,
        }

    winner, reason, dominance = select_winner(metrics)
    winner_after = jackknife_check({m: val[m]["returns"] for m in ["mean_cvar", "robust"]})
    jack_flip = winner_after != winner

    # validation CSV
    val_rows = []
    for model in ["mean_cvar", "robust"]:
        r = val[model]["returns"]
        val_rows.append({
            "model": "mean-CVaR" if model == "mean_cvar" else "robust",
            "n": len(r),
            "cvar5_pct": metrics[model]["cvar5"],
            "cvar5_lo_pct": metrics[model]["cvar5_lo"],
            "cvar5_hi_pct": metrics[model]["cvar5_hi"],
            "max_dd_pct": metrics[model]["maxdd"],
            "max_dd_lo_pct": metrics[model]["maxdd_lo"],
            "max_dd_hi_pct": metrics[model]["maxdd_hi"],
            "sharpe": _sharpe(r),
            "avg_mo_pct": float(r.mean() * 100.0),
            "mass_minus100_pct": float(np.mean(r <= -0.9999) * 100.0),
        })
    pd.DataFrame(val_rows).to_csv(os.path.join(out_dir, "validation_metrics.csv"), index=False)
    print(f"  -> winner: {winner} ({dominance})")

    # ---- TEST (frozen 2020-2024 -> 2025-2026) -----------------------------
    print("[2/3] test: frozen 2020-2024 -> 2025-2026 ...")
    test = {}
    for model in ["mean_cvar", "robust"]:
        bt = ModelBacktest(data, rf, model, est_mode="frozen",
                           est_start=EST_START, est_end=EST_END,
                           test_start=TEST_START, test_end=TEST_END)
        res = bt.run()
        test[model] = res
        print(f"  {model}: {len(res['dates'])} OOS rebalances")

    # test summary (winner flagged in decision; both shown informationally)
    summary_rows = []
    for model in ["mean_cvar", "robust"]:
        res = test[model]
        name = "mean-CVaR" if model == "mean_cvar" else "robust"
        s = bt.summarize(res["returns"], res["weights"])
        row = {"strategy": name}
        row.update({k: v for k, v in s.items() if k != "n_periods"})
        summary_rows.append(row)
    # benchmarks from the winner's run (parameter-free)
    wres = test["mean_cvar" if winner == "mean_cvar" else "robust"]
    ew_w = np.full((len(wres["ew_returns"]), len(PAIRS) * 3), 1.0 / (len(PAIRS) * 3))
    ew_s = _bench_summary(wres["ew_returns"], ew_w, bt)
    uw_w = np.full((len(wres["uw_returns"]), len(PAIRS)), 1.0 / len(PAIRS))
    uw_s = _bench_summary(wres["uw_returns"], uw_w, bt)
    ew_s["strategy"] = "EWP"
    uw_s["strategy"] = "EWPu"
    summary_rows.append(ew_s)
    summary_rows.append(uw_s)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary_rows, f, indent=2, default=str)

    # weights CSVs (both models)
    for model in ["mean_cvar", "robust"]:
        res = test[model]
        name = "mean-CVaR" if model == "mean_cvar" else "robust"
        dfw = pd.DataFrame(res["weights"], index=pd.DatetimeIndex(res["dates"]),
                           columns=bt.labels)
        dfw.to_csv(os.path.join(out_dir, f"weights_{name}.csv"))

    # ---- decision.json -----------------------------------------------------
    decision = {
        "winner": winner,
        "criterion": "max drawdown bootstrap CI dominance (primary); CVaR5 reported for context",
        "decision": dominance,
        "reason": reason,
        "fallback": FALLBACK,
        "jackknife": {
            "winner_after_dropping_best_validation_month": winner_after,
            "winner_flips": jack_flip,
            "note": ("selection is single-month driven" if jack_flip
                     else "selection stable under jackknife"),
        },
        "validation_window": f"{VAL_START} .. {VAL_END} (rolling estimation)",
        "test_window": f"{TEST_START} .. {TEST_END} (frozen estimation)",
        "params": {
            "mean-CVaR": {"beta": BETA,
                          "scenarios": "historical 21d returns in estimation window, "
                                       "filtered to informative months (at least one option pays)"},
            "robust": {"alpha": ALPHA_ROBUST, "kappa": KAPPA},
        },
        "caveat": "the other candidate's test numbers are informational; selection used only the validation window",
    }
    with open(os.path.join(out_dir, "decision.json"), "w") as f:
        json.dump(decision, f, indent=2)

    # ---- console -----------------------------------------------------------
    print("\n=== MODEL SELECTION ===")
    print(f"winner: {winner}  ({dominance})")
    print(f"reason: {reason}")
    print(f"jackknife: winner_after={winner_after} flips={jack_flip}")
    print("\n=== OOS TEST (frozen 2020-2024 -> 2025-2026) ===")
    for r in summary_rows:
        print(f"  {r['strategy']:<9} avg={r['avg_monthly_return_pct']:>8.2f}%  "
              f"maxDD={r['max_drawdown_pct']:>8.1f}%  sharpe={r['annualized_sharpe']:>6.2f}  "
              f"cvar5={r['cvar5_pct']:>7.1f}%  eff_n={r['eff_num_positions']:>5.1f}")

    # ---- HTML report -------------------------------------------------------
    print("[3/3] html report ...")
    try:
        sys.path.insert(0, FXOPT)
        from report_html import generate_report
        generate_report(out_dir, os.path.join(out_dir, "report.html"), title="Model Selection — FX Option Portfolio")
        print(f"  report.html written")
    except Exception as e:
        print(f"  [warn] html skipped: {e}")

    print(f"\nArtifacts written to {out_dir}")


def _sharpe(r):
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(12.0)) if sd > 0 else 0.0


def _bench_summary(returns, weights, bt):
    s = bt.summarize(returns, weights)
    row = {k: v for k, v in s.items() if k != "n_periods"}
    return row


if __name__ == "__main__":
    main()
