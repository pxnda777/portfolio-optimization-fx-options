"""Paper-faithful monthly backtest on FX options (Section 4 of the paper).

- every `rebalance_days` business days, buy options with `maturity_days` to expiry
  and hold to maturity (no overlapping positions);
- dependency matrix Lambda and expected-return vector E[R] are estimated on a
  rolling window of the past `window_days` business days (paper: ~8 years);
- fixed %OTM strikes (paper-faithful): 5% call, 5% put, 10% either-side strangle;
- invest a fixed fraction (1/12) of the virtual cash each period;
- metrics: Sharpe, CRRA(eta=1.5), skew, kurtosis, mass at -100%, 5% CVaR,
  max drawdown, HHI concentration, plus Lambda diagnostics.
"""

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

from copulas import select_copula
from dependency import build_lambda, make_psd
from fx_pricing import smile_nodes, price_option
from loader import aligned_returns, empirical_cdf
from optimizer import optimize_weights

TRADING_DAYS_PER_YEAR = 252.0


# --------------------------------------------------------------------------
def build_option_universe(pairs, scenario="mixed"):
    """List of option specs: dict(pair=..., kind=..., rel=...)."""
    specs = []
    for p in pairs:
        if scenario in ("mixed",):
            specs.append(dict(pair=p, kind="call", rel=1.05))
            specs.append(dict(pair=p, kind="put", rel=0.95))
            specs.append(dict(pair=p, kind="strangle", rel_low=0.90, rel_high=1.10))
        elif scenario == "calls":
            specs.append(dict(pair=p, kind="call", rel=1.05))
        elif scenario == "calls10":
            specs.append(dict(pair=p, kind="call", rel=1.10))
        elif scenario == "puts":
            specs.append(dict(pair=p, kind="put", rel=0.95))
        else:
            raise ValueError(scenario)
    return specs


def _option_label(spec):
    if spec["kind"] == "strangle":
        return f"{spec['pair']}:str{spec['rel_low']:.2f}/{spec['rel_high']:.2f}"
    return f"{spec['pair']}:{spec['kind']}{spec['rel']:.2f}"


# --------------------------------------------------------------------------
class FxOptionBacktest:
    def __init__(self, data, rf, pairs, scenario="mixed",
                 window_days=252 * 8, maturity_days=21, rebalance_days=21,
                 capital=10000.0, invest_fraction=1.0 / 12.0,
                 alphas=(0, 2, 5, 10), ub=0.25,
                 test_start=None, test_end=None, rf_annual=None):
        self.data = data
        self.rf = rf
        self.pairs = pairs
        self.scenario = scenario
        self.window_days = window_days
        self.maturity_days = maturity_days
        self.rebalance_days = rebalance_days
        self.capital = capital
        self.invest_fraction = invest_fraction
        self.alphas = list(alphas)
        self.ub = ub
        self.test_start = test_start
        self.test_end = test_end
        if rf_annual is None:
            if rf is not None and len(rf):
                rf_annual = float(rf["rf"].iloc[-1])
            else:
                rf_annual = 0.0
        self.rf_annual = rf_annual
        self.specs = build_option_universe(pairs, scenario)
        self.labels = [_option_label(s) for s in self.specs]
        self.n_opts = len(self.specs)

    # -- one rebalance date ------------------------------------------------
    def _estimate(self, t, spot_now):
        """Return (Lambda, mu_expected_return, prices, option u params) at date t."""
        window_start = self.all_dates[self.all_dates.get_loc(t) - self.window_days] \
            if (self.all_dates.get_loc(t) - self.window_days) >= 0 else self.all_dates[0]
        rets = aligned_returns(self.data, self.pairs, self.maturity_days,
                               start=window_start, end=t)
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
        from copulas import COPULAS, pseudo_obs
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

    # -- realized monthly return -------------------------------------------
    def _realized_return(self, t, weights, prices, option_rows):
        spot_now = {}
        for p in self.pairs:
            spot_now[p] = self.data[p].loc[t, "spot"]
        T = self.maturity_days / TRADING_DAYS_PER_YEAR
        maturity_date = self.all_dates[self.all_dates.get_loc(t) + self.maturity_days]
        rets = []
        for i, spec in enumerate(self.specs):
            p = spec["pair"]
            s_mat = self.data[p].loc[maturity_date, "spot"]
            kind = spec["kind"]
            if kind == "strangle":
                kl = spot_now[p] * spec["rel_low"]
                kh = spot_now[p] * spec["rel_high"]
                payoff = max(s_mat - kh, 0.0) + max(kl - s_mat, 0.0)
            elif kind == "call":
                k = spot_now[p] * spec["rel"]
                payoff = max(s_mat - k, 0.0)
            else:
                k = spot_now[p] * spec["rel"]
                payoff = max(k - s_mat, 0.0)
            rets.append(payoff / prices[i] - 1.0)
        rets = np.array(rets)
        return weights @ rets, rets

    # -- full run ------------------------------------------------------------
    def run(self):
        all_idx = sorted(set().union(*(set(df.index) for df in self.data.values())))
        self.all_dates = pd.DatetimeIndex(all_idx)

        start_loc = 0
        if self.test_start is not None:
            start_loc = self.all_dates.searchsorted(pd.Timestamp(self.test_start), side="left")
        end_loc = len(self.all_dates) - 1
        if self.test_end is not None:
            end_loc = self.all_dates.searchsorted(pd.Timestamp(self.test_end), side="right") - 1
        if end_loc - start_loc < self.rebalance_days + self.maturity_days:
            raise RuntimeError("Test period too short")

        rebalance_locs = list(range(start_loc, end_loc - self.maturity_days + 1,
                                    self.rebalance_days))
        results = {a: {"dates": [], "weights": [], "returns": [], "prices": []}
                   for a in self.alphas}
        lambda_samples = {}
        mu_samples = {}
        spot_now = {}
        ew_returns = []
        uw_returns = []  # equal-weighted underlying FX spot benchmark

        for loc in rebalance_locs:
            t = self.all_dates[loc]
            Lambda, mu, prices, option_rows, eig_orig = self._estimate(t, spot_now)
            lambda_samples[t] = Lambda
            mu_samples[t] = mu
            for a in self.alphas:
                w = optimize_weights(mu, Lambda, a, ub=self.ub)
                rpi, r_all = self._realized_return(t, w, prices, option_rows)
                results[a]["dates"].append(t)
                results[a]["weights"].append(w)
                results[a]["returns"].append(rpi)
                results[a]["prices"].append(prices)
            # benchmarks
            w_ew = np.full(self.n_opts, 1.0 / self.n_opts)
            rpi_ew, _ = self._realized_return(t, w_ew, prices, option_rows)
            ew_returns.append(rpi_ew)
            # underlying spot benchmark: equal-weight 1-month FX returns
            uw = []
            for p in self.pairs:
                mat = self.all_dates[loc + self.maturity_days]
                uw.append(self.data[p].loc[mat, "spot"] / self.data[p].loc[t, "spot"] - 1.0)
            uw_returns.append(np.mean(uw))

        out = {}
        for a in self.alphas:
            rr = np.array(results[a]["returns"])
            wt = np.array(results[a]["weights"])
            out[a] = self._summarize(rr, wt, results[a]["dates"])
        out["EWP"] = self._summarize(np.array(ew_returns),
                                     np.full((len(ew_returns), self.n_opts), 1.0 / self.n_opts),
                                     [self.all_dates[l] for l in rebalance_locs])
        out["EWPu"] = self._summarize(np.array(uw_returns),
                                      np.full((len(uw_returns), len(self.pairs)), 1.0 / len(self.pairs)),
                                      [self.all_dates[l] for l in rebalance_locs])
        out["_meta"] = dict(
            dates=[self.all_dates[l] for l in rebalance_locs],
            alphas=self.alphas, lambda_samples=lambda_samples,
            mu_samples=mu_samples,
            weights={a: np.array(results[a]["weights"]) for a in self.alphas},
            returns={a: np.array(results[a]["returns"]) for a in self.alphas},
            ew_returns=np.array(ew_returns), uw_returns=np.array(uw_returns),
            ew_weights=np.full((len(ew_returns), self.n_opts), 1.0 / self.n_opts),
            labels=self.labels, scenario=self.scenario,
            ub=self.ub, rf_annual=self.rf_annual,
            capital=self.capital, invest_fraction=self.invest_fraction)
        return out

    # ----------------------------------------------------------------------
    def _summarize(self, monthly_returns, weights, dates):
        r = np.asarray(monthly_returns, dtype=float)
        n = len(r)
        if n == 0:
            return {}
        excess = r - self.rf_annual / 12.0
        sd = excess.std(ddof=1)
        sharpe = (excess.mean() / sd * np.sqrt(12.0)) if sd > 0 else 0.0
        # CRRA is evaluated on the wealth multiplier of the whole capital:
        # each month only invest_fraction of capital is put at risk, so
        # c_t = 1 + invest_fraction * R_pi (always > 0 since R_pi >= -1).
        eta = 1.5
        c = 1.0 + r * self.invest_fraction
        crra = float(np.mean((c ** (1.0 - eta) - 1.0) / (1.0 - eta)))
        invest = self.capital * self.invest_fraction
        pnl = invest * r
        cum = np.cumsum(pnl)
        nav = self.capital + cum
        peak = np.maximum.accumulate(nav)
        dd = nav / peak - 1.0
        max_dd = float(dd.min())
        hhi = float(np.mean(np.sum(weights ** 2, axis=1)))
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
