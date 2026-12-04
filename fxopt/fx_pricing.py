"""FX smile reconstruction and Garman-Kohlhagen pricing from Bloomberg vol quotes.

OTC FX quotes come as ATM vol, risk reversals (RR) and butterflies (BF) at 25D/10D.
We rebuild a 5-point smile (10D put, 25D put, ATM, 25D call, 10D call) in
log-moneyness space, then price any strike via Garman-Kohlhagen with linear
interpolation (flat extrapolation beyond the quoted wings).
"""

import numpy as np
from scipy.stats import norm

from copulas import EPS


def strike_from_delta(F, T, sigma, delta, is_call):
    """Invert the G-K delta formula to find K for a given unadjusted spot delta.

    delta: quoted delta in decimal, e.g. 0.25 for a 25D call,
           -0.25 for a 25D put.
    """
    if is_call:
        nd1 = np.clip(delta, 1e-6, 1 - 1e-6)
    else:
        nd1 = np.clip(1.0 + delta, 1e-6, 1 - 1e-6)
    d1 = norm.ppf(nd1)
    return F * np.exp(-d1 * sigma * np.sqrt(T) + 0.5 * sigma * sigma * T)


def smile_nodes(F, T, atm, rr25, bf25, rr10, bf10):
    """Return sorted list of (log-moneyness x=ln(K/F), sigma) nodes."""
    sig25c = atm + rr25 / 2.0 + bf25
    sig25p = atm - rr25 / 2.0 + bf25
    sig10c = atm + rr10 / 2.0 + bf10
    sig10p = atm - rr10 / 2.0 + bf10
    nodes = []
    k = strike_from_delta(F, T, sig10p, -0.10, False)
    nodes.append((np.log(k / F), sig10p))
    k = strike_from_delta(F, T, sig25p, -0.25, False)
    nodes.append((np.log(k / F), sig25p))
    nodes.append((0.0, atm))
    k = strike_from_delta(F, T, sig25c, 0.25, True)
    nodes.append((np.log(k / F), sig25c))
    k = strike_from_delta(F, T, sig10c, 0.10, True)
    nodes.append((np.log(k / F), sig10c))
    nodes.sort(key=lambda t: t[0])
    return nodes


def sigma_at_strike(F, nodes, K):
    """Interpolate smile vol at a given strike K (linear in log-moneyness)."""
    x = np.log(K / F)
    xs = np.array([n[0] for n in nodes])
    vs = np.array([n[1] for n in nodes])
    if x <= xs[0]:
        return vs[0]
    if x >= xs[-1]:
        return vs[-1]
    return float(np.interp(x, xs, vs))


def gk_price(F, K, T, sigma, is_call, rf=0.0):
    """Garman-Kohlhagen price using the forward (discounting disabled by default:
    T is ~1 month so e^{-rT} ~ 0.998; relative prices are unaffected)."""
    if sigma <= 0 or K <= 0 or F <= 0:
        return 0.0
    st = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / st
    d2 = d1 - st
    disc = np.exp(-rf * T)
    if is_call:
        return disc * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return disc * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def price_option(F, K, T, nodes, is_call):
    """Price a European FX option from the 5-point smile nodes."""
    sigma = sigma_at_strike(F, nodes, K)
    return gk_price(F, K, T, sigma, is_call)
