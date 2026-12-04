"""Numerical verification of the closed-form formulas against brute force.

A) Lambda entries: compare the closed-form intersection probabilities
   (Lemma 2.3 / Prop 2.4) against direct Monte-Carlo counting, using the
   empirical copula on the SAME sample -> agreement should be ~1e-6.
B) Copula MLE: sample from a Frank copula (theta=3) by conditional sampling,
   re-fit, check theta_hat ~ 3.
C) Garman-Kohlhagen sanity: call-put parity Call - Put = F - K.
"""

import numpy as np

from copulas import frank_cdf, fit_copula_mle, pseudo_obs
from dependency import build_lambda, payout_prob
from fx_pricing import gk_price, smile_nodes, strike_from_delta


# ---------------------------------------------------------------- A -------
def test_lambda_formulas():
    rng = np.random.default_rng(7)
    n = 200_000
    # correlated bivariate Gaussian -> any dependence structure
    z = rng.standard_normal((n, 2))
    x = z[:, 0]
    y = 0.6 * z[:, 0] + 0.8 * z[:, 1]

    def q(v, p):
        return np.quantile(v, p)

    # u values (probabilities)
    ul1, uh1 = 0.40, 0.92   # strangle 1 low/high quantiles on x
    ul2, uh2 = 0.30, 0.88   # strangle 2 on y
    uc1, up1 = 0.85, 0.35   # call/put strikes on x
    uc2, up2 = 0.78, 0.32   # call/put strikes on y

    Kl1, Kh1 = q(x, ul1), q(x, uh1)
    Kl2, Kh2 = q(y, ul2), q(y, uh2)
    Kc1, Kp1 = q(x, uc1), q(x, up1)
    Kc2, Kp2 = q(y, uc2), q(y, up2)

    # empirical copula evaluated at arbitrary (u,v) points via ranks
    ux = (np.argsort(np.argsort(x)) + 1.0) / (n + 1.0)
    uy = (np.argsort(np.argsort(y)) + 1.0) / (n + 1.0)

    def Cop(a, b):
        return np.mean((ux <= a) & (uy <= b))

    def check(label, prob_formula, prob_direct, tol=5e-3):
        err = abs(prob_formula - prob_direct)
        status = "OK " if err < tol else "FAIL"
        print(f"  [{status}] {label:28s} formula={prob_formula:.6f} "
              f"direct={prob_direct:.6f} err={err:.2e}")
        assert err < tol, label

    def u_val(v, p):
        # u = F(K) = P(X <= quantile)  (== p up to sample discretisation)
        return np.mean(v <= np.quantile(v, p))

    # events
    C1 = x > Kc1; P1 = x < Kp1
    C2 = y > Kc2; P2 = y < Kp2
    S1 = (x > Kh1) | (x < Kl1)
    S2 = (y > Kh2) | (y < Kl2)

    u1c, u2c = u_val(x, uc1), u_val(y, uc2)
    u1p, u2p = u_val(x, up1), u_val(y, up2)
    u1l, u1h = u_val(x, ul1), u_val(x, uh1)
    u2l, u2h = u_val(y, ul2), u_val(y, uh2)

    # closed-form (empirical copula in place of C)
    p_c1c2 = 1 - u1c - u2c + Cop(u1c, u2c)
    p_p1p2 = Cop(u1p, u2p)
    p_c1p2 = u2p - Cop(u1c, u2p)
    p_p1c2 = u1p - Cop(u1p, u2c)
    p_s1s2 = (1 + u1l + u2l - u1h - u2h + Cop(u1l, u2l) + Cop(u1h, u2h)
              - Cop(u1l, u2h) - Cop(u1h, u2l))
    p_c1s2 = 1 - u1c - u2h + Cop(u1c, u2h) + u2l - Cop(u1c, u2l)
    p_p1s2 = u1p - Cop(u1p, u2h) + Cop(u1p, u2l)
    p_s1c2 = 1 - u1h - u2c + Cop(u1h, u2c) + u1l - Cop(u1l, u2c)
    p_s1p2 = u2p - Cop(u1h, u2p) + Cop(u1l, u2p)

    print("Test A: closed-form intersection probabilities vs brute force")
    check("P(C1 n C2)", p_c1c2, np.mean(C1 & C2))
    check("P(P1 n P2)", p_p1p2, np.mean(P1 & P2))
    check("P(C1 n P2)", p_c1p2, np.mean(C1 & P2))
    check("P(P1 n C2)", p_p1c2, np.mean(P1 & C2))
    check("P(S1 n S2)", p_s1s2, np.mean(S1 & S2))
    check("P(C1 n S2)", p_c1s2, np.mean(C1 & S2))
    check("P(P1 n S2)", p_p1s2, np.mean(P1 & S2))
    check("P(S1 n C2)", p_s1c2, np.mean(S1 & C2))
    check("P(S1 n P2)", p_s1p2, np.mean(S1 & P2))

    # full Lambda via build_lambda (same underlying => comonotonic)
    def mcop(a, b):
        return np.minimum(a, b)

    options = [
        dict(pair="x", kind="call", u=[u1c], payout_prob=1 - u1c),
        dict(pair="x", kind="put", u=[u1p], payout_prob=u1p),
        dict(pair="x", kind="strangle", u=[u1l, u1h], payout_prob=1 - u1h + u1l),
        dict(pair="y", kind="call", u=[u2c], payout_prob=1 - u2c),
        dict(pair="y", kind="put", u=[u2p], payout_prob=u2p),
        dict(pair="y", kind="strangle", u=[u2l, u2h], payout_prob=1 - u2h + u2l),
    ]
    # copula: comonotonic within same pair; empirical copula between x and y
    cop_x_y = lambda a, b: Cop(a, b)
    copulas = {(0, 1): cop_x_y}
    pair_index = {"x": 0, "y": 1}
    Lam, p = build_lambda(options, copulas, pair_index)

    events = [C1, P1, S1, C2, P2, S2]
    for i in range(6):
        for j in range(6):
            direct = np.mean(events[i] & events[j]) / (p[i] * p[j])
            err = abs(Lam[i, j] - direct)
            assert err < 5e-2, (i, j, Lam[i, j], direct)
    sym_err = np.max(np.abs(Lam - Lam.T))
    print(f"  [{'OK ' if sym_err < 1e-12 else 'FAIL'}] Lambda symmetric, "
          f"max |Lam - Lam^T| = {sym_err:.2e}")
    assert sym_err < 1e-12
    print("  Lambda vs brute-force Pij/(pi*pj): all within tolerance")
    print()


# ---------------------------------------------------------------- B -------
def sample_frank(theta, n, seed=1):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 1, n)
    w = rng.uniform(0, 1, n)
    A = np.expm1(-theta * u)          # e^{-theta u} - 1
    D = np.expm1(-theta)              # e^{-theta} - 1
    num = w * A - w * D - np.exp(-theta * u)
    den = w * A - np.exp(-theta * u)
    v = -1.0 / theta * np.log(num / den)
    return u, v


def test_copula_mle():
    print("Test B: copula MLE recovery on Frank(theta=3) samples")
    u, v = sample_frank(3.0, 20_000)
    uu, vv = pseudo_obs(u, v)
    theta_hat = fit_copula_mle(uu, vv, "frank")
    print(f"  theta_hat = {theta_hat:.3f} (true 3.0)")
    assert abs(theta_hat - 3.0) < 0.3
    # cdf value at (0.5,0.5) sanity
    c = frank_cdf(0.5, 0.5, 3.0)
    print(f"  Frank C(0.5,0.5;3) = {c:.4f} (Gaussian rho~0.5 would be ~0.375)")
    print()


# ---------------------------------------------------------------- C -------
def test_gk_parity():
    print("Test C: Garman-Kohlhagen call-put parity Call - Put = F - K")
    F, T, sigma, rf = 1.10, 21.0 / 252.0, 0.075, 0.0
    nodes = smile_nodes(F, T, 0.075, 0.001, 0.0008, 0.002, 0.0015)
    for K in [0.95 * F, F, 1.05 * F, 1.10 * F, 0.90 * F]:
        c = gk_price(F, K, T, sigma, True, rf)
        p = gk_price(F, K, T, sigma, False, rf)
        err = abs((c - p) - (F - K))
        print(f"  K={K:.4f}: C-P={c - p:.6f} vs F-K={F - K:.6f} err={err:.2e}")
        assert err < 1e-10
    # delta inversion sanity: 0.5-delta call strike ~ F
    k50 = strike_from_delta(F, T, sigma, 0.50, True)
    print(f"  50D call strike = {k50:.4f} vs F={F:.4f}")
    assert abs(k50 - F) / F < 0.02
    print()


if __name__ == "__main__":
    test_lambda_formulas()
    test_copula_mle()
    test_gk_parity()
    print("ALL VERIFICATION TESTS PASSED")
