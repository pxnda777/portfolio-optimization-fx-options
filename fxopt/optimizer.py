"""Portfolio optimisation (Section 3 of the paper).

min_w  -w'E[R] + alpha * w'Lambda*w    s.t.  w'1 = 1,  0 <= w_i <= ub_i

Lambda is symmetric PSD after the modified Cholesky fix, so the problem is a
convex QP solved with SLSQP (as in the paper). We also expose the closed-form
unconstrained Lagrange solution (3.1) for reference.
"""

import numpy as np
from scipy.optimize import minimize


def optimize_weights(mu, Lambda, alpha, ub=0.25, w0=None, maxiter=2000):
    """Box-constrained convex QP (no short selling)."""
    n = len(mu)
    mu = np.asarray(mu, dtype=float)
    Lambda = np.asarray(Lambda, dtype=float)
    if w0 is None:
        w0 = np.full(n, 1.0 / n)

    def obj(w):
        return -mu @ w + alpha * (w @ Lambda @ w)

    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    bounds = [(0.0, ub)] * n
    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": maxiter, "ftol": 1e-12})
    if not res.success:
        # fallback: slightly relaxed restart
        res = minimize(obj, w0 + 1e-6 * np.random.default_rng(0).standard_normal(n),
                       method="SLSQP", bounds=bounds, constraints=cons,
                       options={"maxiter": maxiter, "ftol": 1e-10})
    w = np.clip(res.x, 0.0, None)
    s = w.sum()
    if s <= 0:
        s = 1.0
    return w / s


def closed_form_weights(mu, Lambda, alpha):
    """Unconstrained Lagrange solution (3.1); only valid for alpha > 0."""
    mu = np.asarray(mu, dtype=float)
    Lambda = np.asarray(Lambda, dtype=float)
    Linv = np.linalg.inv(Lambda)
    ones = np.ones(len(mu))
    num = ones @ Linv @ mu
    den = ones @ Linv @ ones
    w = Linv @ (mu - ones * ((2.0 * alpha - num) / den)) / (2.0 * alpha)
    return w
