"""Archimedean copulas (Frank, Gumbel, Clayton): cdf, density, semi-parametric MLE, L2 selection.

Implements Section A.3 of the paper: fit each parametric copula by (semi-parametric)
maximum likelihood on rank-transformed pseudo-observations, then pick the copula
closest to the empirical copula in L2 distance.
"""

import numpy as np
from scipy.optimize import minimize_scalar

EPS = 1e-12


# ---------------------------------------------------------------- Frank ----
def frank_cdf(u, v, theta):
    if abs(theta) < 1e-8:
        return u * v
    eu = np.expm1(-theta * u)
    ev = np.expm1(-theta * v)
    ed = np.expm1(-theta)
    return -1.0 / theta * np.log1p(eu * ev / ed)


def frank_density(u, v, theta):
    if abs(theta) < 1e-8:
        return np.ones_like(u)
    eu = np.expm1(-theta * u)
    ev = np.expm1(-theta * v)
    ed = np.expm1(-theta)
    num = -theta * ed * np.exp(-theta * (u + v))
    den = ed + eu * ev
    return num / np.maximum(den * den, EPS)


# --------------------------------------------------------------- Gumbel ----
def gumbel_cdf(u, v, theta):
    lu = -np.log(np.clip(u, EPS, 1.0))
    lv = -np.log(np.clip(v, EPS, 1.0))
    s = lu ** theta + lv ** theta
    return np.exp(-s ** (1.0 / theta))


def gumbel_density(u, v, theta):
    lu = -np.log(np.clip(u, EPS, 1.0))
    lv = -np.log(np.clip(v, EPS, 1.0))
    s = lu ** theta + lv ** theta
    c = np.exp(-s ** (1.0 / theta))
    term = (lu * lv) ** (theta - 1.0) / (u * v)
    return c * term * s ** (1.0 / theta - 2.0) * (s + theta - 1.0)


# -------------------------------------------------------------- Clayton ----
def clayton_cdf(u, v, theta):
    return (u ** (-theta) + v ** (-theta) - 1.0) ** (-1.0 / theta)


def clayton_density(u, v, theta):
    base = u ** (-theta) + v ** (-theta) - 1.0
    return (1.0 + theta) * (u * v) ** (-theta - 1.0) * base ** (-1.0 / theta - 2.0)


COPULAS = {
    "frank": (frank_cdf, frank_density, -50.0, 50.0),
    "gumbel": (gumbel_cdf, gumbel_density, 1.0, 50.0),
    "clayton": (clayton_cdf, clayton_density, 1e-6, 50.0),
}


# -------------------------------------------------------------- helpers ----
def pseudo_obs(x, y):
    """Rank-based pseudo-observations in (0,1), using (rank)/(n+1) normalisation."""
    n = len(x)
    u = (np.argsort(np.argsort(np.asarray(x, dtype=float))) + 1.0) / (n + 1.0)
    v = (np.argsort(np.argsort(np.asarray(y, dtype=float))) + 1.0) / (n + 1.0)
    return u, v


def fit_copula_mle(u, v, name):
    """Semi-parametric MLE of the copula parameter theta on pseudo-observations."""
    _, pdf_f, lo, hi = COPULAS[name]
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    def negll(theta):
        with np.errstate(all="ignore"):
            d = pdf_f(u, v, theta)
            d = np.clip(d, 1e-12, None)
            return -np.sum(np.log(d))

    res = minimize_scalar(negll, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-10})
    return float(res.x)


def empirical_copula_grid(u, v, grid=25):
    """2D histogram + cumulative sum -> empirical copula on a [0,1]^2 grid."""
    n = len(u)
    H, _, _ = np.histogram2d(u, v, bins=grid, range=[[0, 1], [0, 1]])
    C = np.cumsum(np.cumsum(H, axis=0), axis=1) / n
    xs = np.linspace(0, 1, grid + 1)[1:]  # right edges
    return xs, C


def select_copula(u, v, names=("frank", "gumbel", "clayton")):
    """Fit each copula, compare L2 distance to the empirical copula, return best."""
    xs, C_emp = empirical_copula_grid(u, v)
    U, V = np.meshgrid(xs, xs, indexing="ij")
    best_name, best_theta, best_dist = None, None, np.inf
    for name in names:
        theta = fit_copula_mle(u, v, name)
        cdf_f = COPULAS[name][0]
        C_fit = cdf_f(U, V, theta)
        dist = float(np.mean((C_emp - C_fit) ** 2))
        if dist < best_dist:
            best_name, best_theta, best_dist = name, theta, dist
    return best_name, best_theta, best_dist


def comonotonic_cdf(u, v):
    """Perfect-dependence copula used for options on the SAME underlying."""
    return np.minimum(u, v)
