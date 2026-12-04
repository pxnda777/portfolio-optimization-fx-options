"""Closed-form dependency matrix Lambda (Section 2 of the paper).

For a portfolio of European options (calls, puts, either-side strangles) on k
underlyings with a copula between underlyings, every entry

    Lambda_ij = P(Oi pays AND Oj pays) / ( P(Oi pays) * P(Oj pays) )

is computed in closed form from Lemma 2.3 / Proposition 2.4:

    P(C1 n C2) = 1 - u1 - u2 + C(u1, u2)
    P(P1 n P2) = C(u1, u2)
    P(C1 n P2) = u2 - C(u1, u2)
    P(P1 n C2) = u1 - C(u1, u2)
    P(S1 n S2) = 1 + u1 + u2 - uh1 - uh2 + C(u1,u2) + C(uh1,uh2)
                 - C(u1,uh2) - C(uh1,u2)
    P(C1 n S2) = 1 - u1 - uh2 + C(u1, uh2) + u2 - C(u1, u2)
    P(P1 n S2) = u1 - C(u1, uh2) + C(u1, u2)

where u = F(K) is the empirical CDF of the 1-month underlying return at strike
K, uh = F(K_high) for the upper leg of a strangle, and C is the copula between
the two underlyings (comonotonic for options on the SAME underlying).
"""

import numpy as np

from copulas import comonotonic_cdf


# --------------------------------------------------------------------------
def payout_prob(kind, params):
    """P(option pays out) from its strike parameters (u values)."""
    if kind == "call":
        return 1.0 - params[0]
    if kind == "put":
        return params[0]
    if kind == "strangle":
        return 1.0 - params[1] + params[0]
    raise ValueError(kind)


def intersection_prob(kind_i, params_i, kind_j, params_j, cop):
    """P(Oi pays AND Oj pays), given copula function cop(u,v)."""
    if kind_i == "call" and kind_j == "call":
        ui, uj = params_i[0], params_j[0]
        return 1.0 - ui - uj + cop(ui, uj)
    if kind_i == "put" and kind_j == "put":
        return cop(params_i[0], params_j[0])
    if kind_i == "call" and kind_j == "put":
        ui, uj = params_i[0], params_j[0]
        return uj - cop(ui, uj)
    if kind_i == "put" and kind_j == "call":
        ui, uj = params_i[0], params_j[0]
        return ui - cop(ui, uj)
    if kind_i == "strangle" and kind_j == "strangle":
        a, b = params_i
        c, d = params_j
        return (1.0 + a + c - b - d + cop(a, c) + cop(b, d)
                - cop(a, d) - cop(b, c))
    if kind_i == "call" and kind_j == "strangle":
        ui = params_i[0]
        uj, uhj = params_j
        return 1.0 - ui - uhj + cop(ui, uhj) + uj - cop(ui, uj)
    if kind_i == "strangle" and kind_j == "call":
        ui, uhi = params_i
        uj = params_j[0]
        return 1.0 - uhi - uj + cop(uhi, uj) + ui - cop(ui, uj)
    if kind_i == "put" and kind_j == "strangle":
        ui = params_i[0]
        uj, uhj = params_j
        return ui - cop(ui, uhj) + cop(ui, uj)
    if kind_i == "strangle" and kind_j == "put":
        ui, uhi = params_i
        uj = params_j[0]
        return uj - cop(uhi, uj) + cop(ui, uj)
    raise ValueError((kind_i, kind_j))


# --------------------------------------------------------------------------
def build_lambda(options, copulas, pair_index):
    """Compute the n x n dependency matrix.

    options: list of dicts {'pair': pair_name, 'kind': 'call'|'put'|'strangle',
                            'u': [u,...], 'payout_prob': float, ...}
    copulas: dict {(pair_i, pair_j): copula_cdf_function} for i <= j
    pair_index: dict pair_name -> int
    """
    n = len(options)
    Lam = np.zeros((n, n))
    p = np.array([opt["payout_prob"] for opt in options], dtype=float)
    for i in range(n):
        for j in range(n):
            pi_, pj_ = pair_index[options[i]["pair"]], pair_index[options[j]["pair"]]
            if pi_ == pj_:
                cop = comonotonic_cdf
            else:
                # copulas[(lo, hi)] always expects (u_of_lo_pair, u_of_hi_pair)
                key = (pi_, pj_) if pi_ < pj_ else (pj_, pi_)
                base = copulas[key]
                if pi_ < pj_:
                    cop = base
                else:
                    cop = lambda a, b, _base=base: _base(b, a)
            pij = intersection_prob(options[i]["kind"], options[i]["u"],
                                    options[j]["kind"], options[j]["u"], cop)
            denom = p[i] * p[j]
            Lam[i, j] = pij / denom if denom > 1e-12 else 0.0
    return Lam, p


def make_psd(M, delta=0.0):
    """Modified Cholesky / eigen-shift (Cheng-Higham) to enforce PSD.

    Returns (modified matrix, original eigenvalues)."""
    M = (M + M.T) / 2.0
    w, V = np.linalg.eigh(M)
    tau = np.where(w < delta, delta - w, 0.0)
    if tau.sum() == 0.0:
        return M, w
    E = V @ np.diag(tau) @ V.T
    return M + E, w
