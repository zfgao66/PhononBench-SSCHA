"""Static phonon projection of the DFPT Cartesian vertex and two Tc solvers.
Frequencies in THz, moments and temperatures in K, smearing in Ry.
"""

import numpy as np
from finterp import herm, minfreq
from qeconvert import RY, K
from scipy.linalg import eigvalsh
from scipy.optimize import brentq


def spectrum(e, D, normalization="nonzero"):
    """Return all q!=0 modes, and the already q-weighted contribution of each
    to lambda for each smearing. No deletion of unstable branches is allowed.
    """
    q = e["q"]
    mass = e["mass"]
    gam = np.linalg.norm(q - np.rint(q), axis=1) < 1.0e-7
    assert gam.sum() == 1 and len(q) > 1
    minimum = minfreq(D, q, mass)
    if np.min(minimum) <= 0:
        raise ValueError("Nonpositive dynamical matrix: " + str(np.min(minimum)))
    keep = ~gam
    w2, V = np.linalg.eigh(herm(D[keep]))
    assert np.all(w2 > 0)
    # G is the QE Cartesian, mass-normalized, double-delta response.
    p = np.einsum("qia,qsij,qja->sqa", V.conj(), e["G"][keep], V, optimize=True)
    assert abs(p.imag).max() < 1.0e-8 * abs(p.real).max()
    assert p.real.min() > -2.0e-7 * p.real.max()
    gamma = 0.5 * np.pi * p.real
    denom = {"nonzero": len(w2), "full": len(q)}[normalization]
    lam = gamma / (np.pi * e["dos"][:, None, None] * (w2[None] / RY**2) * denom)
    return q[keep], np.sqrt(w2), lam


def moments(w, l):
    w = np.ravel(w) * K
    l = np.ravel(l)
    assert np.all(w > 0) and np.all(np.isfinite(l)) and l.sum() > 0
    return (
        float(l.sum()),
        float(np.exp(np.average(np.log(w), weights=l))),
        float(np.sqrt(np.average(w * w, weights=l))),
    )


def ad(m, mu=0.1):
    # Allen-Dynes including the original f1 and f2 (1975)
    l, wl, w2 = m
    a1 = 2.46 * (1.0 + 3.8 * mu)
    a2 = 1.82 * (1.0 + 6.3 * mu) * w2 / wl
    if l <= mu * (1 + 0.62 * l):
        return 0.0
    f1 = (1 + (l / a1) ** 1.5) ** (1.0 / 3.0)
    f2 = 1 + (w2 / wl - 1) * l**2 / (l**2 + a2**2)
    return float(
        f1 * f2 * wl / 1.2 * np.exp(-1.04 * (1 + l) / (l - mu * (1 + 0.62 * l)))
    )


def eli(w, l, mu=0.1, n=128, cut=10.0, xtol=0.002):
    """Isotropic linearized gap equation on the imaginary axis.
    Constant density of states, positive Matsubara indices 0..n-1.
    Normal-state Z summed to infinity by cancellation. Coulomb block
    truncated symmetrically at cut times the highest phonon energy.
    """
    w = np.ravel(w) * K
    l = np.ravel(l)
    assert np.min(w) > 0 and len(w) == len(l) and np.sum(l) > 0 and mu >= 0
    indices = np.arange(n)
    diff = abs(indices[:, None] - indices[None, :])
    plus = indices[:, None] + indices[None, :] + 1
    odd = 2 * indices + 1
    wmax = np.max(w)
    # Degenerate levels give exactly the same kernel. Combine only to 1e-7 K.
    freq, j = np.unique(w.round(7), return_inverse=True)
    weight = np.bincount(j, weights=l)
    E = (2 * np.pi * np.arange(2 * n)[:, None] / freq[None, :]) ** 2

    def residual(T):
        kernel = (1.0 / (1.0 + (E * T**2))) @ weight
        zodd = odd + 2.0 * np.cumsum(kernel[:n]) - kernel[0]
        assert np.all(zodd > 0)
        use = odd * np.pi * T <= cut * wmax
        pair = kernel[diff] + kernel[plus] - 2.0 * mu * np.outer(use, use)
        # At the transition pair - diag(odd*Z) acquires a zero eigenvalue.
        pair[np.diag_indices(n)] -= zodd
        return eigvalsh(pair, subset_by_index=[n - 1, n - 1], check_finite=False)[0]

    t0 = max(ad(moments(w / K, l), mu), wmax * 1.0e-3)
    lo, hi = t0 * 0.5, t0 * 2
    while residual(lo) < 0 and lo > wmax * 1.0e-7:
        lo *= 0.5
    while residual(hi) > 0 and hi < 1.0e3 * wmax:
        hi *= 2
    Tc = brentq(residual, lo, hi, xtol=xtol)
    if odd[-1] * np.pi * Tc <= cut * wmax:
        raise ValueError("Increase positive Matsubara cutoff")
    return Tc


def inspect(e, D, me=True, n=128, sm=(3,), normalization="nonzero"):
    _, w, L = spectrum(e, D, normalization)
    for s in sm:
        m = moments(w, L[s])
        mu = (0.10, 0.13)
        res = list(m) + [ad(m, x) for x in mu]
        if me:
            res += [eli(w, L[s], x, n) for x in mu]
        print(e["sm"][s], np.round(res, 3))
