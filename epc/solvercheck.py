"""Independent full-frequency checks for the positive-frequency solver."""

import numpy as np
from pairing import K, ad, eli, moments
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits


def full_spectrum_root(freq, weights, mu, n=128, cut=10.0):
    """Both signs of the Matsubara axis and an explicitly truncated Z sum."""
    k = np.arange(-n, n)
    diff = np.abs(k[:, None] - k[None, :])
    w = np.ravel(freq) * K
    weights = np.ravel(weights)

    def test(T):
        mats = np.pi * T * (2 * k + 1)
        chi = (np.abs(mats) <= cut * w.max()).astype(float)
        z = 2 * np.pi * T * np.arange(2 * n)
        phi = 1 / (1 + (z[:, None] / w[None, :]) ** 2) @ weights
        pair = phi[diff]
        Z = 1.0 + (pair @ np.sign(mats)) * np.pi * T / mats
        v = np.sqrt(np.pi * T / (Z * np.abs(mats)))
        gap = (pair - mu * np.outer(chi, chi)) * np.outer(v, v)
        return (
            eigvalsh(gap, subset_by_index=[2 * n - 1, 2 * n - 1], check_finite=False)[0]
            - 1.0
        )

    x = ad(moments(w / K, weights), mu)
    return brentq(test, 0.55 * x, x * 1.5, xtol=0.0001)


def verify_solver(freq, lam, mu=0.1):
    with threadpool_limits(limits=1):
        t = eli(freq, lam, mu, n=128, xtol=0.0001)
        u = eli(freq, lam, mu, n=256, xtol=0.0001)
        ref = full_spectrum_root(freq, lam, mu, n=128)
        ref2 = full_spectrum_root(freq, lam, mu, n=256)
        print("Matsubara positive and full", np.round([t, u, ref, ref2], 5))
        assert abs(t - u) < 0.01 and abs(u - ref2) < 0.05
        return t, u, ref, ref2


def einstein():
    with threadpool_limits(limits=1):
        freq = np.array([10.0])
        lam = np.array([1000.0])
        k = eli(freq, lam, 0.0, xtol=1.0e-5) / (np.sqrt(lam[0]) * freq[0] * K)
        print("Strong coupling Einstein limit", k)
        assert abs(k - 0.1827) < 0.0001


if __name__ == "__main__":
    einstein()
    verify_solver(np.array([14.0, 25.0, 38.0]), np.array([0.6, 1.0, 0.7]))
