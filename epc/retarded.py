"""Dynamical-bubble check on commensurate q. Frequencies are cyclic THz.
At T=0 a two-phonon state j,k contributes only its sum frequency.
"""

import numpy as np
from diagnose import assemble
from finterp import ROOT, RY, mapping
from pairing import eli, moments, spectrum
from quartic import four, modes
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits


def peaks(L, w1, w2):
    # The Schur complement at imaginary frequency z gives the bubble
    # D_aux+z^2-L diag[w2^2/(w2^2+z^2)] L.T, including mode mixing.
    n = len(w1)
    h = np.diag(np.r_[w1, w2] ** 2)
    h[:n, n:] = L * w2[None, :]
    h[n:, :n] = h[:n, n:].T
    val, W = eigh(h, driver="evd", overwrite_a=True, check_finite=False)
    if val.min() <= 0:
        raise ValueError("Nonpositive dynamical-bubble mode.")
    P = W[:n]
    np.testing.assert_allclose(P @ P.T, np.eye(n), atol=3.0e-9)
    for z in [0.0, 30.0, 120.0]:
        A = np.diag(w1**2 + z**2) - (L * (w2**2 / (w2**2 + z**2))) @ L.T
        np.testing.assert_allclose(
            (P / (val + z * z)) @ P.T, np.linalg.inv(A), rtol=1.0e-8, atol=1.0e-9
        )
    return np.sqrt(val), P


def response(key, name, root=ROOT, threads=3, save=True):
    d = root / "epc_v1" / name
    e = np.load(root / "analysis" / (key + "q2.npz"))
    s = assemble(np.load(d / "samples.npz"), np.load(d / "forces.npz"), e["mass"])
    data = np.load(d / "stats.npz")
    m = mapping(data["q"], e["q"])
    W = []
    L = []
    iw = []
    D = data["plug"][m.argsort()]
    _q, w, l = spectrum(e, D)
    _, w0, l0 = spectrum(e, data["trial"][m.argsort()])
    with threadpool_limits(limits=threads):
        prep = modes(s)
        for label in np.unique(e["iq"][1:]):
            arr = np.where(e["iq"] == label)[0]
            iq = arr[0]
            i = np.where(m == iq)[0][0]
            r = four(s, i, check=D[iq], store=True, mode_data=prep, cubic_only=True)
            p, projection = peaks(r["L"], r["omega"], r["omega2"])
            B = r["basis"] @ projection
            g = np.einsum("ia,sij,ja->sa", B.conj(), e["G"][iq], B, optimize=True).real
            np.testing.assert_allclose(
                g.sum(axis=1), np.trace(e["G"][iq], axis1=-2, axis2=-1), atol=1.0e-11
            )
            lam = g / (2 * e["dos"][:, None] * (p / RY) ** 2) * len(arr) / (len(m) - 1)
            assert lam.min() > -max(lam.max() * 1.0e-7, 1.0e-12)
            W.append(p)
            L.append(lam)
            iw.append(np.full(len(p), int(label)))
        W = np.concatenate(W)
        L = np.hstack(L)
        iw = np.concatenate(iw)
        np.testing.assert_allclose(L.sum(axis=1), l.sum(axis=(1, 2)), rtol=1.0e-6)
        np.testing.assert_allclose(
            (L * W**2).sum(axis=1), (l * w**2).sum(axis=(1, 2)), rtol=1.0e-6
        )
        print(
            "sum rules",
            np.max(abs(L.sum(axis=1) - l.sum(axis=(1, 2)))),
            np.max(abs((L * W**2).sum(axis=1) - (l * w**2).sum(axis=(1, 2)))),
        )
        s = 3
        for tag, f, v in [("aux", w0, l0), ("static", w, l), ("dynamic", W, L)]:
            print(
                tag,
                np.round(moments(f, v[s]), 3),
                np.round(
                    [
                        eli(f, v[s], mu=mu, cut=10 * w0.max() / f.max())
                        for mu in [0.1, 0.13]
                    ],
                    2,
                ),
            )
        if save:
            np.savez_compressed(
                d / "dynamic.npz",
                qstar=iw,
                frequency=W,
                lambda_grid=L,
                smear=e["sm"],
                cutoff_THz=10 * w0.max(),
            )
        return W, L
