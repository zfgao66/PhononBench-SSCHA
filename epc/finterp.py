"""Cell-periodic Fourier interpolation using crystallographic shortest images.
Matrix units are squared cyclic THz, coordinates are reduced reciprocal vectors.
"""

from itertools import product

import numpy as np
from qeconvert import ROOT, RY


def grid(d):
    return np.asarray(list(product(range(d), repeat=3))) / d


def mapping(qa, qb):
    dif = qa[:, None, :] - qb[None, :, :]
    dist = np.linalg.norm(dif - np.rint(dif), axis=-1)
    ix = dist.argmin(axis=1)
    assert np.max(dist.min(axis=1)) < 1e-6
    return ix


def herm(x):
    return (x + x.swapaxes(-1, -2).conj()) * 0.5


def sroot(x):
    return np.sign(x) * np.sqrt(abs(x))


def projector(mass):
    return np.linalg.qr(np.kron(np.sqrt(mass)[:, None], np.eye(3)), mode="complete")[0][
        :, 3:
    ]


def acoustic(D, q, mass):
    y = D.copy()
    p = projector(mass)
    p = p @ p.T
    mask = np.linalg.norm(q - np.rint(q), axis=-1) < 1.0e-7
    y[mask] = herm(p @ y[mask] @ p)
    return y


def minfreq(D, q, mass):
    w = np.linalg.eigvalsh(D)[:, 0]
    p = projector(mass)
    ix = np.linalg.norm(q - np.rint(q), axis=1) < 1.0e-7
    if ix.any():
        w[ix] = np.linalg.eigvalsh(p.T @ D[ix] @ p)[:, 0]
    return sroot(w)


class Fourier:
    def __init__(self, D, q, axes, frac):
        # For each atom pair use all degenerate shortest images in the supercell.
        m = round(len(q) ** (1 / 3))
        assert m**3 == len(q)
        r = np.rint(grid(m) * m)
        assert len(set(mapping(grid(m), q))) == len(q)
        n = len(frac)
        delta = frac[None] - frac[:, None]
        shifts = np.asarray(list(product(range(-3, 4), repeat=3))) * m
        rot = np.exp(-2j * np.pi * r @ q.T) / len(q)
        raw = (rot @ D.reshape(len(q), -1)).reshape(len(q), n, 3, n, 3)
        assert abs(raw.imag).max() < 5e-5, (abs(raw.imag).max(), abs(raw.real).max())
        vectors = []
        units = []
        for g, x in zip(r, raw.real):
            vv = g[None, :] + shifts
            d2 = (
                np.linalg.norm((vv[:, None, None, :] + delta[None]) @ axes, axis=3) ** 2
            )
            near = abs(d2 - d2.min(axis=0, keepdims=True)) < 2.0e-6
            count = near.sum(axis=0)
            for j in np.flatnonzero(near.any(axis=(1, 2))):
                assert abs(shifts[j]).max() < 3 * m
                vectors.append(vv[j])
                units.append(
                    (x * (near[j] / count)[:, None, :, None]).reshape(n * 3, n * 3)
                )
        self.vectors = np.asarray(vectors)
        self.fc = np.asarray(units)
        self.n = n
        np.testing.assert_allclose(self(q), D, atol=6.0e-5, rtol=5.0e-7)

    def __call__(self, q):
        values = np.exp(2j * np.pi * q @ self.vectors.T) @ self.fc.reshape(
            len(self.vectors), -1
        )
        out = values.reshape(len(q), 3 * self.n, 3 * self.n)
        assert np.max(abs(out - herm(out))) < 5.0e-5
        return herm(out)


def merged(key, name, gridtag="q4", field="mat", base=ROOT):
    mat = np.load(base / "epc_v1" / name / (field + ".npz"))
    sub = np.load(base / "epc_v1" / name / "samples.npz")
    e = np.load(base / "analysis" / (key + gridtag + ".npz"))
    hybrid_grid = mat["q"]
    q = e["q"]
    axes = e["axes"]
    mass = e["mass"]
    frac = sub["coords"] @ np.linalg.inv(sub["cell"])
    np.testing.assert_allclose(
        axes * e["alat"] * 0.529177210903, sub["cell"], atol=2e-5
    )
    d = frac - e["frac"]
    assert np.max(abs(d - np.rint(d))) < 1.0e-6
    h = e["D"] * RY**2
    h = acoustic(h, q, mass)
    compressed = h[mapping(hybrid_grid, q)]
    result = {"harmonic": h}
    for tag in ["trial", "plug", "cross"]:
        raw = mat[tag]
        assert raw.shape == compressed.shape
        b = Fourier(raw, hybrid_grid, axes, frac)
        a = Fourier(raw - compressed, hybrid_grid, axes, frac)
        result[tag] = b(q)
        result[tag + "_delta"] = h + a(q)
        arr = result[tag + "_delta"][mapping(hybrid_grid, q)]
        np.testing.assert_allclose(arr, raw, atol=1.0e-5)
    return e, result


def audit(key, name, tag="q4", field="mat", fine=12):
    e, mat = merged(key, name, tag, field)
    q = e["q"]
    m = e["mass"]
    summaries = {}
    for mode, v in mat.items():
        d = minfreq(v, q, m)
        b = Fourier(v, q, e["axes"], e["frac"])
        pts = grid(fine)
        y = np.concatenate([minfreq(b(a), a, m) for a in np.array_split(pts, 6)])
        summaries[mode] = [
            float(d.min()),
            int(sum(d < 0)),
            float(y.min()),
            int(sum(y < 0)),
            pts[y.argmin()].tolist(),
        ]
        print(
            mode,
            round(d.min(), 3),
            sum(d < 0),
            round(y.min(), 3),
            sum(y < 0),
            pts[y.argmin()].round(3),
        )
    return summaries
