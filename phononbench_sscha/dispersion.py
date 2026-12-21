"""Fourier interpolation on the hexagonal path and removal of rigid translations at Gamma."""

import numpy as np

from .matrix import signroot


def basis(m):
    return np.linalg.qr(np.kron(np.sqrt(m)[:, None], np.eye(3)), mode="complete")[0][
        :, 3:
    ]


def designation(q, sym):
    i, j, k = np.rint(q * 2).astype(int) % 2
    if sym == 191:
        return "GAML"[2 * int(i or j) + k]
    return ["G", "L", "X", "L"][i + j + k]


points = {
    "G": [0, 0, 0],
    "M": [0.5, 0, 0],
    "K": [1 / 3, 1 / 3, 0],
    "A": [0, 0, 0.5],
    "L": [0.5, 0, 0.5],
    "H": [1 / 3, 1 / 3, 0.5],
}
segments = ["GM", "MK", "KG", "GA", "AL", "LH", "HA", "LM", "KH"]


def pathpoints(n=21):
    paths = [np.linspace(points[a], points[b], n) for a, b in segments]
    return np.concatenate(paths)


def inverse(ph, qs, mats):
    pc = ph.primitive
    sc = ph.supercell
    u = sc.positions @ np.linalg.inv(pc.cell)
    d = u[:, None, :] - pc.scaled_positions[None, :, :]
    err = np.linalg.norm(d - np.rint(d), axis=-1)
    ix = err.argmin(axis=1)
    assert err.min(axis=1).max() < 1.0e-4
    R = np.rint(d[np.arange(len(ix)), ix]).astype(int)
    sign = np.cos(2 * np.pi * R @ qs.T)
    assert np.max(abs(abs(sign) - 1)) < 1.0e-8
    block = (
        np.asarray(mats)
        .reshape(len(qs), len(pc), 3, len(pc), 3)
        .transpose(0, 1, 3, 2, 4)
    )
    cellf = block[:, ix[:, None], ix[None, :]]
    full = np.einsum("iq,jq,qijab->ijab", sign, sign, cellf, optimize=True) / len(qs)
    full *= np.sqrt(np.outer(sc.masses, sc.masses))[:, :, None, None] / 15.633302**2
    return full


def bands(ph, path):
    mat = (
        ph.run_qpoints(path, with_dynamical_matrices=True).dynamical_matrices
        * 15.633302**2
    )
    ww = np.linalg.eigvalsh(mat)
    atG = np.linalg.norm(path, axis=-1) < 1.0e-7
    t = basis(ph.primitive.masses)
    optical = np.linalg.eigvalsh(t.T @ mat[atG] @ t)
    vals = ww.copy()
    vals[atG, :-3] = optical
    vals[atG, -3:] = np.nan
    return signroot(ww), signroot(vals)
