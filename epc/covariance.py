"""Check the periodic phase and covariance of electronic and nuclear matrices."""

import numpy as np
import spglib
from finterp import mapping


def transformations(q, axes, frac, mass, sgn=1):
    cell = (axes, frac, np.unique(mass, return_inverse=True)[1] + 1)
    ops = spglib.get_symmetry(cell, symprec=1.0e-6)
    for S, t in zip(ops["rotations"], ops["translations"]):
        xyz = frac @ S.T + t
        order = mapping(xyz, frac)
        jump = np.rint(xyz - frac[order])
        v = q @ np.linalg.inv(S)
        ix = mapping(v, q)
        r = axes.T @ S @ np.linalg.inv(axes.T)
        P = np.kron(np.eye(len(frac))[order].T, r)
        d = np.repeat(np.exp(-2j * np.pi * sgn * v @ jump.T), 3, axis=-1)
        yield ix, P * d[:, None, :]


def verify(e, extra=None, sgn=1):
    if extra is None:
        extra = {}
    q = e["q"]
    axes = e["axes"]
    mass = e["mass"]
    frac = e["frac"]
    fields = {"D": e["D"], "G": e["G"][:, 3], **extra}
    biggest = {tag: 0.0 for tag in fields}
    for ix, U in transformations(q, axes, frac, mass, sgn):
        for tag, A in fields.items():
            err = np.max(abs(A[ix] - U @ A @ U.swapaxes(-1, -2).conj())) / abs(A).max()
            biggest[tag] = max(biggest[tag], float(err))
    print(sgn, {k: format(v, ".4g") for k, v in biggest.items()})
    return biggest
