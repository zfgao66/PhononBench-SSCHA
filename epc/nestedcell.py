"""Unfold conventional-supercell force constants onto the primitive momenta."""

import numpy as np
from finterp import herm


def unfold(s, matrix):
    U = s["U"]
    ix = s["foldq"]
    m = U.swapaxes(-2, -1).conj() @ matrix[ix] @ U
    check = U @ m @ U.swapaxes(-2, -1).conj()
    rec = np.asarray([check[ix == i].sum(axis=0) for i in range(len(matrix))])
    np.testing.assert_allclose(rec, matrix, atol=1.0e-5)
    return herm(m)
