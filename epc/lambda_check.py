import re
from pathlib import Path as P

import numpy as np
from qeconvert import RY, dynfile, gf


def direct_lambda(p):
    """Direct QE output readback only. Exclude the small modes that QE itself zeros."""
    d = P(p)
    tests = []
    for path in (d / "elph_dir").glob("elph.inp_lambda.*"):
        iq = int(path.name.split(".")[-1])
        _a, _axes, m, _frac, B = dynfile(d / ("hyd.dyn" + str(iq)))
        v = np.repeat(m**-0.5, 3)
        M = np.outer(v, v)
        w, U = np.linalg.eigh(B[0][1] * M)
        text = path.read_text()
        raw = re.findall(r"lambda\(\s*\d+\)=\s*([+-.0-9*]+)", text)
        arr = np.array([float(x) if "*" not in x else np.nan for x in raw]).reshape(
            -1, len(w)
        )
        assert len(arr) == 8
        obs = []
        exp = []
        for j in range(8):
            _sm, _ef, dos, g = gf(d / "elph_dir" / f"a2Fq2r.{51 + j}.{iq}", len(m))
            gamma = (
                np.einsum("ia,ij,ja->a", U.conj(), g[0][1] * M, U).real * np.pi / 2.0
            )
            order = np.split(np.arange(len(w)), np.nonzero(np.diff(w) > 2.0e-8)[0] + 1)
            for k in order:
                if (
                    np.min(abs(w[k])) * RY**2 < 1.0
                    or np.max(abs(arr[j, k])) == 0
                    or np.isnan(arr[j, k]).any()
                ):
                    continue
                obs.append(arr[j, k].sum())
                exp.append(np.sum(gamma[k] / (np.pi * dos * w[k])))
        obs = np.asarray(obs)
        exp = np.asarray(exp)
        err = abs(obs - exp) / np.maximum(abs(obs), 1.0)
        if len(err):
            tests.append((len(err), np.max(err), np.median(err)))
    print(
        d.name,
        "groups",
        sum(x[0] for x in tests),
        f"max scaled error {max(x[1] for x in tests):.4g}",
    )
