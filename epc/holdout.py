"""Split-half audit of the two trial sectors identified in Li04's first half."""

import numpy as np
import torch
from diagnose import assess
from finterp import ROOT
from report import write_rows


def halves(root=ROOT, open_second=False):
    d = root / "epc_v1" / "Li04"
    if open_second:
        ss = np.load(d / "samples.npz")
        xx = np.load(d / "forces.npz")
    else:
        path = root / "epc_v1" / "Li04Half"
        ss = np.load(path / "samples.npz")
        xx = np.load(path / "forces.npz")
    m = np.load(root / "analysis/Li160q2.npz")["mass"]

    def calculate(ids):
        s = {k: ss[k] for k in ss.files}
        x = {"F": xx["F"][ids]}
        s["u"] = s["u"][ids]
        return assess(s, x, m, blocks=8)

    torch.set_num_threads(2)
    raw = np.arange(384).reshape(4, 96)
    sel = raw[:, :48].ravel()
    if open_second:
        assert np.array_equal(xx["ix"], np.arange(384))
        diagnostic = calculate(sel)
        target = calculate(raw[:, 48:].ravel())
    else:
        assert np.array_equal(xx["ix"], sel)
        diagnostic = calculate(np.arange(192))
        target = None
    result = []
    P = {}
    for lab, q0, rk in [("N", [0, 0, 0.5], 1), ("H", [0.5, 0.5, 0.5], 3)]:
        i = np.argmin(np.linalg.norm(diagnostic["q"] - q0, axis=1))
        np.testing.assert_allclose(diagnostic["q"][i], q0)
        w, V = np.linalg.eigh(diagnostic["plug"][i])
        assert sum(abs(w - w[0]) < 1.0e-4) == rk
        P[lab] = V[:, :rk] @ V[:, :rk].T / rk
        print(
            "Fixed",
            lab,
            "rank",
            rk,
            "diagnostic minimum THz",
            round(float(np.sign(w[0]) * np.sqrt(abs(w[0]))), 4),
        )
        if target is None:
            continue
        v = target["avgblocks"][i] - target["trial"][i]
        r = np.einsum("nij,ji->n", v, P[lab])
        se = r.std(ddof=1) / np.sqrt(len(r))
        t = r.mean() / se
        row = {
            "momentum": lab,
            "rank": rk,
            "second_pairs": 96,
            "blocks": 8,
            "residual_THz2": r.mean(),
            "block_standard_error": se,
            "standardized": t,
            "flag": int(abs(t) > 3),
        }
        for f in ("plug", "cross"):
            row["projection_" + f + "_THz2"] = np.sum(target[f][i] * P[lab])
        print(
            lab,
            f"holdout residual {r.mean():.3f} +/- {se:.3f} ({t:.3f} block SE)",
            "flag",
            row["flag"],
        )
        result.append(row)
    if not open_second:
        np.savez_compressed(d / "fixed_subspaces.npz", **P)
    else:
        if (d / "fixed_subspaces.npz").is_file():
            ref = np.load(d / "fixed_subspaces.npz")
            for k, value in P.items():
                np.testing.assert_allclose(value, ref[k], atol=1.0e-7)
        write_rows(root / "results/Li04/split_subspaces.csv", result)
    return result
