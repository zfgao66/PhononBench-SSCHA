"""Apply the same sign and independent stationarity tests to every final ensemble."""

import json

import numpy as np
from diagnose import centered_force, virial
from finterp import ROOT
from stationarity import check


def status(key, name, root=ROOT, hold=False, converged=True):
    d = root / "epc_v1" / name
    r = np.load(d / "stats.npz")
    t = check(key, name, show=0, base=root)
    fails = [x for x in t if x["p_holm"] < 0.05]
    h = []
    assert np.isfinite(r["jk"]).all() and int(r["blocks"]) == 8
    if hold:
        from holdout import halves

        h = halves(root=root, open_second=True)
        fails.extend(a for a in h if a["flag"])
    u = r["jk"][:, :, 2]
    l = r["jk"][:, :, 1]
    good = l.min() > 0
    bad = np.any(u.max(axis=0) < 0.0)
    finding = "positive" if good else ("negative" if bad else "unresolved")
    assignment = "unresolved" if (fails or not converged) else finding
    y = np.load(d / "samples.npz")
    x = np.load(d / "forces.npz")
    raw, pc, pe = virial(y, x)
    f, er = centered_force(y, x)
    i = int(np.argmax(np.linalg.norm(f, axis=1)))
    row = {
        "key": key,
        "ensemble": name,
        "N": len(x["E"]),
        "P_BO": raw,
        "P_var": pc,
        "pressure_error": pe,
        "largest_projected_mean_force_norm": float(np.linalg.norm(f[i])),
        "force_atom": i,
        "force_vec": f[i].tolist(),
        "force_se": er[i].tolist(),
        "min_ordinary": float(np.min(r["jk"][0, :, 0])),
        "min_cross": float(np.min(r["jk"][1, :, 0])),
        "lower_ordinary": float(np.min(l[0])),
        "lower_cross": float(np.min(l[1])),
        "n_groups": len(t),
        "n_multiplet_flags": sum(v["p_holm"] < 0.05 for v in t),
        "hold_flags": sum(v["flag"] for v in h),
        "raw_criterion": finding,
        "converged": bool(converged),
        "assignment": assignment,
    }
    print(
        name,
        "numerical result",
        finding,
        "stationarity flags",
        len(fails),
        "assignment",
        assignment,
    )
    f0 = root / "results" / name / "endpoint.json"
    f0.parent.mkdir(exist_ok=True, parents=True)
    f0.write_text(json.dumps(row, indent=2) + "\n", encoding="utf8", newline="\n")
    return row
