"""Independent diagnostic for stationarity on *trial* normal modes.
Only trial frequencies define a multiplet. Every symmetry-related member
and every pair of opposite displacements enters the displayed mean.
"""

import numpy as np
from diagnose import assemble
from estimator import SCALE, coordinates
from finterp import ROOT
from report import write_rows
from scipy.stats import t


def check(key, name, suffix="stationarity", base=ROOT, show=5):
    d = base / "epc_v1" / name
    s = np.load(d / "samples.npz")
    x = np.load(d / "forces.npz")
    mass = (
        s["masses"]
        if "masses" in s
        else np.load(base / "analysis" / (key + "q2.npz"))["mass"]
    )
    Q, _frac, U, w, z, f = coordinates(assemble(s, x, mass))
    out = []
    for sector, a, k, p, a0 in zip(Q, w, z, f, U):
        assert np.max(abs(k[::2] + k[1::2])) < 1.0e-7
        delta = -(SCALE**2) * (p[::2] - p[1::2]) * 0.5 * (k[::2] * 2 * a)
        for j, val in enumerate((a * SCALE) ** 2):
            out.append(
                [
                    float(val),
                    tuple(map(int, sector)),
                    j,
                    delta[:, j],
                    float(np.linalg.norm(a0[:3, j]) ** 2),
                ]
            )
    out.sort(key=lambda r: r[0])
    groups = np.split(
        np.arange(len(out)), np.nonzero(np.diff([r[0] for r in out]) > 1.0e-4)[0] + 1
    )
    rows = []
    for g in groups:
        first = out[g[0]]
        v = np.mean([out[j][3] for j in g], axis=0)
        n = len(v)
        y = float(v.mean())
        se = float(v.std(ddof=1) / np.sqrt(n))
        star = min((out[j][1] for j in g), key=lambda q: (sum(q), q))
        zeta = y / se if se > 0 else 0.0
        p = float(2 * t.sf(abs(zeta), n - 1))
        rows.append(
            {
                "id": name,
                "representative_q_times_2": " ".join(map(str, star)),
                "trial_THz": np.sqrt(first[0]),
                "rank": len(g),
                "pairs": n,
                "delta_THz2": y,
                "se_THz2": se,
                "standardized": zeta,
                "p_raw": p,
                "fraction_of_trial": y / first[0],
            }
        )
    ind = np.argsort([r["p_raw"] for r in rows])
    prev = 0.0
    for i, j in enumerate(ind):
        row = rows[j]
        prev = max(prev, min(1.0, row["p_raw"] * (len(ind) - i)))
        row["p_holm"] = prev
    if suffix:
        write_rows(base / "results" / name / (suffix + ".csv"), rows)
    if show:
        print(
            name,
            "multiplets",
            len(rows),
            "pairs",
            len(v),
            "Holm 5%",
            sum(r["p_holm"] < 0.05 for r in rows),
        )
        for i in ind[:show]:
            r = rows[i]
            print(
                r["representative_q_times_2"],
                r["rank"],
                "trial {:.2f} shift {:.1f} +/-{:.1f} ({:.2f} SE), adjusted {:.3g}".format(
                    r["trial_THz"],
                    r["delta_THz2"],
                    r["se_THz2"],
                    r["standardized"],
                    r["p_holm"],
                ),
            )
    return rows
