"""Recalculate the static approximation and its mesh and broadening sensitivity."""

import csv
from pathlib import Path as P

import numpy as np
from finterp import ROOT, RY, Fourier, grid, merged, minfreq
from pairing import ad, eli, moments, spectrum
from threadpoolctl import threadpool_limits


def write_rows(path, table):
    path = P(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in table for k in row))
    with path.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(table)


def fmt(v):
    return " ".join(f"{float(w):.6g}" for w in v)


def stability(e, value, fine=12):
    q = e["q"]
    m = e["mass"]
    f = minfreq(value, q, m)
    b = Fourier(value, q, e["axes"], e["frac"])
    qi = grid(fine)
    y = np.concatenate(
        [minfreq(b(a), a, m) for a in np.array_split(qi, 1 + len(qi) // 240)]
    )
    t = np.asarray(
        [
            r
            for r in [
                (1, 0, 0),
                (0, 1, 0),
                (0, 0, 1),
                (1, 1, 0),
                (1, -1, 0),
                (1, 1, 1),
                (1, 1, -1),
                (1, 2, 3),
                (2, -2, 1),
            ]
        ],
        float,
    )
    t /= np.linalg.norm(t @ np.linalg.inv(e["axes"]).T, axis=1)[:, None]
    small = t * 0.001
    near = minfreq(b(small), small, m)
    return {
        "min_THz": round(float(f.min()), 7),
        "min_q": fmt(q[f.argmin()]),
        "unstable_q": int(sum(f <= 0)),
        "fine_n": fine,
        "fine_min_THz": round(float(y.min()), 7),
        "fine_argmin": fmt(qi[y.argmin()]),
        "fine_unstable_q": int(sum(y <= 0)),
        "near_Gamma_min_THz": round(float(near.min()), 7),
    }


def pooled(w, L, e, idx, sm, extra=False):
    l = L[idx]
    u = moments(w, l)
    main = {
        "width_Ry": round(sm, 5),
        "DOS_spin_Ry_inv": float(e["dos"][idx]),
        "lambda_total": u[0],
        "Elog_K": u[1],
        "E2_K": u[2],
        "lambda_pct_lt5THz": 100 * float(l[w < 5].sum()) / u[0],
        "lambda_pct_lt10THz": 100 * float(l[w < 10].sum()) / u[0],
    }
    for mu in [0.10, 0.13]:
        suffix = str(round(100 * mu))
        main["AD_K_mu" + suffix] = ad(u, mu)
        main["ME_K_mu" + suffix] = eli(w, l, mu, n=128)
        if extra:
            main["ME256_K_mu" + suffix] = eli(w, l, mu, n=256)
            main["ME5cut_K_mu" + suffix] = eli(w, l, mu, cut=5)
            main["ME15cut_K_mu" + suffix] = eli(w, l, mu, cut=15)
    return main


def signs(e, sets):
    verdict = {}
    for tag, D in sets.items():
        verdict[tag] = stability(e, D)
    return verdict


def checks(z):
    return z["min_THz"] > 0 and z["fine_min_THz"] > 0 and z["near_Gamma_min_THz"] > 0


def evaluate(
    key,
    name,
    grids,
    field="stats",
    root=ROOT,
    folder=None,
    full=True,
    extras=False,
    eligible=True,
):
    out = root / "results" / name if folder is None else P(folder)
    out.mkdir(exist_ok=True, parents=True)
    freq = []
    results = []
    stability_table = []
    decline = []
    with threadpool_limits(limits=2):
        for tag in grids:
            e, sets = merged(key, name, tag, field, root)
            verdict = signs(e, sets)
            for approx, D in sets.items():
                row = {
                    "material": key,
                    "ensemble": name,
                    "mesh": tag,
                    "approximation": approx,
                }
                stability_table.append({**row, **verdict[approx]})
                f = minfreq(D, e["q"], e["mass"])
                for i, nu in enumerate(f):
                    freq.append(
                        {
                            **row,
                            "iq": int(e["iq"][i]),
                            "q": fmt(e["q"][i]),
                            "nu_min_THz": round(float(nu), 7),
                        }
                    )
                if approx == "harmonic" or (tag == "q2" and approx.endswith("_delta")):
                    continue
                if not eligible:
                    decline.append(
                        {
                            **row,
                            "reason": "No positive commensurate assignment for the independent sample.",
                        }
                    )
                    continue
                suffix = "_delta" if approx.endswith("_delta") else ""
                if any(
                    not checks(verdict[a + suffix]) for a in ("plug", "cross")
                ) or not checks(verdict[approx]):
                    decline.append(
                        {
                            **row,
                            "reason": "At least one nonpositive free-energy mode in this interpolation or spectrum.",
                        }
                    )
                    continue
                q, w, L = spectrum(e, D)
                assert np.allclose(q, e["q"][1:])
                actual = L * (w[None] / RY) ** 2 * 2 * e["dos"][:, None, None] * len(q)
                ref = np.trace(e["G"][1:], axis1=-2, axis2=-1)
                trace_err = abs(actual.sum(axis=2).T - ref).max()
                assert trace_err < 5.0e-10
                print(
                    key,
                    tag,
                    approx,
                    f"min {f.min():.3f}",
                    f"trace err {trace_err:.1e}",
                    flush=True,
                )
                np.savez_compressed(
                    out / (tag + "_" + approx + ".npz"),
                    q=q,
                    frequency_THz=w,
                    lambda_per_mode=L,
                    sigma_Ry=e["sm"],
                    weight_per_q=1 / len(q),
                )
                for idx, sm in enumerate(e["sm"]):
                    if not full and idx != 3:
                        continue
                    v = pooled(w, L, e, idx, sm, extra=extras and idx == 3)
                    results.append({**row, "normalization": "Nq-1", **v})
                    if idx == 3:
                        v = pooled(w, L * len(q) / (len(q) + 1), e, idx, sm)
                        results.append({**row, "normalization": "Nq", **v})
            # Spectral weight sum for the same electronic response.
            for idx in range(len(e["sm"])):
                a = [
                    r
                    for r in results
                    if r["mesh"] == tag
                    and r["normalization"] == "Nq-1"
                    and r["width_Ry"] == round(e["sm"][idx], 5)
                ]
                if len(a) > 1:
                    sw = np.array([r["lambda_total"] * r["E2_K"] ** 2 for r in a])
                    np.testing.assert_allclose(sw, sw[0], rtol=1.0e-7)
    for path, rows in [
        ("stability", stability_table),
        ("wavevectors", freq),
        ("coupling", results),
        ("excluded", decline),
    ]:
        if rows:
            write_rows(out / (path + ".csv"), rows)
    return results, stability_table
