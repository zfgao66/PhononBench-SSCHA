"""Paired diagnostics for the one independent LiH6 follow-up.

Never changes the fixed-distribution assignment. A gap solution constrains
the geometry, spectrum and integration mesh. It is not a stability criterion.
"""

import json

import numpy as np
from finterp import ROOT, RY, Fourier, acoustic, mapping, minfreq, sroot
from pairing import spectrum
from report import checks, pooled, stability, write_rows
from scipy.stats import t
from sectors import letter
from solvercheck import verify_solver
from threadpoolctl import threadpool_limits


def intervals(d, m):
    z = np.load(d / "refit.npz")
    np.testing.assert_array_equal(z["block"], np.arange(-1, 8))
    np.testing.assert_allclose(z["mass"], m, atol=1.0e-5)
    n = int(z["count"][0])
    assert n == 1536
    groups = np.arange(n) // (n // 8)
    for j, i in enumerate(z["block"]):
        rho = z["rho"][j]
        np.testing.assert_array_equal(rho > 0, groups != i)
        np.testing.assert_allclose(rho[::2], rho[1::2], rtol=2.0e-5, atol=1.0e-7)
        np.testing.assert_allclose(
            z["ess"][j], rho.sum() ** 2 / (rho @ rho), rtol=1.0e-6
        )
        assert z["count"][j] == (groups != i).sum()
    accept = bool(z["converged"].all() and np.all(z["ess"] >= 0.5 * z["count"]))
    q = z["q"]
    estimates = []
    reps = []
    for key in ["ordinary", "auxiliary"]:
        cur = np.asarray([minfreq(v, q, m) for v in z[key]])
        lam = cur * abs(cur)
        se = lam[1:].std(axis=0) * np.sqrt(7.0)
        span = t.ppf(0.975, 7) * se
        for i, q0 in enumerate(q):
            name = letter("Li160", q0)
            x = float(lam[0, i])
            estimates.append(
                {
                    "approximation": key,
                    "momentum": name,
                    "iq": i,
                    "nu_THz": cur[0, i],
                    "lower_THz": sroot(x - span[i]),
                    "upper_THz": sroot(x + span[i]),
                    "se_THz2": se[i],
                    "min_deletion_THz": cur[1:, i].min(),
                    "max_deletion_THz": cur[1:, i].max(),
                }
            )
        for j, r in enumerate(cur):
            reps.append(
                {
                    "approximation": key,
                    "omitted": int(z["block"][j]),
                    "n": int(z["count"][j]),
                    "ess": z["ess"][j],
                    "converged": bool(z["converged"][j]),
                    "min_THz": r.min(),
                    "Gamma_THz": r[0],
                    "N_THz": min(
                        r[i] for i, v in enumerate(q) if letter("Li160", v) == "N"
                    ),
                    "H_THz": min(
                        r[i] for i, v in enumerate(q) if letter("Li160", v) == "H"
                    ),
                }
            )
    return z, accept, estimates, reps


def grids(e, q, mat):
    qe = e["q"]
    mass = e["mass"]
    axes = e["axes"]
    x = e["frac"]
    h0 = acoustic(e["D"] * RY**2, qe, mass)
    ref = mapping(q, qe)
    for label, v in mat.items():
        u = Fourier(v, q, axes, x)(qe)
        delta = h0 + Fourier(v - h0[ref], q, axes, x)(qe)
        np.testing.assert_allclose(u[ref], v, atol=0.001)
        np.testing.assert_allclose(delta[ref], v, atol=0.001)
        if len(qe) == 8:
            np.testing.assert_allclose(u, delta, atol=1.0e-6)
        yield label, u, delta


def conditional(base=ROOT, full=False, verify=True):
    key, name = "Li160", "Li06"
    path = base / "epc_v1" / name
    out = base / "results" / name
    out.mkdir(exist_ok=True, parents=True)
    original = json.loads((out / "endpoint.json").read_text(encoding="utf-8"))
    assert (original["key"], original["ensemble"], original["N"]) == (key, name, 1536)
    m = np.load(base / "analysis/Li160q2.npz")["mass"]
    refit, accepted, rows, rep = intervals(path, m)
    write_rows(out / "refit_intervals.csv", rows)
    write_rows(out / "refit_blocks.csv", rep)
    trial = np.load(path / "stats.npz")
    q = trial["q"]
    np.testing.assert_allclose(q, refit["q"], atol=1.0e-7)
    mats = {
        "fixed_ordinary": trial["plug"],
        "fixed_cross": trial["cross"],
        "refit_ordinary": refit["ordinary"][0],
        "refit_auxiliary": refit["auxiliary"][0],
    }
    # The direct gap calculation is always conditional on the complete same-mesh
    # spectrum, never on a selection of individual modes.
    min0 = {k: float(minfreq(v, q, m).min()) for k, v in mats.items()}
    common = bool(accepted and original["converged"] and min(min0.values()) > 0.0)
    refit_bound = min(
        float(r["lower_THz"]) for r in rows if r["approximation"] == "ordinary"
    )
    independent = original["assignment"]
    summary = {
        "independent_assignment": independent,
        "accepted_refits": accepted,
        "refit_lowest_bound_THz": refit_bound,
        "lowest_central_THz": min0,
        "fixed_volume_two_checks_positive": bool(
            accepted and independent == "positive" and refit_bound > 0
        ),
        "conditional_gap_prerequisites": common,
        "min_ess_fraction": float(np.min(refit["ess"] / refit["count"])),
    }
    decisions = []
    values = []
    with threadpool_limits(limits=2):
        for tag in ("q2", "q4", "q4k16", "q6k18"):
            e = np.load(base / "analysis" / (key + tag + ".npz"))
            components = list(grids(e, q, mats))
            for j, kind in enumerate(("full_matrix", "correction"), start=1):
                if tag == "q2" and j == 2:
                    continue
                sub = {item[0]: item[j] for item in components}
                st = {k: stability(e, v) for k, v in sub.items()}
                ready = common and all(checks(v) for v in st.values())
                for label, v in sub.items():
                    row = {
                        "material": key,
                        "ensemble": name,
                        "mesh": tag,
                        "interpolation": "direct" if tag == "q2" else kind,
                        "approximation": label,
                    }
                    decisions.append(
                        {**row, **st[label], "jointly_admissible": bool(ready)}
                    )
                    if not ready:
                        continue
                    q1, freq, coupling = spectrum(e, v)
                    np.testing.assert_allclose(q1, e["q"][1:])
                    rebuilt = (
                        coupling
                        * (freq[None] / RY) ** 2
                        * 2
                        * e["dos"][:, None, None]
                        * len(q1)
                    )
                    trace = np.trace(e["G"][1:], axis1=-2, axis2=-1)
                    np.testing.assert_allclose(
                        rebuilt.sum(axis=2).T, trace, atol=5.0e-10
                    )
                    if verify and tag == "q2":
                        verify_solver(freq, coupling[3])
                    np.savez_compressed(
                        out
                        / ("conditional_" + tag + "_" + kind + "_" + label + ".npz"),
                        q=q1,
                        frequency_THz=freq,
                        lambda_per_mode=coupling,
                        sigma_Ry=e["sm"],
                        weight_per_q=1 / len(q1),
                    )
                    for ix, sm in enumerate(e["sm"]):
                        if not full and ix != 3:
                            continue
                        for variant, c in [
                            ("Nq-1", coupling),
                            ("Nq", coupling * len(q1) / (len(q1) + 1)),
                        ]:
                            if variant == "Nq" and ix != 3:
                                continue
                            v0 = pooled(
                                freq,
                                c,
                                e,
                                ix,
                                sm,
                                extra=(
                                    full
                                    and ix == 3
                                    and variant == "Nq-1"
                                    and label == "refit_ordinary"
                                ),
                            )
                            values.append({**row, "normalization": variant, **v0})
    for tag in ("q2", "q4", "q4k16", "q6k18"):
        for w in {r["width_Ry"] for r in values}:
            sc = [
                x["lambda_total"] * x["E2_K"] ** 2
                for x in values
                if x["mesh"] == tag
                and x["normalization"] == "Nq-1"
                and x["width_Ry"] == w
            ]
            if sc:
                np.testing.assert_allclose(sc, sc[0], rtol=1.0e-7)
    summary["all_spectra_positive"] = all(checks(r) for r in decisions)
    summary["conditional_meshes"] = sorted({r["mesh"] for r in values})
    write_rows(out / "refit_meshes.csv", decisions)
    if values:
        write_rows(out / "conditional_gaps.csv", values)
    elif (out / "conditional_gaps.csv").is_file():
        raise RuntimeError("Use a clean output directory to avoid an obsolete table.")
    (out / "refit_status.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary, values


if __name__ == "__main__":
    print(conditional(full=True)[0])
