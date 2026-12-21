"""Trace the sampled minima, uncertainty intervals and optimizer lineage."""

import numpy as np
from diagnose import centered_force, jackknife, virial
from finterp import ROOT, RY, mapping, minfreq
from report import write_rows


def letter(key, q):
    # Labels refer to the primitive reciprocal basis in the archived QE files.
    k = np.rint(4 * q).astype(int) % 4
    if not k.any():
        return "Gamma"
    if key == "Li160":
        if np.all(k % 2 == 0):
            return "H" if (k == 2).all() else "N"
        if np.all(k % 2 == 1):
            return "P" if (k == k[0]).all() else "Delta"
    if key == "Sr300" and np.all(k % 2 == 0):
        return "X" if (k == 2).sum() == 2 else "L"
    raise ValueError(q)


def sr32f(s, x):
    # Use conventional cubic axes and locate the origin on Sr (4a).
    # The derivative is positive toward increasing 32f coordinate x0 > 1/4.
    assert str(s["key"]) == "Sr300"
    assert s["z"][0] == 38 and len(s["z"]) == 88
    a = 2 * s["cell"][0, 1]
    np.testing.assert_allclose(
        2 * s["cell"], (np.ones((3, 3)) - np.eye(3)) * a, atol=2.0e-6
    )
    origin = s["coords"][0]
    z = (s["center"] - origin) / a
    residual = z - np.rint(z * 2.0) * 0.5
    mask = (np.max(abs(residual), axis=1) < 0.20) & (s["z"] == 1)
    assert mask.sum() == 64
    np.testing.assert_allclose(
        abs(residual[mask]), abs(residual[mask][0, 0]), atol=2.0e-6
    )
    direction = -np.sign(residual[mask]) / np.sqrt(3.0)
    v = np.einsum("nai,ai->n", x["F"][:, mask], direction) / mask.sum()
    d = v.reshape(-1, 2).mean(1)
    f, se = centered_force(s, x)
    np.testing.assert_allclose(
        abs(d.mean()), np.linalg.norm(f, axis=1).max(), atol=1.0e-9
    )
    np.testing.assert_allclose(
        d.std(ddof=1) / np.sqrt(len(d)), np.linalg.norm(se, axis=1).max(), atol=1.0e-9
    )
    return {
        "Sr_origin_x32f": float(0.5 - abs(residual[mask][0, 0])),
        "force_increasing_x_eV_A": float(d.mean()),
        "force_pair_se_eV_A": float(d.std(ddof=1) / np.sqrt(len(d))),
    }


def normal(key, sample, root=ROOT):
    d = root / "epc_v1" / sample
    s = np.load(d / "samples.npz")
    if str(s["key"]) != key:
        raise ValueError("Ensemble mismatch.")
    z = np.load(d / "forces.npz")
    v = np.load(d / "stats.npz")
    q = v["q"]
    tag = "q4k16" if len(q) > 8 else "q2"
    e = np.load(root / "analysis" / (key + tag + ".npz"))
    m = e["mass"]
    np.testing.assert_allclose(v["jk"], jackknife(v, m), rtol=1.0e-5, atol=0.001)
    base = e["D"][mapping(q, e["q"])] * RY**2
    h = minfreq(base, q, m)
    t = minfreq(v["trial"], q, m)
    a = minfreq(v["avg"], q, m)
    pp = virial(s, z)
    f, fe = centered_force(s, z)
    atom_index = int(np.argmax(np.linalg.norm(f, axis=1)))
    out = []
    for i, vec in enumerate(q):
        row = {
            "material": key,
            "ensemble": sample,
            "atoms": len(s["z"]),
            "configurations": len(z["F"]),
            "k_linear": int(z["k"][0]),
            "blocks": int(v["blocks"]),
            "momentum": letter(key, vec),
            "q_fractional": " ".join(f"{x:.4g}" for x in vec),
            "harmonic_mesh": tag,
            "harmonic_THz": h[i],
            "trial_THz": t[i],
            "average_THz": a[i],
        }
        for j, name in enumerate(["ordinary", "cross"]):
            for col, value in zip(
                ["THz", "lower_THz", "upper_THz", "se_THz2"], v["jk"][j, i], strict=True
            ):
                row[name + "_" + col] = value
        out.append(row)
    write_rows(root / "results" / sample / "sectors.csv", out)
    # For a fixed atom the residual vector and component errors are defined in Cartesian axes.
    rows = []
    for i in range(len(f)):
        rows.append(
            {
                "material": key,
                "ensemble": sample,
                "atom": i,
                "x": f[i, 0],
                "y": f[i, 1],
                "z": f[i, 2],
                "se_x": fe[i, 0],
                "se_y": fe[i, 1],
                "se_z": fe[i, 2],
                "norm_eV_per_A": np.linalg.norm(f[i]),
                "norm_largest": int(i == atom_index),
                "P_BO_GPa": pp[0],
                "P_variational_GPa": pp[1],
                "P_pair_se_GPa": pp[2],
            }
        )
    if key == "Sr300":
        value = sr32f(s, z)
        for row in rows:
            row.update(value)
    write_rows(root / "results" / sample / "centroid.csv", rows)
    return out


def lineage(key, cfg, root=ROOT):
    rows = []
    for p in cfg["populations"]:
        name = p["id"]
        d = root / "epc_v1" / name
        s = np.load(d / "samples.npz")
        xx = np.load(d / "forces.npz")
        assert (str(s["key"]), int(s["seed"])) == (key, p["seed"])
        assert len(xx["F"]) == p["n"] and len(s["z"]) == p["atoms"]
        prev = str(s["prev"])
        assert prev == p["prev"]
        row = {
            "material": key,
            "ensemble": name,
            "role": p["role"],
            "previous": prev,
            "seed": p["seed"],
            "samples": p["n"],
            "atoms": p["atoms"],
            "kmesh": " ".join(map(str, p["kmesh"])),
        }
        if prev and "primq" not in s:
            if prev.partition("/")[0] not in {j["id"] for j in cfg["populations"]}:
                raise ValueError(prev)
            src = np.load(root / "epc_v1" / (prev + ".npz"))
            for tag in ("q", "coords", "cell", "dyn"):
                np.testing.assert_allclose(src[tag], s[tag], rtol=1.0e-9, atol=1.0e-9)
        if (d / "min.npz").is_file():
            rho = np.load(d / "min.npz")["rho"]
            assert len(rho) == len(xx["F"])
            row["effective_samples"] = rho.sum() ** 2 / (rho @ rho)
        if (d / "initial.npz").is_file():
            row["initial_fraction"] = float(np.load(d / "initial.npz")["fraction"])
        rows.append(row)
        if p.get("has_stats", False):
            normal(key, name, root)
    write_rows(root / "results" / key / "lineage.csv", rows)
    return rows
