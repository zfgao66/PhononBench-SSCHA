"""Paired PBE forces, zero-T quantum stress and static phonon matrices."""

import numpy as np
import spglib
from ase.units import GPa, Rydberg
from estimator import MA, force_tensors
from finterp import ROOT, mapping, minfreq, sroot
from nestedcell import unfold
from scipy.stats import t


def virial(s, x):
    F = x["F"]
    p = x["stress"][:, :3].mean(axis=1)
    V = abs(np.linalg.det(s["scell"]))
    val = p - (s["u"] * F).sum(axis=(1, 2)) / V / GPa / 3
    pairs = val.reshape(-1, 2).mean(1)
    return (
        float(p.mean()),
        float(val.mean()),
        float(pairs.std(ddof=1) / np.sqrt(len(pairs))),
    )


def centered_force(s, x):
    # Mean force in the centroid space. Average over all primitive translations
    # and project onto the space-group-invariant internal coordinates.
    a = s["cell"]
    u = s["coords"] @ np.linalg.inv(a)
    dx = s["center"] @ np.linalg.inv(a)
    ix = mapping(dx, u)
    F = x["F"]
    z = np.array([s["z"][ix == j][0] for j in range(len(u))])
    g = spglib.get_symmetry((a, u, z), symprec=1.0e-5)
    av = np.array([F[:, ix == i, :].mean(1) for i in range(len(u))]).transpose(1, 0, 2)
    val = np.zeros_like(av)
    for R, shift in zip(g["rotations"], g["translations"]):
        ii = mapping(u @ R.T + shift, u)
        val[:, ii] += av @ (a.T @ R @ np.linalg.inv(a.T)).T
    val /= len(g["rotations"])
    v = val.reshape(-1, 2, len(u), 3).mean(1)
    f = v.mean(0)
    err = v.std(axis=0, ddof=1) / np.sqrt(len(v))
    return f, err


def assemble(s, x, mass):
    n = len(s["coords"])
    z = np.array(
        [
            s["z"][
                mapping(
                    s["coords"] @ np.linalg.inv(s["cell"]),
                    s["center"] @ np.linalg.inv(s["cell"]),
                )[i]
            ]
            for i in range(n)
        ]
    )
    assert len(mass) == n
    F = x["F"]
    return {
        "cell": s["cell"],
        "coords": s["coords"],
        "superpos": s["center"],
        "q": s["q"],
        "z": z,
        "superz": s["z"],
        "masses": mass * MA,
        "aux": s["dyn"],
        "u": s["u"].reshape(len(F), -1),
        "hforce": np.zeros_like(F),
        "forces": (F - F.mean(axis=1, keepdims=True)) / Rydberg,
    }


def assess(s, x, mass, blocks=8, center=False):
    r = force_tensors(
        assemble(s, x, mass), blocks=blocks, center=center, delete_block=True
    )
    d = {
        "q": np.array([a["q"] for a in r]),
        "blocks": blocks,
        "deletion": np.array([a["deletion"] for a in r]),
    }
    for field in ["trial", "avg", "plug", "cross", "jack", "avgblocks"]:
        d[field] = np.array([a["U"] @ a[field] @ a["U"].T for a in r])
    return d


def primitive(s, r):
    if "U" not in s:
        return r
    out = {"q": s["primq"], "blocks": r["blocks"]}
    for field in ("trial", "avg", "plug", "cross", "jack", "avgblocks"):
        z = r[field]
        shape = (len(out["q"]),) + z.shape[1:-2] + (21, 21)
        Z = z.reshape(len(z), -1, *z.shape[-2:])
        out[field] = (
            np.array([unfold(s, w) for w in Z.swapaxes(0, 1)])
            .swapaxes(0, 1)
            .reshape(shape)
        )
    return out


def jackknife(v, mass):
    q = v["q"]
    b = int(v["blocks"])
    ans = []
    for j, key in enumerate(("plug", "cross")):
        p = minfreq(v[key], q, mass)
        w = np.array([minfreq(d, q, mass) for d in v["jack"][:, j].swapaxes(0, 1)])
        w = np.sign(w) * w**2
        se = np.std(w, axis=0, ddof=0) * np.sqrt(b - 1)
        delta = se * t.ppf(0.975, b - 1)
        sq = p * abs(p)
        ans.append(np.stack([p, sroot(sq - delta), sroot(sq + delta), se], axis=-1))
    return np.asarray(ans)


def summary(key, name, blocks=8, field="forces", center=False, root=ROOT, save=True):
    import torch

    torch.set_num_threads(2)
    src = root / "epc_v1" / name
    s = np.load(src / "samples.npz")
    x = np.load(src / (field + ".npz"))
    m = np.load(root / "analysis" / (key + "q2.npz"))["mass"]
    mass = s["masses"] if "U" in s else m
    f, er = centered_force(s, x)
    i = np.linalg.norm(f, axis=1).argmax()
    print(
        name,
        "P BO/quantum/SE",
        np.round(virial(s, x), 3),
        "Fmax mean/SE",
        i,
        f[i].round(4),
        er[i].round(4),
    )
    v = assess(s, x, mass, blocks, center)
    print(
        "residual",
        np.linalg.norm(v["trial"] - v["avg"]) / np.linalg.norm(v["trial"]),
        np.linalg.norm(v["avgblocks"].std(axis=1, ddof=1) / np.sqrt(blocks))
        / np.linalg.norm(v["trial"]),
    )
    v = primitive(s, v)
    print(
        "min trial/average",
        minfreq(v["trial"], v["q"], m).round(2),
        minfreq(v["avg"], v["q"], m).round(2),
    )
    info = jackknife(v, m)
    for tag, dat in zip(("ordinary", "cross"), info):
        print(tag, "min,lo,hi (THz)", np.unique(dat[:, :3].round(3), axis=0).tolist())
    if save:
        np.savez_compressed(
            src / ("stats_c.npz" if center else "stats.npz"), **v, jk=info
        )
    return v
