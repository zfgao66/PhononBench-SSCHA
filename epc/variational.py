"""Fixed-centroid variational check on Li06, with blockwise reoptimization.

This optional replay requires python-sscha and CellConstructor 1.6.2. Use the
original population only, without drawing additional displacements. Deletions
remove the same paired blocks used by the independent curvature assessment.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import sscha.SchaMinimizer as SM
from sscha_replay import build

FACTOR = 109737.36034769034 * 0.0299792458


def as_cartesian(dyn, original, q, masses):
    a = dyn.structure.unit_cell
    np.testing.assert_allclose(a, original["cell"], atol=1.0e-7)
    np.testing.assert_allclose(dyn.structure.coords, original["coords"], atol=1.0e-7)
    reduced = (np.rint(2 * np.asarray(dyn.q_tot) @ a.T).astype(int) % 2) / 2.0
    match = np.linalg.norm(q[:, None] - reduced[None], axis=-1)
    ix = np.argmin(match, axis=1)
    assert len(set(ix)) == len(q) == 8
    assert match.min(axis=1).max() < 1.0e-7
    z = np.repeat(np.sqrt(masses), 3)
    v = np.array(dyn.dynmats)[ix] * FACTOR**2 / np.outer(z, z)
    assert abs(v.imag).max() < 0.001 and np.all(np.isfinite(v))
    v = v.real
    np.testing.assert_allclose(v, v.swapaxes(1, 2), atol=0.001)
    return 0.5 * (v + v.swapaxes(1, 2))


def one(ens, original, data, q, masses, block):
    n = ens.N
    assert n % 16 == 0
    groups = np.arange(n) // (n // 8)
    keep = groups != block
    assert np.all(keep[::2] == keep[1::2])
    # The SSCHA split API preserves whole configurations and their metadata.
    x = ens.split(keep)
    x.update_weights(x.dyn_0, 0.0)
    np.testing.assert_allclose(x.dyn_0.dynmats, original["dyn"], atol=1.0e-8)
    np.testing.assert_allclose(x.u_disps, ens.u_disps[keep], atol=1.0e-8)
    np.testing.assert_allclose(x.forces, ens.forces[keep], atol=1.0e-10)
    assert np.all(x.force_computed)
    np.testing.assert_allclose(x.rho, 1.0, atol=1.0e-5)
    opt = SM.SSCHA_Minimizer(x)
    opt.min_step_dyn = 0.20
    opt.minim_struct = False
    opt.max_ka = 45
    opt.meaningful_factor = 0.20
    opt.kong_liu_ratio = 0.50
    with contextlib.redirect_stdout(io.StringIO()):
        opt.init()
        opt.run(verbose=0)
    accepted = bool(opt.is_converged())
    x.update_weights(opt.dyn, 0.0)
    ess = float(x.get_effective_sample_size())
    w = x.rho.copy()
    assert np.isfinite(w).all() and w.min() > 0.0
    np.testing.assert_allclose(ess, w.sum() ** 2 / np.dot(w, w), rtol=1.0e-6)
    # The original object and the retained trial states are kept distinct.
    np.testing.assert_allclose(ens.dyn_0.dynmats, original["dyn"], atol=1.0e-8)
    t = as_cartesian(opt.dyn, original, q, masses)
    with contextlib.redirect_stdout(io.StringIO()):
        curv = x.get_free_energy_hessian(include_v4=False)
    h = as_cartesian(curv, original, q, masses)
    rho = np.zeros(n)
    rho[keep] = w
    info = {
        "block": block,
        "count": int(x.N),
        "rho": rho,
        "ess": ess,
        "converged": accepted,
        "auxiliary": t,
        "ordinary": h,
    }
    print("Refit", data.name, block, info["count"], accepted, round(ess, 3), flush=True)
    return info


def run(root, name="Li06", just_full=False):
    ens, data = build(root, "Li160", name)
    original = np.load(data / "samples.npz")
    stats = np.load(data / "stats.npz")
    q = stats["q"]
    masses = ens.dyn_0.structure.get_masses_array()
    np.testing.assert_allclose(
        as_cartesian(ens.dyn_0, original, q, masses), stats["trial"], atol=0.001
    )
    results = []
    for block in [-1] if just_full else range(-1, 8):
        results.append(one(ens, original, data, q, masses, block))
    group = {tag: np.stack([c[tag] for c in results]) for tag in results[0]}
    if just_full:
        return group
    group.update(q=q, mass=np.asarray(masses))
    return group


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "epc",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="Write results instead of comparing with archived refits.",
    )
    args = p.parse_args()
    values = run(args.root)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(args.out, **values)
    else:
        with np.load(args.root / "epc_v1/Li06/refit.npz") as r:
            assert set(r.files) == set(values)
            for k, u in values.items():
                if k in ("auxiliary", "ordinary"):
                    np.testing.assert_allclose(u, r[k], atol=5.0e-3, rtol=2.0e-5)
                else:
                    np.testing.assert_allclose(u, r[k], atol=2.0e-5, rtol=2.0e-5)
        print("The variational check agrees with the archived refits.")
