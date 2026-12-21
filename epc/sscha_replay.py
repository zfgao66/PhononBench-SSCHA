"""Optional python-sscha replay with the original fixed pairs and their PBE forces.

Run reproduce.py first to extract and hash-check both archives. Run this check
separately in an environment with python-sscha 1.6.2 and CellConstructor 1.6.2.
Input units are Angstrom and eV. Matrices use the QE Rydberg convention.
"""

import argparse
import contextlib
import io
from pathlib import Path

import cellconstructor.Phonons as CP
import numpy as np
import sscha.Ensemble as SE
import sscha.SchaMinimizer as SM
from ase.units import Rydberg


def build(root, key, name):
    data = root / "epc_v1" / name
    sample = np.load(data / "samples.npz")
    forces = np.load(data / "forces.npz")
    if "primq" in sample:
        raise ValueError(
            "The transferred conventional cell is not an optimization sample."
        )
    prefix = root / "jobs" / ("e" + key + "q2io") / "hyd.dyn"
    irr = int(Path(str(prefix) + "0").read_text().splitlines()[1])
    dyn = CP.Phonons(str(prefix), irr)
    dyn.Symmetrize()
    np.testing.assert_allclose(dyn.q_tot, sample["q"], atol=1.0e-8)
    np.testing.assert_allclose(dyn.structure.unit_cell, sample["cell"], atol=1.0e-8)
    dyn.structure.coords = sample["coords"].copy()
    dyn.dynmats = [m.copy() for m in sample["dyn"]]
    sc = dyn.GetSupercell()
    np.testing.assert_array_equal(sc, [2, 2, 2])
    initial = dyn.structure.generate_supercell(sc)
    np.testing.assert_allclose(initial.coords, sample["center"], atol=1.0e-7)
    structs = []
    for u in sample["u"]:
        s = initial.copy()
        s.coords += u
        structs.append(s)
    e = SE.Ensemble(dyn, 0, sc)
    e.init_from_structures(structs)
    e.update_weights(dyn, 0)
    np.testing.assert_allclose(
        e.u_disps, sample["u"].reshape(e.u_disps.shape), atol=1.0e-8
    )
    F = forces["F"]
    e.forces[:] = (F - F.mean(axis=1, keepdims=True)) / Rydberg
    e.energies[:] = forces["E"] / Rydberg
    e.force_computed[:] = True
    return e, data


def verify(root, key, name):
    e, data = build(root, key, name)
    if (data / "initial.npz").is_file():
        target = np.load(data / "initial.npz")
        alpha = float(target["fraction"])
        grad = e.get_preconditioned_gradient(verbose=False)
        updated = e.dyn_0.Copy()
        updated.dynmats = [
            np.asarray(h - alpha * g, dtype=complex)
            for h, g in zip(updated.dynmats, grad)
        ]
        updated.Symmetrize()
        msg = f"initial fraction {alpha}"
    elif (data / "min.npz").is_file():
        target = np.load(data / "min.npz")
        opt = SM.SSCHA_Minimizer(e)
        opt.min_step_dyn = 0.20
        opt.minim_struct = False
        opt.max_ka = 35 if name in ("Li02", "Sr02") else 45
        opt.meaningful_factor = 0.25 if name in ("Li02", "Sr02") else 0.20
        opt.kong_liu_ratio = 0.50
        with contextlib.redirect_stdout(io.StringIO()):
            opt.init()
            opt.run(verbose=0)
        updated = opt.dyn
        np.testing.assert_allclose(e.rho, target["rho"], atol=5.0e-5, rtol=5.0e-5)
        msg = f"accepted {opt.is_converged()} effective sample size {e.get_effective_sample_size():.4f}"
    else:
        raise ValueError("Select a force-constant update, not its validation ensemble.")
    delta = float(np.max(np.abs(np.asarray(updated.dynmats) - target["dyn"])))
    print(name, msg, "max force-constant difference (Ry/Bohr^2)", delta, flush=True)
    np.testing.assert_allclose(updated.dynmats, target["dyn"], rtol=2.0e-5, atol=2.0e-6)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "sample", nargs="+", help="Population IDs, e.g. Li01 Li02 Li03 Li04"
    )
    ap.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "outputs" / "epc",
    )
    args = ap.parse_args()
    for sample in args.sample:
        if (
            len(sample) != 4
            or sample[:2] not in ("Li", "Sr")
            or not sample[2:].isdigit()
        ):
            raise ValueError(sample)
        verify(args.root, "Li160" if sample[:2] == "Li" else "Sr300", sample)
