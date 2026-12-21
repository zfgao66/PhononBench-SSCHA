"""Predict the phonon path of a P6/mmm AB2H24 probe at 0 K using frozen 5M weights."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ase.data import chemical_symbols
from phonopy import Phonopy
from phonopy.structure.atoms import PhonopyAtoms

from .dispersion import bands, designation, inverse, pathpoints, segments
from .matrix import build_inputs, corrected, freq, pair_id

ROOT = Path(__file__).resolve().parents[1]
PROBES = ROOT / "examples" / "probes"
WEIGHTS = ROOT / "checkpoints" / "transfer_5M.json"


def to_csv(file, rows):
    with open(file, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def predict_response(data, pos, pressure, pack):
    z = data["z"]
    masses = data["masses"]
    assert len(z) == 27 and z[1] == z[2] and z[0] != z[1] and np.all(z[3:] == 1)
    assert (
        150 <= pressure <= 300
        and np.max(abs(pos @ data["cell"] - data["coords"])) < 1.0e-5
    )
    a, b = [chemical_symbols[i] for i in z[:2]]
    pair = pair_id(a, b)
    which = pair if pair in pack["fits"] else "all"
    fit = pack["fits"][which]
    weights = fit["weights"]
    assert not any(k.startswith((a + b + "p", b + a + "p")) for k in fit["train"])
    grid = []
    result = []
    mats = {k: [] for k in ("harm", "static", "avg", "mixed", "center")}
    for i in range(8):
        H, T, U, q, A, B, Bc = [
            data[k + str(i)] for k in ["H", "T", "U", "q", "A", "B", "Bc"]
        ]
        assert (
            np.max(
                abs(
                    np.linalg.eigvalsh(T)
                    - np.sort(np.maximum(abs(np.linalg.eigvalsh(H)), 36))
                )
            )
            < 1.0
        )
        grid.append(q)
        entry = {
            "iq": i,
            "label": designation(q, 191),
            "qx": q[0],
            "qy": q[1],
            "qz": q[2],
        }
        for c, BB in [(False, B), (True, Bc)]:
            X, D = build_inputs(H, T, A, BB, U, z, pressure, "5M")
            row = {"H": H, "A": A, "B": BB, "T": T, "X": X, "D": D}
            for m in ["center"] if c else ["harm", "static", "avg", "mixed"]:
                name = "mixed" if c else m
                mat = corrected(row, weights.get(name), name)
                mats[m].append(U @ mat @ U.T)
                entry[m] = float(freq(mat)[0])
        result.append(entry)
    ph = Phonopy(
        PhonopyAtoms(numbers=z, cell=data["cell"], scaled_positions=pos, masses=masses),
        np.diag([2, 2, 2]),
        primitive_matrix=np.eye(3),
    )
    qgrid = np.array(grid)
    path = pathpoints()
    summary = {
        "formula": a + b + "2H24",
        "pressure_GPa": pressure,
        "temperature_K": 0,
        "fit": which,
        "ntrain": len(fit["train"]),
        "screen": "5M 2x2x2 interpolated path",
        "epsilon_THz": pack["epsilon_THz"],
    }
    dest = {
        "path": path,
        "grid": qgrid,
        "cell": data["cell"],
        "pos": pos,
        "z": z,
        "masses": masses,
    }
    branch = []
    for i, q in enumerate(path):
        branch.append(
            {
                "segment": segments[i // 21],
                "step": i % 21,
                "qx": q[0],
                "qy": q[1],
                "qz": q[2],
            }
        )
    for name, y in mats.items():
        ph.force_constants = inverse(ph, qgrid, y)
        allmodes, without_translations = bands(ph, path)
        v = without_translations[:, 0]
        for i, x in enumerate(v):
            branch[i][name] = x
        dest["D_" + name] = np.array(y)
        dest[name] = allmodes
        summary[name + "_minimum_THz"] = float(v.min())
        summary[name + "_segment"] = segments[int(v.argmin()) // 21]

    def keep(key):
        return summary[key + "_minimum_THz"] >= -pack["epsilon_THz"]

    summary["decision"] = (
        ("retain_harmonic" if keep("mixed") else "inspect_predicted_softening")
        if keep("harm")
        else ("explicit_SSCHA_requested" if keep("mixed") else "not_selected")
    )
    # A separate, post-hoc review request. It cannot change the primary decision.
    summary["additional_SSCHA_review"] = bool(
        not keep("harm") and not keep("mixed") and keep("avg")
    )
    summary["variant_agreement"] = (
        len({keep(x) for x in ("avg", "mixed", "center")}) == 1
    )
    summary["scope"] = (
        "Prediction only. No claim about thermodynamic stability, electron-phonon coupling or Tc."
    )
    return summary, result, branch, dest


def path_positions(name, pressure):
    with np.load(ROOT / "data" / "path_positions.npz", allow_pickle=False) as positions:
        if name not in positions.files or pressure != 300:
            raise ValueError(
                "Use an original 300 GPa inputs/path probe with its unmodified filename."
            )
        return positions[name]


def run_probe(probe, pressure, weights=WEIGHTS):
    """Read the model inputs only. No reference Hessian is accessed."""
    if not __debug__:
        raise RuntimeError(
            "Run without -O so physical consistency checks remain enabled."
        )
    if pressure != 300:
        raise ValueError("The supplied path probes correspond to 300 GPa.")
    pack = json.loads(Path(weights).read_text(encoding="utf-8"))
    with np.load(probe, allow_pickle=False) as data:
        # Use the original fractional coordinates. Re-solving at cell boundaries
        # can change the image convention used in Fourier interpolation.
        pos = path_positions(Path(probe).stem, pressure)
        return predict_response(data, pos, float(pressure), pack)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    names = sorted(p.stem for p in PROBES.glob("*.npz"))
    group.add_argument("--case", choices=names + ["all"], help="Bundled 300 GPa probe")
    group.add_argument(
        "--input", type=Path, help="An inputs/path NPZ from the benchmark"
    )
    parser.add_argument("--pressure", type=float, help="Pressure in GPa for --input")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument(
        "--out", "--output", type=Path, default=Path("outputs/predictions")
    )
    args = parser.parse_args()
    if args.input is not None:
        if args.pressure is None:
            parser.error("--input requires the pressure from the benchmark index")
        jobs = [(args.input, args.pressure)]
    else:
        if args.pressure is not None:
            parser.error("The bundled --case probes have a fixed pressure of 300 GPa")
        cases = names if args.case == "all" else [args.case]
        jobs = [(PROBES / (case + ".npz"), 300.0) for case in cases]
    for probe, pressure in jobs:
        summary, grid, path, arrays = run_probe(probe, pressure, args.weights)
        directory = args.out / probe.stem
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        to_csv(directory / "mesh_minima.csv", grid)
        to_csv(directory / "path_minima.csv", path)
        np.savez_compressed(directory / "phonons.npz", **arrays)
        print(
            f"{probe.stem}  {summary['harm_minimum_THz']:+.4f} -> {summary['mixed_minimum_THz']:+.4f} THz  {summary['decision']}"
        )


if __name__ == "__main__":
    main()
