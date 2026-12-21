"""Stationarity checks for all 191 external Gamma references."""

from __future__ import annotations

import argparse
import csv
import io
import os
import zipfile
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
import numpy as np
import spglib
from ase.units import Bohr
from scipy.stats import t

MASS_RY = 0.0010971597816586067
THZ = 109737.36034769034 * 0.0299792458


def load_npz(z, name):
    with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def operations(cell, frac, z, U):
    ops = spglib.get_symmetry((cell, frac, z), symprec=1.0e-5)
    out = []
    for R, t0 in zip(ops["rotations"], ops["translations"]):
        gap = frac @ R.T + t0
        d = gap[:, None] - frac[None, :]
        e = np.linalg.norm(d - np.rint(d), axis=-1)
        assert e.min(axis=1).max() < 1.0e-4
        P = np.eye(len(z))[:, e.argmin(axis=1)]
        T = cell.T @ R @ np.linalg.inv(cell.T)
        out.append(U.T @ np.kron(P, T) @ U)
    return np.array(out)


def inspect_case(r, a, b, y):
    # a stores the harmonic reference and the basis definition. Only the
    # independently sampled validation forces in y enter the residual.
    U = a["U"]
    h = a["H"]
    aux = b["auxiliary"]
    f = np.sqrt(np.linalg.eigvalsh(aux))
    v, V = np.linalg.eigh(aux)
    assert f[0] > 0
    m = np.repeat(np.sqrt(y["masses"] / MASS_RY), 3)
    reco = U.T @ (y["aux"][0].real / np.outer(m, m)) @ U * THZ**2
    np.testing.assert_allclose(reco, aux, atol=1.0e-5)
    u = y["u"] * m / Bohr
    F = (y["forces"] - y["hforce"]).reshape(len(u), -1) * Bohr / m
    q = u @ U @ V
    residual = F @ U @ V
    if not np.count_nonzero(y["hforce"]):
        residual += q * v / THZ**2
    if np.max(abs(q[::2] + q[1::2])) < 1.0e-6:
        ix = np.arange(len(q)).reshape(-1, 2)
    else:
        ix = np.arange(len(q)).reshape(2, -1).T
    np.testing.assert_allclose(q[ix[:, 0]], -q[ix[:, 1]], atol=1.0e-6)
    tmode = q[ix[:, 0]] * (2 * f / THZ)
    odd = 0.5 * (residual[ix[:, 0]] - residual[ix[:, 1]])
    d = -odd.T @ tmode / len(ix) * THZ**2
    R = operations(y["cell"], y["coords"] @ np.linalg.inv(y["cell"]), y["z"], U @ V)
    avg = np.mean(R @ ((d + d.T) / 2) @ R.transpose(0, 2, 1), axis=0)
    eta = np.linalg.norm(avg / np.sqrt(np.outer(v + 100, v + 100))) / np.sqrt(len(v))
    # Replace just the residual of the first derivative condition as a
    # sensitivity test. These are diagnostics, not new SSCHA solutions.
    AminusT = V @ avg @ V.T

    def signed_min(matrix):
        x = np.linalg.eigvalsh(matrix)[0]
        return float(np.sign(x) * np.sqrt(abs(x)))

    # Trial subspaces are defined before looking at the validation forces.
    groups = np.split(np.arange(len(v)), np.flatnonzero(np.diff(v) > 1.0e-4) + 1)
    z = []
    p = []
    for g in groups:
        a0 = (-odd[:, g] * tmode[:, g]).mean(axis=1) * THZ**2
        scale = a0.std(ddof=1) / np.sqrt(len(a0))
        z.append(float(a0.mean() / scale))
        p.append(2 * t.sf(abs(z[-1]), len(a0) - 1))
    # The first Holm rejection equals the Bonferroni test at the same level.
    out = {
        "structure_id": r["structure_id"],
        "harmonic_miss": int(r["harmonic_miss"]),
        "pairs": len(ix),
        "eta": float(eta),
        "cross_THz": signed_min(b["F"]),
        "ordinary_THz": signed_min(b["F_ordinary"]),
        "cross_shifted_THz": signed_min(b["F"] + AminusT),
        "ordinary_shifted_THz": signed_min(b["F_ordinary"] + AminusT),
        "trial_multiplets": len(groups),
        "max_abs_t": float(np.max(np.abs(z))),
        "any_Holm_005": int(min(p) * len(p) < 0.05),
    }
    v0, W = np.linalg.eigh(h)
    neg = v0 < -(0.1**2)
    if neg.any():
        P = V.T @ W[:, neg]
        P = P @ P.T
        S = np.mean(R.transpose(0, 2, 1) @ P @ R, axis=0)
        shifts = -np.sum((odd @ S) * tmode, axis=1) * THZ**2 / neg.sum()
        np.testing.assert_allclose(
            np.sum(P * avg) / neg.sum(), shifts.mean(), atol=1.0e-6
        )
        se = shifts.std(ddof=1) / np.sqrt(len(ix))
        out.update(
            soft_rank=int(neg.sum()),
            soft_residual_THz2=float(shifts.mean()),
            soft_se_THz2=float(se),
            soft_t=float(shifts.mean() / se),
        )
    else:
        out.update(soft_rank=0, soft_residual_THz2="", soft_se_THz2="", soft_t="")
    return out


def run(base, dest, repository):
    with (repository / "benchmark/index.csv").open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["subset"] == "external" and r["has_reference"] == "1"
        ]
    assert len(rows) == 191
    out = []
    with (
        zipfile.ZipFile(base / "PhononBench-SSCHA.zip") as core,
        zipfile.ZipFile(base / "Benchmark-ensembles.zip") as forces,
    ):
        names = forces.namelist()
        for r in rows:
            uid = r["structure_id"]
            fl = [
                n
                for n in names
                if "/" + uid + "_D1_" in n and n.endswith("verify/eval.npz")
            ]
            assert len(fl) == 1, (uid, fl)
            a, b, y = (
                load_npz(core, "inputs/external/" + uid + ".npz"),
                load_npz(core, "targets/external/" + uid + ".npz"),
                load_npz(forces, fl[0]),
            )
            out.append(inspect_case(r, a, b, y))
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(out)
    for tag, rw in (("all", out), ("missed", [r for r in out if r["harmonic_miss"]])):
        print(
            tag,
            len(rw),
            "eta median and max",
            np.round([np.median([r["eta"] for r in rw]), max(r["eta"] for r in rw)], 5),
            "eta<0.10",
            sum(r["eta"] < 0.10 for r in rw),
            "Holm flags",
            sum(r["any_Holm_005"] for r in rw),
            "soft |t|>3",
            sum(r["soft_rank"] > 0 and abs(r["soft_t"]) > 3 for r in rw),
        )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("downloads"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/gamma_stationarity.csv")
    )
    args = parser.parse_args()
    run(args.archives, args.output, Path(__file__).resolve().parents[1])
