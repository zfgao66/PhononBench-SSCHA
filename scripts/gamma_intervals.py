"""Rebuild 191 Gamma targets and propagate finite-sample uncertainty.

Eight blocks of independent displacement pairs are deleted in turn. The
cross product within each replicate still uses all distinct PAIRS, unlike a
different estimator formed from the eight block means. Frequencies are in
THz. All intervals condition on the same archived Gaussian distribution.
"""

from __future__ import annotations

import argparse
import csv
import os
import zipfile
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
from gamma_stationarity import MASS_RY, THZ, Bohr, load_npz, operations
from scipy.stats import t

PRODUCTS = ("ordinary", "cross", "ordinary_shifted", "cross_shifted")


def preprocess(a, b, y):
    U = a["U"]
    aux = b["auxiliary"]
    d, V = np.linalg.eigh(aux)
    assert d[0] > 0
    m = np.repeat(np.sqrt(y["masses"] / MASS_RY), 3)
    reco = U.T @ (y["aux"][0].real / np.outer(m, m)) @ U * THZ**2
    np.testing.assert_allclose(reco, aux, atol=1.0e-5)
    q = (y["u"] * m / Bohr) @ U @ V
    f = ((y["forces"] - y["hforce"]).reshape(len(q), -1) * Bohr / m) @ U @ V
    if not np.count_nonzero(y["hforce"]):
        f += q * d / THZ**2
    ix = np.arange(len(q)).reshape(-1, 2)
    if np.max(abs(q[::2] + q[1::2])) > 1.0e-6:
        ix = np.arange(len(q)).reshape(2, -1).T
    np.testing.assert_allclose(q[ix[:, 0]], -q[ix[:, 1]], atol=1.0e-6)
    rep = operations(y["cell"], y["coords"] @ np.linalg.inv(y["cell"]), y["z"], U @ V)
    w = np.sqrt(d) / THZ
    z = q[ix[:, 0]] * (2 * w)
    even = f[ix].mean(axis=1)
    odd = 0.5 * (f[ix[:, 0]] - f[ix[:, 1]])
    return d, V, z, even, odd, w, rep


def accumulate(w, rep, z, even, odd, blocks=8, chunk=8):
    # Store just the sum and the sum of self contractions in each block.
    # The trial inverse covariance and Rydberg mass convention match the
    # released reference labels, including polarization degeneracies.
    assert len(z) % blocks == 0
    r = len(w)
    amp = THZ / np.sqrt(4 * w[:, None] * w[None, :] * (w[:, None] + w[None, :]))
    inv = np.diag(2 * w)
    sl = np.zeros((blocks, r, r * r))
    diagonal = np.zeros((blocks, r, r))
    shift = np.zeros_like(diagonal)
    rt = rep.transpose(0, 2, 1)
    for g, ii in enumerate(np.split(np.arange(len(z)), blocks)):
        x = -(odd[ii].T @ z[ii]) * THZ**2
        shift[g] = (rep @ (0.5 * (x + x.T)) @ rt).mean(axis=0)
        for i in range(0, len(ii), chunk):
            take = ii[i : i + chunk]
            a = (z[take] @ rt).transpose(1, 0, 2)
            f = (even[take] @ rt).transpose(1, 2, 0)
            h = inv - a[:, :, :, None] * a[:, :, None, :]
            v = (f @ h.reshape(len(take), len(rep), -1)).reshape(-1, r, r, r)
            v = (v + v.swapaxes(1, 2) + v.swapaxes(1, 3)) * (amp / (3 * len(rep)))
            v = v.reshape(-1, r, r * r)
            sl[g] += v.sum(axis=0)
            diagonal[g] += (v @ v.transpose(0, 2, 1)).sum(axis=0)
    return sl, diagonal, shift


def signedsqrt(x):
    return np.sign(x) * np.sqrt(abs(x))


def matrix(q, sum_l, selfs, shift, n):
    full = sum_l @ sum_l.T
    ordinary = q - full / n**2
    cross = q - (full - selfs) / (n * (n - 1))
    return np.stack((ordinary, cross, ordinary + shift / n, cross + shift / n))


def case(r, a, b, y, ref, blocks=8):
    d, V, z, even, odd, w, rep = preprocess(a, b, y)
    us = accumulate(w, rep, z, even, odd, blocks)
    n = len(z)
    aux = np.diag(d)
    totals = [u.sum(axis=0) for u in us]
    full = matrix(aux, *totals, n)
    err = 0.0
    for handle, got in zip(("F_ordinary", "F"), full[:2], strict=True):
        reco = V @ got @ V.T
        err = max(err, float(np.max(abs(reco - b[handle]))))
        np.testing.assert_allclose(reco, b[handle], rtol=1.0e-5, atol=2.0e-4)
    point = np.linalg.eigvalsh(full)[:, 0]
    delete = []
    for i in range(blocks):
        cur = [s - u[i] for s, u in zip(totals, us, strict=True)]
        delete.append(np.linalg.eigvalsh(matrix(aux, *cur, n - n // blocks))[:, 0])
    delete = np.array(delete)
    se = delete.std(axis=0, ddof=0) * np.sqrt(blocks - 1)
    pm = t.ppf(0.975, blocks - 1) * se
    out = {
        k: r[k]
        for k in (
            "structure_id",
            "formula",
            "metal_pair",
            "harm_THz",
            "harmonic_pass",
            "harmonic_miss",
        )
    }
    out.update(pairs=n, blocks=blocks, max_abs_matrix_error_THz2=err)
    for j, key in enumerate(PRODUCTS):
        center = signedsqrt(point[j])
        np.testing.assert_allclose(center, float(ref[key + "_THz"]), atol=1.0e-4)
        out[key + "_THz"] = center
        out[key + "_se_THz2"] = se[j]
        out[key + "_lower_THz"] = signedsqrt(point[j] - pm[j])
        out[key + "_upper_THz"] = signedsqrt(point[j] + pm[j])
        out[key + "_deletion_min_THz"] = signedsqrt(delete[:, j].min())
        out[key + "_deletion_max_THz"] = signedsqrt(delete[:, j].max())
    out["two_positive_bounds"] = int((point[:2] - pm[:2]).min() > 0)
    out["four_positive_bounds"] = int((point - pm).min() > 0)
    return out


def run(base, dest, repository):
    with (repository / "benchmark/index.csv").open(encoding="utf-8-sig") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["subset"] == "external" and r["has_reference"] == "1"
        ]
    with (repository / "benchmark/gamma_stationarity.csv").open(
        encoding="utf-8-sig"
    ) as f:
        refs = {r["structure_id"]: r for r in csv.DictReader(f)}
    assert len(rows) == len(refs) == 191
    dest.parent.mkdir(exist_ok=True, parents=True)
    out = []
    with (
        zipfile.ZipFile(base / "PhononBench-SSCHA.zip") as core,
        zipfile.ZipFile(base / "Benchmark-ensembles.zip") as forces,
    ):
        nm = forces.namelist()
        for i, r in enumerate(rows):
            uid = r["structure_id"]
            fl = [
                n
                for n in nm
                if "/" + uid + "_D1_" in n and n.endswith("verify/eval.npz")
            ]
            assert len(fl) == 1
            a = load_npz(core, r["input_file"])
            b = load_npz(core, r["target_file"])
            y = load_npz(forces, fl[0])
            out.append(case(r, a, b, y, refs[uid]))
            if (i + 1) % 20 == 0:
                print(i + 1, "of", len(rows), flush=True)
    with dest.open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(out)
    print(
        "Max absolute matrix reconstruction error in THz^2",
        max(row["max_abs_matrix_error_THz2"] for row in out),
    )
    for criterion in ("two_positive_bounds", "four_positive_bounds"):
        kept = [v for v in out if v[criterion]]
        print(criterion, sum(v["harmonic_pass"] == "0" for v in kept), "of", len(kept))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=Path("downloads"))
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/gamma_intervals.csv")
    )
    args = parser.parse_args()
    run(args.archives, args.output, Path(__file__).resolve().parents[1])
