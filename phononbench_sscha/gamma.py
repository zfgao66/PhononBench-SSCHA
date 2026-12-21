"""Count zone-center exclusions and project the SSCHA Hessian onto harmonic sectors."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from .archive import CORE, Benchmark

TOL = 0.1


def minimum(block):
    value = np.linalg.eigvalsh(block)[0]
    return float(np.sign(value) * np.sqrt(abs(value)))


def split(h, f):
    w, v = np.linalg.eigh(h)
    mask = w < -(TOL**2)
    if not mask.any() or mask.all():
        raise ValueError("Expected both negative and retained harmonic subspaces")
    a, b = v[:, mask], v[:, ~mask]
    soft = minimum(a.T @ f @ a)
    other = minimum(b.T @ f @ b)
    full = minimum(f)
    if full >= -TOL:
        group = "pass"
    elif soft < -TOL:
        group = "soft"
    elif other < -TOL:
        group = "complement"
    else:
        group = "mixing"
    return int(mask.sum()), soft, other, full, group


def analyze(data, output):
    with Benchmark(data) as archive:
        entries = archive.rows()
        candidates = [r for r in entries if r["subset"] == "external"]
        refs = [r for r in candidates if r["has_reference"] == "1"]
        unresolved = [r for r in candidates if r["has_reference"] != "1"]
        if not all(float(r["harm_THz"]) < -TOL for r in unresolved):
            raise ValueError("Missing-reference bound assumes harmonic rejections")
        table = Counter(
            (float(r["harm_THz"]) >= -TOL, float(r["cross_THz"]) >= -TOL) for r in refs
        )
        sectors = []
        for r in refs:
            if float(r["harm_THz"]) >= -TOL:
                continue
            h = archive.arrays(r["input_file"])["H"]
            y = archive.arrays(r["target_file"])
            np.testing.assert_allclose(minimum(h), float(r["harm_THz"]), atol=1.0e-4)
            result = {
                k: r[k] for k in ("structure_id", "formula", "metal_pair", "harm_THz")
            }
            for label, key in [("cross", "F"), ("ordinary", "F_ordinary")]:
                count, a, b, full, category = split(h, y[key])
                np.testing.assert_allclose(full, float(r[label + "_THz"]), atol=1.0e-4)
                result["harmonic_negative_modes"] = count
                for suffix, value in [
                    ("soft_THz", a),
                    ("complement_THz", b),
                    ("full_THz", full),
                    ("classification", category),
                ]:
                    result[label + "_" + suffix] = value
            sectors.append(result)
    extra = table[False, True]
    passing = extra + table[True, True]
    n = len(unresolved)
    missed = [r for r in sectors if r["cross_classification"] == "pass"]
    strict = sum(
        float(r["harm_THz"]) < -1
        and min(r["cross_full_THz"], r["ordinary_full_THz"]) > 1
        for r in missed
    )
    assert len(missed) == extra
    print(
        "Rows harmonic, columns SSCHA, reject then pass",
        [[table[i, j] for j in (False, True)] for i in (False, True)],
    )
    print(
        f"Excluded {extra}/{passing} across {len({r['metal_pair'] for r in missed})} metal pairs. Both products >1 THz after harmonic minimum below -1 THz: {strict}."
    )
    print(
        f"Identification interval including {n} missing labels: {extra / passing:.3%} to {(extra + n) / (passing + n):.3%}"
    )
    for label in ["cross", "ordinary"]:
        print(label, dict(Counter(r[label + "_classification"] for r in sectors)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(sectors[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(sectors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CORE)
    parser.add_argument("--out", type=Path, default=Path("outputs/gamma_sectors.csv"))
    args = parser.parse_args()
    analyze(args.data, args.out)
