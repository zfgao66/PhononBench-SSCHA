"""Rebuild the retained material list from archived harmonic and corrected minima."""

import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 0.10


def read(name):
    with (ROOT / "screening" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def select():
    selected = {}
    counts = Counter()
    rows = read("all_structures.csv")
    if len(rows) != 2276 or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Unexpected screening IDs")
    for row in rows:
        branch = "harmonic"
        if float(row["harmonic_THz"]) < -TOLERANCE:
            branch = "retained" if float(row["model_THz"]) >= -TOLERANCE else "rejected"
        if row["branch"] != branch:
            raise ValueError(f"Branch mismatch for {row['uid']}")
        counts[branch] += 1
        if branch == "retained":
            selected[row["uid"]] = row

    # Join the published CIF paths only after identifying the selection.
    catalog = read("generated.csv")
    if len(catalog) != len(selected) or set(selected) != {r["id"] for r in catalog}:
        raise ValueError("Selected IDs differ from the published catalog")
    for row in catalog:
        raw = selected[row["id"]]
        if raw["geometry_sha256"] != row["cif_sha256"] or float(raw["p_GPa"]) != float(
            row["P_GPa"]
        ):
            raise ValueError(f"Geometry mismatch for {row['id']}")
        for src, dest in [
            ("harmonic_THz", "harmonic_min_THz"),
            ("model_THz", "corrected_min_THz"),
            ("WC_K", "Tc_WC_K"),
            ("JLU_K", "Tc_JLU_K"),
        ]:
            if abs(float(raw[src]) - float(row[dest])) > 0.00501:
                raise ValueError(f"Value mismatch for {row['id']} in {dest}")
    return catalog, counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/generated.csv"))
    dest = parser.parse_args().out
    if dest.resolve().is_relative_to((ROOT / "screening").resolve()):
        raise SystemExit(
            "Choose an output folder outside the published screening tables."
        )
    kept, summary = select()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=kept[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(kept)
    print(dict(summary))
    print(len(kept), "retained records in", dest)
