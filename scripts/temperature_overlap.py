"""Check exposure of the pressure models to the candidate chemistries.

The key (composition, pressure, space group) does not compare full structures.
The training partition here contains only the two temperature targets, never
the phonon references, active learning inputs or general literature records.
"""

import argparse
import collections
import csv
from pathlib import Path

import spglib
from ase.formula import Formula


def read(p):
    with p.open(encoding="utf-8-sig") as inp:
        return list(csv.DictReader(inp))


def symbol(s):
    return s.replace(" ", "").replace("_", "").split(":")[0]


def comp(name):
    return tuple(sorted(Formula(name).reduce()[0].count().items()))


def overlap(hproot, repo):
    t = [
        j for j in read(hproot / "curated" / "registry.csv") if j["role"] == "train_cv"
    ]
    assert collections.Counter(j["protocol"] for j in t) == {"WC": 679, "JLU": 161}
    lookup = {}
    for i in range(1, 531):
        r = spglib.get_spacegroup_type(i)
        lookup[symbol(r.international_short)] = r.number
    out = []
    for file in ["generated", "substitutions"]:
        for sample in read(repo / "screening" / (file + ".csv")):
            meta = {
                k: sample[k]
                for k in ("id", "formula", "P_GPa", "space_group", "cif_sha256")
            }
            y = {"cohort": file, **meta}
            for model in ("WC", "JLU"):
                train = [a for a in t if a["protocol"] == model]
                f = comp(sample["formula"])
                group = sorted(x for x, _ in f if x != "H")
                groups = [j for j in train if sorted(j["group"].split("-")) == group]
                seen = [j for j in groups if comp(j["formula"]) == f]
                assert len(seen) == sum(comp(j["formula"]) == f for j in train)
                atp = [
                    j
                    for j in seen
                    if abs(float(j["p_GPa"]) - float(sample["P_GPa"])) < 1.0e-5
                ]
                samesg = [
                    j
                    for j in atp
                    if lookup[symbol(j["spacegroup"])] == int(sample["space_group"])
                ]
                y.update(
                    {
                        model + "_chemical_group": len(groups),
                        model + "_composition": len(seen),
                        model + "_composition_pressure": len(atp),
                        model + "_composition_pressure_SG": len(samesg),
                        model + "_match_IDs": " ".join(a["uid"] for a in samesg),
                    }
                )
            out.append(y)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hp", type=Path, help="Unpacked v1.0.0 SuperconGNN-HP archive")
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/temperature_overlap.csv")
    )
    args = parser.parse_args()
    rows = overlap(args.hp, Path(__file__).resolve().parents[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Checked", len(rows), "candidate records in both temperature models.")


if __name__ == "__main__":
    main()
