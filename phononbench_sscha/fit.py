"""Refit the frozen primitive-cell and path models from the published pilot tasks."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .archive import CORE, ROOT, Benchmark
from .matrix import build_inputs, fit, sym


def pilot_task(data, row):
    x = data.arrays(row["input_file"])
    h = x["H"]
    features, scale = build_inputs(
        h, x["T0"], x["A"], x["B"], x["U"], x["z"], float(row["p_GPa"]), "5M"
    )
    target = data.arrays(row["target_file"])["F"]
    return {"X": features, "Y": sym((target - h) / scale)}


def folds():
    groups = {}
    with (ROOT / "data/splits/training_ids.csv").open(encoding="utf-8") as src:
        for line in csv.DictReader(src):
            groups.setdefault(line["fold"], []).append(line["structure_id"])
    return groups


def train(data, out):
    memberships = folds()
    with Benchmark(data) as db:
        rows = db.rows()
        pilot = {
            r["structure_id"]: r
            for r in rows
            if r["subset"] == "pilot"
            and r["potential"] == "MatterSim-5M"
            and r["has_reference"] == "1"
        }
        external_pairs = {r["metal_pair"] for r in rows if r["subset"] == "external"}
        if len(pilot) != 64 or set(memberships["all"]) != set(pilot):
            raise ValueError(
                "The 64-task pilot cohort does not match the frozen split."
            )
        if {n for n, r in pilot.items() if r["in_frozen_fit"] == "1"} != set(
            memberships["frozen"]
        ) or len(memberships["frozen"]) != 21:
            raise ValueError("Unexpected external-fit membership.")
        if external_pairs.intersection(r["metal_pair"] for r in pilot.values()):
            raise ValueError("An external metal pair is in the pilot cohort.")
        cohort = {n: pilot_task(db, r) for n, r in pilot.items()}
    learned = {}
    for label, ids in memberships.items():
        if label not in ("all", "frozen"):
            expected = {n for n, r in pilot.items() if r["metal_pair"] != label}
            if set(ids) != expected or len(ids) != len(expected):
                raise ValueError(f"Unexpected membership in {label}")
        examples = [cohort[n] for n in ids]
        learned[label] = {
            model: fit(examples, model).tolist() for model in ("static", "avg", "mixed")
        }

    # The published coefficient values are read only after the fits to check reproduction.
    weights = ROOT / "checkpoints"
    gamma = json.loads((weights / "bench1_weights.json").read_bytes())
    path = json.loads((weights / "transfer_5M.json").read_bytes())
    if set(learned) - {"frozen"} != set(path["fits"]):
        raise ValueError("Unexpected path models.")
    max_diff = 0.0
    for label, params in learned.items():
        entry = gamma if label == "frozen" else path["fits"][label]
        field = "coefficients" if label == "frozen" else "weights"
        if (
            memberships[label]
            != entry["training_ids" if label == "frozen" else "train"]
        ):
            raise ValueError(f"Mismatch in training order for {label}")
        for name, values in params.items():
            diff = float(np.max(np.abs(np.array(values) - entry[field][name])))
            if not np.isfinite(diff) or diff >= 5e-4:
                raise ValueError(f"Coefficient mismatch for {label} {name}: {diff}")
            max_diff = max(max_diff, diff)
        entry[field] = params
    if out.resolve() == weights.resolve():
        raise ValueError(
            "Choose an output directory separate from the released checkpoints."
        )
    out.mkdir(parents=True, exist_ok=True)
    for name, values in [("bench1_weights", gamma), ("transfer_5M", path)]:
        (out / (name + ".json")).write_text(
            json.dumps(values, indent=2) + "\n", encoding="utf-8"
        )
    print(
        f"Reconstructed the 21-task frozen fit and {len(path['fits'])} path fits. Maximum coefficient difference {max_diff:.3g}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=CORE,
        help="Benchmark ZIP or its extracted directory",
    )
    parser.add_argument("--out", type=Path, default=Path("outputs/checkpoints"))
    args = parser.parse_args()
    train(args.data, args.out)
