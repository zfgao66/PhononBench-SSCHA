"""Repeat the two SuperconGNN pressure readouts on the relaxed PBE cells.
Run with the pinned SuperconGNN-HP archive unpacked into a separate directory.
"""

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def leave_group(hp, base, rows, out):
    import numpy as np
    import torch
    from compact_gnn import dostack, infer, readrows

    training = [
        r
        for r in readrows(hp / "curated/registry.csv")
        if r["protocol"] == "WC" and r["role"] == "train_cv"
    ]
    x, g, p, _ = dostack(rows, base / "compact")
    checks = {
        0: "1d46152a30c4b1c588a2365992cb5f767942ac003da101a8ea8e739e5dd43ce4",
        3: "c5459447e7fa35710c13b89db338d7d1b4324c4019a58d9c83505d2142851609",
    }
    results = []
    for i, row in enumerate(rows):
        group = "Li" if "Li" in row["uid"] else "Sr"
        members = [r for r in training if r["group"] == group]
        folds = {int(r["fold"]) for r in members}
        if len(folds) != 1:
            raise ValueError("Inconsistent group assignment.")
        k = folds.pop()
        path = hp / "hp_compact" / f"WC_split{k}.pt"
        if sha(path) != checks[k]:
            raise ValueError("Unexpected split weights.")
        states = torch.load(path, map_location="cpu", weights_only=True)
        values = np.array([infer(x, g, p, state)[i] for state in states])
        if len(values) != 5:
            raise ValueError("Expected five temperature estimates.")
        results.append(
            dict(
                uid=row["uid"],
                cif_sha256=row["cif_sha256"],
                excluded_fold=k,
                chemical_group=group,
                records_in_group=len(members),
                mean_K=float(values.mean()),
                sd_K=float(values.std(ddof=1)),
                **{f"member_{j + 1}_K": float(z) for j, z in enumerate(values)},
            )
        )
    with (out / "wc_excluded_fold.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, list(results[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    ref = base / "wc_excluded_fold.csv"
    if ref.exists():
        old = readrows(ref)
        for r2, r1 in zip(results, old, strict=True):
            assert r2["uid"] == r1["uid"]
            for key in [f for f in r2 if f.endswith("_K")]:
                np.testing.assert_allclose(r2[key], float(r1[key]), atol=0.002)
    print(
        "Held-out WC folds",
        [(r["uid"], r["excluded_fold"], round(r["mean_K"], 2)) for r in results],
    )


def replay(hp, base):
    base = Path(base).resolve()
    hp = Path(hp).resolve()
    for model, expected in [
        ("WC", "19c559290696ef03563568d8f055d0a79e584f764bea1f09bf33c3c847882335"),
        ("JLU", "5e20f8ee886b0b3be24e60c5cf323bbfb4a8c36a463d91002e98403567cfeced"),
    ]:
        if sha(hp / "hp_compact" / (model + "_fit.pt")) != expected:
            raise ValueError(f"{model} checkpoint does not match the paper.")
    sys.path.insert(0, str(hp))
    old = Path.cwd()
    try:
        os.chdir(hp)
        from score_hp import predict

        with (base / "scores.csv").open(encoding="utf8") as r:
            ref = list(csv.DictReader(r))
        rows = [
            {key: r[key] for key in ("uid", "formula", "p_GPa", "cif_sha256")}
            for r in ref
        ]
        for row in rows:
            if sha(base / "cifs" / (row["uid"] + ".cif")) != row["cif_sha256"]:
                raise ValueError("Structure digest mismatch.")
        out = base.parents[1] / "outputs" / "epc" / "results" / "pressure_models.csv"
        out.parent.mkdir(exist_ok=True, parents=True)
        predict(rows, base / "compact", out)
        leave_group(hp, base, rows, out.parent)
        for row, z in zip(rows, ref, strict=True):
            for head in ("WC", "JLU"):
                for field in ("score_Kscale", "ensemble_sd", "q95", "distance"):
                    name = head + "_" + field
                    if abs(float(row[name]) - float(z[name])) > 0.002:
                        raise ValueError(name)
                if row[head + "_ood"] != z[head + "_ood"]:
                    raise ValueError("Domain flags do not agree.")
            print(
                row["uid"],
                round(row["WC_score_Kscale"], 3),
                round(row["JLU_score_Kscale"], 3),
            )
        print("Pressure-model predictions only. They are not EPC results.")
    finally:
        os.chdir(old)
        sys.path.pop(0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("hp", type=Path, help="Path to unpacked SuperconGNN-HP archive")
    replay(cli.parse_args().hp, Path(__file__).resolve().parent / "models")
