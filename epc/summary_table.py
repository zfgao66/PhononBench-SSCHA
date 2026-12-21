"""Build the two-candidate summary from the exact archived meshes and geometry hashes."""

import csv
import json
from pathlib import Path

import numpy as np
from finterp import ROOT
from report import write_rows

HERE = Path(__file__).resolve().parent


def read(path):
    with Path(path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def selected(key, root=ROOT, folder=HERE):
    meta = json.loads((root / (key + ".json")).read_text(encoding="utf8"))
    name = meta["primary"]
    pop = next(p for p in meta["populations"] if p["id"] == name)
    row = json.loads((root / "results" / name / "endpoint.json").read_text())
    assert pop["n"] == row["N"] and row["assignment"] == meta["commensurate_status"]
    model = next(
        x for x in read(folder / "models/scores.csv") if x["uid"] == "PBE" + key + "r"
    )
    dropped = next(
        x
        for x in read(folder / "models/wc_excluded_fold.csv")
        if x["uid"] == model["uid"]
    )
    assert model["cif_sha256"] == dropped["cif_sha256"]
    trace = read(root / "results" / key / "electronic_trace.csv")
    top = max(
        trace,
        key=lambda r: (int(r["q"]), int(r["k"]), -abs(float(r["width_Ry"]) - 0.02)),
    )
    data = {
        "material": key,
        "screen_id": meta["screen_id"],
        "space_group": meta["space_group"],
        "P_static_GPa": meta["target_static_GPa"],
        "cif_sha256": model["cif_sha256"],
        "WC_model_K": float(model["WC_score_Kscale"]),
        "WC_seed_sd_K": float(model["WC_ensemble_sd"]),
        "JLU_model_K": float(model["JLU_score_Kscale"]),
        "JLU_seed_sd_K": float(model["JLU_ensemble_sd"]),
        "JLU_extrapolation": model["JLU_ood"],
        "WC_excluded_fold_K": float(dropped["mean_K"]),
        "WC_excluded_sd_K": float(dropped["sd_K"]),
        "ensemble": name,
        "atoms": pop["atoms"],
        "configurations": row["N"],
        "P_quantum_GPa": row["P_var"],
        "P_pair_se_GPa": row["pressure_error"],
        "max_centroid_force_eV_A": row["largest_projected_mean_force_norm"],
        "residual_flags": row["n_multiplet_flags"],
        "multiplets": row["n_groups"],
        "ordinary_min_THz": row["min_ordinary"],
        "cross_min_THz": row["min_cross"],
        "raw_interval_criterion": row["raw_criterion"],
        "stationarity_checked_sign": row["assignment"],
        "mesh": top["mesh"],
        "width_Ry": top["width_Ry"],
        "negative_mode_pct": top["modes_negative_pct"],
        "electron_trace_pct": top["trace_negative_pct"],
        "site_control_pct": top["trace_site_blocks_pct"],
        "all_grids_ratio_min": min(float(x["ratio_full_to_site"]) for x in trace),
        "all_grids_ratio_max": max(float(x["ratio_full_to_site"]) for x in trace),
    }
    s = read(root / "results" / name / "sectors.csv")
    for field in ("ordinary", "cross"):
        v = min(float(r[field + "_THz"]) for r in s)
        np.testing.assert_allclose(v, row["min_" + field], atol=1.0e-5)
    assert len(s) == 8
    # Each inequivalent wave vector appears once in this summary. The full
    # star, Cartesian matrices and sampling intervals remain available.
    ends = []
    seen = set()
    for r in s:
        if r["momentum"] in seen:
            continue
        seen.add(r["momentum"])
        ends.append({**r, "material_sign": row["assignment"]})
    assert len(ends) == 3
    return data, ends


def pair(root=ROOT, folder=HERE):
    a, b = zip(*(selected(k, root, folder) for k in ("Li160", "Sr300")), strict=True)
    write_rows(root / "results" / "summary.csv", a)
    write_rows(root / "results" / "sampled_sectors.csv", [r for x in b for r in x])
    write_rows(
        root / "results" / "electronic_trace.csv",
        [
            row
            for k in ("Li160", "Sr300")
            for row in read(root / "results" / k / "electronic_trace.csv")
        ],
    )
