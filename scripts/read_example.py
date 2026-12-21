"""Read the bundled gamma-point task without a GPU or a model checkpoint."""

import json
from pathlib import Path

import numpy as np

base = Path(__file__).resolve().parents[1] / "examples"
row = json.loads((base / "record.json").read_text(encoding="utf-8"))


def signed_modes(matrix):
    values = np.linalg.eigvalsh(matrix)
    return np.sign(values) * np.sqrt(np.abs(values))


with (
    np.load(base / "input.npz", allow_pickle=False) as a,
    np.load(base / "prediction.npz", allow_pickle=False) as p,
    np.load(base / "target.npz", allow_pickle=False) as t,
):
    harmonic = signed_modes(a["H"])
    reference = signed_modes(t["F"])
    corrected = p["mixed"]
    np.testing.assert_allclose(t["delta"], t["F"] - a["H"], atol=1e-7)
    np.testing.assert_allclose(reference, t["cross_THz"], atol=1e-6)
    np.testing.assert_allclose(harmonic, p["harm"], atol=1e-6)
    print(row["formula"], row["p_GPa"], "GPa", row["potential"], row["q_test"])
    print("force probe shape", a["forces_Ry_A"].shape)
    for name, values in [
        ("harm", harmonic),
        ("mixed", corrected),
        ("cross", reference),
    ]:
        np.testing.assert_allclose(values.min(), float(row[name + "_THz"]), atol=1e-6)
        print(f"{name:>8}   minimum {values.min():.4f} THz")
    for name, values in [("harm", harmonic), ("mixed", corrected)]:
        err = np.mean(np.abs(values - reference))
        np.testing.assert_allclose(err, float(row[name + "_mae_THz"]), atol=1e-6)
        print(f"{name:>8}   MAE     {err:.4f} THz")
