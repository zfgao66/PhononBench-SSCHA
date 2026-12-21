"""Data integrity checks for the two PBE cells and the pressure overlays."""

import csv
import hashlib
import io
import json
import unittest
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "epc"


def table(path):
    with path.open(encoding="utf-8-sig") as src:
        return list(csv.DictReader(src))


class FollowUp(unittest.TestCase):
    def test_compositions(self):
        audit = table(ROOT / "screening/temperature_overlap.csv")
        for unit, n, t in (("generated", 82, 2), ("substitutions", 24, 3)):
            rows = [r for r in audit if r["cohort"] == unit]
            self.assertEqual(len(rows), n)
            cand = table(ROOT / "screening" / (unit + ".csv"))
            self.assertEqual(
                {(r["id"], r["cif_sha256"]) for r in cand},
                {(r["id"], r["cif_sha256"]) for r in rows},
            )
            self.assertEqual(
                sum(
                    any(
                        int(r[f"{model}_composition_pressure_SG"])
                        for model in ["WC", "JLU"]
                    )
                    for r in rows
                ),
                t,
            )
        self.assertEqual(
            next(r for r in audit if r["id"] == "D02007")["WC_match_IDs"], "WC0371"
        )

    def test_lithium_followup(self):
        path = D / "results" / "Li160"
        outcome = json.loads((path / "endpoint.json").read_text())
        initial = json.loads((path / "Li05_endpoint.json").read_text())
        check = json.loads((path / "refit_status.json").read_text())
        self.assertEqual((initial["ensemble"], initial["N"]), ("Li05", 512))
        self.assertEqual((outcome["ensemble"], outcome["N"]), ("Li06", 1536))
        self.assertEqual(initial["assignment"], "unresolved")
        self.assertEqual(outcome["assignment"], check["independent_assignment"])
        blocks = table(path / "refit_blocks.csv")
        self.assertEqual(len(blocks), 18)
        self.assertEqual({int(r["omitted"]) for r in blocks}, set(range(-1, 8)))
        self.assertTrue(
            all(
                int(r["n"]) == (1536 if int(r["omitted"]) < 0 else 1344) for r in blocks
            )
        )
        converged = all(
            r["converged"] == "True" and float(r["ess"]) >= 0.50 * int(r["n"])
            for r in blocks
        )
        self.assertEqual(check["accepted_refits"], converged)
        intervals = table(path / "refit_intervals.csv")
        self.assertEqual(len(intervals), 16)
        lower = min(
            float(r["lower_THz"]) for r in intervals if r["approximation"] == "ordinary"
        )
        self.assertAlmostEqual(check["refit_lowest_bound_THz"], lower)
        self.assertEqual(
            check["fixed_volume_two_checks_positive"],
            converged and outcome["assignment"] == "positive" and lower > 0.0,
        )
        available = table(path / "refit_meshes.csv")
        self.assertEqual(len(available), 28)
        self.assertEqual(
            len(
                {(r["mesh"], r["interpolation"], r["approximation"]) for r in available}
            ),
            28,
        )
        has_direct = [r for r in available if r["mesh"] == "q2"]
        self.assertEqual(len(has_direct), 4)
        self.assertEqual(
            check["conditional_gap_prerequisites"],
            converged
            and outcome["converged"]
            and all(float(r["min_THz"]) > 0.0 for r in has_direct),
        )
        expected = set()
        for r in available:
            siblings = [
                s
                for s in available
                if (s["mesh"], s["interpolation"]) == (r["mesh"], r["interpolation"])
            ]
            self.assertEqual(len(siblings), 4)
            ready = check["conditional_gap_prerequisites"] and all(
                float(s[k]) > 0
                for s in siblings
                for k in ["min_THz", "fine_min_THz", "near_Gamma_min_THz"]
            )
            self.assertEqual(r["jointly_admissible"], str(ready))
            if ready:
                expected.add((r["mesh"], r["interpolation"], r["approximation"]))
        gap_path = path / "conditional_gaps.csv"
        self.assertEqual(bool(expected), gap_path.is_file())
        self.assertEqual(check["conditional_meshes"], sorted({x[0] for x in expected}))
        if not expected:
            return
        rows = table(gap_path)
        self.assertEqual(len(rows), 9 * len(expected))
        moments = {}
        seen = set()
        for row in rows:
            mode = (row["mesh"], row["interpolation"], row["approximation"])
            self.assertIn(mode, expected)
            sm = float(row["width_Ry"])
            weight = row["normalization"]
            self.assertIn(weight, ("Nq-1", "Nq"))
            self.assertIn(
                sm,
                (
                    [round(0.005 * i, 3) for i in range(1, 9)]
                    if weight == "Nq-1"
                    else [0.020]
                ),
            )
            self.assertNotIn((*mode, sm, weight), seen)
            seen.add((*mode, sm, weight))
            fields = [
                "lambda_total",
                "Elog_K",
                "E2_K",
                "AD_K_mu10",
                "AD_K_mu13",
                "ME_K_mu10",
                "ME_K_mu13",
            ]
            self.assertTrue(
                all(np.isfinite(float(row[k])) and float(row[k]) > 0.0 for k in fields)
            )
            self.assertLessEqual(float(row["Elog_K"]), float(row["E2_K"]) + 1.0e-8)
            z = (row["mesh"], sm, weight)
            value = float(row["lambda_total"]) * float(row["E2_K"]) ** 2
            self.assertAlmostEqual(value / moments.setdefault(z, value), 1.0, places=6)

    def test_cubic_cells(self):
        entries = table(D / "results/summary.csv")
        self.assertEqual({r["screen_id"] for r in entries}, {"D02007", "O00006"})
        digest = dict(
            line.split()[::-1]
            for line in (D / "inputs/SHA256SUMS.txt").read_text().splitlines()
        )
        for r in entries:
            key = r["material"]
            part = D / "inputs" / (key + ".zip")
            self.assertEqual(
                hashlib.sha256(part.read_bytes()).hexdigest(), digest[part.name]
            )
            with zipfile.ZipFile(part) as z:
                meta = json.loads(z.read(key + ".json"))
                self.assertEqual(meta["screen_id"], r["screen_id"])
                self.assertEqual(
                    meta["commensurate_status"], r["stationarity_checked_sign"]
                )
                final = [pop for pop in meta["populations"] if pop["final"]]
                self.assertEqual([p["id"] for p in final], [meta["primary"]])
                self.assertEqual(
                    len({p["seed"] for p in meta["populations"]}),
                    len(meta["populations"]),
                )
                root = "epc_v1/" + meta["primary"] + "/"

                def load(label, root=root, z=z):
                    return np.load(
                        io.BytesIO(z.read(root + label + ".npz")), allow_pickle=False
                    )

                sample = load("samples")
                forces = load("forces")
                self.assertEqual(len(forces["F"]), int(r["configurations"]))
                np.testing.assert_allclose(
                    sample["u"][0::2], -sample["u"][1::2], atol=1.0e-7
                )
                np.testing.assert_array_equal(forces["ix"], np.arange(len(sample["u"])))
                self.assertTrue(np.isfinite(forces["F"]).all())
                stats = load("stats")
                self.assertEqual(stats["jk"].shape, (2, 8, 4))
                self.assertEqual(int(stats["blocks"]), 8)
                np.testing.assert_allclose(
                    stats["plug"], load("library")["ordinary"], rtol=1.0e-6, atol=0.002
                )
                self.assertGreater(
                    np.linalg.eigvalsh(stats["cross"] - stats["plug"]).min(), -1.0e-5
                )
                s = stats["jk"]
                if meta["commensurate_status"] == "positive":
                    self.assertGreater(s[:, :, 1].min(), 0.0)
                    self.assertEqual(int(r["residual_flags"]), 0)
                if meta["commensurate_status"] == "negative":
                    self.assertTrue(np.any(s[:, :, 2].max(axis=0) < 0))
                    self.assertEqual(int(r["residual_flags"]), 0)
            model = D / "models" / "cifs" / ("PBE" + key + "r.cif")
            self.assertEqual(
                hashlib.sha256(model.read_bytes()).hexdigest(), r["cif_sha256"]
            )

    def test_subspace_weights(self):
        t = table(D / "results/electronic_trace.csv")
        self.assertEqual(len(t), 56)
        self.assertEqual(
            len({(r["material"], r["mesh"], r["width_Ry"]) for r in t}), 56
        )
        for r in t:
            m = 21 if r["material"] == "Li160" else 33
            self.assertEqual(int(r["modes"]), (int(r["q"]) ** 3 - 1) * m)
            y = float(r["trace_negative_pct"])
            z = float(r["trace_site_blocks_pct"])
            self.assertLess(abs(float(r["printed_negative_pct"]) - y), 0.00014)
            self.assertAlmostEqual(float(r["ratio_full_to_site"]), y / z, places=8)
            self.assertGreater(y / z, 2.0)
            self.assertLess(y, 100.0)


if __name__ == "__main__":
    unittest.main()
