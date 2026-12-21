"""CPU checks for the model, fixed cohorts, and material selection."""

import csv
import unittest
from pathlib import Path

import numpy as np

from phononbench_sscha.fit import folds
from phononbench_sscha.inference import PROBES, run_probe
from scripts.reproduce_screening import select

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


class PaperTests(unittest.TestCase):
    def test_variational_residuals(self):
        rows = read("benchmark/gamma_stationarity.csv")
        baseline = {
            r["structure_id"]: r
            for r in read("benchmark/index.csv")
            if r["subset"] == "external" and r["has_reference"] == "1"
        }
        self.assertEqual(len(rows), 191)
        self.assertEqual({r["structure_id"] for r in rows}, set(baseline))
        keys = (
            "cross_THz",
            "ordinary_THz",
            "cross_shifted_THz",
            "ordinary_shifted_THz",
        )
        passes = [r for r in rows if min(float(r[k]) for k in keys) > 0]
        self.assertEqual(len(passes), 130)
        robust = [
            r for r in passes if float(baseline[r["structure_id"]]["harm_THz"]) < -0.1
        ]
        self.assertEqual(len(robust), 44)
        self.assertEqual(
            sum(
                float(baseline[r["structure_id"]]["harm_THz"]) < -1
                and min(float(r[k]) for k in keys) > 1
                for r in robust
            ),
            40,
        )
        for r in rows:
            original = baseline[r["structure_id"]]
            self.assertAlmostEqual(
                float(r["cross_THz"]), float(original["cross_THz"]), places=6
            )
            self.assertEqual(original["harmonic_miss"], r["harmonic_miss"])

    def test_frozen_ids(self):
        rows = read("benchmark/index.csv")
        self.assertEqual(len(rows), 549)
        self.assertEqual(sum(int(r["has_reference"]) for r in rows), 394)
        self.assertEqual(
            [r["task"] for r in rows],
            [r["task"] for r in read("data/splits/tasks.csv")],
        )
        pilot = {
            r["structure_id"]: r
            for r in rows
            if r["subset"] == "pilot"
            and r["has_reference"] == "1"
            and r["potential"] == "MatterSim-5M"
        }
        ids = folds()
        self.assertEqual(len(ids["frozen"]), 21)
        self.assertEqual(len(ids["all"]), 64)
        self.assertEqual(set(ids["all"]), set(pilot))
        external = {r["metal_pair"] for r in rows if r["subset"] == "external"}
        self.assertFalse(external & {r["metal_pair"] for r in pilot.values()})
        for fold, keys in ids.items():
            if fold not in {"frozen", "all"}:
                self.assertEqual(
                    set(keys), {n for n, r in pilot.items() if r["metal_pair"] != fold}
                )

    def test_six_predictions(self):
        rows = {
            r["structure_id"]: r
            for r in read("benchmark/index.csv")
            if r["subset"] == "path"
        }
        probes = sorted(PROBES.glob("*.npz"))
        self.assertEqual(len(probes), 6)
        for probe in probes:
            with self.subTest(case=probe.stem):
                ref = rows[probe.stem]
                summary, grid, path, arrays = run_probe(probe, 300)
                self.assertEqual(len(grid), 8)
                self.assertEqual(len(path), 189)
                self.assertEqual(arrays["mixed"].shape, (189, 81))
                for method in ("harm", "mixed", "avg", "static", "center"):
                    self.assertAlmostEqual(
                        summary[method + "_minimum_THz"],
                        float(ref[method + "_THz"]),
                        delta=2e-4,
                    )
                self.assertEqual(
                    summary["decision"] == "explicit_SSCHA_requested",
                    ref["harmonic_pass"] == "0" and ref["predicted_pass"] == "1",
                )
                if probe.stem == "LaScp300_5M":
                    self.assertEqual(summary["fit"], "La-Sc")
                    self.assertEqual(summary["ntrain"], 60)

    def test_path_pressure(self):
        with self.assertRaises(ValueError):
            run_probe(PROBES / "CaNap300_5M.npz", 200)

    def test_screening(self):
        rows, counts = select()
        self.assertEqual(sum(counts.values()), 2276)
        self.assertEqual(len(rows), 82)
        small = [r["id"] for r in rows if float(r["corrected_min_THz"]) <= 0]
        self.assertEqual(small, ["G0633"])

    def test_harmonic_subspaces(self):
        from phononbench_sscha.gamma import split

        h = np.diag([-4.0, 3.0])
        f = np.array([[1.0, 2.0], [2.0, 1.0]])
        n, a, b, c, group = split(h, f)
        self.assertEqual((n, a, b, c, group), (1, 1.0, 1.0, -1.0, "mixing"))
        with (ROOT / "benchmark/gamma_sectors.csv").open(encoding="utf8") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), 104)
        self.assertEqual(sum(r["cross_classification"] == "mixing" for r in rows), 5)
        self.assertEqual(sum(r["cross_classification"] == "pass" for r in rows), 47)

    def test_candidate_wave_vectors(self):
        with (ROOT / "screening/candidate_frequencies.csv").open(
            encoding="utf8"
        ) as src:
            rows = {r["id"]: r for r in csv.DictReader(src)}
        self.assertEqual(len(rows), 82)
        self.assertEqual(sum(bool(r["sscha0_N"]) for r in rows.values()), 72)
        self.assertEqual(sum(bool(r["sscha1_N"]) for r in rows.values()), 45)
        for r in rows.values():
            self.assertGreaterEqual(
                float(r["model_at_harmonic_q_THz"]) + 1e-6,
                float(r["corrected_min_THz"]),
            )
        self.assertAlmostEqual(
            float(rows["N02011"]["model_at_harmonic_q_THz"]), 5.529, places=3
        )
        self.assertAlmostEqual(
            float(rows["N02011"]["corrected_min_THz"]), 0.230, places=3
        )

    def test_figure_1(self):
        with (ROOT / "benchmark/index.csv").open(encoding="utf8") as f:
            rows = [r for r in csv.DictReader(f) if r["subset"] == "external"]
        ref = [r for r in rows if r["has_reference"] == "1"]
        table = np.zeros((2, 2), int)
        for r in ref:
            table[
                int(float(r["harm_THz"]) >= -0.10), int(float(r["cross_THz"]) >= -0.10)
            ] += 1
        np.testing.assert_array_equal(table, [[57, 47], [1, 86]])
        np.testing.assert_array_equal(
            table,
            np.loadtxt(ROOT / "figures/fig1-counts.csv", delimiter=",", skiprows=1),
        )
        self.assertEqual(len(rows) - len(ref), 16)
        self.assertTrue(
            all(r["harmonic_pass"] == "0" for r in rows if r["has_reference"] == "0")
        )
        self.assertEqual(
            len(
                {
                    r["metal_pair"]
                    for r in ref
                    if r["sscha_pass"] == "1" and r["harmonic_pass"] == "0"
                }
            ),
            41,
        )

    def test_figure_2(self):
        data = np.genfromtxt(
            ROOT / "figures/fig2-dispersion.csv", delimiter=",", skip_header=1
        )
        self.assertEqual(data.shape, (141, 10))
        idx = [0, *[i for i in range(1, 147) if i % 21]]
        for num, case in enumerate(["CaNap300_5M", "NaScp300_5M"]):
            with np.load(
                ROOT / "data" / "figures" / (case + ".npz"), allow_pickle=False
            ) as z:
                np.testing.assert_allclose(data[:, 1:4], z["q"][idx])
                for j, key in enumerate(("harm", "mixed", "cross"), 4 + 3 * num):
                    np.testing.assert_allclose(data[:, j], z[key][idx, 0])

    def test_figure_3(self):
        with (ROOT / "data/figures/KYH19_width.csv").open(encoding="utf8") as f:
            means = {r["setting"]: float(r["mean"]) for r in csv.DictReader(f)}
        self.assertLess(means["bare"], 0)
        self.assertLess(means["only_metals"], 0)
        self.assertGreater(means["without_K"], means["only_K"])
        self.assertAlmostEqual(means["only_H"] / means["all_1000"], 1.0, places=2)


if __name__ == "__main__":
    unittest.main()
