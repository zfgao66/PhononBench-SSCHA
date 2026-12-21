"""The deleted-block estimator uses distinct displacement pairs at every step."""

import csv
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gamma_intervals import PRODUCTS, THZ, accumulate, matrix


class Intervals(unittest.TestCase):
    def test_explicit_pairs(self):
        # Tiny synthetic fixture to contract all ordered, distinct pairs by hand.
        gen = np.random.default_rng(116)
        b = 4
        n = 12
        w = np.array([0.003, 0.003, 0.007])
        reps = np.array([np.eye(3), np.eye(3)[[1, 0, 2]]])
        z = gen.standard_normal((n, 3)) * 0.1
        even = gen.standard_normal((n, 3)) * 1.0e-5
        odd = gen.standard_normal((n, 3)) * 1.0e-5
        parts = accumulate(w, reps, z, even, odd, blocks=b, chunk=2)
        trial = np.diag((w * THZ) ** 2)
        vertex = []
        odd_terms = []
        norm = THZ / np.sqrt(4 * w[:, None] * w[None, :] * (w[:, None] + w[None, :]))
        for i in range(n):
            v = 0.0
            u = 0.0
            for rotation in reps:
                x = rotation @ z[i]
                a = np.diag(2 * w) - np.outer(x, x)
                h = np.einsum("i,jk->ijk", rotation @ even[i], a)
                v = v + (h + h.transpose(1, 0, 2) + h.transpose(2, 1, 0)) * norm / (
                    3 * len(reps)
                )
                r = np.outer(rotation @ odd[i], x)
                u = u - (r + r.T) * 0.5 * THZ**2 / len(reps)
            vertex.append(v.reshape(3, -1))
            odd_terms.append(u)
        for delete in [-1, *range(b)]:
            groups = np.arange(b) != delete
            ii = np.arange(n)[np.repeat(groups, n // b)]
            found = matrix(trial, *[a[groups].sum(axis=0) for a in parts], len(ii))
            ordinary = np.mean(
                [vertex[i] @ vertex[j].T for i in ii for j in ii], axis=0
            )
            cross = np.mean(
                [vertex[i] @ vertex[j].T for i in ii for j in ii if i != j], axis=0
            )
            shift = np.mean([odd_terms[i] for i in ii], axis=0)
            expected = [
                trial - ordinary,
                trial - cross,
                trial - ordinary + shift,
                trial - cross + shift,
            ]
            np.testing.assert_allclose(found, expected, atol=1.0e-11, rtol=1.0e-11)
            self.assertGreaterEqual(
                np.min(np.linalg.eigvalsh(found[1] - found[0])), -1.0e-11
            )

    def test_coverage_and_bounds(self):
        def read(name):
            with (ROOT / "benchmark" / name).open(encoding="utf-8-sig") as f:
                return {row["structure_id"]: row for row in csv.DictReader(f)}

        a = read("gamma_stationarity.csv")
        b = read("gamma_intervals.csv")
        self.assertEqual(len(a), 191)
        self.assertEqual(a.keys(), b.keys())
        for uid, v in b.items():
            self.assertEqual(a[uid]["pairs"], v["pairs"])
            self.assertEqual(v["blocks"], "8")
            self.assertLess(float(v["max_abs_matrix_error_THz2"]), 2.0e-4)
            ok = []
            for estimator in PRODUCTS:
                center = float(v[estimator + "_THz"])
                self.assertAlmostEqual(
                    float(a[uid][estimator + "_THz"]), center, places=4
                )
                lower = float(v[estimator + "_lower_THz"])
                upper = float(v[estimator + "_upper_THz"])
                self.assertLessEqual(lower, center)
                self.assertGreaterEqual(upper, center)
                ok.append(lower > 0.0)
            self.assertEqual(int(v["two_positive_bounds"]), int(all(ok[:2])))
            self.assertEqual(int(v["four_positive_bounds"]), int(all(ok)))


if __name__ == "__main__":
    unittest.main()
