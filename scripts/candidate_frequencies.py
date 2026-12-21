"""Evaluate minima at the original harmonic wave vector and over the full screen."""

import argparse
import csv
import io
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def minima(modes, q):
    # Remove the three translations only at reciprocal-lattice origins.
    v = modes.copy()
    for i in np.flatnonzero(np.linalg.norm(q - np.rint(q), axis=1) < 1e-6):
        v[i, abs(v[i]).argsort()[:3]] = np.inf
    return v.min(axis=1)


def arrays(z, path):
    with np.load(io.BytesIO(z.read(path)), allow_pickle=False) as src:
        return dict(src)


def run(folder, out):
    with (ROOT / "screening/generated.csv").open(encoding="utf8") as stream:
        items = list(csv.DictReader(stream))
    joined = []
    with ExitStack() as stack:
        ss = stack.enter_context(ZipFile(folder / "5M-SSCHA.zip"))
        catalog = stack.enter_context(ZipFile(folder / "Material-catalog.zip"))
        ix = list(
            csv.DictReader(
                io.StringIO(catalog.read("5M显式SSCHA逐次结果.csv").decode("utf-8-sig"))
            )
        )
        paths = {}
        for letter in "ABCDEFG":
            z = stack.enter_context(ZipFile(folder / ("Screen-" + letter + ".zip")))
            for f in z.namelist():
                if f.endswith("/pred.npz"):
                    uid = f.split("/")[-2]
                    if uid in paths:
                        raise ValueError(uid)
                    paths[uid] = z, f[:-8]
        for row in items:
            uid = row["id"]
            z, root = paths[uid]
            p = arrays(z, root + "path.npz")
            q = p["q"]
            h = minima(p["harm"], q)
            pred = minima(arrays(z, root + "pred.npz")["mixed"], q)
            v = np.fromstring(row["harmonic_q"], sep=" ")
            i = int(np.argmin(np.linalg.norm(q - v, axis=1)))
            np.testing.assert_allclose(q[i], v, atol=1e-6)
            np.testing.assert_allclose(
                [h[i], h.min(), pred.min()],
                [float(row["harmonic_min_THz"])] * 2
                + [float(row["corrected_min_THz"])],
                atol=1.0e-5,
            )
            x = {
                k: row[k]
                for k in [
                    "id",
                    "formula",
                    "P_GPa",
                    "space_group",
                    "harmonic_q",
                    "harmonic_min_THz",
                    "corrected_q",
                    "corrected_min_THz",
                    "Tc_WC_K",
                    "Tc_JLU_K",
                    "cif_sha256",
                ]
            }
            x["model_at_harmonic_q_THz"] = float(pred[i])
            for stage in ["sscha0", "sscha1", "sschaC"]:
                for suffix in [
                    "N",
                    "cross_q_THz",
                    "ordinary_q_THz",
                    "cross_min_THz",
                    "ordinary_min_THz",
                    "seed",
                ]:
                    x[stage + "_" + suffix] = ""
            for ref in ix:
                if ref["结构ID"] != uid:
                    continue
                stage = ref["记录"]
                assert int(ref["压力_GPa"]) == int(row["P_GPa"])
                y = arrays(ss, root + stage + ".npz")
                x[stage + "_N"] = ref["末轮构型数"]
                x[stage + "_seed"] = ref["随机种子"]
                for label, field, check in [
                    ("cross", "cross", "交叉最低_THz"),
                    ("ordinary", "plug", "普通最低_THz"),
                ]:
                    w = minima(y[field], q)
                    np.testing.assert_allclose(w.min(), float(ref[check]), atol=1.0e-5)
                    x[stage + "_" + label + "_q_THz"] = float(w[i])
                    x[stage + "_" + label + "_min_THz"] = float(w.min())
            joined.append(x)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=joined[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(joined)
    print(
        "Structures",
        len(joined),
        "with SSCHA",
        sum(bool(x["sscha0_N"]) for x in joined),
    )
    return joined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "downloads")
    parser.add_argument(
        "--out", type=Path, default=ROOT / "outputs" / "candidate_frequencies.csv"
    )
    args = parser.parse_args()
    run(args.data, args.out)
