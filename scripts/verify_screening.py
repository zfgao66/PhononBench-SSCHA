"""Check the screening records, geometry hashes and reported local curvatures.

From the repository root run:
    python scripts/download.py --group screening
    python scripts/verify_screening.py
The --quick option reads only the archive members required for the cross-checks.
"""

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path as P

if not __debug__:
    raise SystemExit("Run without -O so that all assertions are enabled.")
root = P(__file__).resolve().parents[1]
tables = root / "screening"


def sha(v):
    return hashlib.sha256(v).hexdigest()


def readbytes(x):
    return list(csv.DictReader(io.StringIO(x.decode("utf-8-sig"))))


def read(f):
    return readbytes(f.read_bytes())


def table(records, k="uid"):
    out = {r[k]: r for r in records}
    assert len(out) == len(records), k
    return out


def loadz(f, key):
    with zipfile.ZipFile(base / f) as z:
        return readbytes(z.read(key))


def validate_z(z):
    rows = z.read("SHA256SUMS").decode().splitlines()
    assert len(set(z.namelist())) == len(z.namelist()) == len(rows) + 1
    used = set()
    for a in rows:
        h, n = a.split("  ", 1)
        assert n not in used and not P(n).is_absolute() and ".." not in P(n).parts, n
        assert sha(z.read(n)) == h, n
        used.add(n)
    assert used.union({"SHA256SUMS"}) == set(z.namelist())
    return len(rows)


def basic(fast):
    raw = {}
    selection = {}
    seen = set()
    errs = [0.0]
    for part in "ABCDEFG":
        name = f"Screen-{part}"
        with zipfile.ZipFile(base / (name + ".zip")) as z:
            if not fast:
                validate_z(z)
            rec = table(readbytes(z.read("index.csv")))
            assert not (seen & set(rec)), name
            seen.update(rec)
            for u, row in rec.items():
                b = row["batch"]
                dr = "idfh/" + b + "/pb/" + u + "/"
                assert (
                    sha(z.read("structures/" + u + ".cif")) == row["geometry_sha256"]
                ), u
                x = json.loads(z.read(dr + "harm.json"))
                assert (
                    x["uid"] == u and x["p"] == int(row["p_GPa"]) and x["n_mesh"] == 512
                )
                assert x["harmonic"]["min"] == float(row["harmonic_THz"])
                aux = json.loads(z.read("idfh/formegnn/" + u + ".json"))
                assert (
                    aux["uid"] == u
                    and int(aux["p_GPa"]) == x["p"]
                    and all(math.isfinite(q) for q in aux["cutoff"].values())
                )
                assert {float(w) for w in aux["cutoff"]} == {4.0, 5.0, 6.0}
                arm = "harmonic"
                if x["harmonic"]["min"] < -0.1:
                    r = json.loads(z.read(dr + "prediction.json"))
                    assert (
                        r["mixed"]["min"] == float(row["model_THz"])
                        and int(row["seed"]) == r["seed"]
                        and r["n_samples"] == 64
                    )
                    arm = "retained" if r["mixed"]["min"] >= -0.1 else "rejected"
                    if arm == "retained":
                        selection[u] = row
                else:
                    assert not row["model_THz"]
                assert row["branch"] == arm
                errs.append(float(row["max_replay_error_THz"]))
                raw[u] = dict(
                    row,
                    part=part,
                    FE4=aux["cutoff"]["4.0"],
                    FE5=aux["cutoff"]["5.0"],
                    FE6=aux["cutoff"]["6.0"],
                )
            print("Screen", part, len(rec), "OK", flush=True)
    assert len(raw) == 2276 and max(errs) < 0.02
    a = table(loadz("Search-inputs.zip", "all_scores.csv"))
    assert a == table(read(tables / "all_scores.csv"))
    q = loadz("Pressure-readouts.zip", "work/scores_replayed.csv")
    replay = {(r["uid"], r["hash"]): r for r in q}
    assert len(q) == len(replay) == 2446
    assert max(float(x[k + "_error"]) for x in q for k in ("WC", "JLU")) < 0.002
    h = table(loadz("Competition.zip", "idfh/hullS1515O7.csv"))
    n = table(loadz("Competition.zip", "idfh/noveltyS1515O7.csv"))
    train = [
        x
        for x in loadz("Pressure-readouts.zip", "curated/registry.csv")
        if x["role"] == "train_cv"
    ]
    assert collections.Counter(x["protocol"] for x in train) == {"WC": 679, "JLU": 161}
    assert not any(x["group"] in ["K-Li", "Li-K", "La-Sc", "Sc-La"] for x in train)
    assert sum(x["reduced_hill"] == "H6Li" for x in train) == 4
    assert set(a) == set(h) == set(n) == set(raw)
    for u, r in raw.items():
        t = a[u]
        v = replay[u, r["geometry_sha256"]]
        assert (
            int(r["p_GPa"])
            == float(t["p_GPa"])
            == float(h[u]["p_GPa"])
            == float(n[u]["p_GPa"])
            == float(v["p_GPa"])
        )
        assert r["batch"] == t["batch"] == h[u]["batch"] == n[u]["batch"]
        assert r["geometry_sha256"] == t["cif_sha256"]
        assert r["sg"] == t["spg"] and t["hill"] == h[u]["red"]
        for k in ["WC", "JLU"]:
            assert float(r[k + "_K"]) == float(t[k + "_score_Kscale"])
            assert r[k + "_flag"] == t[k + "_ood"]
            assert abs(float(v[k]) - float(r[k + "_K"])) < 0.002
            r[k + "_sd_K"] = float(t[k + "_ensemble_sd"])
        r.update(
            hill=t["hill"],
            above_hull_meV_atom=h[u]["hull_meV_atom"],
            other_mix_gap_meV_atom=h[u]["margin_meV_atom"],
            scope=h[u]["scope"],
            comparison=n[u]["status"],
            same_structure_as=n[u]["duplicate_of"],
        )
    g = table(loadz("Material-catalog.zip", "模型找回材料与预测Tc.csv"), "结构ID")
    sub = table(loadz("Material-catalog.zip", "原型替换候选与预测Tc.csv"), "结构ID")
    assert set(g) == set(selection) and len(g) == 82 and len(sub) == 24
    hits = []
    for u, r in raw.items():
        if r["branch"] != "rejected" and min(float(r["WC_K"]), float(r["JLU_K"])) > 270:
            hits.append(u)
        if u in g:
            ref = g[u]
            assert ref["模型结构CIF_SHA256"] == r["geometry_sha256"]
            assert float(ref["谐波最低频率_THz"]) == float(r["harmonic_THz"])
            assert float(ref["模型修正最低频率_THz"]) == float(r["model_THz"])
            assert abs(float(ref["模型结构预测Tc_K"]) - float(r["WC_K"])) < 0.00501
            assert abs(float(ref["模型结构JLU_K"]) - float(r["JLU_K"])) < 0.00501
    assert sorted(hits) == ["O00006", "O00007", "O00009", "O10007", "O10009"]
    with zipfile.ZipFile(base / "Material-catalog.zip") as z:
        nf = validate_z(z)
        for root, rows in [("model", g), ("prototype", sub)]:
            for u, v in rows.items():
                assert sha(z.read(root + "/" + u + ".cif")) == v["模型结构CIF_SHA256"]
        local = loadz("Material-catalog.zip", "DFT-SSCHA与预测Tc.csv")
        pos = loadz("Material-catalog.zip", "DFT-SSCHA局部正曲率.csv")
        assert len(local) == 25 and len(pos) == 16
        for x in local + pos:
            assert (
                sha(z.read("PBE/" + x["DFT结构ID"] + ".cif")) == x["DFT结构CIF_SHA256"]
            )
            assert (x in pos) == (x["局部结果"] == "正曲率")
            if x in pos:
                assert min(float(x[k]) for k in ["交叉下限_THz", "普通下限_THz"]) > 0
        for v in loadz("Material-catalog.zip", "超过270K的模型线索.csv"):
            u = v["结构ID"]
            root = "model" if u in g else "prototype" if u in sub else "direct"
            assert sha(z.read(root + "/" + u + ".cif")) == v["CIF_SHA256"]
        print("Matching geometry hashes and PBE wave vectors OK", nf)
    print("ALL ROWS", len(raw), "Max archived frequency discrepancy", max(errs), "THz")
    return list(raw.values())


def check_tables(rows):
    assert read(tables / "all_structures.csv") == [
        {key: str(value) for key, value in row.items()} for row in rows
    ]
    retained = {row["uid"] for row in rows if row["branch"] == "retained"}
    assert retained == set(table(read(tables / "generated.csv"), "id"))
    with zipfile.ZipFile(base / "Material-catalog.zip") as catalog:
        for filename, count in [
            ("generated.csv", 82),
            ("substitutions.csv", 24),
            ("pbe_wavevectors.csv", 34),
        ]:
            records = read(tables / filename)
            assert len(records) == count
            for row in records:
                member = row["cif_in_catalog"]
                assert sha(catalog.read(member)) == row["cif_sha256"], member


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir",
        type=P,
        default=root / "downloads",
        help="Directory of downloaded ZIP files",
    )
    parser.add_argument(
        "--quick", action="store_true", help="Skip rereading unused force arrays"
    )
    args = parser.parse_args()
    base = args.dir
    ans = basic(args.quick)
    check_tables(ans)
    if not args.quick:
        for name in ["Pressure-readouts", "Search-inputs", "Competition"]:
            with zipfile.ZipFile(base / (name + ".zip")) as z:
                print(name, validate_z(z), "OK")
    print("Verified", len(ans), "screening rows and the linked catalog.")
