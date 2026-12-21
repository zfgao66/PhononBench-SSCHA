"""Reproduce the fixed-cell PBE tests from the two archived calculations."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
from decision import status
from electronic_trace import electronic_trace
from finterp import minfreq
from qeconvert import ROOT, readset
from report import evaluate, write_rows
from sectors import lineage
from solvercheck import einstein, verify_solver

HERE = Path(__file__).resolve().parent


def unpack(key):
    part = HERE / "inputs" / (key + ".zip")
    recorded = dict(
        v.split()[::-1]
        for v in (HERE / "inputs/SHA256SUMS.txt").read_text().splitlines()
    )
    if hashlib.sha256(part.read_bytes()).hexdigest() != recorded[part.name]:
        raise ValueError(f"Digest mismatch for {part.name}")
    ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(part) as z:
        for f in z.infolist():
            path = (ROOT / f.filename).resolve()
            if not path.is_relative_to(ROOT.resolve()) or f.is_dir():
                raise ValueError(f.filename)
            value = z.read(f)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(value)
    return json.loads((ROOT / (key + ".json")).read_text(encoding="utf8"))


def convert(key, config, check_symmetry=False):
    m = None
    for tag, parts in config["grids"].items():
        plan = [(j["part"], j["q_indices"]) for j in parts]
        g = parts[0]["q"]
        dst = readset(key, g, plan, extra=tag[2:])
        with np.load(dst) as r:
            w = r["checks"]
            np.testing.assert_array_equal(w[:, 3], w[:, 4])
            if w[:, 2].max() > 0.05:
                raise ValueError("Linewidth check failed")
            if check_symmetry:
                from covariance import verify
                from lambda_check import direct_lambda

                stats = verify(r)
                if max(stats.values()) > 2.0e-6:
                    raise ValueError("Space-group check failed")
                for part, _ in plan:
                    direct_lambda(ROOT / "jobs" / ("e" + key + part))
            m = r["mass"]
    return m


def report_ensembles(key, cfg, mass):
    from stationarity import check

    report = []
    for item in cfg["populations"]:
        name = item["id"]
        d = ROOT / "epc_v1" / name
        x = np.load(d / "forces.npz")
        s = np.load(d / "samples.npz")
        n = len(x["F"])
        np.testing.assert_allclose(s["u"][::2], -s["u"][1::2], atol=1.0e-7)
        np.testing.assert_array_equal(x["ix"], np.arange(n))
        assert n == item["n"] and n % 2 == 0
        raw = x["stress"][:, :3].mean(axis=1)
        # ASE 2014 unit convention, converted to GPa
        p = raw - (s["u"] * x["F"]).sum(axis=(1, 2)) * 160.21766208 / (
            3 * abs(np.linalg.det(s["scell"]))
        )
        error = np.std(p.reshape(-1, 2).mean(1), ddof=1) / np.sqrt(n // 2)
        row = {
            "ensemble": name,
            "role": item.get("role", ""),
            "atoms": item["atoms"],
            "n": n,
            "kmesh": " ".join(map(str, item["kmesh"])),
            "static_GPa": cfg["target_static_GPa"],
            "BO_GPa": raw.mean(),
            "quantum_GPa": p.mean(),
            "SE_GPa": error,
        }
        if item.get("has_stats", False):
            v = np.load(d / "stats.npz")
            for label in ["trial", "avg", "plug", "cross"]:
                row[label + "_min_THz"] = minfreq(v[label], v["q"], mass).min()
            row["lower_o_THz"] = v["jk"][0, :, 1].min()
            row["lower_x_THz"] = v["jk"][1, :, 1].min()
            checks = check(key, name, show=0)
            row["trial_multiplets"] = len(checks)
            row["residual_flags"] = sum(v["p_holm"] < 0.05 for v in checks)
            if name == "LiC1":
                with np.load(d / "test5.npz") as fine:
                    np.testing.assert_array_equal(fine["ix"], [0, 1])
                    np.testing.assert_array_equal(fine["k"], [5, 5])
                    row["first_pair_rms_difference_pct_vs_k5"] = (
                        100.0
                        * np.linalg.norm(x["F"][:2] - fine["F"])
                        / np.linalg.norm(fine["F"])
                    )
        report.append(row)
    write_rows(ROOT / "results" / key / "ensembles.csv", report)


def rebuild(key, cfg, all_pops=False):
    # torch runs on the CPU and is needed only for the force estimator.
    from diagnose import summary

    for item in cfg["populations"]:
        name = item["id"]
        if not all_pops and not item.get("final"):
            continue
        d = ROOT / "epc_v1" / name
        ref = d / "stats.npz"
        if not item.get("has_stats", False):
            if item.get("final"):
                raise FileNotFoundError(ref)
            continue
        print(f"Rebuilding {name} from force pairs")
        ref = np.load(ref)
        fresh = summary(key, name, blocks=int(ref["blocks"]), save=False)
        for tag in ["trial", "avg", "plug", "cross", "jack"]:
            np.testing.assert_allclose(fresh[tag], ref[tag], rtol=3.0e-6, atol=0.002)
        if item.get("final"):
            with np.load(d / "library.npz") as independent:
                np.testing.assert_allclose(independent["q"], fresh["q"], atol=1.0e-7)
                np.testing.assert_allclose(
                    independent["ordinary"], fresh["plug"], rtol=1.0e-6, atol=0.002
                )
        if name == "Li04":
            status(key, name, hold=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--material", choices=["Li160", "Sr300", "both"], default="both")
    ap.add_argument(
        "--forces",
        action="store_true",
        help="Rebuild final static Hessians from independent force pairs",
    )
    ap.add_argument(
        "--all-populations",
        action="store_true",
        help="Also reconstruct the audit and finite-size matrices where archived",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="Test symmetry, QE projections and the Eliashberg solvers",
    )
    ap.add_argument(
        "--full", action="store_true", help="Include all widths and cutoff tests"
    )
    ap.add_argument(
        "--response",
        action="store_true",
        help="Recompute the available frequency-dependent and fourth-order checks",
    )
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit(
            "Please run without the -O switch. The checks require assertions."
        )
    if args.check:
        einstein()
    for key in ["Li160", "Sr300"] if args.material == "both" else [args.material]:
        config = unpack(key)
        mass = convert(key, config, args.check)
        electronic_trace(key, config["grids"])
        lineage(key, config)
        report_ensembles(key, config, mass)
        if args.forces or args.all_populations:
            rebuild(key, config, args.all_populations)
        name = config["primary"]
        final = [item for item in config["populations"] if item.get("final")]
        if len(final) != 1 or final[0]["id"] != name:
            raise ValueError(
                "Configuration must name exactly one primary confirmation ensemble."
            )
        row = status(key, name, converged=config["optimizer_converged"])
        if row["assignment"] != config["commensurate_status"]:
            raise ValueError("Recomputed endpoint does not match the archive")
        ready = row["assignment"] == "positive"
        print(key, name, "commensurate test", config["commensurate_status"])
        if ready:
            v = np.load(ROOT / "epc_v1" / name / "stats.npz")
            assert v["jk"][:, :, 1].min() > 0
        rows, _ = evaluate(
            key,
            name,
            list(config["grids"]),
            full=args.full,
            extras=args.full,
            eligible=ready,
        )
        if args.check and any(v["mesh"] == "q2" for v in rows):
            for tag in ["trial", "plug", "cross"]:
                if not any(
                    v["mesh"] == "q2" and v["approximation"] == tag for v in rows
                ):
                    continue
                x = np.load(ROOT / "results" / name / ("q2_" + tag + ".npz"))
                verify_solver(x["frequency_THz"], x["lambda_per_mode"][3])
        if key == "Li160" and name == "Li06":
            from conditional import conditional

            # Keep the first endpoint unchanged, including an unresolved sign.
            prior = status(key, "Li05")
            assert prior["assignment"] == "unresolved"
            extra, _ = conditional(full=args.full, verify=args.check)
            print("Li06 fitted-distribution checks", extra)
        if args.response:
            from quartic import diagnostic
            from retarded import response

            if config.get("include_fourth"):
                checks = diagnostic(
                    key,
                    name,
                    targets=[0, 1, 7] if key == "Li160" else [0, 1, 5],
                    save=False,
                )
                fourth = []
                for r in checks:
                    for kind in ("raw", "hermite"):
                        val = r[kind + "_min"]
                        fourth.append(
                            {
                                "ensemble": name,
                                "q": " ".join(map(str, r["q"])),
                                "method": kind,
                                "dimension": r["dimension"],
                                "minimum_denominator": r[kind + "_denom"][0],
                                "maximum_denominator": r[kind + "_denom"][1],
                                "frequency_THz": float(val) if np.isfinite(val) else "",
                                "usable": bool(np.isfinite(val)),
                            }
                        )
                write_rows(ROOT / "results" / name / "fourth.csv", fourth)
            if config.get("dynamic") and ready:
                response(key, name, save=False)
    if args.material == "both":
        from summary_table import pair

        pair()
    print("Results written under", ROOT / "results")


if __name__ == "__main__":
    main()
