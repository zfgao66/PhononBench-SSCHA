"""Rebuild the 230 saved 5M paths on the CPU and compare to the archived predictions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .archive import CORE, Benchmark
from .inference import WEIGHTS, path_positions, predict_response


def verify(data):
    weights = json.loads(WEIGHTS.read_text(encoding="utf-8"))
    with Benchmark(data) as b:
        rows = [r for r in b.rows() if r["subset"] == "path"]
        if len(rows) != 230:
            raise ValueError("Expected all 230 path tasks.")
        max_error = 0.0
        failures = []
        for i, row in enumerate(rows, 1):
            name = row["structure_id"]
            probe = b.arrays(row["input_file"])
            pressure = float(row["p_GPa"])
            pos = path_positions(name, pressure)
            summary, _, _, spectra = predict_response(probe, pos, pressure, weights)
            saved = b.arrays(row["prediction_file"])
            for channel in ["harm", "static", "avg", "mixed", "center"]:
                delta = abs(
                    float(row[channel + "_THz"]) - summary[channel + "_minimum_THz"]
                )
                if channel in saved:
                    delta = max(
                        delta, float(np.max(np.abs(spectra[channel] - saved[channel])))
                    )
                if not np.isfinite(delta) or delta >= 2e-4:
                    failures.append((name, channel, delta))
                max_error = max(max_error, delta)
            if i % 25 == 0 or i == len(rows):
                print(
                    f"{i}/{len(rows)} paths. Maximum deviation {max_error:.3g} THz. Mismatches {len(failures)}",
                    flush=True,
                )
        if failures:
            raise ValueError(f"First discrepancies: {failures[:5]}")
        return max_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=CORE)
    verify(parser.parse_args().data)
