# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare the short and full G1 fits on the same test recordings using Newton Ideal as denominator."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from examples.wm_calibration.common import read_json, sha256_file

_ALLOWANCE = {"open": 0.10, "closed": 0.05}
_COVERAGE = {"open": [9700, 9700], "closed": [24899, 24899]}


def compare(ideal: dict, full: dict, short: dict) -> dict:
    """Check each motion and the pooled result using unrounded RMSEs."""
    results = (ideal, full, short)
    clips = ("walk1_subject1", "run1_subject2")
    for result, backend in zip(results, ("newton", "nerd", "nerd"), strict=True):
        metrics = result["metrics"]
        if (
            result["backend"] != backend
            or result["protocol"] != ideal["protocol"]
            or set(result["protocol"]["control_grid_sha256"]) != set(clips)
            or not metrics["valid"]
            or metrics["coverage"] != _COVERAGE
        ):
            raise ValueError("Require matched, complete Newton Ideal, full-fit and short-fit replays")

    rows = []
    for clip in (*clips, "pooled"):
        for mode, allowance in _ALLOWANCE.items():
            errors = []
            for result in results:
                metrics = result["metrics"]
                value = metrics["rmse_deg"][mode] if clip == "pooled" else metrics["per_clip_deg"][clip][mode]
                if value is None or not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {clip} {mode} RMSE")
                errors.append(value)
            base, reference, candidate = errors
            if base == 0:
                raise ValueError(f"Undefined relative reduction for {clip} {mode}")
            limit = reference + allowance * base
            rows.append(
                {
                    "clip": clip,
                    "mode": mode,
                    "ideal_deg": base,
                    "full_deg": reference,
                    "short_deg": candidate,
                    "limit_deg": limit,
                    "full_reduction_pct": 100 * (base - reference) / base,
                    "short_reduction_pct": 100 * (base - candidate) / base,
                    "loss_pp": 100 * (candidate - reference) / base,
                    "passed": candidate <= limit,
                }
            )
    return {"passed": all(row["passed"] for row in rows), "rows": rows}


def main(argv=None):
    """Report all six comparisons from the replay directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("ideal", "full", "short"):
        parser.add_argument("--" + key, required=True, type=Path, help="Replay directory with receipt.json.")
    args = parser.parse_args(argv)
    files = {key: directory / "receipt.json" for key, directory in vars(args).items()}
    result = compare(**{key: read_json(path) for key, path in files.items()})
    result["receipt_sha256"] = {key: sha256_file(path) for key, path in files.items()}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
