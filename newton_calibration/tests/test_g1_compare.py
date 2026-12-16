# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the Newton Ideal denominator and paired G1 replay requirements."""

import unittest

from examples.wm_calibration.g1.dct.compare import compare


def _result(backend, open_deg, closed_deg):
    scores = {"open": open_deg, "closed": closed_deg}
    return {
        "backend": backend,
        "protocol": {"control_grid_sha256": {"run1_subject2": "a", "walk1_subject1": "b"}},
        "metrics": {
            "rmse_deg": scores,
            "per_clip_deg": {"run1_subject2": scores.copy(), "walk1_subject1": scores.copy()},
            "valid": True,
            "coverage": {"open": [9700, 9700], "closed": [24899, 24899]},
        },
    }


class TestG1Compare(unittest.TestCase):
    def test_ideal_denominator(self):
        """Allow ten or five percent of Ideal, even at the exact boundary."""
        ideal = _result("newton", 10, 4)
        full = _result("nerd", 8, 3)
        short = _result("nerd", 9, 3.2)
        result = compare(ideal, full, short)
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["rows"]), 6)
        short["metrics"]["per_clip_deg"]["run1_subject2"]["closed"] += 0.000001
        self.assertFalse(compare(ideal, full, short)["passed"])

    def test_paired_replay(self):
        """Reject incomplete scores and comparisons between different targets."""
        for problem in ("protocol", "coverage", "backend", "nonfinite"):
            ideal = _result("newton", 10, 4)
            full = _result("nerd", 3, 1)
            short = _result("nerd", 4, 1)
            if problem == "protocol":
                short["protocol"]["control_grid_sha256"]["run1_subject2"] = "changed"
            elif problem == "coverage":
                full["metrics"]["coverage"]["open"][0] -= 1
            elif problem == "backend":
                ideal["backend"] = "nerd"
            else:
                short["metrics"]["rmse_deg"]["closed"] = float("nan")
            with self.subTest(problem=problem), self.assertRaises(ValueError):
                compare(ideal, full, short)
