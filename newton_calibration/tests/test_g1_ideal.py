# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check Newton Ideal slot assignment and aggregation without launching a simulator."""

import unittest

import numpy as np

from examples.wm_calibration.g1.dct import ideal


class TestG1Ideal(unittest.TestCase):
    def test_restore_slots(self):
        """Undo cyclic slot assignment before discarding the leading duplicate jobs."""
        canonical = (np.arange(8).reshape(4, 1, 2), np.arange(4), np.array([True, False, False, True]))
        for shift in range(3):
            rotated = tuple(np.roll(x, -shift, axis=0) for x in canonical)
            result = ideal._restore_slots(rotated, 2, shift)
            for actual, source in zip(result, canonical, strict=True):
                np.testing.assert_array_equal(actual, source[-2:])

    def test_aggregate_rotations(self):
        """Average each motion's three RMSEs before pooling with unequal frame counts."""
        rows = [
            {
                "total": 4,
                "covered": 4,
                "compared_steps": {"run": 1, "walk": 3},
                "failures": [],
                "per_clip_deg": {"run": i, "walk": 4},
            }
            for i in (1, 2, 3)
        ]
        result = ideal._aggregate(rows)
        self.assertEqual(result["per_clip_deg"], {"run": 2, "walk": 4})
        self.assertAlmostEqual(result["rmse_deg"], np.sqrt(13))
        self.assertEqual(result["covered"], 4)
        with self.assertRaises(ValueError):
            ideal._aggregate(rows[:2])
        rows[1].update(covered=3, compared_steps={"run": 1, "walk": 2}, failures=[{"name": "walk"}])
        rows[1]["per_clip_deg"]["walk"] = None
        invalid = ideal._aggregate(rows)
        self.assertIsNone(invalid["rmse_deg"])
        self.assertEqual(invalid["per_clip_deg"], {"run": 2, "walk": None})
        self.assertTrue(invalid["failures"])
        self.assertEqual(invalid["covered"], 3)
