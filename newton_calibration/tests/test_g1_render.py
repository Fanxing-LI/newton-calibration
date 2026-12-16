# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check reference playback without installing a graphics backend."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.wm_calibration.common import sha256_file
from examples.wm_calibration.g1.dct import render


class TestG1Render(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.source = Path(folder.name) / "step.csv"
        self.rows = np.zeros((10, 36))
        self.rows[:, 0] = np.arange(10)
        self.rows[:, 3:7] = [0.6, 0, 0, 0.8]
        self.rows[:, 7:] = np.arange(29)
        np.savetxt(self.source, self.rows, delimiter=",")
        self.clip = {
            "file": self.source.name,
            "name": "step",
            "sha256": sha256_file(self.source),
            "csv_frames": 10,
            "collection_controls": 5,
            "start_control": 0,
        }

    def test_reference_window(self):
        """Display only the collected interval and convert xyzw to MuJoCo's wxyz order."""
        poses = render._poses(self.source.parent, self.clip)
        self.assertEqual(poses.shape, (3, 36))
        np.testing.assert_array_equal(poses[:, :3], self.rows[:3, :3])
        np.testing.assert_array_equal(poses[:, 3:7], self.rows[:3, [6, 3, 4, 5]])
        np.testing.assert_array_equal(poses[:, 7:], self.rows[:3, 7:])

    def test_bad_window(self):
        """Reject tampered source data and windows that would drift or consume the endpoint."""
        for key, value in (("sha256", "bad"), ("collection_controls", 4), ("collection_controls", 20)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                render._poses(self.source.parent, {**self.clip, key: value})

    def test_preview_interval(self):
        """Find one continuous active excerpt without scoring the transition after it."""
        poses = np.zeros((8, 36))
        poses[-3:, 7] = [0, 1, 2]
        self.assertEqual(render._preview_start(poses, 3), 5)
        self.assertEqual(render._preview_start(poses, 10), 0)
