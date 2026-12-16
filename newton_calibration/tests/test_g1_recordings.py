# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise the G1 logger interface without simulation or a policy checkpoint."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.wm_calibration.g1.dct.recordings import Episode, load_episode


class TestG1Recordings(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.file = Path(self.directory.name) / "clip.npz"
        self.joints = [f"joint_{i}" for i in range(29)]
        self.fields = {
            "joint_names": self.joints,
            "time_s": 100 + np.arange(4) * 0.02,
            "orientation_xyzw": np.tile([0, 0, 0.6, 0.8], (4, 1)),
            "base_height": np.full(4, 0.8),
            "linear_velocity_body": np.tile([1, 0, 0], (4, 1)),
            "gyro": np.tile([0, 1, 0], (4, 1)),
            "joint_position": np.zeros((4, 29)),
            "joint_velocity": np.ones((4, 29)),
            "actions": np.arange(87, dtype=np.float32).reshape(3, 29),
        }

    def _read(self, fields):
        np.savez(self.file, **fields)
        return load_episode(self.file, self.joints, 3, self.file.with_suffix(".csv"))

    def test_onboard(self):
        """Rotate body estimates, keep raw actions and preserve the terminal state."""
        episode = self._read(self.fields)
        self.assertIsInstance(episode, Episode)
        self.assertEqual(episode.states.shape, (4, 71))
        np.testing.assert_allclose(episode.states[-1, :3], [0, 0, 0.8])
        np.testing.assert_allclose(episode.states[-1, 7:13], [0.28, 0.96, 0, -0.96, 0.28, 0], atol=1e-6)
        np.testing.assert_array_equal(episode.actions, self.fields["actions"])
        np.testing.assert_array_equal(episode.states[:, 42:], self.fields["joint_velocity"])

    def test_world(self):
        """Read world-frame logs without a rotation round trip."""
        log = self.fields.copy()
        del log["base_height"], log["gyro"], log["linear_velocity_body"]
        for field in ("base_position", "linear_velocity", "angular_velocity"):
            log[field] = np.arange(12, dtype=np.float32).reshape(4, 3)
        episode = self._read(log)
        np.testing.assert_array_equal(episode.states[:, 10:13], log["angular_velocity"])
        np.testing.assert_array_equal(episode.states[:, :3], log["base_position"])

    def test_reject_misaligned_log(self):
        """Reject missing, ambiguous, damaged or shifted measurements."""
        for key, value in (
            ("joint_names", self.joints[::-1]),
            ("gyro", np.ones((4, 2))),
            ("angular_velocity", np.zeros((4, 3))),
            ("actions", np.zeros((4, 29))),
            ("time_s", [0, 0.02, 0.04, 0.07]),
            ("time_s", [0, 0.02, 0.02, 0.06]),
            ("orientation_xyzw", np.zeros((4, 4))),
            ("joint_position", np.full((4, 29), np.nan)),
            ("joint_velocity", np.zeros((3, 29))),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self._read({**self.fields, key: value})
        for key in ("gyro", "base_height", "linear_velocity_body", "time_s"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self._read({k: v for k, v in self.fields.items() if k != key})
