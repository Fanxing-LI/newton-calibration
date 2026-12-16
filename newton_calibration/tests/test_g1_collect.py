# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise G1 capture at policy boundaries without importing the simulation runtime."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples.wm_calibration.g1.dct import collect
from examples.wm_calibration.g1.dct.recordings import load_episode


class TestG1Collection(unittest.TestCase):
    def setUp(self):
        self.states = np.zeros((3, 2, 71), dtype=np.float32)
        self.actions = np.zeros((2, 2, 29), dtype=np.float32)
        self.transition = {
            "s": self.states[0].copy(),
            "s1": np.ones((2, 71), dtype=np.float32),
            "a": np.ones((2, 29), dtype=np.float32),
            "f": np.array([100, 200]),
            "done": np.array([False, False]),
            "term": np.array([False, False]),
        }
        self.starts = np.array([100, 200])
        self.counts = np.array([1, 2])
        self.reference = np.array([11, 2])

    def _record(self, step):
        collect._record_step(
            self.states,
            self.actions,
            self.transition,
            step,
            self.starts,
            self.counts,
            self.reference,
        )

    def test_capture_control_endpoints(self):
        """Record the final pre-reset state and exclude the lookahead tail of a shorter clip."""
        self._record(0)
        self.transition["s"][:] = self.transition["s1"]
        self.transition["s1"][:] = 2
        self.transition["a"][:] = 3
        self.transition["f"][:] = [100, 201]
        self.transition["term"][0] = True
        self.transition["done"][:] = True
        self._record(1)
        np.testing.assert_array_equal(self.states[:, :, 0], [[0, 0], [1, 1], [0, 2]])
        np.testing.assert_array_equal(self.actions[:, :, 0], [[1, 1], [0, 3]])

    def test_reject_invalid_transition(self):
        """Reject early resets, failed endpoints, phase slips and discontinuous state history."""
        for field, value in (("done", True), ("term", True), ("f", 101), ("s", 1), ("s1", np.nan), ("a", np.inf)):
            with self.subTest(field=field):
                previous = self.transition[field].copy()
                self.transition[field][0] = value
                with self.assertRaises(ValueError):
                    self._record(0)
                self.transition[field] = previous

    def test_nonfinite_reset(self):
        """Reject an infinite initial state even if the pre-action reading agrees."""
        self.states[0, 0, 0] = self.transition["s"][0, 0] = np.inf
        with self.assertRaises(ValueError):
            self._record(0)

    def test_logger_roundtrip(self):
        """Keep every 50 Hz control boundary and raw action in the common onboard format."""
        states = np.arange(3 * 71, dtype=np.float32).reshape(3, 71)
        states[:, 3:7] = [0.0, 0.0, 0.6, 0.8]
        actions = np.arange(2 * 29, dtype=np.float32).reshape(2, 29)
        joints = [f"joint_{i}" for i in range(29)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            collect._save(path, states, actions, joints)
            log = load_episode(path, joints, len(actions), path.with_suffix(".csv"))
            np.testing.assert_array_equal(log.states, states)
            np.testing.assert_array_equal(log.actions, actions)

    def test_reference_tail(self):
        """Require all ten preview steps on a training prefix and no padding on a full test motion."""
        train = {
            "name": "run",
            "file": "run.csv",
            "start_control": 0,
            "collection_controls": 250,
            "reference_controls": 260,
        }
        test = {
            "name": "walk",
            "file": "walk.csv",
            "start_control": 0,
            "collection_controls": 250,
            "reference_controls": 250,
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split, clip in (("train", train), ("eval", test)):
                folder = root / f"sysid_datasets_{split}"
                folder.mkdir()
                (folder / clip["file"]).touch()
            with patch.object(collect, "load_plan", side_effect=[[train], [test]]):
                plan = collect._prepare_motions(root, root, root / "library")
            self.assertEqual([clip["split"] for clip in plan.values()], ["train", "eval"])
            for i, (first, second) in enumerate(
                (
                    (dict(train, reference_controls=259), test),
                    (train, dict(test, reference_controls=260)),
                    (train, train),
                )
            ):
                with (
                    self.subTest(i=i),
                    patch.object(collect, "load_plan", side_effect=[[first], [second]]),
                    self.assertRaises(ValueError),
                ):
                    collect._prepare_motions(root, root, root / str(i))
