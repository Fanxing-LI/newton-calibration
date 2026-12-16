# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the paired G1 training recipe without a robot, GPU, or model checkpoint."""

import unittest
from types import SimpleNamespace

import numpy as np

from examples.wm_calibration.g1.dct import fit
from examples.wm_calibration.g1.dct.closed import ClosedLoop
from newton_calibration.world_model import FloatingBaseStateSpace


class TestG1Dct(unittest.TestCase):
    def test_recipe(self):
        """Keep the whole-motion and development runs distinct."""
        flags = ["--case", "data", "--out", "runs/trial"]
        args = fit._args(flags)
        self.assertEqual((args.horizon, args.split, args.seed), (33, 32, 101))
        self.assertEqual((args.batch, args.open_burnin, args.gamma), (1024, 24, 1.0))
        self.assertEqual((args.closed_batch, args.closed_horizon, args.tbptt), (128, 128, 40))
        self.assertTrue(args.graph)
        dev = fit._args([*flags, "--horizon", "32", "--split", "36"])
        self.assertEqual((dev.horizon, dev.split), (32, 36))
        self.assertNotEqual(fit.EXPECTED_STARTS[32, 101], fit.EXPECTED_STARTS[36, 101])

    def test_delayed_open(self):
        """Preserve the first 300 updates and delay only the last eighth thereafter."""
        args = fit._args(["--case", "data", "--out", "runs/trial"])
        rows = np.arange(args.batch)
        calls = []

        def primary(indices, starts, *, burnin=0, scale=1.0):
            np.testing.assert_array_equal(starts, indices + 100)
            calls.append((indices[0], len(indices), burnin, scale))
            return 11.0 if burnin else 3.0

        graph = SimpleNamespace(primary=primary)
        for step, expected in [(300, 3.0), (301, 4.0)]:
            result = fit._primary(None, rows, rows + 100, None, args, step, graph)
            self.assertEqual(result["open_loss"], expected)
        self.assertEqual(calls, [(0, 1024, 0, 1.0), (0, 896, 0, 0.875), (896, 128, 24, 0.125)])

    def test_ramp(self):
        """Match the policy ramp and the learning-rate endpoints."""
        self.assertEqual([fit._weight(i) for i in (300, 301, 350, 400, 1000)], [0, 0.005, 0.25, 0.5, 0.5])
        self.assertAlmostEqual(fit._lr(1), 1e-6)
        self.assertAlmostEqual(fit._lr(50), 5e-5)
        self.assertAlmostEqual(fit._lr(1000), 5e-6)

    def test_holdout(self):
        """Reject a partial set of excluded motions before sampling."""
        windows = SimpleNamespace(corpus=SimpleNamespace(episode_names=["train"] * 32 + list(fit.HOLDOUT[:3])))
        with self.assertRaisesRegex(ValueError, "four fixed holdouts"):
            fit._split(windows, 32)

    def test_sensor_scale(self):
        """Score the same 61 channels with packed and full state-increment scales."""
        try:
            import torch
        except ImportError:
            self.skipTest("Requires PyTorch")

        space = FloatingBaseStateSpace(29, sensor_only=True)
        reference = torch.zeros(2, 3, 71)
        reference[..., 6] = 1
        estimate = reference.clone()
        estimate[..., 10:] += 0.25
        prediction = space.unflatten(estimate)
        scale = torch.linspace(0.1, 1.0, 70)

        def score(std):
            return space.observation_errors(prediction, reference, output_std=std, error_floor=std, loss_type="huber")

        expected = score(scale)
        self.assertTrue((expected > 0).all())
        torch.testing.assert_close(score(scale[-61:]), expected)

    def test_feedback_prefix(self):
        """Score only the first 128 rows and preserve their absolute start times."""
        args = fit._args(["--case", "data", "--out", "runs/trial"])
        rows = np.arange(args.batch)
        calls = []

        def feedback(indices, starts, horizon, weight):
            np.testing.assert_array_equal(indices, rows[:128])
            np.testing.assert_array_equal(starts, rows[:128] + 17)
            calls.append((horizon, weight))
            return 1.5

        graph = SimpleNamespace(feedback=feedback)
        for step in (300, 301, 400):
            result = fit._feedback(None, rows, rows + 17, args, None, step, graph)
            self.assertEqual(result["closed_loss"], 1.5 if step > 300 else 0)
        self.assertEqual(calls, [(128, 0.005), (128, 0.5)])

    def test_chunk_weight(self):
        """Give the last eight policy steps the same per-step weight as the first 120."""

        branch = SimpleNamespace(fit=SimpleNamespace(rollout_discount=1.0, loss=lambda _p, _t: 1.0))
        segments = [(None, np.zeros((1, n)), None) for n in (40, 40, 40, 8)]
        weights = list(ClosedLoop._chunk_losses(branch, iter(segments), 128, 1.0))
        self.assertEqual(weights, [40 / 128, 40 / 128, 40 / 128, 8 / 128])
