# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check the paired G1 training recipe without a robot, GPU, or model checkpoint."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples.wm_calibration.dense_rollout import DenseWindows
from examples.wm_calibration.g1.dct import fit
from examples.wm_calibration.g1.dct.recordings import Episode
from newton_calibration.world_model import FloatingBaseStateSpace


class TestG1Dct(unittest.TestCase):
    def test_recipe(self):
        """Keep only the selected joint fit."""
        recipe = fit.RECIPE
        self.assertEqual((recipe.window, recipe.updates, recipe.seed), (40, 700, 101))
        self.assertEqual((recipe.batch_size, recipe.open_burnin), (1024, 24))
        self.assertEqual((recipe.closed_batch, recipe.closed_horizon, recipe.tbptt), (128, 64, 32))
        self.assertEqual((recipe.wm_lr, recipe.theta_lr), (3.5e-5, 0.01))

    def test_delayed_open(self):
        """Preserve the first 300 updates and delay only the last eighth thereafter."""
        rows = np.arange(fit.RECIPE.batch_size)
        calls = []

        def primary(indices, starts, *, burnin=0, scale=1.0):
            np.testing.assert_array_equal(starts, indices + 100)
            calls.append((indices[0], len(indices), burnin, scale))
            return 11.0 if burnin else 3.0

        graph = SimpleNamespace(primary=primary, feedback=lambda *_: 0.0)
        for step, expected in [(300, 3.0), (301, 4.0)]:
            result = fit._backward(rows, rows + 100, step, graph)
            self.assertEqual(result["open_loss"], expected)
        self.assertEqual(calls, [(0, 1024, 0, 1.0), (0, 896, 0, 0.875), (896, 128, 24, 0.125)])

    def test_ramp(self):
        """Match the policy ramp and the learning-rate endpoints."""
        self.assertEqual([fit._weight(i) for i in (300, 301, 350, 400, 700)], [0, 0.005, 0.25, 0.5, 0.5])
        self.assertAlmostEqual(fit._lr(1), 7e-7)
        self.assertAlmostEqual(fit._lr(50), 3.5e-5)
        self.assertAlmostEqual(fit._lr(700), 3.5e-6)

    def test_boundaries(self):
        """Keep the leading history and final state inside each independent episode."""
        episodes = [
            Episode(str(n), np.arange(n + 1) + 1000 * n, np.arange(n) + 100 * n, Path("motion.csv")) for n in (92, 93)
        ]
        windows = DenseWindows(episodes)
        np.testing.assert_array_equal(windows.train, [[0, 28], [1, 28], [1, 29]])
        states, actions = windows.gather(*windows.train.T, 64)
        np.testing.assert_array_equal(states[:, [0, -1]], [[92000, 92092], [93000, 93092], [93001, 93093]])
        np.testing.assert_array_equal(actions[:, [0, -1]], [[9200, 9291], [9300, 9391], [9301, 9392]])
        for i, t in [(0, 29), (1, 27), (-1, 28)]:
            with self.assertRaises(ValueError):
                windows.gather(np.array([i]), np.array([t]), 64)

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
        rows = np.arange(fit.RECIPE.batch_size)
        calls = []

        def feedback(indices, starts, weight):
            np.testing.assert_array_equal(indices, rows[:128])
            np.testing.assert_array_equal(starts, rows[:128] + 17)
            calls.append(weight)
            return 1.5

        graph = SimpleNamespace(feedback=feedback, primary=lambda *_a, **_kw: 0.0)
        for step in (300, 301, 400):
            result = fit._backward(rows, rows + 17, step, graph)
            self.assertEqual(result["closed_loss"], 1.5 if step > 300 else 0)
        self.assertEqual(calls, [0.005, 0.5])
