# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for the G1 measured-history test protocol."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples.wm_calibration.common import read_json, sha256_file, write_json
from examples.wm_calibration.g1.dct import evaluate
from newton_calibration.world_model import FloatingBaseStateSpace


def _episode(name, n):
    states = np.zeros((n + 1, 71), dtype=np.float32)
    states[:, 6] = 1
    states[:, 13:42] = np.arange(n + 1)[:, None]
    actions = np.repeat(np.arange(n, dtype=np.float32)[:, None], 29, axis=1)
    return SimpleNamespace(name=name, states=states, actions=actions)


class TestG1Evaluation(unittest.TestCase):
    def test_export_identity(self):
        """Reject a different parent model, train/test overlap and a mismatched USD."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hashes = {}
            for name in ("world_model.pt", "theta_final.npy", "calibrated.usd"):
                (root / name).write_bytes(name.encode())
                hashes[name] = sha256_file(root / name)
            reference = read_json(Path(evaluate.__file__).with_name("reference.json"))
            config = {
                "initial_sha256": reference["case_files"]["models/pre_E8/world_model.pt"]["sha256"],
                "checkpoint": "world_model.pt",
                "checkpoint_sha256": hashes["world_model.pt"],
                "paired_sha256": hashes,
                "fit_metadata": {"clips": [{"clip": "train"}]},
                "saved_update": 700,
            }
            meta = root / "model_config.json"
            write_json(meta, {**config, "initial_sha256": "wrong"})
            with self.assertRaisesRegex(ValueError, "E8"):
                evaluate._pair(root, [_episode("eval", 32)])
            write_json(meta, config)
            self.assertEqual(evaluate._pair(root, [_episode("eval", 32)])["paired_sha256"], hashes)
            with self.assertRaisesRegex(ValueError, "disjoint"):
                evaluate._pair(root, [_episode("train", 32)])
            (root / "calibrated.usd").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "one export"):
                evaluate._pair(root, [_episode("eval", 32)])

    def test_windows(self):
        """Use only full 256-tick blocks for open replay and a single continuous run for closed replay."""
        episodes = [_episode("run1_subject2", 11890), _episode("walk1_subject1", 13065)]
        windows = evaluate._windows(episodes, closed=False)
        self.assertEqual(len(windows), 97)
        self.assertEqual([windows[i].start for i in (0, 1, 45, 46, 96)], [28, 284, 11548, 28, 12828])
        self.assertEqual(sum(job.steps for job in windows), 9700)
        closed = evaluate._windows(episodes, closed=True)
        self.assertEqual([(job.start, job.steps) for job in closed], [(28, 11862), (28, 13037)])

    def test_score(self):
        """Pool squared joint errors by frame count and reject a shifted pre-action start."""
        episodes = [_episode("one", 30), _episode("two", 31)]
        jobs = evaluate._windows(episodes, closed=True)
        q = np.array([ep.states[28:31, 13:42] for ep in episodes])
        q[0, 1] += 2
        valid = np.zeros(2, dtype=bool)
        row = evaluate._score(jobs, (q, np.array([2, 3]), valid), closed=True)
        self.assertAlmostEqual(row["rmse_deg"], math.degrees(math.sqrt(4 / 5)))
        self.assertAlmostEqual(row["per_clip_deg"]["one"], math.degrees(math.sqrt(2)))
        self.assertEqual(row["per_clip_deg"]["two"], 0)
        q[0, 0] += 1
        with self.assertRaisesRegex(ValueError, "warm start"):
            evaluate._score(jobs, (q, np.array([2, 3]), valid), closed=True)

    def test_failure(self):
        """Withhold scores on partial, nonfinite or failed rollouts even at full reported length."""
        jobs = evaluate._windows([_episode("one", 256)], closed=False)
        q = np.repeat(np.arange(29, 129)[None, :, None], 29, axis=2).astype(float)
        for n, failed, last in ((99, False, 128), (100, True, 128), (100, False, np.nan)):
            with self.subTest(n=n, failed=failed, last=last):
                q[0, -1] = last
                row = evaluate._score(jobs, (q, [n], [failed]), closed=False)
                self.assertIsNone(row["rmse_deg"])
                self.assertIsNone(row["per_clip_deg"]["one"])
                self.assertEqual(len(row["failures"]), 1)

    def test_replay(self):
        """Prime all 28 history tokens, align previous actions, and avoid feeding future measurements to the actor."""
        try:
            import torch
        except ImportError:
            self.skipTest("Requires PyTorch")

        episode = _episode("motion", 256)
        history = []

        def predict_increment(state, action, theta, *, history):
            history.append((state[4][0, 0].item(), action[0, 0].item()))

        def step(state, action, theta, *, history):
            return (*state[:4], state[4] + action, state[5])

        model = SimpleNamespace(
            state_space=FloatingBaseStateSpace(29),
            history=lambda _: history,
            predict_increment=predict_increment,
            step=step,
        )
        theta = np.zeros(326, dtype=np.float32)
        jobs = evaluate._windows([episode], closed=False)
        episode.actions[28:] = 1
        result = evaluate._replay(jobs, model, theta, "cpu")
        self.assertEqual(history, [(i, i) for i in range(28)])
        self.assertEqual(evaluate._score(jobs, result, closed=False)["rmse_deg"], 0)

        class Actor:
            hist = 10

            def __call__(self, obs, goal):
                if goal.item() == 28:
                    torch.testing.assert_close(obs[0, :, 0], torch.arange(19, 29).float())
                    torch.testing.assert_close(obs[0, :, 1], torch.arange(18, 28).float())
                return torch.ones((1, 29))

        motion = SimpleNamespace(
            names=["motion"], clip_start=torch.tensor([0]), clip_end=torch.tensor([256]), goal=lambda frame, _: frame
        )
        mdp = SimpleNamespace(
            motion=motion,
            obs=lambda state, prev, _xi, _frame: torch.stack((state[4][:, 0], prev[:, 0]), dim=1),
            termination=lambda _state, frame: frame > 256,
        )
        jobs = evaluate._windows([episode], closed=True)
        episode.actions[28:] = 999
        result = evaluate._replay(jobs, model, theta, "cpu", policy=(mdp, Actor(), 10, None))
        self.assertEqual(evaluate._score(jobs, result, closed=True)["rmse_deg"], 0)

        # A terminal transition still has a valid pre-action pose, but invalidates the score.
        mdp.termination = lambda _state, frame: frame == 30
        result = evaluate._rollout(
            jobs,
            model.state_space,
            torch.tensor(episode.states[[28]]),
            lambda state, action: step(state, action, theta, history=[]),
            policy=(mdp, Actor(), 10, None),
            graph=False,
        )
        row = evaluate._score(jobs, result, closed=True)
        self.assertEqual(row["covered"], 2)
        self.assertEqual(row["failures"][0]["length"], 2)
        self.assertIsNone(row["rmse_deg"])
