# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the 5-step USD-driven WM calibration configs, corpus, and Markdown reporting."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.wm_calibration.common import (
    TrajectoryCorpus,
    build_state_space,
    case_paths,
    load_yaml,
    resolve_actuator_maps,
    resolve_error_config,
    write_shard,
)
from examples.wm_calibration.evaluate import _render_markdown
from examples.wm_calibration.sysID import _build_disjoint_split

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "wm_calibration"


class TestWMPipelineConfigsAndCorpus(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("yaml"), "requires PyYAML")
    def test_g1_and_franka_yaml_configs_define_all_hyperparameters(self):
        """Validate that both G1 and Franka configs define complete numerical hyperparameters."""
        shared_error = _EXAMPLES / "error.yaml"
        self.assertTrue(shared_error.is_file())
        for name, expected_fb, n_bodies, n_joints in (("franka", False, 7, 7), ("g1", True, 30, 29)):
            with self.subTest(system=name):
                paths = case_paths(_EXAMPLES / name / "cfgs" / "sim_cfgs.yaml")
                self.assertEqual(paths["error_cfg"], shared_error.resolve())
                sim_cfg = load_yaml(paths["sim_cfg"])
                err_cfg = resolve_error_config(sim_cfg, load_yaml(paths["error_cfg"]))
                self.assertEqual(sim_cfg["system"]["name"], name)
                self.assertIs(sim_cfg["system"]["floating_base"], expected_fb)
                self.assertEqual(len(err_cfg["bodies"]), n_bodies)
                self.assertEqual(len(err_cfg["joints"]), n_joints)
                self.assertEqual(err_cfg["num_real"], 5)
                self.assertEqual(err_cfg["num_rand"], 1024)
                for key in (
                    "real_seed",
                    "real_sampling",
                    "rand_sampling",
                    "inertia_triangle_margin",
                    "sobol_batch_size",
                    "max_rejection_draws",
                ):
                    self.assertIn(key, err_cfg)
                for key in (
                    "rigid_linear_damping",
                    "rigid_angular_damping",
                    "self_collision_enabled",
                ):
                    self.assertIn(key, sim_cfg["solver"])
                for key in (
                    "model_dt",
                    "training_mode",
                    "optimizer",
                    "weight_decay",
                    "lr_schedule",
                    "warmup_updates",
                    "min_lr_ratio",
                    "noise",
                    "error_kind",
                    "grad_clip_norm",
                    "progress_every",
                    "in_norm_eps",
                    "out_norm_eps",
                    "norm_max_count",
                    "feature_limit",
                    "eval_horizons",
                    "eval_window_count",
                    "eval_min_stride",
                    "smoke_eval_windows",
                    "prefetch_queue_size",
                ):
                    self.assertIn(key, sim_cfg["world_model"])
                for key in (
                    "steps",
                    "batch_size",
                    "imagine_steps",
                    "lr",
                    "loss_type",
                    "huber_delta",
                    "grad_clip_norm",
                    "prior_weight",
                    "prior_blocks",
                    "adam_betas",
                    "adam_epsilon",
                    "eval_every",
                    "development_windows",
                    "dev_grid_step",
                    "sensor_only",
                    "chunk_size",
                    "seed",
                ):
                    self.assertIn(key, sim_cfg["sysid"])
                self.assertEqual(sim_cfg["sysid"]["imagine_steps"], 16)
                self.assertEqual(sim_cfg["sysid"]["prior_weight"], 1.0)
                self.assertEqual(sim_cfg["sysid"]["prior_blocks"], [])
                self.assertEqual(sim_cfg["world_model"]["model_dt"], 0.02)
                self.assertEqual(sim_cfg["world_model"]["temporal_attention_spans"], [4, 4, 4, 4])
                self.assertIn("preload_limit_gb", sim_cfg["evaluation"])
                self.assertIn("nerd_batch_size", sim_cfg["evaluation"])
                self.assertEqual(sim_cfg["world_model"]["max_updates"], 30000)
                self.assertEqual(sim_cfg["sysid"]["steps"], 800)
                self.assertEqual(sim_cfg["evaluation"]["heldout_count"], 4)
                arm, eff, kd = resolve_actuator_maps(sim_cfg, err_cfg["joints"])
                self.assertEqual(len(arm), n_joints)
                self.assertEqual(len(eff), n_joints)
                self.assertEqual(len(kd), n_joints)
                space = build_state_space(floating_base=expected_fb, num_joints=n_joints)
                self.assertEqual(space.state_dim, (13 + 2 * n_joints) if expected_fb else 2 * n_joints)

    def test_trajectory_corpus_supports_preloaded_mmap_and_strided_observations(self):
        """Align strided observation records (100 Hz) with fine actions (500 Hz) and preload cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "shard_0"
            # 2 episodes: 500 Hz physics (50 fine steps), 100 Hz recording (10 obs intervals -> 11 obs states).
            n_eps, n_obs, n_fine, s_dim, a_dim = 2, 11, 50, 4, 2
            states = np.arange(n_eps * n_obs * s_dim, dtype=np.float32).reshape(n_eps * n_obs, s_dim)
            actions = np.arange(n_eps * n_fine * a_dim, dtype=np.float32).reshape(n_eps * n_fine, a_dim)
            index = np.array(
                [
                    [0, 0, 0, n_obs, 0, n_fine, 0],
                    [0, 1, n_obs, n_obs, n_fine, n_fine, 0],
                ],
                dtype=np.int64,
            )
            meta = {
                "physics_dt": 0.002,
                "control_dt": 0.02,
                "record_dt": 0.01,
                "state_dim": s_dim,
                "action_dim": a_dim,
                "heldout_episodes": [1],
                "episode_names": ["ep_fit", "ep_heldout"],
            }
            write_shard(root, states=states, actions=actions, index=index, metadata=meta)

            preloaded = TrajectoryCorpus(root, include_heldout=False, preload=True)
            mapped = TrajectoryCorpus(root, include_heldout=False, preload=False)
            self.assertEqual(preloaded.record_stride, 5)
            self.assertEqual(len(preloaded.table), 1)
            self.assertEqual(preloaded.episode_names, ["ep_fit"])
            # imagine_steps=15 with stride=5 -> 3 obs intervals -> starts = 11 - 3 = 8 legal starts.
            np.testing.assert_array_equal(preloaded.starts(15), [8])

            s1, a1, c1 = preloaded.sample(6, 15, np.random.default_rng(42))
            s2, a2, c2 = mapped.sample(6, 15, np.random.default_rng(42))
            self.assertEqual(s1.shape, (6, 4, s_dim))
            self.assertEqual(a1.shape, (6, 15, a_dim))
            np.testing.assert_array_equal(s1, s2)
            np.testing.assert_array_equal(a1, a2)
            np.testing.assert_array_equal(c1, c2)

            heldout = TrajectoryCorpus(root, include_heldout=True)
            self.assertEqual(heldout.episode_names, ["ep_heldout"])

            # Verify control-rate action_dt storage produces bit-for-bit identical gathered actions.
            ctrl_root = Path(tmp) / "shard_ctrl"
            ctrl_actions = np.arange(n_eps * 5 * a_dim, dtype=np.float32).reshape(n_eps * 5, a_dim)
            fine_actions = np.repeat(ctrl_actions.reshape(n_eps, 5, a_dim), 10, axis=1).reshape(-1, a_dim)
            idx_ctrl = np.array([[0, 0, 0, n_obs, 0, 5, 0], [0, 1, n_obs, n_obs, 5, 5, 0]], dtype=np.int64)
            idx_fine = np.array([[0, 0, 0, n_obs, 0, 50, 0], [0, 1, n_obs, n_obs, 50, 50, 0]], dtype=np.int64)
            write_shard(
                ctrl_root, states=states, actions=ctrl_actions, index=idx_ctrl, metadata={**meta, "action_dt": 0.02}
            )
            fine_root = Path(tmp) / "shard_fine"
            write_shard(
                fine_root, states=states, actions=fine_actions, index=idx_fine, metadata={**meta, "action_dt": 0.002}
            )
            c_ctrl = TrajectoryCorpus(ctrl_root, include_heldout=False, preload=True)
            c_fine = TrajectoryCorpus(fine_root, include_heldout=False, preload=True)
            np.testing.assert_array_equal(c_ctrl.starts(15), c_fine.starts(15))
            sc, ac, cc = c_ctrl.sample(8, 15, np.random.default_rng(7))
            sf, af, cf = c_fine.sample(8, 15, np.random.default_rng(7))
            np.testing.assert_array_equal(sc, sf)
            np.testing.assert_array_equal(ac, af)
            np.testing.assert_array_equal(cc, cf)

            # Verify 50 Hz (step_dt=0.02) subsampling and causal history warm-up on the same 100 Hz shard.
            c_50hz = TrajectoryCorpus(ctrl_root, include_heldout=False, step_dt=0.02, preload=True)
            self.assertEqual((c_50hz.record_stride, c_50hz.obs_sub_stride), (1, 2))
            np.testing.assert_array_equal(c_50hz.starts(3), [3])
            hs, ha, vh, s50, a50, _ = c_50hz.gather_with_history(np.array([0, 0]), np.array([0, 2]), 2, 4)
            self.assertEqual(
                (hs.shape, ha.shape, s50.shape, a50.shape), ((2, 4, s_dim), (2, 4, a_dim), (2, 3, s_dim), (2, 2, a_dim))
            )
            np.testing.assert_array_equal(vh, [0, 2])

    def test_markdown_report_renders_metrics_and_parameter_errors(self):
        """Render a complete evaluation Markdown report with reduction summary and tables."""
        report = {
            "system": "franka",
            "backend": "nerd",
            "target": 0,
            "calibrated_usd": "outputs/franka_r0.usd",
            "heldout_episodes": ["e0", "e1", "e2", "e3"],
            "elapsed_seconds": 1.25,
            "groups": {
                "ideal": {
                    "open": {"joint_pos_deg": 4.0, "joint_vel_rad_s": 0.5},
                    "closed": {"joint_pos_deg": 2.0, "joint_vel_rad_s": 0.3},
                    "per_episode": {f"e{i}": {"joint_pos_deg": 2.0} for i in range(4)},
                },
                "calibrated": {
                    "open": {"joint_pos_deg": 1.0, "joint_vel_rad_s": 0.1},
                    "closed": {"joint_pos_deg": 0.5, "joint_vel_rad_s": 0.08},
                    "per_episode": {f"e{i}": {"joint_pos_deg": 0.5} for i in range(4)},
                },
            },
            "parameter_errors": {
                "normalized_rmse_ideal": 0.6,
                "normalized_rmse_calibrated": 0.2,
                "block_mass_rmse": 0.15,
            },
        }
        md = _render_markdown(report)
        self.assertIn("# World-Model SysID Evaluation Report (`franka`)", md)
        self.assertIn("75.0%", md)
        self.assertIn("| `mass` | 0.1500 |", md)

    def test_window_disjoint_split_uses_all_episodes_with_zero_state_overlap(self):
        """All non-heldout episodes participate in fit while excluding exact dev-window footprints."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "shard_0"
            n_eps, n_obs, s_dim, a_dim = 4, 2000, 4, 2
            states = np.zeros((n_eps * n_obs, s_dim), dtype=np.float32)
            actions = np.zeros((n_eps * (n_obs - 1), a_dim), dtype=np.float32)
            index = np.array(
                [[0, e, e * n_obs, n_obs, e * (n_obs - 1), n_obs - 1, 0] for e in range(n_eps)],
                dtype=np.int64,
            )
            meta = {
                "physics_dt": 0.002,
                "control_dt": 0.02,
                "record_dt": 0.002,
                "action_dt": 0.002,
                "state_dim": s_dim,
                "action_dim": a_dim,
                "heldout_episodes": [],
                "episode_names": [f"ep_{e}" for e in range(n_eps)],
            }
            write_shard(root, states=states, actions=actions, index=index, metadata=meta)
            corpus = TrajectoryCorpus(root, include_heldout=False, preload=True)
            fit_view, dev_wins = _build_disjoint_split(
                corpus, imagine_steps=32, loss_stride=1, dev_windows_target=16, dev_grid_step=200, seed=0
            )
            self.assertEqual(len(dev_wins), 16)
            # Every single episode must retain > 80% of its starts in fit.
            self.assertTrue(np.all(fit_view.counts > 1600))
            # Check strictly zero state-frame overlap between ALL legal fit starts and ALL dev windows.
            dev_by_ep: dict[int, list[int]] = {e: [] for e in range(n_eps)}
            for ep, st in dev_wins:
                dev_by_ep[int(ep)].append(int(st))
            for ep in range(n_eps):
                ranks = np.arange(int(fit_view.counts[ep]), dtype=np.int64)
                actual_fit = fit_view.map_starts(np.full_like(ranks, ep), ranks)
                self.assertEqual(len(np.unique(actual_fit)), len(actual_fit))
                for d in dev_by_ep[ep]:
                    # No fit window [f, f+32] may overlap dev window [d, d+32].
                    overlap = (actual_fit <= d + 32) & (actual_fit + 32 >= d)
                    self.assertFalse(bool(np.any(overlap)))
