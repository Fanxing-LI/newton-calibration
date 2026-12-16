# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep Torch optional until a fit starts.

"""Matched, warm-started G1 rollouts for frozen, joint and model-only fitting."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from newton_calibration.world_model import FloatingBaseStateSpace, USDParameterSpec, compute_loss_stride, triangle_ok

from .common import TrajectoryCorpus, load_trained_world_model, sha256_file

HISTORY = 28
TRAIN_FOOTPRINT = 256
DEV_WINDOW = 32
GUARD = 50
DEV_FRACTION = 0.10
RECORDS_PER_CONTROL = 4
SENSOR_CHANNELS = 61
TRAIN_OBJECTIVE = "mean_torch_huber_delta2_scaled_body_gyro_q_dq_native_steps"
DEV_OBJECTIVE = "joint_angle_rmse_deg_32_control_steps"


def project_dense_theta(spec: USDParameterSpec, theta: np.ndarray, *, triangle_margin: float) -> np.ndarray:
    """Project one optimizer iterate to feasible parameters before development and USD export."""
    projected = spec.project_valid(theta, triangle_margin=triangle_margin).astype(np.float32)

    def moments():
        # Both the optimizer (theta) and USD (diagonalInertia) round to float32 independently.
        diag = spec.physical(projected)["diag"][0]
        return np.stack((diag, diag.astype(np.float32)), axis=1)

    diag = moments()
    invalid = ~triangle_ok(diag, margin=0)
    if invalid.any():
        # Allow for both roundings, changing only the offending bodies, not the global fit bounds.
        margin = triangle_margin + 4 * float(np.spacing(np.float32(diag[invalid].max())))
        safe = spec.project_valid(projected, triangle_margin=margin)
        block = spec.block(projected, "inertia").reshape(-1, 3)
        block[invalid] = spec.block(safe, "inertia").reshape(-1, 3)[invalid]
        if not triangle_ok(moments(), margin=0).all():
            raise ValueError("Infeasible inertia after float32 USD projection")
    return projected


def normalizer_fingerprint(model: Any) -> str:
    """Compute a SHA-256 fingerprint over all running normalizer buffers."""
    digest = hashlib.sha256()
    for name in ("in_norm", "out_norm", "contact_norm"):
        mod = getattr(model, name, None)
        if mod is None:
            continue
        for buf_name, buf in mod.named_buffers():
            digest.update(f"{name}.{buf_name}".encode())
            digest.update(buf.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _finite_prefix(array: np.ndarray) -> int:
    bad = np.flatnonzero(~np.isfinite(array).all(axis=1))
    return int(bad[0]) if len(bad) else len(array)


def _usable_ticks(corpus: TrajectoryCorpus, row: int) -> int:
    """Count complete controls before the first invalid record, including off-grid records."""
    shard, _, _, s, ns, a, na, failed = map(int, corpus.table[row])
    states, actions = corpus.shards[shard]
    if min(s, a, na) < 0 or ns < 1 or s + ns > len(states) or a + na > len(actions):
        raise ValueError(f"Invalid target episode index at row {row}")
    # A failed episode's terminal observation is never a valid endpoint, even when finite.
    n_states = _finite_prefix(states[s : s + ns - int(bool(failed))])
    n_actions = _finite_prefix(actions[a : a + na])
    return max(0, min(n_actions, (n_states - 1) // RECORDS_PER_CONTROL))


class DenseWindows:
    """Keep coordinates in control ticks until gathering a complete native-grid footprint."""

    def __init__(self, corpus: TrajectoryCorpus) -> None:
        self.corpus = corpus
        self.k = compute_loss_stride(corpus.step_dt, corpus.control_dt)
        if (
            self.k not in (1, 2, 4)
            or (corpus.physics_dt, corpus.record_dt, corpus.action_dt, corpus.control_dt) != (0.001, 0.005, 0.02, 0.02)
            or corpus.record_stride != 1
            or corpus.obs_sub_stride * self.k != RECORDS_PER_CONTROL
        ):
            raise ValueError("Dense fitting requires 1 ms physics, 5 ms records, 20 ms actions and 5/10/20 ms models")
        if any(corpus.is_heldout):
            raise ValueError("Held-out clips must be filtered before constructing fitting windows")
        self.usable = np.array([_usable_ticks(corpus, row) for row in range(len(corpus.table))])
        self.clips = []
        train, dev = [], []
        for row in np.argsort(corpus.table[:, 2]):
            ticks = int(self.usable[row])
            # On short clips reserve at least one complete central development footprint.
            # Never fall back to putting the entire clip in training.
            span = min(ticks, max(HISTORY + DEV_WINDOW, round(ticks * DEV_FRACTION)))
            lo = (ticks - span) // 2
            hi = lo + span
            development = np.arange(lo + HISTORY, hi - DEV_WINDOW + 1, DEV_WINDOW)
            starts = np.arange(HISTORY, ticks - TRAIN_FOOTPRINT + 1)
            starts = starts[(starts + TRAIN_FOOTPRINT < lo - GUARD) | (starts - HISTORY > hi + GUARD)]
            train.append(np.column_stack((np.full_like(starts, row), starts)))
            dev.append(np.column_stack((np.full_like(development, row), development)))
            self.clips.append(
                {
                    "clip_id": int(corpus.table[row, 2]),
                    "clip": corpus.episode_names[row],
                    "failed": bool(corpus.table[row, 7]),
                    "recorded_controls": int(corpus.table[row, 6]),
                    "usable_controls": ticks,
                    "dev_bounds_inclusive": [lo, hi],
                    "train_starts": len(starts),
                    "dev_windows": len(development),
                    "use": "train_dev" if len(starts) else ("dev_only" if len(development) else "too_short"),
                }
            )
        self.train = np.concatenate(train)
        self.dev = np.concatenate(dev)
        if not len(self.train) or not len(self.dev):
            raise ValueError("No complete guard-separated warm training and development windows")
        self.train_sha256 = hashlib.sha256(self._coordinates(*self.train.T)).hexdigest()
        self.dev_sha256 = hashlib.sha256(self._coordinates(*self.dev.T)).hexdigest()
        self.sampled = hashlib.sha256()
        self.sample_count = 0

    def _coordinates(self, trajectories: np.ndarray, starts: np.ndarray) -> bytes:
        # Use original clip IDs, not indices into the held-out-filtered table.
        return np.column_stack((self.corpus.table[trajectories, 2], starts)).astype("<i8", copy=False).tobytes()

    def sample(self, batch: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw uniformly with replacement, independently of horizon, model rate and micro-batching."""
        rows = self.train[rng.integers(len(self.train), size=batch)]
        return rows[:, 0], rows[:, 1]

    def record(self, trajectories: np.ndarray, starts: np.ndarray) -> np.ndarray:
        """Fingerprint only optimizer batches (not Tuning's gradient warm-up) and map to raw records."""
        self.sampled.update(self._coordinates(trajectories, starts))
        self.sample_count += len(starts)
        return starts * RECORDS_PER_CONTROL

    def gather(self, trajectories: np.ndarray, starts: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Fetch the prefix and rollout together, with each raw action held for exactly k steps."""
        if np.any(starts < HISTORY) or np.any(starts + window > self.usable[trajectories]):
            raise ValueError("Incomplete measured history or rollout beyond the finite episode prefix")
        states, actions, _ = self.corpus.gather(trajectories, (starts - HISTORY) * self.k, (HISTORY + window) * self.k)
        return states, actions


class DenseRollout:
    """Share the target split, causal rollouts, sensor loss and development score across all three routes."""

    def __init__(
        self,
        model: Any,
        corpus: TrajectoryCorpus,
        *,
        loss_scale_model: str | Path | None,
        window: int,
        batch_size: int,
        micro_batch_size: int,
        max_updates: int,
        eval_every: int,
        seed: int,
        eval_batch: int = 512,
        rollout_discount: float = 1.0,
    ) -> None:
        import torch

        if (
            not 1 <= window <= TRAIN_FOOTPRINT
            or min(batch_size, micro_batch_size, max_updates, eval_every, eval_batch) < 1
        ):
            raise ValueError("Dense fitting requires 1 <= H <= 256 and positive budgets and batch sizes")
        if seed != 101:
            raise ValueError("Dense fitting requires seed 101 for paired physical batches")
        if loss_scale_model is None:
            raise ValueError("Dense supervision requires --loss-scale-model")
        if (
            len(corpus.shards) != 1
            or corpus.meta.get("physics_backend") != "ovphysx"
            or len(np.unique(corpus.table[:, 1])) != 1
            or len(corpus.table) != 36
            or len(np.unique(corpus.table[:, 2])) != 36
            or len(set(corpus.meta.get("heldout_episodes", []))) != 4
            or corpus.meta.get("num_episodes") != 40
        ):
            raise ValueError("Expected one OvPhysX target with 36 non-test clips and four held-out clips")
        if (
            not isinstance(model.state_space, FloatingBaseStateSpace)
            or model.state_space.num_joints != 29
            or model.action_dim != 29
            or model.state_space.observation_channels != SENSOR_CHANNELS
            or (model.state_dim, model.action_dim) != (corpus.state_dim, corpus.action_dim)
            or (model.physics_dt, model.control_dt) != (corpus.step_dt, corpus.control_dt)
        ):
            raise ValueError("Dense supervision requires an aligned G1 model with joint and body gyro sensors")
        ref, meta = load_trained_world_model(loss_scale_model, device="cpu")
        if (
            ref.system_name != model.system_name
            or type(ref.state_space) is not type(model.state_space)
            or ref.output_dim != model.output_dim
            or ref.action_dim != model.action_dim
            or ref.theta_dim <= 0
            or model.theta_dim not in (0, ref.theta_dim)
            or (ref.physics_dt, ref.control_dt) != (0.02, 0.02)
            or "finetune" in meta
            or "joint_optimization" in meta
        ):
            raise ValueError("Loss scales must come from the conditioned 20 ms pretrained checkpoint")
        self.scale_path = Path(loss_scale_model).expanduser().resolve() / meta.get("checkpoint", "world_model.pt")
        self.scale_checkpoint = sha256_file(self.scale_path)
        if meta.get("checkpoint_sha256", self.scale_checkpoint) != self.scale_checkpoint:
            raise ValueError("Loss scale checkpoint hash mismatch")
        scale = torch.maximum(ref.out_norm.std(), ref.error_floor).detach()[-SENSOR_CHANNELS:]
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("Loss scales must be positive and finite")
        torch.set_float32_matmul_precision("high")
        self.scale_sha256 = hashlib.sha256(scale.numpy().astype("<f4", copy=False).tobytes()).hexdigest()
        self.device = model.error_floor.device
        self.scale = scale.to(self.device)
        self.model = model.eval()
        self.normalizer_before = normalizer_fingerprint(model)
        self.windows = DenseWindows(corpus)
        self.k = self.windows.k
        self.window = window
        self.rollout_discount = float(rollout_discount)
        if not 0.0 < self.rollout_discount <= 1.0:
            raise ValueError("Rollout discount must be in (0, 1]")
        # t=0 is the first forecast, not the last warm-up token. Do not discount
        # state propagation, validation or the optimizer step itself.
        times = np.arange(self.window * self.k, dtype=np.float64)
        weights = self.rollout_discount**times
        self.time_weights = torch.as_tensor(weights / weights.sum(), dtype=torch.float32, device=self.device)
        self.batch_size = batch_size
        self.micro_batch_size = min(batch_size, micro_batch_size)
        self.max_updates = max_updates
        self.eval_every = eval_every
        self.eval_batch = eval_batch
        self.seed = seed

    def predict(self, trajectories, starts, theta, window):
        """Prime the model with measured native pairs, then predict without any reference resets."""
        import torch

        states, actions = self.windows.gather(trajectories, starts, window)
        states = torch.from_numpy(states).to(self.device)
        actions = torch.from_numpy(actions).to(self.device)
        prefix = HISTORY * self.k
        prediction = self.model.rollout(
            states[:, prefix],
            actions[:, prefix:],
            theta,
            history_states=states[:, :prefix],
            history_actions=actions[:, :prefix],
        )
        if not torch.stack([torch.isfinite(part).all() for part in prediction]).all():
            raise FloatingPointError("Nonfinite dense rollout; aborting fit")
        return prediction, states[:, prefix + 1 :]

    def loss(self, prediction, reference):
        """Mean Torch Huber over windows, native time steps and the 61 onboard sensor channels."""
        space = self.model.state_space
        # The shared sensor implementation returns 2 * sum(Huber) / increment_dim.
        # Undo both conventions without changing either the state space or the dynamics normalizers.
        errors = space.observation_errors(
            prediction, reference, output_std=self.scale, error_floor=self.scale, loss_type="huber", huber_delta=2.0
        )
        if self.rollout_discount == 1.0:
            return errors.mean() * (space.loss_denominator / (2 * SENSOR_CHANNELS))
        if errors.ndim != 2 or errors.shape[1] != self.time_weights.numel():
            raise ValueError("Expected one sensor error per batch item and prediction time")
        weighted = (errors * self.time_weights).sum(dim=1).mean()
        return weighted * (space.loss_denominator / (2 * SENSOR_CHANNELS))

    def backward(self, trajectories: np.ndarray, starts: np.ndarray, theta: Any) -> float:
        """Accumulate one effective batch, weighting even the final partial micro-batch by sample count."""
        import torch

        total = 0.0
        for first in range(0, len(starts), self.micro_batch_size):
            sl = slice(first, first + self.micro_batch_size)
            prediction, target = self.predict(trajectories[sl], starts[sl], theta, self.window)
            loss = self.loss(prediction, target) * (len(target) / len(starts))
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite dense sensor loss; aborting fit")
            loss.backward()
            total += value
        if theta is not None and (theta.grad is None or not torch.isfinite(theta.grad.norm())):
            raise FloatingPointError("Missing or nonfinite dense theta gradient; aborting fit")
        return total

    def development(self, theta: Any) -> float:
        """Pool squared joint-angle errors at 20 ms boundaries before taking one root [deg]."""
        import torch

        self.model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for first in range(0, len(self.windows.dev), self.eval_batch):
                trajectories, starts = self.windows.dev[first : first + self.eval_batch].T
                pred, ref = self.predict(trajectories, starts, theta, DEV_WINDOW)
                ticks = slice(self.k - 1, None, self.k)
                delta = pred[4][:, ticks] - self.model.state_space.unflatten(ref[:, ticks])[4]
                total += float(delta.double().square().sum())
                count += delta.numel()
        score = math.degrees(math.sqrt(total / count))
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite development joint-angle RMSE; aborting fit")
        return score

    def metadata(self, best_update: int) -> dict[str, Any]:
        """Check completion invariants and return common, control-coordinate provenance."""
        windows = self.windows
        if windows.sample_count != self.batch_size * self.max_updates:
            raise RuntimeError("Dense fitting did not consume exactly the requested optimizer batches")
        after = normalizer_fingerprint(self.model)
        if after != self.normalizer_before:
            raise RuntimeError("Running normalizers changed during dense fitting")
        return {
            "dense_supervision": True,
            "training_objective": TRAIN_OBJECTIVE
            if self.rollout_discount == 1.0
            else "normalized_discount_" + TRAIN_OBJECTIVE,
            "rollout_discount": self.rollout_discount,
            "discount_units": "per_native_prediction_step",
            "discount_normalization": "gamma ** t / sum(gamma ** t), t = 0..H-1",
            "bptt": "full",
            "time_weights": self.time_weights.cpu().tolist(),
            "development_objective": DEV_OBJECTIVE,
            "loss_mean_denominator": SENSOR_CHANNELS,
            "window_units": "control_ticks",
            "window": self.window,
            "dev_window": DEV_WINDOW,
            "sample_window": TRAIN_FOOTPRINT,
            "history_control_steps": HISTORY,
            "steps_per_action": self.k,
            "native_history_steps": HISTORY * self.k,
            "native_window": self.window * self.k,
            "target_physics_dt": windows.corpus.physics_dt,
            "record_dt": windows.corpus.record_dt,
            "action_dt": windows.corpus.action_dt,
            "score_dt": self.model.physics_dt,
            "development_score_dt": self.model.control_dt,
            "val_fraction": DEV_FRACTION,
            "guard_frames": GUARD,
            "train_starts": len(windows.train),
            "development_windows": len(windows.dev),
            "short_clip_policy": "reserve at least one 60-control development footprint or omit if shorter",
            "clips": windows.clips,
            "target_data_sha256": windows.corpus.data_sha256,
            "coordinates": "little-endian int64 (clip_id, start_control_tick)",
            "train_split_sha256": windows.train_sha256,
            "dev_split_sha256": windows.dev_sha256,
            "split_sha256": hashlib.sha256(bytes.fromhex(windows.train_sha256 + windows.dev_sha256)).hexdigest(),
            "sample_count": windows.sample_count,
            "sampled_starts_sha256": windows.sampled.hexdigest(),
            "loss_scale_checkpoint_sha256": self.scale_checkpoint,
            "loss_scale_sha256": self.scale_sha256,
            "normalizer_sha256_before": self.normalizer_before,
            "normalizer_sha256": after,
            "batch_size": self.batch_size,
            "micro_batch_size": self.micro_batch_size,
            "eval_batch": self.eval_batch,
            "max_updates": self.max_updates,
            "eval_every": self.eval_every,
            "seed": self.seed,
            "best_update": best_update,
            "skipped_total": 0,
        }
