# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep Torch optional until a fit starts.

"""Sample complete G1 training windows and score 61 onboard sensor channels."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from newton_calibration.world_model import FloatingBaseStateSpace, USDParameterSpec, triangle_ok

from .g1.dct.recordings import CONTROL_DT, Episode

HISTORY = 28
TRAIN_FOOTPRINT = 64
SENSOR_CHANNELS = 61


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


class DenseWindows:
    """Draw uniform start ticks without ever crossing a reset or the end of a recording."""

    def __init__(self, episodes: list[Episode]) -> None:
        self.names = [episode.name for episode in episodes]
        self.usable = np.array([len(episode.actions) for episode in episodes])
        if not episodes or np.any(self.usable < HISTORY + TRAIN_FOOTPRINT):
            raise ValueError("Each training clip must provide a complete history and rollout")
        self.states = np.concatenate([episode.states for episode in episodes])
        self.actions = np.concatenate([episode.actions for episode in episodes])
        self.action_offsets = np.cumsum(self.usable) - self.usable
        # Each reset adds one more state than action to the packed arrays.
        self.state_offsets = self.action_offsets + np.arange(len(episodes))
        train = []
        for row, count in enumerate(self.usable):
            ticks = np.arange(HISTORY, count - TRAIN_FOOTPRINT + 1)
            train.append(np.column_stack((np.full_like(ticks, row), ticks)))
        self.train = np.concatenate(train)
        self.sampled = hashlib.sha256()

    def sample(self, batch: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Draw complete windows with replacement and fingerprint the optimizer batches."""
        rows = self.train[rng.integers(len(self.train), size=batch)]
        self.sampled.update(rows.astype("<i8", copy=False).tobytes())
        return rows[:, 0], rows[:, 1]

    def gather(self, trajectories: np.ndarray, starts: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Gather states through the terminal observation and actions up to that transition."""
        if (
            window < 1
            or starts.ndim != 1
            or starts.shape != trajectories.shape
            or np.any(trajectories < 0)
            or np.any(trajectories >= len(self.usable))
            or np.any(starts < HISTORY)
            or np.any(starts + window > self.usable[trajectories])
        ):
            raise ValueError("Incomplete measured history or rollout outside its episode")
        ticks = starts[:, None] + np.arange(-HISTORY, window + 1)
        states = self.states[self.state_offsets[trajectories, None] + ticks]
        actions = self.actions[self.action_offsets[trajectories, None] + ticks[:, :-1]]
        return states, actions


class DenseRollout:
    """Share the warm history, model and frozen sensor scales between the two training losses."""

    def __init__(self, model: Any, episodes: list[Episode], reference: dict[str, Any]) -> None:
        import torch

        if (
            not isinstance(model.state_space, FloatingBaseStateSpace)
            or model.state_space.num_joints != 29
            or model.action_dim != 29
            or model.theta_dim != 326
            or model.state_space.observation_channels != SENSOR_CHANNELS
            or (model.physics_dt, model.control_dt) != (CONTROL_DT, CONTROL_DT)
        ):
            raise ValueError("Expected the parameter-conditioned 20 ms G1 model with body gyro supervision")
        self.device = model.error_floor.device
        self.model = model.eval()
        self.windows = DenseWindows(episodes)
        self.normalizer_before = normalizer_fingerprint(model)
        spec = reference["loss_scale"]
        scale = np.asarray(spec["values"], dtype="<f4")
        if (
            self.normalizer_before != reference["normalizers_sha256"]
            or scale.shape != (SENSOR_CHANNELS,)
            or not np.isfinite(scale).all()
            or np.any(scale <= 0)
            or hashlib.sha256(scale.tobytes()).hexdigest() != spec["float32_le_sha256"]
        ):
            raise ValueError("Unexpected pretrained normalizers or sensor scale")
        self.scale = torch.as_tensor(scale, device=self.device)

    def loss(self, prediction, reference):
        """Average the Huber loss over all batch items, ticks and sensor channels."""
        space = self.model.state_space
        errors = space.observation_errors(
            prediction, reference, output_std=self.scale, error_floor=self.scale, loss_type="huber", huber_delta=2.0
        )
        # The shared observation loss returns twice the sum divided by the increment dimension.
        return errors.mean() * (space.loss_denominator / (2 * SENSOR_CHANNELS))
