# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 -- Keep the PyTorch backend optional.

"""Backpropagate through frozen SuperMimic and the 20 ms G1 model."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from examples.wm_calibration import evaluate
from examples.wm_calibration.dense_rollout import HISTORY, TRAIN_FOOTPRINT, DenseRollout

if TYPE_CHECKING:
    import torch


class ClosedLoop:
    """Share a DenseRollout's model, admissible training starts and frozen loss scales."""

    def __init__(
        self, fit: DenseRollout, controller_paths: tuple[Path, Path, Path], *, offset_scale: float = 0.02
    ) -> None:
        import torch

        self.fit = fit
        self.offset_scale = offset_scale
        # Constructing the checkpoint's MLPs must not perturb the training RNG.
        with torch.random.fork_rng(devices=[]):
            self.policy = evaluate._load_tracking_policy(
                controller_paths, device=str(fit.device), num_envs=1, offsets=None
            )
        mdp, actor, goal_frames, _ = self.policy
        actor.eval().requires_grad_(False)
        if fit.device.type == "cpu":
            actor.amp_dtype = None
        if actor.hist != 10 or goal_frames != 10:
            raise ValueError("Expected ten observations and ten future reference frames")

        windows = fit.windows
        motion = mdp.motion
        ids = [motion.names.index(name) for name in windows.names]
        self.origins = motion.clip_start.cpu().numpy()[ids]
        self.ends = motion.clip_end.cpu().numpy()[ids]
        if np.any(self.ends - self.origins < windows.usable + goal_frames - 1):
            raise ValueError("Training references must cover the final policy lookahead")

    def prepare(self, trajectories: np.ndarray, starts: np.ndarray, horizon: int):
        """Transfer a complete policy batch before entering the CUDA graph."""
        import torch

        if not 1 <= horizon <= TRAIN_FOOTPRINT:
            raise ValueError("Invalid closed-loop training horizon")
        states, actions = self.fit.windows.gather(trajectories, starts, horizon)
        frames = self.origins[trajectories] + starts
        return tuple(torch.as_tensor(x, device=self.fit.device) for x in (frames, states, actions))

    def _context(self, theta: torch.Tensor, batch: int) -> torch.Tensor:
        import torch

        if theta.shape != (326,):
            raise ValueError("Expected a single shared normalized G1 parameter vector")
        # USDParameterSpec places joint offsets after 7 parameters per body.
        offsets = theta[7 * 30 : 7 * 30 + 29] * self.offset_scale
        xi = self.policy.xi
        return torch.cat((xi[:, :1], offsets[None], xi[:, 30:]), dim=1).expand(batch, -1)

    def losses(
        self,
        frame: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        theta: torch.Tensor,
        tbptt: int,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield weighted chunk losses, detaching both histories at each truncation."""
        import torch

        batch = len(frame)
        horizon = actions.shape[1] - HISTORY
        model = self.fit.model
        mdp, actor, lookahead, _ = self.policy
        history = model.history(batch)
        prefix = model.state_space.unflatten(states[:, : HISTORY + 1])
        state = tuple(x[:, HISTORY] for x in prefix)
        prev = actions[:, :HISTORY]
        ticks = frame[:, None] + torch.arange(horizon, device=frame.device)
        goals = mdp.motion.goal(ticks.flatten(), lookahead).reshape(batch, horizon, -1)
        for lo in range(0, horizon, tbptt):
            hi = min(lo + tbptt, horizon)
            # Build a fresh parameter graph so each chunk can backpropagate independently.
            xi = self._context(theta, batch)
            th = theta.expand(batch, -1)
            if lo == 0:
                for t in range(HISTORY):
                    history = {k: v.clone() for k, v in history.items()}
                    model.predict_increment(tuple(x[:, t] for x in prefix), prev[:, t], th, history=history)
                first = HISTORY + 1 - actor.hist
                obs = mdp.obs(
                    tuple(x[:, first:] for x in prefix),
                    prev[:, first - 1 :],
                    xi[:, None],
                    frame[:, None] + torch.arange(1 - actor.hist, 1, device=frame.device),
                )
            else:
                state = tuple(x.detach() for x in state)
                history = {k: v.detach() for k, v in history.items()}
                obs = obs.detach()

            predictions, generated = [], []
            for t in range(lo, hi):
                action = actor(obs, goals[:, t]).float()
                # Clone the attention rings before their in-place updates.
                history = {k: v.clone() for k, v in history.items()}
                state = model.step(state, action, th, history=history)
                predictions.append(state)
                generated.append(action)
                if t + 1 < horizon:
                    now = mdp.obs(state, action, xi, ticks[:, t + 1])
                    obs = torch.cat((obs[:, 1:], now[:, None]), dim=1)
            prediction = tuple(torch.stack(parts, dim=1) for parts in zip(*predictions, strict=True))
            raw = torch.stack(generated, dim=1)
            finite = torch.stack([torch.isfinite(x).all() for x in (*prediction, raw)]).all()
            target = states[:, HISTORY + lo + 1 : HISTORY + hi + 1]
            yield self.fit.loss(prediction, target) * ((hi - lo) / horizon), finite
