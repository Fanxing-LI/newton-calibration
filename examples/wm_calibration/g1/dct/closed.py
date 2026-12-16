# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 -- Keep the PyTorch backend optional.

"""Differentiate the frozen G1 policy or replay matched recorded actions with warm 20 ms NeRD."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from examples.wm_calibration import evaluate
from examples.wm_calibration.dense_rollout import HISTORY, SENSOR_CHANNELS, TRAIN_FOOTPRINT, DenseRollout

if TYPE_CHECKING:
    import torch

    _Rollout = tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]


class ClosedLoop:
    """Share a DenseRollout's model, admissible training starts and frozen loss scales."""

    def __init__(
        self, fit: DenseRollout, controller_paths: tuple[Path, Path, Path], *, offset_scale: float = 0.02
    ) -> None:
        import torch

        if fit.k != 1 or fit.model.theta_dim != 326 or fit.model.physics_dt != 0.02:
            raise ValueError("Expected a 20 ms G1 model with one normalized 326-parameter USD vector")
        self.fit = fit
        self.offset_scale = offset_scale
        # Constructing the checkpoint's MLPs must not perturb a resumed fit's RNG.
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

        # Corpus rows are renumbered after removing test clips. Motion frames are not.
        windows = fit.windows
        motion = mdp.motion
        ids = [motion.names.index(name) for name in windows.corpus.episode_names]
        self.origins = motion.clip_start.cpu().numpy()[ids]
        self.ends = motion.clip_end.cpu().numpy()[ids]
        self.allowed = np.zeros((len(ids), int(windows.usable.max()) + 1), dtype=bool)
        self.allowed[tuple(windows.train.T)] = True

    def _frames(self, trajectories: np.ndarray, starts: np.ndarray, horizon: int) -> torch.Tensor:
        import torch

        if not 1 <= horizon <= TRAIN_FOOTPRINT:
            raise ValueError("Invalid closed-loop training horizon")
        if (
            starts.ndim != 1
            or starts.shape != trajectories.shape
            or not starts.size
            or (trajectories < 0).any()
            or (trajectories >= self.allowed.shape[0]).any()
            or (starts < HISTORY).any()
            or (starts >= self.allowed.shape[1]).any()
            or not self.allowed[trajectories, starts].all()
        ):
            raise ValueError("Closed-loop fitting requires guard-separated training windows")
        frames = self.origins[trajectories] + starts
        if (frames + horizon - 1 + self.policy.goal_frames > self.ends[trajectories]).any():
            raise ValueError("Closed-loop lookahead would cross a reference clip boundary")
        return torch.as_tensor(frames, dtype=torch.long, device=self.fit.device)

    def _context(self, theta: torch.Tensor, batch: int) -> torch.Tensor:
        import torch

        if theta.shape != (326,):
            raise ValueError("Expected a single shared normalized G1 parameter vector")
        # USDParameterSpec places joint offsets after 7 parameters per body.
        offsets = theta[7 * 30 : 7 * 30 + 29] * self.offset_scale
        xi = self.policy.xi
        return torch.cat((xi[:, :1], offsets[None], xi[:, 30:]), dim=1).expand(batch, -1)

    def _segments(
        self,
        trajectories: np.ndarray,
        starts: np.ndarray,
        theta: torch.Tensor,
        horizon: int,
        *,
        mode: str,
        burnin: int,
        tbptt: int,
        stop_action_grad: bool,
    ) -> Iterator[_Rollout]:
        """Yield scored trajectory chunks. A detached boundary preserves every numeric history entry."""
        import torch

        if mode not in ("policy", "replay", "recorded") or burnin < 0 or tbptt < 0 or horizon < 1:
            raise ValueError("Expected policy or replay mode, positive scored steps and nonnegative burnin and tbptt")
        total = burnin + horizon
        frame = self._frames(trajectories, starts, total)
        states, actions = self.fit.windows.gather(trajectories, starts, total)
        yield from self._tensor_segments(
            frame,
            torch.as_tensor(states, device=self.fit.device),
            torch.as_tensor(actions, device=self.fit.device),
            theta,
            horizon,
            mode=mode,
            burnin=burnin,
            tbptt=tbptt,
            stop_action_grad=stop_action_grad,
        )

    def _tensor_segments(
        self,
        frame: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        theta: torch.Tensor,
        horizon: int,
        *,
        mode: str,
        burnin: int,
        tbptt: int,
        stop_action_grad: bool,
        finite_checks: list[torch.Tensor] | None = None,
    ) -> Iterator[_Rollout]:
        """Run staged trajectories. A supplied status list defers finite checks to graph replay."""
        import torch

        total = burnin + horizon
        policy = mode == "policy"
        # The policy never receives a recorded action from the forecast interval.
        prev = actions[:, :HISTORY]
        recorded = None if policy else actions[:, HISTORY:]
        batch = len(frame)
        model = self.fit.model
        space = model.state_space
        mdp, actor, lookahead, _ = self.policy
        history = model.history(batch)
        differentiable = torch.is_grad_enabled()
        prefix = space.unflatten(states[:, : HISTORY + 1])
        state = tuple(x[:, HISTORY] for x in prefix)
        if policy:
            ticks = frame[:, None] + torch.arange(total, device=frame.device)
            goals = mdp.motion.goal(ticks.flatten(), lookahead).reshape(batch, total, -1)
        bounds = ([0] if burnin else []) + list(range(burnin, total, tbptt or horizon)) + [total]
        for lo, hi in pairwise(bounds):
            # No gradient tape for measured warmup when it leads only into the unscored prefix.
            grad = differentiable and lo >= burnin
            with torch.set_grad_enabled(grad):
                # A fresh graph from the same parameters lets each scored chunk call backward once.
                xi = self._context(theta, batch) if policy else None
                th = theta.expand(batch, -1)
                if lo == 0:
                    for t in range(HISTORY):
                        # The archived WM mutates its rolling caches. Preserve their BPTT graph.
                        if grad:
                            history = {k: v.clone() for k, v in history.items()}
                        model.predict_increment(tuple(x[:, t] for x in prefix), prev[:, t], th, history=history)
                    if policy:
                        first = HISTORY + 1 - actor.hist
                        obs = mdp.obs(
                            tuple(x[:, first:] for x in prefix),
                            prev[:, first - 1 :],
                            xi[:, None],
                            frame[:, None] + torch.arange(1 - actor.hist, 1, device=frame.device),
                        )
                else:
                    # The actor history contains both past state observations and previous raw actions.
                    state = tuple(x.detach() for x in state)
                    history = {k: v.detach() for k, v in history.items()}
                    if policy:
                        obs = obs.detach()

                predictions, generated = [], []
                for t in range(lo, hi):
                    if policy:
                        with torch.set_grad_enabled(grad and not stop_action_grad):
                            action = actor(obs, goals[:, t]).float()
                    else:
                        action = recorded[:, t]
                    if grad:
                        history = {k: v.clone() for k, v in history.items()}
                    state = model.step(state, action, th, history=history)
                    predictions.append(state)
                    generated.append(action)
                    if policy and t + 1 < total:
                        with torch.set_grad_enabled(grad and not stop_action_grad):
                            now = mdp.obs(state, action, xi, ticks[:, t + 1])
                            obs = torch.cat((obs[:, 1:], now[:, None]), dim=1)

                prediction = tuple(torch.stack(parts, dim=1) for parts in zip(*predictions, strict=True))
                generated = torch.stack(generated, dim=1)
                finite = torch.stack([torch.isfinite(x).all() for x in (*prediction, generated)]).all()
                if finite_checks is not None:
                    finite_checks.append(finite)
                elif not finite:
                    raise FloatingPointError("Nonfinite policy or replay rollout")
            if lo >= burnin:
                yield prediction, states[:, HISTORY + lo + 1 : HISTORY + hi + 1], generated

    def loss_chunks(
        self,
        trajectories: np.ndarray,
        starts: np.ndarray,
        theta: torch.Tensor,
        horizon: int,
        *,
        mode: str = "policy",
        burnin: int = 0,
        tbptt: int = 0,
        stop_action_grad: bool = False,
        discount: float = 1.0,
    ) -> Iterator[torch.Tensor]:
        """Yield losses normalized across all K scored ticks for optional immediate, per-chunk backward."""
        if not 0.0 < discount <= 1.0:
            raise ValueError("Expected closed-loop discount in (0, 1]")
        if horizon == 0:
            yield theta.sum() * 0.0
            return
        segments = self._segments(
            trajectories,
            starts,
            theta,
            horizon,
            mode=mode,
            burnin=burnin,
            tbptt=tbptt,
            stop_action_grad=stop_action_grad,
        )
        yield from self._chunk_losses(segments, horizon, discount)

    def _chunk_losses(self, segments: Iterator[_Rollout], horizon: int, discount: float) -> Iterator[torch.Tensor]:
        """Normalize every chunk against the entire scored horizon, including a short final chunk."""
        weights = None
        if discount != 1.0:
            # Use this branch's own discount and clock. Never restart either at chunk boundaries.
            values = discount ** np.arange(horizon, dtype=np.float64)
            weights = self.fit.scale.new_tensor(values / values.sum())
        elif self.fit.rollout_discount != 1.0:
            # A discounted open fit owns different time weights. Keep this uniform branch device-only.
            weights = self.fit.scale.new_full((horizon,), 1.0 / horizon)
        tick = 0
        for prediction, target, _ in segments:
            count = target.shape[1]
            if weights is None:
                value = self.fit.loss(prediction, target)
                yield value if count == horizon else value * (count / horizon)
            else:
                space = self.fit.model.state_space
                errors = space.observation_errors(
                    prediction,
                    target,
                    output_std=self.fit.scale,
                    error_floor=self.fit.scale,
                    loss_type="huber",
                    huber_delta=2.0,
                )
                weighted = (errors * weights[tick : tick + count]).sum(dim=1).mean()
                yield weighted * (space.loss_denominator / (2 * SENSOR_CHANNELS))
            tick += count
