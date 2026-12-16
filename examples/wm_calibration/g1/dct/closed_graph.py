# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: PLC0415 -- Keep the PyTorch backend optional.

"""Stage G1 training windows before capture and keep policy rollout status on the training device."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

from examples.wm_calibration.dense_rollout import HISTORY

from .closed import ClosedLoop

if TYPE_CHECKING:
    import numpy as np
    import torch


class GraphClosed:
    """Reuse the eager policy, dynamics, clocks and reduction on CUDA graph inputs."""

    def __init__(self, branch: ClosedLoop) -> None:
        self.branch = branch

    def prepare(
        self, trajectories: np.ndarray, starts: np.ndarray, horizon: int, mode: str, burnin: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Validate the training footprint and stage absolute frames, states and actions before capture."""
        import torch

        if mode not in ("policy", "replay", "recorded") or horizon < 1 or burnin < 0:
            raise ValueError("Invalid mode, horizon or burn-in")
        total = horizon + burnin
        frame = self.branch._frames(trajectories, starts, total)
        fit = self.branch.fit
        states, actions = fit.windows.gather(trajectories, starts, total)
        return frame, torch.as_tensor(states, device=fit.device), torch.as_tensor(actions, device=fit.device)

    def losses(
        self,
        frame: torch.Tensor,
        states: torch.Tensor,
        actions: torch.Tensor,
        theta: torch.Tensor,
        horizon: int,
        *,
        mode: str = "policy",
        burnin: int = 0,
        tbptt: int = 0,
        stop_action_grad: bool = False,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield each globally normalized loss and the corresponding device-side finite flag."""
        total = horizon + burnin
        if mode not in ("policy", "replay", "recorded") or horizon < 1 or burnin < 0 or tbptt < 0:
            raise ValueError("Invalid rollout options")
        if any(t.device != self.branch.fit.device for t in (frame, states, actions, theta)):
            raise ValueError("Expected every input on the model device")
        if states.shape[:2] != (len(frame), HISTORY + total + 1) or actions.shape[:2] != (len(frame), HISTORY + total):
            raise ValueError("Expected the full measured history and the complete training window")
        checks = []
        segments = self.branch._tensor_segments(
            frame,
            states,
            actions,
            theta,
            horizon,
            mode=mode,
            burnin=burnin,
            tbptt=tbptt,
            stop_action_grad=stop_action_grad,
            finite_checks=checks,
        )
        for index, loss in enumerate(self.branch._chunk_losses(segments, horizon, discount=1.0)):
            # The first loss also covers the finite status of the unscored burn-in.
            if len(checks) != (2 if index == 0 and burnin else 1):
                raise RuntimeError("Incorrect number of status flags for the current trajectory chunk")
            finite = checks[0] if len(checks) == 1 else checks[0] & checks[1]
            checks.clear()
            yield loss, finite
