# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Capture G1 losses and gradients with changing batches and fixed optimizer-owned parameters."""

from __future__ import annotations

# ruff: noqa: PLC0415 -- Load optional GPU dependencies only when requested.
import numpy as np

from examples.wm_calibration.dense_rollout import HISTORY


def _finite(prediction):
    import torch

    return torch.stack([torch.isfinite(t).all() for t in prediction]).all()


def _stack(states):
    import torch

    return tuple(torch.stack(parts, dim=1) for parts in zip(*states, strict=True))


def open_segment(model, states, actions, theta, burnin):
    """Use only the initial history and recorded actions, retaining every numeric cache at the BPTT boundary."""
    import torch

    first = HISTORY + burnin
    if burnin < 0 or actions.shape[1] <= first or states.shape[:2] != (len(actions), actions.shape[1] + 1):
        raise ValueError("Require a measured prefix, all actions and at least one scored open-loop prediction")
    if not burnin:
        pred = model.rollout(
            states[:, HISTORY],
            actions[:, HISTORY:],
            theta,
            history_states=states[:, :HISTORY],
            history_actions=actions[:, :HISTORY],
        )
        return pred, states[:, HISTORY + 1 :], _finite(pred)

    # The standard rollout owns its history internally. Use the same tensor steps
    # here so both the state and the mutable attention rings survive the cut.
    batch = len(actions)
    with torch.no_grad():
        history = model.history(batch)
        fixed = theta.detach().expand(batch, -1)
        prefix = model.state_space.unflatten(states[:, : HISTORY + 1])
        for t in range(HISTORY):
            model.predict_increment(tuple(x[:, t] for x in prefix), actions[:, t], fixed, history=history)
        state = tuple(x[:, HISTORY] for x in prefix)
        warm = []
        for t in range(HISTORY, first):
            state = model.step(state, actions[:, t], fixed, history=history)
            warm.append(state)
        valid = _finite(_stack(warm))
    state = tuple(x.detach() for x in state)
    history = {key: x.detach() for key, x in history.items()}
    live = theta.expand(batch, -1)
    scored = []
    for t in range(first, actions.shape[1]):
        # The next step writes to its ring in place. Keep the previous versions
        # needed by gradients inside the scored H-step segment.
        history = {key: x.clone() for key, x in history.items()}
        state = model.step(state, actions[:, t], live, history=history)
        scored.append(state)
    prediction = _stack(scored)
    return prediction, states[:, first + 1 :], valid & _finite(prediction)


def open_loss(fit, states, actions, theta, burnin):
    """Apply the 61-channel Huber reduction to a contiguous suffix."""
    pred, target, valid = open_segment(fit.model, states, actions, theta, burnin)
    return fit.loss(pred, target), valid


class Captured:
    """Return an unscaled loss and accumulate weighted gradients in the live training step."""

    def __init__(self, tensors, params, backward):
        import torch

        self.params = params
        self.buffers = [t.clone(memory_format=torch.contiguous_format) for t in tensors]
        self.buffers.append(torch.ones((), device=tensors[0].device))
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        keep = [p.grad for p in params]
        try:
            with torch.cuda.stream(stream):
                for _ in range(2):
                    for p in params:
                        p.grad = None
                    backward(*self.buffers)
                for p in params:
                    p.grad = None
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = backward(*self.buffers)
            self.grads = [p.grad for p in params]
        finally:
            for p, old in zip(params, keep, strict=True):
                p.grad = old

    def __call__(self, tensors, weight):
        for target, source in zip(self.buffers[:-1], tensors, strict=True):
            target.copy_(source)
        self.buffers[-1].fill_(weight)
        self.graph.replay()
        out = self.output.tolist()
        if not out[1] or not np.isfinite(out[0]):
            raise FloatingPointError("Nonfinite captured prediction or loss")
        for p, g in zip(self.params, self.grads, strict=True):
            if g is not None:
                if p.grad is None:
                    p.grad = g.clone()
                else:
                    p.grad.add_(g)
        return out[0]


class Steps:
    """Keep one capture per active loss, independent of model history from any other update."""

    def __init__(self, fit, theta, branch, recipe):
        self.fit, self.theta, self.branch, self.recipe = fit, theta, branch, recipe
        self.params = [*fit.model.trainable_parameters(), theta]
        self.graphs = {}

    def run(self, tag, tensors, weight, backward):
        if tag not in self.graphs:
            self.graphs[tag] = Captured(tensors, self.params, backward)
        return self.graphs[tag](tensors, weight)

    def primary(self, rows, starts, *, burnin=0, scale=1.0):
        import torch

        def backward(states, actions, weight):
            value, valid = open_loss(self.fit, states, actions, self.theta, burnin)
            (value * weight).backward()
            return torch.stack((value.detach(), valid.float()))

        source = self.fit.windows.gather(rows, starts, burnin + self.recipe.window)
        values = [torch.as_tensor(t, device=self.fit.device) for t in source]
        return self.run(("primary", len(rows), burnin), values, scale, backward)

    def feedback(self, rows, starts, weight):
        import torch

        def backward(frame, states, actions, w):
            vals, checks = [], []
            for value, valid in self.branch.losses(frame, states, actions, self.theta, self.recipe.tbptt):
                vals.append(value.detach())
                checks.append(valid)
                (value * w).backward()
            return torch.stack((torch.stack(vals).sum(), torch.stack(checks).all().float()))

        values = self.branch.prepare(rows, starts, self.recipe.closed_horizon)
        return self.run("feedback", values, weight, backward)
