# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep the scoring code independent of GPU and USD dependencies.

"""Replay the G1 walk and run test recordings with a paired NeRD and calibrated USD export."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np

from examples.wm_calibration.common import load_trained_world_model, read_json, sha256_file, write_json
from examples.wm_calibration.dense_rollout import HISTORY
from examples.wm_calibration.evaluate import _load_tracking_policy
from newton_calibration.world_model import USDParameterSpec, read_usd_physical

from .recordings import CONTROL_DT, MOTIONS, Episode, controller_paths, load_split

_STRIDE = 256
_HORIZON = 100
_SLOTS = {"open": 188, "closed": 4}
_REFERENCE = Path(__file__).with_name("reference.json")


class _Window(NamedTuple):
    episode: Episode
    start: int
    steps: int


def _windows(episodes, *, closed):
    if closed:
        return [_Window(ep, HISTORY, len(ep.actions) - HISTORY) for ep in episodes]
    return [_Window(ep, HISTORY + i * _STRIDE, _HORIZON) for ep in episodes for i in range(len(ep.actions) // _STRIDE)]


def _execute(step, count, device, *, graph, lengths=None):
    """Capture a single control tick after eight actual steps on the replay stream."""
    import torch

    warmup = 8
    if not graph or device.type != "cuda" or count <= warmup:
        for t in range(count):
            if lengths is not None and not bool((t < lengths).any()):
                break
            step()
        return
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(warmup):
                step()
            captured = torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured, stream=stream):
                step()
            # Capture records operations. The first replay executes the next tick.
            for _ in range(count - warmup):
                captured.replay()
        current.wait_stream(stream)


def _stack(rows, device):
    import torch

    return torch.as_tensor(np.stack(rows), dtype=torch.float32, device=device)


def _replay(jobs, model, theta, device, *, policy=None):
    """Warm NeRD with measured state/action pairs and advance without any further state resets."""
    import torch

    space = model.state_space
    batch = len(jobs)
    states = _stack([ep.states[s - HISTORY : s] for ep, s, _ in jobs], device)
    actions = _stack([ep.actions[s - HISTORY : s] for ep, s, _ in jobs], device)
    initial = _stack([ep.states[s] for ep, s, _ in jobs], device)
    theta = torch.as_tensor(theta, device=device, dtype=torch.float32).expand(batch, -1)
    history = model.history(batch)
    for t in range(HISTORY):
        model.predict_increment(space.unflatten(states[:, t]), actions[:, t], theta, history=history)

    def advance(state, action):
        return model.step(state, action, theta, history=history)

    return _rollout(jobs, space, initial, advance, policy=policy, graph=True)


def _rollout(jobs, space, initial, advance, *, policy, graph):
    """Use the same open and closed control clock for Newton and NeRD."""
    import torch

    def finite(parts):
        return torch.isfinite(torch.cat([x.flatten(1) for x in parts], dim=1)).all(1)

    device = initial.device
    batch = len(jobs)
    state = tuple(x.contiguous() for x in space.unflatten(initial))
    tick = torch.zeros(1, device=device, dtype=torch.long)
    count = max(job.steps for job in jobs)
    pred = initial.new_empty((batch, count, 29))

    def step(action):
        # Keep stable buffers across CUDA Graph replays, including the model's in-place history.
        following = advance(state, action)
        for dest, src in zip(state, following, strict=True):
            dest.copy_(src)

    if policy is None:
        recorded = _stack([ep.actions[s : s + n] for ep, s, n in jobs], device)
        valid = torch.empty((batch, count), device=device, dtype=torch.bool)

        def open_step():
            step(torch.index_select(recorded, 1, tick).squeeze(1))
            pred.index_copy_(1, tick, state[4][:, None])
            valid.index_copy_(1, tick, finite(state)[:, None])
            tick.add_(1)

        _execute(open_step, count, device, graph=graph)
        lengths = np.logical_and.accumulate(valid.cpu().numpy(), axis=1).sum(1)
        return pred.cpu().numpy(), lengths, lengths < count

    mdp, actor, lookahead, xi = policy
    motion = mdp.motion
    ids = torch.tensor([motion.names.index(job.episode.name) for job in jobs], device=device)
    origin, end = motion.clip_start[ids], motion.clip_end[ids]
    lengths = torch.tensor([job.steps for job in jobs], device=device)
    if actor.hist != 10 or lookahead != 10 or not torch.equal(end - origin, lengths + HISTORY):
        raise ValueError("Expected ten-frame SuperMimic history and lookahead with complete test recordings")
    # Pair states 19..28 with the previous raw actions 18..27 at the restart.
    first = HISTORY + 1 - actor.hist
    prefix = _stack([ep.states[first : HISTORY + 1] for ep, _, _ in jobs], device)
    previous = _stack([ep.actions[first - 1 : HISTORY] for ep, _, _ in jobs], device)
    obs = torch.stack(
        [mdp.obs(space.unflatten(prefix[:, t]), previous[:, t], xi, origin + first + t) for t in range(actor.hist)],
        dim=1,
    )
    frame = origin + HISTORY
    failed = torch.zeros(batch, dtype=torch.bool, device=device)

    def closed_step():
        pred.index_copy_(1, tick, state[4][:, None])
        action = actor(obs, motion.goal(frame, lookahead)).float()
        step(action)
        frame.copy_(torch.minimum(frame + 1, end))
        terminal = (tick < lengths) & (mdp.termination(state, frame) | ~finite((*state, action)))
        failed.logical_or_(terminal)
        lengths.copy_(torch.where(terminal, tick + 1, lengths))
        obs.copy_(torch.cat((obs[:, 1:], mdp.obs(state, action, xi, frame).unsqueeze(1)), dim=1))
        tick.add_(1)

    _execute(closed_step, count, device, graph=graph, lengths=lengths)
    sizes = lengths.cpu().numpy()
    return pred[:, : sizes.max()].cpu().numpy(), sizes, failed.cpu().numpy()


def _score(jobs, prediction, *, closed):
    """Pool joint squared errors across frames and withhold scores for incomplete clips."""
    q, lengths, failed = prediction
    counts = dict.fromkeys((job.episode.name for job in jobs), 0)
    sse = dict.fromkeys(counts, 0.0)
    failures = []
    for (ep, start, expected), row, length, bad in zip(jobs, q, lengths, failed, strict=True):
        n = int(length)
        if not 0 <= n <= expected or row[:n].shape != (n, 29):
            raise ValueError("Invalid G1 joint trace")
        offset = start + int(not closed)
        target = ep.states[offset : offset + n, 13:42]
        if closed and n and not np.array_equal(row[0], target[0]):
            raise ValueError("Misaligned closed-loop warm start")
        if bad or n != expected or not np.isfinite(row[:n]).all():
            failures.append({"name": ep.name, "start": start, "length": n, "expected": expected})
        else:
            sse[ep.name] += float(np.square(row[:n].astype(float) - target).sum())
        counts[ep.name] += n
    invalid = {row["name"] for row in failures}
    covered = sum(counts.values())
    return {
        "total": sum(job.steps for job in jobs),
        "covered": covered,
        "compared_steps": counts,
        "failures": failures,
        "rmse_deg": None if invalid else math.degrees(math.sqrt(sum(sse.values()) / (29 * covered))),
        "per_clip_deg": {
            name: None if name in invalid else math.degrees(math.sqrt(sse[name] / (29 * n)))
            for name, n in counts.items()
        },
    }


def _save_trace(path, jobs, prediction):
    """Save the measured-length prediction from each window for independent rescoring."""
    q, lengths, failed = prediction
    np.savez(
        path,
        name=[job.episode.name for job in jobs],
        start=[job.start for job in jobs],
        length=lengths,
        failed=failed,
        q_rad=np.concatenate([p[:n] for p, n in zip(q, lengths, strict=True)]),
    )
    return sha256_file(path)


def _metrics(episodes, rows):
    return {
        "rmse_deg": {m: row["rmse_deg"] for m, row in rows.items()},
        "per_clip_deg": {ep.name: {m: row["per_clip_deg"][ep.name] for m, row in rows.items()} for ep in episodes},
        "coverage": {m: [row["covered"], row["total"]] for m, row in rows.items()},
        "valid": all(row["covered"] == row["total"] and not row["failures"] for row in rows.values()),
    }


def _protocol(episodes, paths):
    """Bind both replays to identical targets, timing and tracking inputs."""
    return {
        "history": HISTORY,
        "control_dt": CONTROL_DT,
        "open": f"post-action, {_HORIZON} steps, stride {_STRIDE}",
        "closed": "pre-action, continuous to end",
        "slots": _SLOTS,
        "policy_sha256": sha256_file(paths[0]),
        "mjcf_sha256": sha256_file(paths[1]),
        "motion_sha256": {ep.name: sha256_file(ep.reference) for ep in episodes},
        "control_grid_sha256": {
            ep.name: hashlib.sha256(ep.states.tobytes() + ep.actions.tobytes()).hexdigest() for ep in episodes
        },
    }


def _pair(model, episodes):
    """Check export identity and exclude evaluation episodes from the model's training split."""
    cfg = read_json(model / "model_config.json")
    if cfg["initial_sha256"] != read_json(_REFERENCE)["case_files"]["models/pre_E8/world_model.pt"]["sha256"]:
        raise ValueError("Expected a model initialized from LAFAN E8")
    hashes = {name: sha256_file(model / name) for name in ("world_model.pt", "theta_final.npy", "calibrated.usd")}
    if (
        cfg["checkpoint"] != "world_model.pt"
        or cfg["checkpoint_sha256"] != hashes["world_model.pt"]
        or cfg["paired_sha256"] != hashes
    ):
        raise ValueError("The model, parameters and calibrated USD must come from one export")
    clips = [r["clip"] for r in cfg["fit_metadata"]["clips"]]
    if not clips or any(ep.name in clips for ep in episodes):
        raise ValueError("Expected a training split disjoint from the test motions")
    return {
        "model_config_sha256": sha256_file(model / "model_config.json"),
        "paired_sha256": hashes,
        "training_clips": clips,
        "saved_update": cfg["saved_update"],
        "initial_sha256": cfg["initial_sha256"],
    }


def _run(args):
    import torch
    from pxr import Usd

    episodes = load_split(args.case, args.recordings, args.motions, "eval")
    paths = controller_paths(args.case, args.motions, "eval")
    assets = read_json(_REFERENCE)["case_files"]
    for name in ("cfgs/robot/ideal.json", "assets/g1_description/g1_29dof.xml"):
        if sha256_file(args.case / name) != assets[name]["sha256"]:
            raise ValueError(f"Input hash mismatch for {name}")
    pair = _pair(args.model, episodes)
    spec = USDParameterSpec.load(args.case / "cfgs/robot/ideal.json")
    usd = args.model / "calibrated.usd"
    params = read_usd_physical(usd, spec)
    # Replay the physical values read back from USD, including their float32 rounding.
    theta = spec.normalize(params)
    stored = np.load(args.model / "theta_final.npy", allow_pickle=False)
    stage = Usd.Stage.Open(str(usd))
    embedded = stage.GetDefaultPrim().GetAttribute("sysid:theta").Get()
    if (
        stored.shape != (326,)
        or not np.isfinite(stored).all()
        or not np.array_equal(stored, embedded)
        or not np.allclose(stored, theta, atol=1e-5, rtol=0)
    ):
        raise ValueError("Calibrated USD does not represent the saved G1 parameters")
    torch.set_float32_matmul_precision("highest")
    model, _ = load_trained_world_model(args.model, device=args.device)
    dimensions = (model.theta_dim, model.state_dim, model.action_dim)
    if model.physics_dt != CONTROL_DT or model.control_dt != CONTROL_DT or dimensions != (326, 71, 29):
        raise ValueError("Expected a physics-conditioned 20 ms G1 world model")
    policy = _load_tracking_policy(paths, device=args.device, num_envs=_SLOTS["closed"], offsets=params["offset"])
    if torch.device(args.device).type == "cpu":
        policy.actor.amp_dtype = None
    args.out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for mode, slots in _SLOTS.items():
        closed = mode == "closed"
        jobs = _windows(episodes, closed=closed)
        # Preserve the original GPU matrix sizes and row indices for reproducibility.
        padded = jobs[: slots - len(jobs)] + jobs
        if len(padded) != slots:
            raise ValueError("Expected the complete E25 walk and run test set")
        with torch.no_grad():
            prediction = _replay(padded, model, theta, args.device, policy=policy if closed else None)
        subset = tuple(array[-len(jobs) :] for array in prediction)
        row = rows[mode] = _score(jobs, subset, closed=closed)
        row["sha256"] = _save_trace(args.out / f"{mode}_0.npz", jobs, subset)

    if pair != _pair(args.model, episodes):
        raise ValueError("Model export changed during evaluation")
    metrics = _metrics(episodes, rows)
    receipt = {
        "backend": "nerd",
        "physics_dt": model.physics_dt,
        "pair": pair,
        "rows": rows,
        "metrics": metrics,
        "protocol": _protocol(episodes, paths),
        "runtime": {
            "torch": str(torch.__version__),
            "device": torch.cuda.get_device_name(args.device)
            if torch.device(args.device).type == "cuda"
            else args.device,
        },
    }
    write_json(args.out / "receipt.json", receipt)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--motions", type=Path, default=MOTIONS)
    parser.add_argument("--model", type=Path, required=True, help="The fitted final/ directory.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the receipt and joint traces.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Use a new --out directory")
    metrics = _run(args)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    if not metrics["valid"]:
        raise SystemExit("G1 test replay failed or did not cover all expected frames")


if __name__ == "__main__":
    main()
