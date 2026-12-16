# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Import the GPU runtime only when running the benchmark.

"""Replay the G1 evaluation recordings with the nominal Newton robot and frozen SuperMimic policy."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from examples.wm_calibration.common import read_json, sha256_file, write_json
from examples.wm_calibration.sim_isaaclab import (
    apply_tracking_physical,
    capture_tracking_state,
    step_tracking_open_loop,
    tracking_policy_session,
    write_tracking_state,
)
from newton_calibration.world_model import FloatingBaseStateSpace, USDParameterSpec, read_usd_physical

from . import evaluate
from .recordings import CONTROL_DT, MOTIONS, controller_paths, load_split

_PHYSICS_DT = 0.00125
_ROTATIONS = 3


def _restore_slots(prediction, count, shift):
    """Return the scored jobs in canonical order after rotating the padded batch to the left."""
    return tuple(np.roll(array, shift, axis=0)[-count:] for array in prediction)


def _aggregate(rotations):
    """Average each clip's RMSE over slot rotations, then pool by the number of scored frames."""
    if len(rotations) != _ROTATIONS:
        raise ValueError("Newton Ideal requires three slot rotations")
    total = rotations[0]["total"]
    counts = {name: min(r["compared_steps"][name] for r in rotations) for name in rotations[0]["compared_steps"]}
    failures = [{**failure, "rotation": i} for i, row in enumerate(rotations) for failure in row["failures"]]
    per_clip = {}
    for name in counts:
        values = [row["per_clip_deg"][name] for row in rotations]
        per_clip[name] = None if None in values else float(np.mean(values))
    pooled = None
    if not failures and sum(counts.values()) == total:
        pooled = math.sqrt(sum(count * per_clip[name] ** 2 for name, count in counts.items()) / total)
    return {
        "total": total,
        "covered": sum(counts.values()),
        "compared_steps": counts,
        "failures": failures,
        "rmse_deg": pooled,
        "per_clip_deg": per_clip,
        "rotations": rotations,
    }


def _replay(jobs, paths, usd, spec, params, ground, device, *, closed):
    """Start each slot once from the measured state, bypassing tracking-task autoresets."""
    import torch
    from isaaclab_newton.physics import NewtonCfg

    def use_ground(env_cfg):
        env_cfg.scene.ground.spawn.usd_path = str(ground)

    with (
        tracking_policy_session(
            usd,
            {"solver": {"num_substeps": 1}},
            num_envs=len(jobs),
            physics_dt=_PHYSICS_DT,
            control_dt=CONTROL_DT,
            seed=0,
            device=device,
            policy_checkpoint=paths[0],
            mjcf_path=paths[1],
            motions_dir=paths[2],
            armature_from_usd=False,
            configure_env=use_ground,
        ) as (_, native, actor),
        torch.no_grad(),
    ):
        if (
            not isinstance(native.cfg.sim.physics, NewtonCfg)
            or native.cfg.decimation != 16
            or not np.isclose(native.physics_dt, _PHYSICS_DT)
            or list(native.scene["robot"].joint_names) != list(spec.joints)
        ):
            raise ValueError("Unexpected Newton control clock or G1 joint order")
        physical = {key: np.repeat(value[None], len(jobs), axis=0) for key, value in params.items()}
        apply_tracking_physical(native, spec, physical)
        initial = evaluate._stack([ep.states[start] for ep, start, _ in jobs], native.device)
        write_tracking_state(native, initial)
        space = FloatingBaseStateSpace(spec.num_joints)
        policy = None
        if closed:
            command = native.command_manager.get_term("motion")
            policy = (command.mdp, actor, command.cfg.goal_frames, command.xi)

        def advance(_state, action):
            step_tracking_open_loop(native, action)
            return space.unflatten(capture_tracking_state(native))

        return evaluate._rollout(jobs, space, initial, advance, policy=policy, graph=False)


def _run(args):
    import torch

    episodes = load_split(args.case, args.recordings, args.motions, "eval")
    paths = controller_paths(args.case, args.motions, "eval")
    ground = (args.ground or args.case / "assets/default_ground_plane.usda").resolve()
    reference = read_json(Path(__file__).with_name("reference.json"))
    assets = {**reference["case_files"], **reference["simulation_files"]}
    hashes = {
        "cfgs/robot/ideal.usd": sha256_file(args.case / "cfgs/robot/ideal.usd"),
        "cfgs/robot/ideal.json": sha256_file(args.case / "cfgs/robot/ideal.json"),
        "assets/default_ground_plane.usda": sha256_file(ground),
        "assets/g1_description/g1_29dof.xml": sha256_file(paths[1]),
    }
    for name, digest in hashes.items():
        if digest != assets[name]["sha256"]:
            raise ValueError(f"Unexpected Newton Ideal input {name}")
    usd = args.case / "cfgs/robot/ideal.usd"
    spec = USDParameterSpec.load(args.case / "cfgs/robot/ideal.json")
    params = read_usd_physical(usd, spec)
    protocol = evaluate._protocol(episodes, paths)
    torch.set_float32_matmul_precision("highest")
    args.out.mkdir(parents=True, exist_ok=False)
    rows = {}
    for mode, slots in evaluate._SLOTS.items():
        closed = mode == "closed"
        jobs = evaluate._windows(episodes, closed=closed)
        padded = jobs[: slots - len(jobs)] + jobs
        if len(padded) != slots:
            raise ValueError("Expected the complete walk and run test set")
        rotations = []
        for shift in range(_ROTATIONS):
            print(f"Newton Ideal {mode} rotation {shift + 1}/{_ROTATIONS}", flush=True)
            rotated = padded[shift:] + padded[:shift]
            prediction = _replay(rotated, paths, usd, spec, params, ground, args.device, closed=closed)
            subset = _restore_slots(prediction, len(jobs), shift)
            row = evaluate._score(jobs, subset, closed=closed)
            row["sha256"] = evaluate._save_trace(args.out / f"{mode}_{shift}.npz", jobs, subset)
            rotations.append(row)
        rows[mode] = _aggregate(rotations)

    metrics = evaluate._metrics(episodes, rows)
    write_json(
        args.out / "receipt.json",
        {
            "backend": "newton",
            "physics_dt": _PHYSICS_DT,
            "inputs_sha256": hashes,
            "protocol": protocol,
            "rows": rows,
            "metrics": metrics,
            "runtime": {"torch": str(torch.__version__), "device": torch.cuda.get_device_name(args.device)},
        },
    )
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--recordings", type=Path, required=True)
    parser.add_argument("--motions", type=Path, default=MOTIONS)
    parser.add_argument("--ground", type=Path, help="Local Isaac Lab default_ground_plane.usda")
    parser.add_argument("--out", type=Path, required=True, help="New directory for the receipt and six joint traces")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if not args.device.startswith("cuda"):
        parser.error("Newton Ideal replay requires a CUDA device")
    if args.out.exists():
        parser.error("Use a new --out directory")
    metrics = _run(args)
    print(json.dumps(metrics, indent=2, allow_nan=False))
    if not metrics["valid"]:
        raise SystemExit("Newton Ideal replay failed or did not cover all expected frames")


if __name__ == "__main__":
    main()
