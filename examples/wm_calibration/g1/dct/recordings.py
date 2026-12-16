# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read synchronized 50 Hz G1 sensor logs and raw policy outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from examples.wm_calibration.common import read_json, sha256_file
from examples.wm_calibration.evaluate import _quat_xyzw_matrix

MOTIONS = Path(__file__).resolve().parents[1]
CONTROL_DT = 0.02


@dataclass(frozen=True)
class Episode:
    """Keep a single reset, all subsequent states and their intervening actions together."""

    name: str
    states: np.ndarray
    actions: np.ndarray
    reference: Path


def controller_paths(case: Path, motions: Path, split: str) -> tuple[Path, Path, Path]:
    """Locate only the policy, robot and references for the requested split."""
    if split not in ("train", "eval"):
        raise ValueError(f"Invalid split {split}")
    assets = case / "assets"
    return assets / "policy.pt", assets / "g1_description/g1_29dof.xml", motions / f"sysid_datasets_{split}"


def load_episode(path: Path, joints: list[str], controls: int, reference: Path) -> Episode:
    """Check one logger file and pack the pelvis link and joint states in model order."""
    count = controls + 1
    with np.load(path, allow_pickle=False) as log:

        def field(key, shape, dtype=np.float32):
            if key not in log:
                raise ValueError(f"{path.name} is missing {key}")
            raw = log[key]
            if raw.shape != shape or raw.dtype.kind not in "fiu":
                raise ValueError(f"{path.name} requires numeric {key} with shape {shape}")
            data = raw.astype(dtype, copy=False)
            if not np.isfinite(data).all():
                raise ValueError(f"Nonfinite {key} in {path.name}")
            return data

        def choose_first(first, second):
            if (first in log) == (second in log):
                raise ValueError(f"{path.name} requires exactly one of {first} and {second}")
            return first in log

        if len(joints) != 29 or "joint_names" not in log or not np.array_equal(log["joint_names"], joints):
            raise ValueError(f"Expected all 29 G1 joint names in SDK order in {path.name}")
        times = field("time_s", (count,), np.float64)
        if not np.allclose(times - times[0], np.arange(count) * CONTROL_DT, atol=1e-4, rtol=0):
            raise ValueError(f"Expected a synchronized 20 ms grid without missing samples in {path.name}")
        quat = field("orientation_xyzw", (count, 4))
        if np.any(np.abs(np.linalg.norm(quat, axis=1) - 1) > 1e-4):
            raise ValueError(f"Expected unit xyzw quaternions in {path.name}")

        def velocity(world, body):
            if choose_first(world, body):
                return field(world, (count, 3))
            return np.einsum("tij,tj->ti", _quat_xyzw_matrix(quat), field(body, (count, 3)))

        if choose_first("base_position", "base_height"):
            position = field("base_position", (count, 3))
        else:
            # The flat-ground model is invariant to horizontal translation.
            position = np.zeros((count, 3), dtype=np.float32)
            position[:, 2] = field("base_height", (count,))
        states = np.concatenate(
            (
                position,
                quat,
                velocity("linear_velocity", "linear_velocity_body"),
                velocity("angular_velocity", "gyro"),
                field("joint_position", (count, 29)),
                field("joint_velocity", (count, 29)),
            ),
            axis=1,
        )
        actions = field("actions", (controls, 29))
    return Episode(path.stem, states, actions, reference)


def load_plan(case: Path, motions: Path, split: str) -> list[dict]:
    """Validate the split, policy and complete set of motion references."""
    policy, _, folder = controller_paths(case, motions, split)
    manifest = read_json(folder / "manifest.json")
    expected = read_json(Path(__file__).with_name("reference.json"))["motion_manifests_sha256"][split]
    if sha256_file(folder / "manifest.json") != expected or manifest["policy_sha256"] != sha256_file(policy):
        raise ValueError(f"Unexpected {split} schedule or tracking policy")
    clips = manifest["clips"]
    # MotionLib recursively scans both file types. Extra files change its frame offsets.
    files = {p for ext in ("*.csv", "*.npy") for p in folder.rglob(ext)}
    if files != {folder / clip["file"] for clip in clips}:
        raise ValueError(f"Missing or extra references in {folder}. Prepare the motion library first.")
    for clip in clips:
        reference = folder / clip["file"]
        if sha256_file(reference) != clip["sha256"]:
            raise ValueError(f"Reference hash mismatch for {reference.name}")
    return clips


def load_split(case: Path, recordings: Path, motions: Path, split: str) -> list[Episode]:
    """Bind exactly one NPZ per reference motion, without opening the other split."""
    clips = load_plan(case, motions, split)
    _, _, folder = controller_paths(case, motions, split)
    directory = recordings / split
    if {p.stem for p in directory.glob("*.npz")} != {clip["name"] for clip in clips}:
        raise ValueError(f"Expected one NPZ per {split} motion in {directory}")
    joints = read_json(case / "cfgs/robot/ideal.json")["joints"]
    episodes = []
    for clip in clips:
        reference = folder / clip["file"]
        path = directory / (clip["name"] + ".npz")
        episodes.append(load_episode(path, joints, clip["collection_controls"], reference))
    return episodes
