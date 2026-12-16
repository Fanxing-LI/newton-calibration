# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional Torch / USD / PyYAML imports lightweight.

"""Shared config loading, state-space construction, probe kinematics, and trajectory storage."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from newton_calibration.world_model import (
    EuclideanStateSpace,
    FloatingBaseStateSpace,
    StateSpace,
    USDParameterSpec,
    compute_loss_stride,
    create_world_model,
)

# Preload corpora up to 4 GiB into read-only RAM for lock-free multi-worker GPU training.
_PRELOAD_LIMIT_BYTES = 4 * 1024**3


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from disk."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: str | Path, value: Any) -> Path:
    """Atomically write finite-only JSON to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def sha256_file(path: str | Path) -> str:
    """Compute SHA-256 of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def case_paths(sim_cfg_path: str | Path) -> dict[str, Path]:
    """Resolve standard directory layout relative to ``<case>/cfgs/sim_cfgs.yaml``."""
    cfg_file = Path(sim_cfg_path).expanduser().resolve()
    cfgs_dir = cfg_file.parent
    case_dir = cfgs_dir.parent
    local_err = cfgs_dir / "error.yaml"
    shared_err = case_dir.parent / "error.yaml"
    robot_dir = cfgs_dir / "robot"
    return {
        "sim_cfg": cfg_file,
        "error_cfg": local_err if local_err.is_file() else shared_err,
        "case_dir": case_dir,
        "robot_dir": robot_dir,
        "ideal_usd": robot_dir / "ideal.usd",
        "ideal_json": robot_dir / "ideal.json",
        "real_cfgs": robot_dir / "real_cfgs",
        "rand_cfgs": robot_dir / "rand_cfgs",
        "datasets": case_dir / "datasets",
        "wm_dataset": case_dir / "datasets" / "wm",
        "sysid_dataset": case_dir / "datasets" / "sysid",
        "models": case_dir / "models",
        "outputs": case_dir / "outputs",
    }


def resolve_error_config(sim_cfg: Mapping[str, Any], error_cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Merge shared ``error.yaml`` bounds with robot-specific ``system.bodies/joints`` and ``error_overrides``."""
    merged = dict(error_cfg)
    sys_cfg = sim_cfg.get("system", {})
    if sys_cfg.get("bodies"):
        merged["bodies"] = list(sys_cfg["bodies"])
    if sys_cfg.get("joints"):
        merged["joints"] = list(sys_cfg["joints"])
    overrides = sim_cfg.get("error_overrides")
    if isinstance(overrides, Mapping):
        for key, val in overrides.items():
            if key == "body_overrides" and isinstance(val, Mapping):
                merged["body_overrides"] = {**dict(merged.get("body_overrides") or {}), **dict(val)}
            else:
                merged[key] = val
    return merged


def resolve_actuator_maps(
    sim_cfg: Mapping[str, Any], joints: list[str]
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Expand per-joint or pattern-based actuator armature, effort, and damping maps."""
    act = sim_cfg.get("actuators", {})
    armature: dict[str, float] = {}
    effort: dict[str, float] = {}
    kd: dict[str, float] = {}

    patterns = act.get("pattern_specs", {})
    for joint in joints:
        for token, vals in patterns.items():
            if token in joint:
                if "armature" in vals:
                    armature[joint] = float(vals["armature"])
                if "effort" in vals:
                    effort[joint] = float(vals["effort"])
                if "kd" in vals:
                    kd[joint] = float(vals["kd"])
                break

    for key, target in (("armature", armature), ("effort", effort), ("damping", kd)):
        val = act.get(key)
        if isinstance(val, Mapping):
            for j, v in val.items():
                target[j] = float(v)
        elif isinstance(val, (int, float)) and not isinstance(val, bool):
            for j in joints:
                target.setdefault(j, float(val))
    return armature, effort, kd


def extract_usd_contact_kinematics(
    usd_path: str | Path,
    spec: USDParameterSpec,
    probe_cfg: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Extract JSON-serializable kinematic chains from ``ideal.usd`` for configured contact probes."""
    if not probe_cfg or not probe_cfg.get("spheres"):
        return None
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage for probe kinematics: {usd_path}")

    joint_index_by_name = {j: i for i, j in enumerate(spec.joints)}
    root_name = spec.bodies[0]

    # Map child body name -> joint prim
    child_to_joint: dict[str, Any] = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            japi = UsdPhysics.Joint(prim)
            rel1 = japi.GetBody1Rel().GetTargets()
            if rel1:
                child_prim = stage.GetPrimAtPath(rel1[0])
                child_to_joint[child_prim.GetName()] = prim

    def _quat_xyzw(gf_quat) -> list[float]:
        imag = gf_quat.GetImaginary()
        return [float(imag[0]), float(imag[1]), float(imag[2]), float(gf_quat.GetReal())]

    def _axis_vec(axis_token: str) -> list[float]:
        if axis_token == "X":
            return [1.0, 0.0, 0.0]
        if axis_token == "Y":
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    spheres = list(probe_cfg["spheres"])
    ordered_bodies: list[str] = []
    for item in spheres:
        bname = str(item["body"])
        if bname not in ordered_bodies:
            ordered_bodies.append(bname)

    chains: list[dict[str, Any]] = []
    for bname in ordered_bodies:
        chain_prims = []
        cur = bname
        while cur != root_name:
            if cur not in child_to_joint:
                raise ValueError(f"Cannot trace kinematic chain from {bname!r} back to root {root_name!r} at {cur!r}")
            jprim = child_to_joint[cur]
            chain_prims.append(jprim)
            rel0 = UsdPhysics.Joint(jprim).GetBody0Rel().GetTargets()
            if not rel0:
                raise ValueError(f"Joint {jprim.GetName()} has no parent body0 target")
            cur = stage.GetPrimAtPath(rel0[0]).GetName()
        chain_prims.reverse()

        types, q_idx, qd_idx = [], [], []
        parent_p, parent_q, child_p, child_q, axes = [], [], [], [], []
        for jprim in chain_prims:
            japi = UsdPhysics.Joint(jprim)
            p0 = japi.GetLocalPos0Attr().Get()
            r0 = japi.GetLocalRot0Attr().Get()
            p1 = japi.GetLocalPos1Attr().Get()
            r1 = japi.GetLocalRot1Attr().Get()
            parent_p.append([float(p0[0]), float(p0[1]), float(p0[2])] if p0 is not None else [0.0, 0.0, 0.0])
            parent_q.append(_quat_xyzw(r0) if r0 is not None else [0.0, 0.0, 0.0, 1.0])
            child_p.append([float(p1[0]), float(p1[1]), float(p1[2])] if p1 is not None else [0.0, 0.0, 0.0])
            child_q.append(_quat_xyzw(r1) if r1 is not None else [0.0, 0.0, 0.0, 1.0])

            jname = jprim.GetName()
            if jprim.IsA(UsdPhysics.RevoluteJoint):
                types.append("revolute")
                idx = joint_index_by_name[jname]
                q_idx.append(idx)
                qd_idx.append(idx)
                axes.append(_axis_vec(str(UsdPhysics.RevoluteJoint(jprim).GetAxisAttr().Get() or "Z")))
            elif jprim.IsA(UsdPhysics.PrismaticJoint):
                types.append("prismatic")
                idx = joint_index_by_name[jname]
                q_idx.append(idx)
                qd_idx.append(idx)
                axes.append(_axis_vec(str(UsdPhysics.PrismaticJoint(jprim).GetAxisAttr().Get() or "Z")))
            else:
                types.append("fixed")
                q_idx.append(0)
                qd_idx.append(0)
                axes.append([0.0, 0.0, 0.0])

        pts = [[float(x) for x in s["point"]] for s in spheres if str(s["body"]) == bname]
        rads = [float(s["radius"]) for s in spheres if str(s["body"]) == bname]
        chains.append(
            {
                "body": bname,
                "types": types,
                "q_idx": q_idx,
                "qd_idx": qd_idx,
                "parent_p": parent_p,
                "parent_q": parent_q,
                "child_p": child_p,
                "child_q": child_q,
                "axis": axes,
                "points": pts,
                "radii": rads,
            }
        )

    return {
        "ground_normal": [float(x) for x in probe_cfg.get("ground_normal", [0.0, 0.0, 1.0])],
        "ground_offset": float(probe_cfg.get("ground_offset", 0.0)),
        "touch_distance": float(probe_cfg.get("touch_distance", 0.02)),
        "chains": chains,
    }


def build_prior_mask(spec: USDParameterSpec, blocks: list[str] | tuple[str, ...]) -> np.ndarray | None:
    """Build a 1D float32 mask over ``theta`` selecting parameter blocks for prior shrinkage."""
    if not blocks:
        return None
    nb, nj = spec.num_bodies, spec.num_joints
    layout = {
        "mass": slice(0, nb),
        "com": slice(nb, 4 * nb),
        "inertia": slice(4 * nb, 7 * nb),
        "offset": slice(7 * nb, 7 * nb + nj),
        "armature": slice(7 * nb + nj, 7 * nb + 2 * nj),
        "friction": slice(7 * nb + 2 * nj, 7 * nb + 3 * nj),
        "damping": slice(7 * nb + 3 * nj, 7 * nb + 4 * nj),
    }
    mask = np.zeros(spec.dim, dtype=np.float32)
    for name in blocks:
        if name not in layout:
            raise ValueError(f"Unknown parameter block {name!r}; expected one of {sorted(layout)}")
        mask[layout[name]] = 1.0
    return mask


def build_state_space(
    *,
    floating_base: bool,
    num_joints: int,
    error_floor: list[float] | None = None,
    sensor_only: bool = True,
    default_joint_pos_floor: float = 0.003,
    default_joint_vel_floor: float = 0.05,
) -> StateSpace:
    """Construct the generic ``StateSpace`` for either a floating-base or fixed-base system."""
    if floating_base:
        return FloatingBaseStateSpace(num_joints, error_floor=error_floor, sensor_only=sensor_only)
    floors = (
        error_floor
        if error_floor is not None
        else [float(default_joint_pos_floor)] * num_joints + [float(default_joint_vel_floor)] * num_joints
    )
    return EuclideanStateSpace(
        2 * num_joints,
        error_floor=floors,
        loss_denominator=2 * num_joints,
        metric_slices={"joint_pos": slice(0, num_joints), "joint_vel": slice(num_joints, 2 * num_joints)},
    )


def load_trained_world_model(model_dir: str | Path, device: str = "cpu") -> tuple[Any, dict[str, Any]]:
    """Load ``world_model.pt`` and its ``model_config.json`` from ``models/<name>/``."""
    import torch

    root = Path(model_dir).expanduser().resolve()
    meta_path = root / "model_config.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing model metadata JSON: {meta_path}")
    meta = read_json(meta_path)
    ckpt_path = root / meta.get("checkpoint", "world_model.pt")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing world-model checkpoint: {ckpt_path}")

    floating_base = bool(meta["floating_base"])
    num_joints = int(meta["num_joints"])
    space = build_state_space(
        floating_base=floating_base,
        num_joints=num_joints,
        error_floor=meta.get("error_floor"),
        sensor_only=bool(meta.get("sensor_only", True)),
    )
    model = create_world_model(
        space,
        action_dim=int(meta["action_dim"]),
        parameter_dim=int(meta["theta_dim"]),
        floor_scale=float(meta.get("floor_scale", 1.0)),
        amp_dtype=meta.get("amp_dtype", "bfloat16"),
        physics_dt=float(meta["physics_dt"]),
        control_dt=float(meta["control_dt"]),
        temporal_attention_spans=meta.get("temporal_attention_spans", [4, 4, 4, 4]),
        head_count=int(meta.get("head_count", 8)),
        head_dim=int(meta.get("head_dim", 64)),
        ffn_dim=int(meta.get("ffn_dim", 1024)),
        readout_hidden_dim=int(meta.get("readout_hidden_dim", 256)),
        contact_kinematics=meta.get("contact_kinematics"),
        in_norm_eps=float(meta.get("in_norm_eps", 1e-6)),
        out_norm_eps=float(meta.get("out_norm_eps", 1e-6)),
        norm_max_count=float(meta.get("norm_max_count", 2e8)),
        feature_limit=float(meta.get("feature_limit", 10.0)),
        system_name=meta.get("system"),
    )
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, meta


class TrajectoryCorpus:
    """Unified contiguous-shard dataset supporting arbitrary ``model_dt`` and ``record_dt``.

    When ``step_dt`` (for example, a 50 Hz ``0.02 s`` world model) is an integer
    multiple of ``record_dt`` (for example, ``0.002 s`` or ``0.02 s`` shards),
    windows and causal attention histories are gathered directly on the
    ``step_dt`` grid without duplicating files on disk.
    """

    def __init__(
        self,
        roots: str | Path | list[str | Path],
        *,
        configs_npz: str | Path | None = None,
        splits: tuple[str, ...] | None = None,
        include_heldout: bool | None = None,
        load_theta: bool = False,
        step_dt: float | None = None,
        preload: bool | None = None,
        preload_limit_bytes: int = _PRELOAD_LIMIT_BYTES,
    ) -> None:
        if isinstance(roots, (str, Path)):
            root_path = Path(roots).expanduser().resolve()
            shard_dirs = sorted(p for p in root_path.glob("shard_*") if p.is_dir())
            if not shard_dirs:
                shard_dirs = [root_path]
        else:
            shard_dirs = [Path(p).expanduser().resolve() for p in roots]
        if not shard_dirs:
            raise ValueError("No dataset shards found")

        self.shard_dirs = shard_dirs
        self.meta = read_json(shard_dirs[0] / "metadata.json")
        self.physics_dt = float(self.meta["physics_dt"])
        self.control_dt = float(self.meta["control_dt"])
        self.record_dt = float(self.meta.get("record_dt", self.physics_dt))
        self.action_dt = float(self.meta.get("action_dt", self.physics_dt))
        self.step_dt = float(self.physics_dt if step_dt is None else step_dt)
        self.state_dim = int(self.meta["state_dim"])
        self.action_dim = int(self.meta["action_dim"])

        self.fine_per_record = compute_loss_stride(self.physics_dt, self.record_dt)
        self.fine_per_action = compute_loss_stride(self.physics_dt, self.action_dt)
        self.fine_per_step = compute_loss_stride(self.physics_dt, self.step_dt)
        if self.step_dt <= self.record_dt + 1e-12:
            self.record_stride = compute_loss_stride(self.step_dt, self.record_dt)
            self.obs_sub_stride = 1
        else:
            self.record_stride = 1
            self.obs_sub_stride = compute_loss_stride(self.record_dt, self.step_dt)

        cfg_path = Path(configs_npz).expanduser().resolve() if configs_npz is not None else None
        if cfg_path is None and (shard_dirs[0] / "configs.npz").is_file():
            cfg_path = shard_dirs[0] / "configs.npz"
        split_arr = None
        self.theta: np.ndarray | None = None
        if cfg_path is not None and cfg_path.is_file():
            with np.load(cfg_path, allow_pickle=False) as archive:
                if "split" in archive:
                    split_arr = np.asarray(archive["split"])
                if load_theta and "theta" in archive:
                    self.theta = np.asarray(archive["theta"], dtype=np.float32)

        total_bytes = sum((d / name).stat().st_size for d in shard_dirs for name in ("states.npy", "actions.npy"))
        do_preload = (total_bytes <= int(preload_limit_bytes)) if preload is None else bool(preload)
        self.preloaded = do_preload

        self.shards: list[tuple[np.ndarray, np.ndarray]] = []
        rows: list[tuple[int, int, int, int, int, int, int, int]] = []
        self.episode_names: list[str] = []
        self.is_heldout: list[bool] = []
        self.data_sha256: dict[str, Any] = {"shards": []}

        for shard_idx, directory in enumerate(shard_dirs):
            meta = read_json(directory / "metadata.json")
            for key in ("physics_dt", "control_dt", "state_dim", "action_dim"):
                if meta[key] != self.meta[key]:
                    raise ValueError(f"Shard {directory} differs on {key}")
            if do_preload:
                states = np.load(directory / "states.npy", allow_pickle=False)
                actions = np.load(directory / "actions.npy", allow_pickle=False)
                states.setflags(write=False)
                actions.setflags(write=False)
            else:
                states = np.load(directory / "states.npy", mmap_mode="r", allow_pickle=False)
                actions = np.load(directory / "actions.npy", mmap_mode="r", allow_pickle=False)
                for arr in (states, actions):
                    if hasattr(arr, "_mmap") and hasattr(arr._mmap, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                        arr._mmap.madvise(mmap.MADV_RANDOM)
            index = np.load(directory / "index.npy", allow_pickle=False)
            heldout_set = {int(i) for i in meta.get("heldout_episodes", [])}
            names = meta.get("episode_names", [f"ep_{i:03d}" for i in range(len(index))])

            for row_i, row in enumerate(index):
                cfg_id, ep_id, s_start, n_states, a_start, n_actions, failed = map(int, row)
                if splits is not None and split_arr is not None and str(split_arr[cfg_id]) not in splits:
                    continue
                ep_heldout = ep_id in heldout_set
                if include_heldout is True and not ep_heldout:
                    continue
                if include_heldout is False and ep_heldout:
                    continue
                rows.append((shard_idx, cfg_id, ep_id, s_start, n_states, a_start, n_actions, failed))
                self.episode_names.append(str(names[row_i]) if row_i < len(names) else f"ep_{ep_id:03d}")
                self.is_heldout.append(ep_heldout)

            self.shards.append((states, actions))
            self.data_sha256["shards"].append(
                {"dir": directory.name, "metadata": sha256_file(directory / "metadata.json")}
            )

        self.table = np.asarray(rows, dtype=np.int64).reshape(-1, 8)
        if len(self.table) == 0:
            raise ValueError("No trajectories matched the requested filters")

    def _effective_state_counts(self) -> np.ndarray:
        if self.obs_sub_stride == 1:
            return self.table[:, 4]
        return (self.table[:, 4] - 1) // self.obs_sub_stride + 1

    def starts(self, imagine_steps: int, *, loss_stride: int | None = None) -> np.ndarray:
        """Number of legal step-grid window starts per trajectory."""
        stride = self.record_stride if loss_stride is None else int(loss_stride)
        if imagine_steps < stride:
            return np.zeros(len(self.table), dtype=np.int64)
        num_obs = imagine_steps // stride
        by_states = self._effective_state_counts() - num_obs
        total_fine = self.table[:, 6] * self.fine_per_action
        total_steps = total_fine // self.fine_per_step
        by_actions = (total_steps - imagine_steps) // stride + 1
        return np.maximum(np.minimum(by_states, by_actions), 0)

    def gather(
        self,
        trajectories: np.ndarray,
        starts: np.ndarray,
        imagine_steps: int,
        *,
        loss_stride: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Gather ``(states [B, num_obs+1, S], actions [B, imagine_steps, A], config_ids [B])``."""
        stride = self.record_stride if loss_stride is None else int(loss_stride)
        traj = np.asarray(trajectories, dtype=np.int64)
        start = np.asarray(starts, dtype=np.int64)
        counts = self.starts(imagine_steps, loss_stride=stride)
        if np.any(traj < 0) or np.any(traj >= len(self.table)) or np.any(start < 0) or np.any(start >= counts[traj]):
            raise IndexError("Window trajectory/start out of range")
        num_obs = imagine_steps // stride
        out_states = np.empty((len(traj), num_obs + 1, self.state_dim), dtype=np.float32)
        out_actions = np.empty((len(traj), imagine_steps, self.action_dim), dtype=np.float32)
        shard_ids = self.table[traj, 0]
        s_base = self.table[traj, 3] + start * self.obs_sub_stride
        a_ep_start = self.table[traj, 5]
        obs_offs = np.arange(num_obs + 1, dtype=np.int64) * self.obs_sub_stride
        step_offs = np.arange(imagine_steps, dtype=np.int64)
        for shard_idx in np.unique(shard_ids):
            mask = shard_ids == shard_idx
            src_s, src_a = self.shards[int(shard_idx)]
            out_states[mask] = src_s[s_base[mask, None] + obs_offs]
            fine_pos = (start[mask, None] * stride + step_offs) * self.fine_per_step
            a_idx = a_ep_start[mask, None] + (
                fine_pos if self.fine_per_action == 1 else fine_pos // self.fine_per_action
            )
            out_actions[mask] = src_a[a_idx]
        return out_states, out_actions, self.table[traj, 1].copy()

    def gather_with_history(
        self,
        trajectories: np.ndarray,
        starts: np.ndarray,
        imagine_steps: int,
        history_len: int,
        *,
        loss_stride: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gather causal history ``(h_states, h_actions, valid_hist)`` alongside ``gather`` outputs."""
        states, actions, cfg_ids = self.gather(trajectories, starts, imagine_steps, loss_stride=loss_stride)
        stride = self.record_stride if loss_stride is None else int(loss_stride)
        traj = np.asarray(trajectories, dtype=np.int64)
        start = np.asarray(starts, dtype=np.int64)
        b = len(traj)
        h_len = int(history_len)
        h_states = np.empty((b, h_len, self.state_dim), dtype=np.float32)
        h_actions = np.empty((b, h_len, self.action_dim), dtype=np.float32)
        valid_hist = np.empty(b, dtype=np.int64)
        if h_len == 0 or stride != 1:
            valid_hist.fill(0)
            return h_states[:, :0], h_actions[:, :0], valid_hist, states, actions, cfg_ids

        for i in range(b):
            shard_idx, _, _, s_ep, _, a_ep, _, _ = map(int, self.table[int(traj[i])])
            src_s, src_a = self.shards[shard_idx]
            s0 = int(start[i])
            avail = min(s0, h_len)
            pad = h_len - avail
            valid_hist[i] = avail
            if pad > 0:
                h_states[i, :pad] = src_s[s_ep]
                h_actions[i, :pad] = src_a[a_ep]
            if avail > 0:
                h_offs = np.arange(s0 - avail, s0, dtype=np.int64)
                h_states[i, pad:] = src_s[s_ep + h_offs * self.obs_sub_stride]
                fine_pos = h_offs * self.fine_per_step
                a_idx = a_ep + (fine_pos if self.fine_per_action == 1 else fine_pos // self.fine_per_action)
                h_actions[i, pad:] = src_a[a_idx]
        return h_states, h_actions, valid_hist, states, actions, cfg_ids

    def sample(self, batch: int, imagine_steps: int, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample uniformly across all legal windows (used by WM training & normalizers)."""
        counts = self.starts(imagine_steps)
        cum = np.cumsum(counts)
        if batch < 1 or cum[-1] < 1:
            raise ValueError("No legal windows available for sampling")
        ranks = rng.integers(int(cum[-1]), size=batch)
        traj = np.searchsorted(cum, ranks, side="right")
        starts = ranks - (cum[traj] - counts[traj])
        return self.gather(traj, starts, imagine_steps)

    def windows(self, horizon: int, *, stride: int | None = None) -> np.ndarray:
        """Enumerate ``(trajectory, start)`` evaluation windows without crossing episodes."""
        step = horizon if stride is None else int(stride)
        return np.asarray(
            [(t, s) for t, n in enumerate(self.starts(horizon)) for s in range(0, int(n), step)],
            dtype=np.int64,
        ).reshape(-1, 2)

    def episode_arrays(self, row_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return full ``(states [T_obs, S], actions [T_fine, A])`` for one trajectory row."""
        shard_idx, _, _, s_start, n_states, a_start, n_actions, _ = map(int, self.table[row_index])
        src_s, src_a = self.shards[shard_idx]
        raw_a = np.array(src_a[a_start : a_start + n_actions])
        fine_a = raw_a if self.fine_per_action == 1 else np.repeat(raw_a, self.fine_per_action, axis=0)
        return np.array(src_s[s_start : s_start + n_states]), fine_a


def write_shard(
    out_dir: str | Path,
    *,
    states: np.ndarray,
    actions: np.ndarray,
    index: np.ndarray,
    metadata: Mapping[str, Any],
    configs_npz: str | Path | None = None,
) -> Path:
    """Persist one contiguous trajectory shard directory."""
    import shutil

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "states.npy", np.asarray(states, dtype=np.float32))
    np.save(target / "actions.npy", np.asarray(actions, dtype=np.float32))
    np.save(target / "index.npy", np.asarray(index, dtype=np.int64))
    if configs_npz is not None:
        src = Path(configs_npz).resolve()
        dst = (target / "configs.npz").resolve()
        if src != dst:
            shutil.copy2(src, dst)
    write_json(target / "metadata.json", dict(metadata))
    return target


def read_usd_theta_table(
    usd_dir: str | Path,
    spec: USDParameterSpec,
    *,
    stem: str,
    count: int | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[Path]]:
    """Read physical parameters and normalized ``theta`` directly from generated ``<stem>_<i>.usd`` files."""
    from newton_calibration.world_model import read_usd_physical

    root = Path(usd_dir)
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        manifest = read_json(manifest_path)
        usd_paths = [root / entry["usd"] for entry in manifest["configs"]]
    else:
        usd_paths = sorted(root.glob(f"{stem}_*.usd"), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    if count is not None:
        usd_paths = usd_paths[:count]
    if not usd_paths:
        raise FileNotFoundError(f"No generated USD files found under {root}")

    phys_rows = [read_usd_physical(path, spec) for path in usd_paths]
    stacked = {k: np.stack([row[k] for row in phys_rows], axis=0) for k in phys_rows[0]}
    thetas = np.stack([spec.normalize(row) for row in phys_rows], axis=0).astype(np.float32)
    return thetas, stacked, usd_paths
