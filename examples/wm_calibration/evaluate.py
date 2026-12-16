# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Load Torch / Isaac Lab / USD only during evaluation.

"""Step 5: Evaluate a calibrated USD on 4 held-out trajectories and write a Markdown report.

Supports two backends via ``--backend``:
  - ``isaaclab`` (default): Isaac Lab + Newton physical replay (open-loop + closed-loop).
  - ``nerd``: FlashNeRD neural world-model rollout using parameters read from the USDs.

Reads ``outputs/<name>.usd`` (plus ``ideal.usd`` and optional truth USD from
``real_cfgs/``) and saves ``outputs/<name>.md`` (and companion ``.json``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from newton_calibration.world_model import USDParameterSpec, compute_loss_stride, read_usd_physical

from .common import TrajectoryCorpus, case_paths, load_trained_world_model, load_yaml, write_json
from .sim_isaaclab import (
    MultisineIsaacLabSession,
    apply_tracking_physical,
    capture_tracking_state,
    play_tracking_fine,
    resolve_controller_paths,
    step_tracking_open_loop,
    tracking_policy_session,
    write_tracking_state,
)


def _quat_xyzw_matrix(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (q[..., i] for i in range(4))
    return np.stack(
        (
            np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)), -1),
            np.stack((2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)), -1),
            np.stack((2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1),
        ),
        -2,
    )


def _trajectory_metrics(pred: np.ndarray, ref: np.ndarray, *, floating_base: bool, num_joints: int) -> dict[str, float]:
    """Compute joint position [deg], joint velocity [rad/s], and optional root RMSE."""
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if floating_base:
        q_sl = slice(13, 13 + num_joints)
        dq_sl = slice(13 + num_joints, 13 + 2 * num_joints)
        rp, rr = _quat_xyzw_matrix(pred[..., 3:7]), _quat_xyzw_matrix(ref[..., 3:7])
        rel = np.einsum("...ji,...jk->...ik", rr, rp)
        ang = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0))
        return {
            "joint_pos_deg": float(np.sqrt(np.mean(np.degrees(pred[..., q_sl] - ref[..., q_sl]) ** 2))),
            "joint_vel_rad_s": float(np.sqrt(np.mean((pred[..., dq_sl] - ref[..., dq_sl]) ** 2))),
            "root_pos_m": float(np.sqrt(np.mean(np.sum((pred[..., :3] - ref[..., :3]) ** 2, axis=-1)))),
            "root_ori_deg": float(np.sqrt(np.mean(np.degrees(ang) ** 2))),
        }
    return {
        "joint_pos_deg": float(np.sqrt(np.mean(np.degrees(pred[..., :num_joints] - ref[..., :num_joints]) ** 2))),
        "joint_vel_rad_s": float(np.sqrt(np.mean((pred[..., num_joints:] - ref[..., num_joints:]) ** 2))),
    }


def _control_grid_episodes(corpus: TrajectoryCorpus, *, heldout_count: int) -> list[dict[str, Any]]:
    """Extract held-out episodes on their control-step boundary grid."""
    stride_ctrl = compute_loss_stride(corpus.physics_dt, corpus.control_dt)
    if stride_ctrl % corpus.record_stride != 0:
        raise ValueError("control_dt must be an integer multiple of record_dt for evaluation")
    obs_per_ctrl = stride_ctrl // corpus.record_stride
    episodes = []
    for row_i in range(min(heldout_count, len(corpus.table))):
        states, actions = corpus.episode_arrays(row_i)
        n_ctrl = len(actions) // stride_ctrl
        ctrl_states = states[::obs_per_ctrl][: n_ctrl + 1]
        ctrl_actions = actions[::stride_ctrl][:n_ctrl]
        episodes.append(
            {
                "name": corpus.episode_names[row_i],
                "episode_id": int(corpus.table[row_i, 2]),
                "states_ctrl": ctrl_states,
                "actions_ctrl": ctrl_actions,
                "states_raw": states,
                "actions_fine": actions,
            }
        )
    if not episodes:
        raise ValueError("No held-out episodes found in SysID target dataset")
    return episodes


def _rollout_control_steps(model: Any, s0, act_model, theta, *, ctrl_stride: int, floating_base: bool):
    """Batched FlashNeRD rollout with streaming attention history capturing control-boundary states."""
    import torch

    state = model.state_space.unflatten(s0)
    hist = model.history(len(s0)) if hasattr(model, "history") else None
    n_ctrl = act_model.shape[1] // ctrl_stride
    out = torch.empty((len(s0), n_ctrl, s0.shape[-1]), dtype=torch.float32, device=s0.device)
    for c in range(n_ctrl):
        lo = c * ctrl_stride
        for k in range(ctrl_stride):
            state = (
                model.step(state, act_model[:, lo + k], theta, history=hist)
                if hist is not None
                else model.step(state, act_model[:, lo + k], theta)
            )
        out[:, c] = _flatten_prediction(state, floating_base=floating_base)
    return out


class _TrackingPolicy(NamedTuple):
    mdp: Any
    actor: Any
    goal_frames: int
    xi: Any


def _load_tracking_policy(
    controller_paths: tuple[Path, Path, Path], *, device: str, num_envs: int, offsets: np.ndarray | None
) -> _TrackingPolicy:
    """Load the frozen tracking policy used for training and evaluation."""
    import re

    import torch
    from isaaclab_rl.supermimic.networks import Policy
    from isaaclab_tasks.contrib.g1_tracking.kinematics import G1_JOINT_NAMES, G1Kinematics
    from isaaclab_tasks.contrib.g1_tracking.motion import MotionLib
    from isaaclab_tasks.contrib.g1_tracking.tracking import XI_DIM, RewardCfg, TrackingObjective

    policy_path, mjcf_path, motions_dir = controller_paths
    checkpoint = torch.load(policy_path, map_location="cpu", weights_only=True)
    env_cfg = checkpoint["env_cfg"]
    agent = checkpoint["agent_cfg"]
    motion_cfg = env_cfg["commands"]["motion"]
    obs_policy_cfg = env_cfg["observations"]["policy"]

    # Resolve default joint positions in G1_JOINT_NAMES order from the checkpoint's init_state regex dict.
    init_jpos = env_cfg["scene"]["robot"]["init_state"]["joint_pos"]
    default_q_vals = []
    for jname in G1_JOINT_NAMES:
        val = 0.0
        for pattern, v in init_jpos.items():
            if re.fullmatch(pattern, jname):
                val = float(v)
                break
        default_q_vals.append(val)
    default_q = torch.tensor(default_q_vals, dtype=torch.float32, device=device)

    kin = G1Kinematics(str(mjcf_path), device)
    motion = MotionLib(
        str(motions_dir),
        kin,
        device,
        src_fps=float(motion_cfg.get("source_fps", 30.0)),
        goal_mode=str(motion_cfg.get("goal_mode", "reference")),
    )
    obj_cfg_dict = motion_cfg.get("objective", {})
    reward_cfg = RewardCfg(**{k: v for k, v in obj_cfg_dict.items() if hasattr(RewardCfg, k)})
    mdp_obj = TrackingObjective(kin, motion, default_q, cfg=reward_cfg, observe_object=False)

    hist_len = int(obs_policy_cfg.get("history_length", 10))
    goal_mode = str(agent.get("actor_goal_mode", "task"))
    goal_frames = int(
        agent.get("actor_goal_frames", 10) if goal_mode == "reference" else motion_cfg.get("goal_frames", 10)
    )
    goal_dim = (motion.reference_goal_dim if goal_mode == "reference" else motion.goal_dim) * goal_frames
    amp_dtype = torch.bfloat16 if agent.get("amp") == "bf16" else None
    pi = Policy(mdp_obj.obs_dim, goal_dim, hist=hist_len, amp_dtype=amp_dtype).to(device)
    pi.load_state_dict(checkpoint["pi"])
    pi.eval()
    xi = torch.zeros((num_envs, XI_DIM), dtype=torch.float32, device=device)
    if offsets is not None:
        xi[:, 1 : 1 + len(G1_JOINT_NAMES)] = torch.as_tensor(offsets, dtype=torch.float32, device=device)
    return _TrackingPolicy(mdp_obj, pi, goal_frames, xi)


def _closed_loop_nerd_tracking(
    *,
    model: Any,
    episodes: list[dict[str, Any]],
    groups: dict[str, dict[str, np.ndarray]],
    group_order: list[str],
    thetas_np: dict[str, np.ndarray],
    sim_cfg: dict[str, Any],
    cfg_dir: Path,
    ctrl_stride: int,
    device: str,
    policy: Path | None,
    mjcf: Path | None,
    motions: Path | None,
    max_control_steps: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run true closed-loop policy rollout inside ParallelNeRD using Isaac Lab's built-in tracking policy."""
    import torch

    paths = resolve_controller_paths(sim_cfg, cfg_dir, policy=policy, mjcf=mjcf, motions=motions)
    full_slots = [(g, ep) for g in group_order for ep in episodes]
    n_slots = len(full_slots)
    offsets = np.stack([groups[g]["offset"] for g, _ in full_slots], axis=0)
    mdp_obj, pi, goal_frames, xi = _load_tracking_policy(paths, device=device, num_envs=n_slots, offsets=offsets)
    motion = mdp_obj.motion
    max_ctrl = max(len(ep["actions_ctrl"]) for _, ep in full_slots)
    if max_control_steps is not None:
        max_ctrl = min(max_ctrl, int(max_control_steps))

    s0_t = torch.as_tensor(
        np.stack([ep["states_ctrl"][0] for _, ep in full_slots], axis=0), dtype=torch.float32, device=device
    )
    th_t = torch.as_tensor(np.stack([thetas_np[g] for g, _ in full_slots], axis=0), dtype=torch.float32, device=device)
    clip_ids = torch.tensor([motion.names.index(ep["name"]) for _, ep in full_slots], dtype=torch.long, device=device)
    f0 = motion.clip_start[clip_ids]
    clip_end = motion.clip_end[clip_ids]
    ep_limits = torch.tensor(
        [min(len(ep["actions_ctrl"]), max_ctrl) for _, ep in full_slots], dtype=torch.long, device=device
    )

    state = model.state_space.unflatten(s0_t)
    a_prev = torch.zeros((n_slots, offsets.shape[1]), dtype=torch.float32, device=device)
    obs0 = mdp_obj.obs(state, a_prev, xi, f0)
    obs_hist = obs0.unsqueeze(1).repeat(1, pi.hist, 1)

    preds = torch.empty((n_slots, max_ctrl, s0_t.shape[-1]), dtype=torch.float32, device=device)
    alive = torch.ones(n_slots, dtype=torch.bool, device=device)
    failed = torch.zeros(n_slots, dtype=torch.bool, device=device)
    lengths = torch.zeros(n_slots, dtype=torch.long, device=device)
    nerd_hist = model.history(n_slots) if hasattr(model, "history") else None

    for step in range(max_ctrl):
        preds[:, step] = _flatten_prediction(state, floating_base=True)
        within = alive & (step < ep_limits)
        if not bool(within.any()):
            break
        lengths = torch.where(within, torch.full_like(lengths, step + 1), lengths)
        f = torch.minimum(f0 + step, clip_end)
        goal = motion.goal(f, goal_frames)
        act = pi(obs_hist, goal).float()
        for _ in range(ctrl_stride):
            state = (
                model.step(state, act, th_t, history=nerd_hist)
                if nerd_hist is not None
                else model.step(state, act, th_t)
            )
        f_next = torch.minimum(f0 + step + 1, clip_end)
        term = mdp_obj.termination(state, f_next) & within
        failed |= term
        alive &= ~term
        next_obs = mdp_obj.obs(state, act, xi, f_next)
        obs_hist = torch.cat((obs_hist[:, 1:], next_obs.unsqueeze(1)), dim=1)
        a_prev = act

    return preds.cpu().numpy(), lengths.cpu().numpy(), failed.cpu().numpy()


def _evaluate_nerd(
    *,
    episodes: list[dict[str, Any]],
    groups: dict[str, dict[str, np.ndarray]],
    spec: USDParameterSpec,
    model_dir: Path,
    sim_cfg: dict[str, Any],
    cfg_dir: Path,
    eval_cfg: dict[str, Any],
    floating_base: bool,
    device: str,
    policy: Path | None = None,
    mjcf: Path | None = None,
    motions: Path | None = None,
    max_control_steps: int | None = None,
) -> dict[str, Any]:
    """Evaluate USDs inside the trained ParallelNeRD neural simulator using batched GPU rollouts."""
    import torch

    model, model_meta = load_trained_world_model(model_dir, device=device)
    model_dt = float(model_meta["physics_dt"])
    control_dt = float(model_meta["control_dt"])
    ctrl_stride = compute_loss_stride(model_dt, control_dt)
    open_win = int(eval_cfg["open_window_control_steps"])
    open_score = int(eval_cfg["open_score_control_steps"])
    batch_size = int(eval_cfg["nerd_batch_size"])
    group_order = list(groups.keys())
    thetas_np = {g: spec.normalize(groups[g]).astype(np.float32) for g in group_order}
    ctrl_type = str(sim_cfg["controller"]["type"])

    with torch.no_grad():
        # 1. Batched open-loop rollout across all groups and windows.
        open_jobs: list[tuple[dict[str, Any], int, int]] = []
        for ep in episodes:
            n_ctrl = len(ep["actions_ctrl"])
            for start in range(0, max(1, n_ctrl - open_win + 1), open_win):
                horizon_ctrl = min(open_score, n_ctrl - start)
                if horizon_ctrl >= 1:
                    open_jobs.append((ep, start, horizon_ctrl))

        open_slots = [(g, job) for g in group_order for job in open_jobs]
        open_preds_by_group: dict[str, list[np.ndarray]] = {g: [] for g in group_order}
        open_refs_by_group: dict[str, list[np.ndarray]] = {g: [] for g in group_order}
        for lo in range(0, len(open_slots), batch_size):
            chunk = open_slots[lo : lo + batch_size]
            max_h = max(h for _, (_ep, _st, h) in chunk)
            s0_np = np.stack([ep["states_ctrl"][st] for _, (ep, st, _h) in chunk], axis=0)
            th_np = np.stack([thetas_np[g] for g, _ in chunk], axis=0)
            a_dim = chunk[0][1][0]["actions_ctrl"].shape[1]
            act_np = np.zeros((len(chunk), max_h * ctrl_stride, a_dim), dtype=np.float32)
            for idx, (_, (ep, st, h)) in enumerate(chunk):
                ctrl_slice = ep["actions_ctrl"][st : st + h]
                act_np[idx, : h * ctrl_stride] = (
                    ctrl_slice if ctrl_stride == 1 else np.repeat(ctrl_slice, ctrl_stride, axis=0)
                )
            pred_ctrl = (
                _rollout_control_steps(
                    model,
                    torch.as_tensor(s0_np, dtype=torch.float32, device=device),
                    torch.as_tensor(act_np, dtype=torch.float32, device=device),
                    torch.as_tensor(th_np, dtype=torch.float32, device=device),
                    ctrl_stride=ctrl_stride,
                    floating_base=floating_base,
                )
                .cpu()
                .numpy()
            )
            for idx, (g, (ep, st, h)) in enumerate(chunk):
                open_preds_by_group[g].append(pred_ctrl[idx, :h])
                open_refs_by_group[g].append(ep["states_ctrl"][st + 1 : st + 1 + h])

        # 2. Closed-loop full-trajectory rollout: policy-driven for tracking_policy, target-driven for multisine_pd.
        full_slots = [(g, ep) for g in group_order for ep in episodes]
        use_tracking_policy = ctrl_type == "tracking_policy"
        if use_tracking_policy:
            full_preds_all, closed_lengths, closed_failed_arr = _closed_loop_nerd_tracking(
                model=model,
                episodes=episodes,
                groups=groups,
                group_order=group_order,
                thetas_np=thetas_np,
                sim_cfg=sim_cfg,
                cfg_dir=cfg_dir,
                ctrl_stride=ctrl_stride,
                device=device,
                policy=policy,
                mjcf=mjcf,
                motions=motions,
                max_control_steps=max_control_steps,
            )
        else:
            max_ctrl = max(len(ep["actions_ctrl"]) for _, ep in full_slots)
            if max_control_steps is not None:
                max_ctrl = min(max_ctrl, int(max_control_steps))
            a_dim = episodes[0]["actions_ctrl"].shape[1]
            s0_full = np.stack([ep["states_ctrl"][0] for _, ep in full_slots], axis=0)
            th_full = np.stack([thetas_np[g] for g, _ in full_slots], axis=0)
            act_full = np.zeros((len(full_slots), max_ctrl * ctrl_stride, a_dim), dtype=np.float32)
            for idx, (_, ep) in enumerate(full_slots):
                n_ctrl = min(len(ep["actions_ctrl"]), max_ctrl)
                ctrl_slice = ep["actions_ctrl"][:n_ctrl]
                act_full[idx, : n_ctrl * ctrl_stride] = (
                    ctrl_slice if ctrl_stride == 1 else np.repeat(ctrl_slice, ctrl_stride, axis=0)
                )

            full_preds_all = (
                _rollout_control_steps(
                    model,
                    torch.as_tensor(s0_full, dtype=torch.float32, device=device),
                    torch.as_tensor(act_full, dtype=torch.float32, device=device),
                    torch.as_tensor(th_full, dtype=torch.float32, device=device),
                    ctrl_stride=ctrl_stride,
                    floating_base=floating_base,
                )
                .cpu()
                .numpy()
            )
            closed_lengths = np.array([min(len(ep["actions_ctrl"]), max_ctrl) for _, ep in full_slots], dtype=np.int64)
            closed_failed_arr = np.zeros(len(full_slots), dtype=bool)

    results: dict[str, Any] = {}
    for gi, gname in enumerate(group_order):
        full_preds, full_refs = [], []
        per_ep = {}
        group_fails = 0
        for ei, ep in enumerate(episodes):
            slot_idx = gi * len(episodes) + ei
            n_cmp = int(closed_lengths[slot_idx])
            if bool(closed_failed_arr[slot_idx]):
                group_fails += 1
            if use_tracking_policy:
                # Pre-action states 0..n_cmp-1 match Isaac Lab closed-loop convention.
                p_ep = full_preds_all[slot_idx, :n_cmp]
                r_ep = ep["states_ctrl"][:n_cmp]
            else:
                p_ep = full_preds_all[slot_idx, :n_cmp]
                r_ep = ep["states_ctrl"][1 : 1 + n_cmp]
            full_preds.append(p_ep)
            full_refs.append(r_ep)
            per_ep[ep["name"]] = _trajectory_metrics(
                p_ep, r_ep, floating_base=floating_base, num_joints=spec.num_joints
            )
        closed_m = _trajectory_metrics(
            np.concatenate(full_preds, axis=0),
            np.concatenate(full_refs, axis=0),
            floating_base=floating_base,
            num_joints=spec.num_joints,
        )
        if use_tracking_policy:
            closed_m["failed_episodes"] = group_fails
        results[gname] = {
            "open": _trajectory_metrics(
                np.concatenate(open_preds_by_group[gname], axis=0),
                np.concatenate(open_refs_by_group[gname], axis=0),
                floating_base=floating_base,
                num_joints=spec.num_joints,
            ),
            "closed": closed_m,
            "per_episode": per_ep,
        }
    return results


def _flatten_prediction(pred: Any, *, floating_base: bool):
    """Convert model rollout output (tuple for SE(3) or tensor for Euclidean) to flat state tensor."""
    import torch

    if not floating_base:
        return pred
    from newton_calibration._src.world_model_network import _mat_to_quat_xyzw

    p, R, v, w, q, dq = pred
    return torch.cat((p, _mat_to_quat_xyzw(R), v, w, q, dq), dim=-1)


def _evaluate_isaaclab_multisine(
    *,
    episodes: list[dict[str, Any]],
    groups: dict[str, dict[str, np.ndarray]],
    base_usd: Path,
    sim_cfg: dict[str, Any],
    spec: USDParameterSpec,
    eval_cfg: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    physics_dt = float(sim_cfg["sysid_sim"]["physics_dt"])
    control_dt = float(sim_cfg["sysid_sim"]["control_dt"])
    open_win = int(eval_cfg["open_window_control_steps"])
    open_score = int(eval_cfg["open_score_control_steps"])
    rotations = int(eval_cfg["rotations"])
    group_order = list(groups.keys())

    open_buckets: dict[str, list[dict[str, float]]] = {g: [] for g in group_order}
    closed_buckets: dict[str, list[dict[str, float]]] = {g: [] for g in group_order}
    per_ep_buckets: dict[str, dict[str, list[dict[str, float]]]] = {
        g: {ep["name"]: [] for ep in episodes} for g in group_order
    }

    for rot in range(rotations):
        order = group_order[rot % len(group_order) :] + group_order[: rot % len(group_order)]
        # Build open-loop jobs and closed-loop jobs.
        for mode in ("open", "closed"):
            jobs = []
            for ep in episodes:
                n_ctrl = len(ep["actions_ctrl"])
                if mode == "open":
                    starts = list(range(0, max(1, n_ctrl - open_win + 1), open_win))
                    for st in starts:
                        jobs.append((ep, st, min(open_win, n_ctrl - st), min(open_score, n_ctrl - st)))
                else:
                    jobs.append((ep, 0, n_ctrl, n_ctrl))

            slots = [(g, job) for g in order for job in jobs]
            horizon = max(j[3] for _, j in slots)
            phys_batch = {k: np.stack([groups[g][k] for g, _ in slots], axis=0) for k in next(iter(groups.values()))}
            init_states = np.stack([j[0]["states_ctrl"][j[1]] for _, j in slots], axis=0)

            sim = MultisineIsaacLabSession(
                base_usd,
                sim_cfg,
                spec,
                num_envs=len(slots),
                physics_dt=physics_dt,
                control_dt=control_dt,
                device=device,
            )
            try:
                sim.apply_physical(phys_batch)
                sim.set_state(init_states)
                preds = np.empty((len(slots), horizon, 2 * spec.num_joints), dtype=np.float32)
                for step in range(horizon):
                    act = np.stack(
                        [j[0]["actions_ctrl"][min(j[1] + step, len(j[0]["actions_ctrl"]) - 1)] for _, j in slots],
                        axis=0,
                    )
                    fine, _ = sim.step_control(act)
                    preds[:, step] = fine[-1]
            finally:
                sim.close()

            for g in order:
                g_preds, g_refs = [], []
                for idx, (sg, (ep, st, _h, score_h)) in enumerate(slots):
                    if sg != g:
                        continue
                    p_slice = preds[idx, :score_h]
                    r_slice = ep["states_ctrl"][st + 1 : st + 1 + score_h]
                    g_preds.append(p_slice)
                    g_refs.append(r_slice)
                    if mode == "closed":
                        per_ep_buckets[g][ep["name"]].append(
                            _trajectory_metrics(p_slice, r_slice, floating_base=False, num_joints=spec.num_joints)
                        )
                m = _trajectory_metrics(
                    np.concatenate(g_preds, axis=0),
                    np.concatenate(g_refs, axis=0),
                    floating_base=False,
                    num_joints=spec.num_joints,
                )
                (open_buckets if mode == "open" else closed_buckets)[g].append(m)

    return {
        g: {
            "open": {k: float(np.mean([r[k] for r in open_buckets[g]])) for k in open_buckets[g][0]},
            "closed": {k: float(np.mean([r[k] for r in closed_buckets[g]])) for k in closed_buckets[g][0]},
            "per_episode": {
                ep_name: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                for ep_name, rows in per_ep_buckets[g].items()
            },
        }
        for g in group_order
    }


def _evaluate_isaaclab_tracking(
    *,
    episodes: list[dict[str, Any]],
    groups: dict[str, dict[str, np.ndarray]],
    base_usd: Path,
    sim_cfg: dict[str, Any],
    cfg_dir: Path,
    spec: USDParameterSpec,
    eval_cfg: dict[str, Any],
    device: str,
    policy: Path | None,
    mjcf: Path | None,
    motions: Path | None,
    max_control_steps: int | None = None,
) -> dict[str, Any]:
    import torch

    physics_dt = float(sim_cfg["sysid_sim"]["physics_dt"])
    control_dt = float(sim_cfg["sysid_sim"]["control_dt"])
    ctrl_stride = compute_loss_stride(physics_dt, control_dt)
    open_win = int(eval_cfg["open_window_control_steps"])
    open_score = int(eval_cfg["open_score_control_steps"])
    rotations = int(eval_cfg["rotations"])
    seed = int(sim_cfg["sysid_sim"]["seed"])
    clip_tail_steps = int(sim_cfg["controller"]["clip_tail_steps"])
    log_every = int(sim_cfg["sysid_sim"]["log_every"])
    policy_path, mjcf_path, motions_dir = resolve_controller_paths(
        sim_cfg, cfg_dir, policy=policy, mjcf=mjcf, motions=motions
    )
    group_order = list(groups.keys())

    # Open-loop replay (simulate only up to the scored horizon).
    open_jobs = []
    for ep in episodes:
        n_ctrl = len(ep["actions_ctrl"])
        for st in range(0, max(1, n_ctrl - open_win + 1), open_win):
            open_jobs.append((ep, st, min(open_win, n_ctrl - st), min(open_score, n_ctrl - st)))
    open_slots = [(g, j) for g in group_order for j in open_jobs]
    open_horizon = max(j[3] for _, j in open_slots)
    open_phys = {k: np.stack([groups[g][k] for g, _ in open_slots], axis=0) for k in next(iter(groups.values()))}
    open_init = np.stack([j[0]["states_ctrl"][j[1]] for _, j in open_slots], axis=0)

    with tracking_policy_session(
        base_usd,
        sim_cfg,
        num_envs=len(open_slots),
        physics_dt=physics_dt,
        control_dt=control_dt,
        seed=seed,
        device=device,
        policy_checkpoint=policy_path,
        mjcf_path=mjcf_path,
        motions_dir=motions_dir,
        armature_from_usd=False,
    ) as (env, native, _pi):
        apply_tracking_physical(native, spec, open_phys)
        env.reset()
        step_tracking_open_loop(native, torch.zeros(native.num_envs, spec.num_joints, device=native.device))
        write_tracking_state(native, open_init)
        open_preds = np.empty((len(open_slots), open_horizon, open_init.shape[1]), dtype=np.float32)
        for step in range(open_horizon):
            act = torch.as_tensor(
                np.stack(
                    [j[0]["actions_ctrl"][min(j[1] + step, len(j[0]["actions_ctrl"]) - 1)] for _, j in open_slots]
                ),
                dtype=torch.float32,
                device=native.device,
            )
            step_tracking_open_loop(native, act)
            open_preds[:, step] = capture_tracking_state(native).detach().cpu().numpy()

    open_metrics = {}
    for g in group_order:
        gp, gr = [], []
        for idx, (sg, (ep, st, _h, sc_h)) in enumerate(open_slots):
            if sg != g:
                continue
            gp.append(open_preds[idx, :sc_h])
            gr.append(ep["states_ctrl"][st + 1 : st + 1 + sc_h])
        open_metrics[g] = _trajectory_metrics(
            np.concatenate(gp, axis=0), np.concatenate(gr, axis=0), floating_base=True, num_joints=spec.num_joints
        )

    # Closed-loop replay across rotations (capture only at control boundaries).
    n_clips = int(sim_cfg["sysid_sim"]["episodes_per_target"])
    closed_buckets: dict[str, list[dict[str, float]]] = {g: [] for g in group_order}
    per_ep_buckets: dict[str, dict[str, list[dict[str, float]]]] = {
        g: {ep["name"]: [] for ep in episodes} for g in group_order
    }
    closed_failed: dict[str, int] = dict.fromkeys(group_order, 0)
    for rot in range(rotations):
        order = group_order[rot % len(group_order) :] + group_order[: rot % len(group_order)]
        phys_batch = {
            k: np.concatenate([np.repeat(groups[g][k][None], n_clips, axis=0) for g in order], axis=0)
            for k in next(iter(groups.values()))
        }
        with tracking_policy_session(
            base_usd,
            sim_cfg,
            num_envs=len(order) * n_clips,
            physics_dt=physics_dt,
            control_dt=control_dt,
            seed=seed,
            device=device,
            policy_checkpoint=policy_path,
            mjcf_path=mjcf_path,
            motions_dir=motions_dir,
            armature_from_usd=False,
        ) as (env, native, pi):
            apply_tracking_physical(native, spec, phys_batch)
            closed_cap = (
                max(len(ep["actions_ctrl"]) for ep in episodes) if max_control_steps is None else int(max_control_steps)
            )
            rec = play_tracking_fine(
                env,
                native,
                pi,
                offset=0,
                physics_dt=physics_dt,
                control_dt=control_dt,
                max_control_steps=closed_cap,
                record_stride=ctrl_stride,
                clip_tail_steps=clip_tail_steps,
                log_every=log_every,
            )
        for gi, g in enumerate(order):
            gp, gr = [], []
            for ep in episodes:
                env_i = gi * n_clips + ep["episode_id"]
                pred_ctrl = rec["states"][:, env_i]
                ref_ctrl = ep["states_ctrl"]
                n_cmp = min(int(rec["length"][env_i]), len(ref_ctrl) - 1)
                if bool(rec["failed"][env_i]):
                    closed_failed[g] += 1
                p_slice, r_slice = pred_ctrl[:n_cmp], ref_ctrl[:n_cmp]
                gp.append(p_slice)
                gr.append(r_slice)
                per_ep_buckets[g][ep["name"]].append(
                    _trajectory_metrics(p_slice, r_slice, floating_base=True, num_joints=spec.num_joints)
                )
            closed_buckets[g].append(
                _trajectory_metrics(
                    np.concatenate(gp, axis=0),
                    np.concatenate(gr, axis=0),
                    floating_base=True,
                    num_joints=spec.num_joints,
                )
            )

    return {
        g: {
            "open": open_metrics[g],
            "closed": {
                **{k: float(np.mean([r[k] for r in closed_buckets[g]])) for k in closed_buckets[g][0]},
                "failed_episodes": closed_failed[g],
            },
            "per_episode": {
                ep_name: {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
                for ep_name, rows in per_ep_buckets[g].items()
            },
        }
        for g in group_order
    }


def _parameter_summary(
    spec: USDParameterSpec, calibrated: dict[str, np.ndarray], truth: dict[str, np.ndarray]
) -> dict[str, float]:
    th_cal = spec.normalize(calibrated)
    th_true = spec.normalize(truth)
    th_idl = spec.nominal_theta()
    return {
        "normalized_rmse_ideal": float(np.sqrt(np.mean((th_idl - th_true) ** 2))),
        "normalized_rmse_calibrated": float(np.sqrt(np.mean((th_cal - th_true) ** 2))),
        **{
            f"block_{b}_rmse": float(np.sqrt(np.mean((spec.block(th_cal, b) - spec.block(th_true, b)) ** 2)))
            for b in spec.blocks
        },
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# World-Model SysID Evaluation Report (`{report['system']}`)",
        "",
        f"- **Backend**: `{report['backend']}`",
        f"- **Target index**: `{report['target']}`",
        f"- **Calibrated USD**: `{report['calibrated_usd']}`",
        f"- **Held-out trajectories ({len(report['heldout_episodes'])})**: "
        + ", ".join(f"`{e}`" for e in report["heldout_episodes"]),
        f"- **Elapsed**: {report['elapsed_seconds']:.2f} s",
        "",
        "## Summary Metrics",
        "",
        "| Group | Open Joint Pos RMSE (deg) | Open Joint Vel RMSE (rad/s) | Closed Joint Pos RMSE (deg) | Closed Joint Vel RMSE (rad/s) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    groups = report["groups"]
    for gname, vals in groups.items():
        op, cl = vals["open"], vals["closed"]
        lines.append(
            f"| `{gname}` | {op['joint_pos_deg']:.4f} | {op['joint_vel_rad_s']:.4f} "
            f"| {cl['joint_pos_deg']:.4f} | {cl['joint_vel_rad_s']:.4f} |"
        )

    if "ideal" in groups and "calibrated" in groups:
        op_red = (
            1.0 - groups["calibrated"]["open"]["joint_pos_deg"] / max(groups["ideal"]["open"]["joint_pos_deg"], 1e-12)
        ) * 100.0
        cl_red = (
            1.0
            - groups["calibrated"]["closed"]["joint_pos_deg"] / max(groups["ideal"]["closed"]["joint_pos_deg"], 1e-12)
        ) * 100.0
        lines.extend(
            [
                "",
                f"- **Open-loop joint position RMSE reduction vs Ideal**: **{op_red:.1f}%**",
                f"- **Closed-loop joint position RMSE reduction vs Ideal**: **{cl_red:.1f}%**",
            ]
        )

    lines.extend(["", "## Per-Trajectory Closed-Loop Joint Position RMSE (deg)", ""])
    header = "| Trajectory | " + " | ".join(f"`{g}`" for g in groups) + " |"
    sep = "| --- | " + " | ".join("---:" for _ in groups) + " |"
    lines.extend([header, sep])
    for ep_name in report["heldout_episodes"]:
        row = [f"`{ep_name}`"] + [f"{groups[g]['per_episode'][ep_name]['joint_pos_deg']:.4f}" for g in groups]
        lines.append("| " + " | ".join(row) + " |")

    if report.get("parameter_errors"):
        pe = report["parameter_errors"]
        lines.extend(
            [
                "",
                "## Parameter Error vs Ground Truth USD (Normalized `[-1, 1]`)",
                "",
                f"- Ideal normalized RMSE: `{pe['normalized_rmse_ideal']:.4f}`",
                f"- Calibrated normalized RMSE: `{pe['normalized_rmse_calibrated']:.4f}`",
                "",
                "| Parameter Block | Normalized RMSE |",
                "| --- | ---: |",
            ]
        )
        for k, v in pe.items():
            if k.startswith("block_"):
                lines.append(f"| `{k.removeprefix('block_').removesuffix('_rmse')}` | {v:.4f} |")

    return "\n".join(lines) + "\n"


def evaluate_usd(
    sim_cfg_path: str | Path,
    *,
    calibrated_usd: str | Path,
    target: int = 0,
    backend: str = "isaaclab",
    model_dir: str | Path | None = None,
    output_md: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    truth_usd: str | Path | None = None,
    device: str | None = None,
    policy: Path | None = None,
    mjcf: Path | None = None,
    motions: Path | None = None,
    rotations: int | None = None,
    open_window_control_steps: int | None = None,
    open_score_control_steps: int | None = None,
    heldout_count: int | None = None,
    max_control_steps: int | None = None,
) -> dict[str, Any]:
    """Evaluate a calibrated USD on the held-out trajectories and write a Markdown report."""
    started = time.perf_counter()
    paths = case_paths(sim_cfg_path)
    sim_cfg = load_yaml(paths["sim_cfg"])
    spec = USDParameterSpec.load(paths["ideal_json"])
    name = str(sim_cfg["system"]["name"])
    floating_base = bool(sim_cfg["system"]["floating_base"])
    eval_cfg = dict(sim_cfg["evaluation"])
    if rotations is not None:
        eval_cfg["rotations"] = int(rotations)
    if open_window_control_steps is not None:
        eval_cfg["open_window_control_steps"] = int(open_window_control_steps)
    if open_score_control_steps is not None:
        eval_cfg["open_score_control_steps"] = int(open_score_control_steps)
    if heldout_count is not None:
        eval_cfg["heldout_count"] = int(heldout_count)
    run_device = str(device or eval_cfg["device"])
    preload_limit_bytes = int(float(eval_cfg["preload_limit_gb"]) * 1024**3)

    cal_usd_path = Path(calibrated_usd).expanduser().resolve()
    groups: dict[str, dict[str, np.ndarray]] = {
        "ideal": read_usd_physical(paths["ideal_usd"], spec),
        "calibrated": read_usd_physical(cal_usd_path, spec),
    }
    truth_path = Path(truth_usd).resolve() if truth_usd else (paths["real_cfgs"] / f"{name}_{target}.usd")
    if truth_path.is_file():
        groups["truth"] = read_usd_physical(truth_path, spec)

    target_dir = Path(dataset_dir).resolve() if dataset_dir else (paths["sysid_dataset"] / f"r{target}")
    corpus = TrajectoryCorpus(
        target_dir, include_heldout=True, load_theta=False, preload_limit_bytes=preload_limit_bytes
    )
    episodes = _control_grid_episodes(corpus, heldout_count=int(eval_cfg["heldout_count"]))

    if backend == "nerd":
        if model_dir is None:
            raise ValueError("--backend nerd requires --model pointing to models/<name>/")
        group_metrics = _evaluate_nerd(
            episodes=episodes,
            groups=groups,
            spec=spec,
            model_dir=Path(model_dir).resolve(),
            sim_cfg=sim_cfg,
            cfg_dir=paths["sim_cfg"].parent,
            eval_cfg=eval_cfg,
            floating_base=floating_base,
            device=run_device,
            policy=policy,
            mjcf=mjcf,
            motions=motions,
            max_control_steps=max_control_steps,
        )
    elif backend == "isaaclab":
        ctrl_type = str(sim_cfg["controller"]["type"])
        if ctrl_type == "multisine_pd":
            group_metrics = _evaluate_isaaclab_multisine(
                episodes=episodes,
                groups=groups,
                base_usd=paths["ideal_usd"],
                sim_cfg=sim_cfg,
                spec=spec,
                eval_cfg=eval_cfg,
                device=run_device,
            )
        elif ctrl_type == "tracking_policy":
            group_metrics = _evaluate_isaaclab_tracking(
                episodes=episodes,
                groups=groups,
                base_usd=paths["ideal_usd"],
                sim_cfg=sim_cfg,
                cfg_dir=paths["sim_cfg"].parent,
                spec=spec,
                eval_cfg=eval_cfg,
                device=run_device,
                policy=policy,
                mjcf=mjcf,
                motions=motions,
                max_control_steps=max_control_steps,
            )
        else:
            raise ValueError(f"Unsupported controller.type: {ctrl_type}")
    else:
        raise ValueError(f"Unsupported backend: {backend} (expected 'isaaclab' or 'nerd')")

    out_md_path = Path(output_md).resolve() if output_md else cal_usd_path.with_suffix(".md")
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "system": name,
        "backend": backend,
        "target": target,
        "calibrated_usd": str(cal_usd_path),
        "ideal_usd": str(paths["ideal_usd"]),
        "truth_usd": str(truth_path) if "truth" in groups else None,
        "heldout_episodes": [ep["name"] for ep in episodes],
        "groups": group_metrics,
        "parameter_errors": _parameter_summary(spec, groups["calibrated"], groups["truth"])
        if "truth" in groups
        else None,
        "elapsed_seconds": time.perf_counter() - started,
    }
    out_md_path.write_text(_render_markdown(report), encoding="utf-8")
    write_json(out_md_path.with_suffix(".json"), report)
    return report


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to cfgs/sim_cfgs.yaml")
    parser.add_argument("--usd", type=Path, required=True, help="Calibrated USD path (outputs/<name>.usd)")
    parser.add_argument("--target", type=int, default=0, help="Target index in datasets/sysid/r<target>/")
    parser.add_argument(
        "--backend",
        choices=("isaaclab", "nerd"),
        default="isaaclab",
        help="Evaluation simulator backend: isaaclab (Newton physics) or nerd (FlashNeRD world model)",
    )
    parser.add_argument("--model", type=Path, help="Model directory under models/<name>/ (required for --backend nerd)")
    parser.add_argument("--output", type=Path, help="Output Markdown report path (default: <usd_stem>.md)")
    parser.add_argument("--dataset", type=Path, help="Optional override path to SysID target dataset directory")
    parser.add_argument("--truth-usd", type=Path, help="Optional override path to ground-truth USD")
    parser.add_argument("--device", type=str, help="Override execution device (e.g., cuda:0)")
    parser.add_argument("--policy", type=Path, help="Pretrained policy checkpoint (for tracking_policy)")
    parser.add_argument("--mjcf", type=Path, help="Kinematics MJCF path (for tracking_policy)")
    parser.add_argument("--motions", type=Path, help="Reference motions directory (for tracking_policy)")
    parser.add_argument("--rotations", type=int, help="Override closed-loop evaluation rotations")
    parser.add_argument(
        "--open-window-control-steps", type=int, help="Override open-loop window length [control steps]"
    )
    parser.add_argument(
        "--open-score-control-steps", type=int, help="Override open-loop scored horizon [control steps]"
    )
    parser.add_argument("--heldout-count", type=int, help="Override held-out trajectory count")
    parser.add_argument("--max-control-steps", type=int, help="Optional cap on closed-loop control steps")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    report = evaluate_usd(
        args.config,
        calibrated_usd=args.usd,
        target=args.target,
        backend=args.backend,
        model_dir=args.model,
        output_md=args.output,
        dataset_dir=args.dataset,
        truth_usd=args.truth_usd,
        device=args.device,
        policy=args.policy,
        mjcf=args.mjcf,
        motions=args.motions,
        rotations=args.rotations,
        open_window_control_steps=args.open_window_control_steps,
        open_score_control_steps=args.open_score_control_steps,
        heldout_count=args.heldout_count,
        max_control_steps=args.max_control_steps,
    )
    print(
        json.dumps(
            {"output_md": str(args.output or args.usd.with_suffix(".md")), "groups": report["groups"]}, indent=2
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
