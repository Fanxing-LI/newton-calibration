# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Load Isaac Lab / Torch only inside collection routines.

"""Step 2: Generate WM training and SysID target datasets using Isaac Lab + Newton.

Reads physical parameters directly from the generated USDs under
``cfgs/robot/rand_cfgs/`` (for WM training) and ``cfgs/robot/real_cfgs/``
(for SysID targets) and saves contiguous shards under ``datasets/wm/`` and
``datasets/sysid/r<i>/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from newton_calibration.world_model import USDParameterSpec, compute_loss_stride, read_usd_physical

from .common import case_paths, load_yaml, read_usd_theta_table, write_json, write_shard
from .sim_isaaclab import (
    MultisineIsaacLabSession,
    apply_tracking_physical,
    make_multisine_commands,
    play_tracking_fine,
    resolve_controller_paths,
    tracking_policy_session,
)


def _pack_episodes(
    episode_states: list[np.ndarray],
    episode_actions: list[np.ndarray],
    episode_meta: list[tuple[int, int, bool]],
    *,
    record_stride: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Concatenate variable-length episodes into contiguous ``(states, actions, index)`` arrays.

    ``episode_states[i]`` has fine shape ``(T_fine + 1, S)`` and is subsampled by
    ``record_stride`` (``record_dt / physics_dt``); ``episode_actions[i]`` retains
    all ``T_fine`` fine-step held actions ``(T_fine, A)``.
    """
    sampled_states = [s[::record_stride].astype(np.float32) for s in episode_states]
    fine_actions = [a.astype(np.float32) for a in episode_actions]
    states_cat = np.concatenate(sampled_states, axis=0)
    actions_cat = np.concatenate(fine_actions, axis=0)
    index = np.zeros((len(episode_meta), 7), dtype=np.int64)
    s_cur, a_cur = 0, 0
    for row_i, (s_arr, a_arr, (cfg_id, ep_id, failed)) in enumerate(
        zip(sampled_states, fine_actions, episode_meta, strict=True)
    ):
        ns, na = len(s_arr), len(a_arr)
        index[row_i] = (cfg_id, ep_id, s_cur, ns, a_cur, na, int(failed))
        s_cur += ns
        a_cur += na
    return states_cat, actions_cat, index


def _collect_multisine_corpus(
    *,
    usd_path: Path,
    sim_cfg: dict[str, Any],
    spec: USDParameterSpec,
    phys_table: dict[str, np.ndarray],
    config_indices: list[int],
    episodes_per_config: int,
    sim_section: dict[str, Any],
    out_dir: Path,
    heldout_count: int = 0,
    configs_npz: Path | None = None,
    device_override: str | None = None,
    duration_override: float | None = None,
    num_envs_override: int | None = None,
    physics_dt_override: float | None = None,
    control_dt_override: float | None = None,
    record_dt_override: float | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    physics_dt = float(sim_section["physics_dt"] if physics_dt_override is None else physics_dt_override)
    control_dt = float(sim_section["control_dt"] if control_dt_override is None else control_dt_override)
    record_dt = float(sim_section["record_dt"] if record_dt_override is None else record_dt_override)
    control_stride = compute_loss_stride(physics_dt, control_dt)
    record_stride = compute_loss_stride(physics_dt, record_dt)
    duration_s = float(sim_section["duration_s"] if duration_override is None else duration_override)
    controls = round(duration_s / control_dt)
    device = str(device_override or sim_section["device"])
    seed = int(sim_section["seed"] if seed_override is None else seed_override)

    ac = sim_cfg["actuators"]
    home = np.array([float(ac["home_joint_pos"][j]) for j in spec.joints], dtype=np.float32)
    lower = np.asarray(ac["joint_lower"], dtype=np.float32)
    upper = np.asarray(ac["joint_upper"], dtype=np.float32)
    jobs = [(cfg_id, ep_id) for cfg_id in config_indices for ep_id in range(episodes_per_config)]
    # Give every (config, episode) pair a distinct multisine trajectory so the WM covers the full state space.
    cmd_stride = max(episodes_per_config, 1)
    max_envs = int(num_envs_override or sim_section["num_envs"])
    env_count = min(max_envs, len(jobs))

    started = time.perf_counter()
    session = MultisineIsaacLabSession(
        usd_path,
        sim_cfg,
        spec,
        num_envs=env_count,
        physics_dt=physics_dt,
        control_dt=control_dt,
        device=device,
    )
    ep_states: list[np.ndarray] = []
    ep_actions: list[np.ndarray] = []
    ep_meta: list[tuple[int, int, bool]] = []
    ep_names: list[str] = []
    try:
        for offset in range(0, len(jobs), env_count):
            batch_jobs = jobs[offset : offset + env_count]
            size = len(batch_jobs)
            batch_cmds = [
                make_multisine_commands(
                    controls,
                    control_dt=control_dt,
                    home=home,
                    lower=lower,
                    upper=upper,
                    ctrl_cfg=sim_cfg["controller"],
                    seed=seed + cfg_id * cmd_stride + ep_id,
                )
                for cfg_id, ep_id in batch_jobs
            ]
            padded_cfg = [batch_jobs[i][0] if i < size else batch_jobs[0][0] for i in range(env_count)]
            batch_phys = {k: np.stack([phys_table[k][idx] for idx in padded_cfg], axis=0) for k in phys_table}
            session.apply_physical(batch_phys)
            s0 = session.set_state(None)

            fine_s = np.empty((controls * control_stride + 1, size, s0.shape[1]), dtype=np.float32)
            ctrl_a = np.empty((controls, size, spec.num_joints), dtype=np.float32)
            fine_s[0] = s0[:size]
            failed_any = np.zeros(size, dtype=bool)
            for step in range(controls):
                act = np.stack(
                    [batch_cmds[i][step] if i < size else batch_cmds[0][step] for i in range(env_count)],
                    axis=0,
                )
                step_fine, step_failed = session.step_control(act)
                lo, hi = step * control_stride, (step + 1) * control_stride
                fine_s[lo + 1 : hi + 1] = step_fine[:, :size]
                ctrl_a[step] = act[:size]
                failed_any |= step_failed[:size]

            for i, (cfg_id, ep_id) in enumerate(batch_jobs):
                ep_states.append(fine_s[:, i].copy())
                ep_actions.append(ctrl_a[:, i].copy())
                ep_meta.append((cfg_id, ep_id, bool(failed_any[i])))
                ep_names.append(f"c{cfg_id:04d}_e{ep_id:03d}")
    finally:
        session.close()

    states_cat, actions_cat, index = _pack_episodes(ep_states, ep_actions, ep_meta, record_stride=record_stride)
    heldout_eps = list(range(episodes_per_config - heldout_count, episodes_per_config)) if heldout_count > 0 else []
    meta = {
        "system": sim_cfg["system"]["name"],
        "floating_base": bool(sim_cfg["system"]["floating_base"]),
        "physics_dt": physics_dt,
        "control_dt": control_dt,
        "record_dt": record_dt,
        "action_dt": control_dt,
        "state_dim": int(states_cat.shape[1]),
        "action_dim": int(actions_cat.shape[1]),
        "num_episodes": len(index),
        "failed_episodes": int(index[:, 6].sum()),
        "heldout_episodes": heldout_eps,
        "episode_names": ep_names,
        "elapsed_seconds": time.perf_counter() - started,
    }
    write_shard(out_dir, states=states_cat, actions=actions_cat, index=index, metadata=meta, configs_npz=configs_npz)
    return meta


def _collect_tracking_shard(
    *,
    usd_path: Path,
    sim_cfg: dict[str, Any],
    cfg_dir: Path,
    spec: USDParameterSpec,
    phys_batch: dict[str, np.ndarray] | None,
    config_of_env: np.ndarray,
    offset: int,
    sim_section: dict[str, Any],
    out_dir: Path,
    heldout_clips: list[str],
    configs_npz: Path | None = None,
    device_override: str | None = None,
    policy: Path | None = None,
    mjcf: Path | None = None,
    motions: Path | None = None,
    max_control_steps: int | None = None,
    physics_dt_override: float | None = None,
    control_dt_override: float | None = None,
    record_dt_override: float | None = None,
    seed_override: int | None = None,
    log_every_override: int | None = None,
) -> dict[str, Any]:
    import shutil

    physics_dt = float(sim_section["physics_dt"] if physics_dt_override is None else physics_dt_override)
    control_dt = float(sim_section["control_dt"] if control_dt_override is None else control_dt_override)
    record_dt = float(sim_section["record_dt"] if record_dt_override is None else record_dt_override)
    record_stride = compute_loss_stride(physics_dt, record_dt)
    device = str(device_override or sim_section["device"])
    seed = int(sim_section["seed"] if seed_override is None else seed_override)
    log_every = int(sim_section["log_every"] if log_every_override is None else log_every_override)
    clip_tail_steps = int(sim_cfg["controller"]["clip_tail_steps"])
    policy_path, mjcf_path, motions_dir = resolve_controller_paths(
        sim_cfg, cfg_dir, policy=policy, mjcf=mjcf, motions=motions
    )

    with tracking_policy_session(
        usd_path,
        sim_cfg,
        num_envs=len(config_of_env),
        physics_dt=physics_dt,
        control_dt=control_dt,
        seed=seed,
        device=device,
        policy_checkpoint=policy_path,
        mjcf_path=mjcf_path,
        motions_dir=motions_dir,
        armature_from_usd=(phys_batch is None),
    ) as (env, native, pi):
        if phys_batch is not None:
            apply_tracking_physical(native, spec, phys_batch)
        else:
            # Target USD already carries mass/CoM/inertia/armature/friction/damping; set joint offsets only.
            import torch

            robot = native.scene["robot"]
            joint_ids = torch.as_tensor(
                [robot.joint_names.index(j) for j in spec.joints], dtype=torch.long, device=native.device
            )
            target_phys = read_usd_physical(usd_path, spec)
            command = native.command_manager.get_term("motion")
            xi_offsets = command.xi[:, 1 : 1 + len(robot.joint_names)].clone()
            xi_offsets[:, joint_ids] = torch.as_tensor(
                target_phys["offset"], dtype=torch.float32, device=native.device
            ).expand(len(config_of_env), -1)
            command.xi[:, 1 : 1 + len(robot.joint_names)] = xi_offsets

        rec = play_tracking_fine(
            env,
            native,
            pi,
            offset=offset,
            physics_dt=physics_dt,
            control_dt=control_dt,
            max_control_steps=max_control_steps,
            record_stride=record_stride,
            clip_tail_steps=clip_tail_steps,
            log_every=log_every,
        )

    # Stream episodes directly into final .npy files without duplicating full arrays in RAM.
    obs_per_ctrl = int(rec["obs_per_ctrl"])
    n_eps = len(config_of_env)
    s_dim = int(rec["states"].shape[2])
    a_dim = int(rec["actions"].shape[2])
    ep_ctrl_lens = [int(rec["length"][e]) for e in range(n_eps)]
    ep_state_lens = [cl * obs_per_ctrl + 1 for cl in ep_ctrl_lens]
    total_states = sum(ep_state_lens)
    total_actions = sum(ep_ctrl_lens)

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    states_mm = np.lib.format.open_memmap(
        target / "states.npy", mode="w+", dtype=np.float32, shape=(total_states, s_dim)
    )
    actions_mm = np.lib.format.open_memmap(
        target / "actions.npy", mode="w+", dtype=np.float32, shape=(total_actions, a_dim)
    )
    index = np.zeros((n_eps, 7), dtype=np.int64)
    ep_names: list[str] = []
    s_cur, a_cur = 0, 0
    for e in range(n_eps):
        ns = ep_state_lens[e]
        na = ep_ctrl_lens[e]
        clip_idx = int(rec["clips"][e])
        states_mm[s_cur : s_cur + ns] = rec["states"][:ns, e]
        actions_mm[a_cur : a_cur + na] = rec["actions"][:na, e]
        index[e] = (int(config_of_env[e]), clip_idx, s_cur, ns, a_cur, na, int(rec["failed"][e]))
        ep_names.append(str(rec["clip_names"][clip_idx]))
        s_cur += ns
        a_cur += na
    states_mm.flush()
    actions_mm.flush()
    del states_mm, actions_mm
    np.save(target / "index.npy", index)
    if configs_npz is not None:
        src = Path(configs_npz).resolve()
        dst = (target / "configs.npz").resolve()
        if src != dst:
            shutil.copy2(src, dst)

    heldout_set = set(heldout_clips)
    heldout_ids = [i for i, n in enumerate(rec["clip_names"]) if n in heldout_set]
    meta = {
        "system": sim_cfg["system"]["name"],
        "floating_base": bool(sim_cfg["system"]["floating_base"]),
        "physics_dt": physics_dt,
        "control_dt": control_dt,
        "record_dt": record_dt,
        "action_dt": control_dt,
        "state_dim": s_dim,
        "action_dim": a_dim,
        "num_episodes": len(index),
        "failed_episodes": int(index[:, 6].sum()),
        "heldout_episodes": heldout_ids,
        "episode_names": ep_names,
        "clip_names": list(rec["clip_names"]),
        "offset": int(offset),
        "elapsed_seconds": float(rec["seconds"]),
    }
    write_json(target / "metadata.json", meta)
    return meta


def generate_datasets(
    sim_cfg_path: str | Path,
    *,
    split: str = "all",
    targets: list[int] | None = None,
    offsets: list[int] | None = None,
    device: str | None = None,
    policy: Path | None = None,
    mjcf: Path | None = None,
    motions: Path | None = None,
    duration_s: float | None = None,
    max_control_steps: int | None = None,
    episodes_per_config: int | None = None,
    episodes_per_target: int | None = None,
    num_envs: int | None = None,
    physics_dt: float | None = None,
    control_dt: float | None = None,
    record_dt: float | None = None,
    seed: int | None = None,
    log_every: int | None = None,
) -> dict[str, Any]:
    """Run Isaac Lab + Newton simulations to generate WM and/or SysID datasets."""
    paths = case_paths(sim_cfg_path)
    sim_cfg = load_yaml(paths["sim_cfg"])
    spec = USDParameterSpec.load(paths["ideal_json"])
    name = str(sim_cfg["system"]["name"])
    ctrl_type = str(sim_cfg["controller"]["type"])
    summary: dict[str, Any] = {"system": name, "controller": ctrl_type}

    if split in ("wm", "all"):
        wm_sec = sim_cfg["wm_sim"]
        _, rand_phys, _ = read_usd_theta_table(paths["rand_cfgs"], spec, stem=name)
        n_cfg = len(rand_phys["mass"])
        ep_per_cfg = int(wm_sec["episodes_per_config"] if episodes_per_config is None else episodes_per_config)
        cfg_npz = paths["rand_cfgs"] / "configs.npz"
        if ctrl_type == "multisine_pd":
            summary["wm"] = _collect_multisine_corpus(
                usd_path=paths["ideal_usd"],
                sim_cfg=sim_cfg,
                spec=spec,
                phys_table=rand_phys,
                config_indices=list(range(n_cfg)),
                episodes_per_config=ep_per_cfg,
                sim_section=wm_sec,
                out_dir=paths["wm_dataset"] / "shard_0",
                configs_npz=cfg_npz,
                device_override=device,
                duration_override=duration_s,
                num_envs_override=num_envs,
                physics_dt_override=physics_dt,
                control_dt_override=control_dt,
                record_dt_override=record_dt,
                seed_override=seed,
            )
        elif ctrl_type == "tracking_policy":
            selected_offsets = list(range(ep_per_cfg)) if offsets is None else [int(o) for o in offsets]
            shards = []
            for offset in selected_offsets:
                shards.append(
                    _collect_tracking_shard(
                        usd_path=paths["ideal_usd"],
                        sim_cfg=sim_cfg,
                        cfg_dir=paths["sim_cfg"].parent,
                        spec=spec,
                        phys_batch=rand_phys,
                        config_of_env=np.arange(n_cfg, dtype=np.int64),
                        offset=offset,
                        sim_section=wm_sec,
                        out_dir=paths["wm_dataset"] / f"shard_{offset}",
                        heldout_clips=[],
                        configs_npz=cfg_npz,
                        device_override=device,
                        policy=policy,
                        mjcf=mjcf,
                        motions=motions,
                        max_control_steps=max_control_steps,
                        physics_dt_override=physics_dt,
                        control_dt_override=control_dt,
                        record_dt_override=record_dt,
                        seed_override=seed,
                        log_every_override=log_every,
                    )
                )
            summary["wm"] = shards
        else:
            raise ValueError(f"Unsupported controller.type: {ctrl_type}")

    if split in ("sysid", "all"):
        sys_sec = sim_cfg["sysid_sim"]
        _, real_phys, real_usds = read_usd_theta_table(paths["real_cfgs"], spec, stem=name)
        selected = list(range(len(real_usds))) if targets is None else [int(t) for t in targets]
        ep_per_target = int(sys_sec["episodes_per_target"] if episodes_per_target is None else episodes_per_target)
        heldout_count = int(sys_sec["heldout_count"])
        target_results = {}
        for tid in selected:
            usd_i = real_usds[tid]
            out_i = paths["sysid_dataset"] / f"r{tid}"
            if ctrl_type == "multisine_pd":
                single_phys = {k: v[tid : tid + 1] for k, v in real_phys.items()}
                target_results[str(tid)] = _collect_multisine_corpus(
                    usd_path=usd_i,
                    sim_cfg=sim_cfg,
                    spec=spec,
                    phys_table=single_phys,
                    config_indices=[0],
                    episodes_per_config=ep_per_target,
                    sim_section=sys_sec,
                    out_dir=out_i,
                    heldout_count=heldout_count,
                    device_override=device,
                    duration_override=duration_s,
                    num_envs_override=num_envs,
                    physics_dt_override=physics_dt,
                    control_dt_override=control_dt,
                    record_dt_override=record_dt,
                    seed_override=seed,
                )
            elif ctrl_type == "tracking_policy":
                target_results[str(tid)] = _collect_tracking_shard(
                    usd_path=usd_i,
                    sim_cfg=sim_cfg,
                    cfg_dir=paths["sim_cfg"].parent,
                    spec=spec,
                    phys_batch=None,
                    config_of_env=np.full(ep_per_target, tid, dtype=np.int64),
                    offset=0,
                    sim_section=sys_sec,
                    out_dir=out_i,
                    heldout_clips=list(sim_cfg["controller"].get("heldout_clips", [])),
                    device_override=device,
                    policy=policy,
                    mjcf=mjcf,
                    motions=motions,
                    max_control_steps=max_control_steps,
                    physics_dt_override=physics_dt,
                    control_dt_override=control_dt,
                    record_dt_override=record_dt,
                    seed_override=seed,
                    log_every_override=log_every,
                )
        summary["sysid"] = target_results
    return summary


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to cfgs/sim_cfgs.yaml")
    parser.add_argument("--split", choices=("wm", "sysid", "all"), default="all")
    parser.add_argument("--targets", type=int, nargs="+", help="Subset of real_cfgs target indices")
    parser.add_argument("--offsets", type=int, nargs="+", help="Subset of tracking_policy WM shard offsets")
    parser.add_argument("--device", type=str, help="Override CUDA device (e.g., cuda:0)")
    parser.add_argument("--policy", type=Path, help="Pretrained policy checkpoint (for tracking_policy)")
    parser.add_argument("--mjcf", type=Path, help="Kinematics MJCF path (for tracking_policy)")
    parser.add_argument("--motions", type=Path, help="Reference motions directory (for tracking_policy)")
    parser.add_argument("--duration-s", type=float, help="Override episode duration [s] (for multisine_pd)")
    parser.add_argument("--max-control-steps", type=int, help="Optional control-step cap (for tracking_policy)")
    parser.add_argument("--episodes-per-config", type=int, help="Override WM episodes per config")
    parser.add_argument("--episodes-per-target", type=int, help="Override SysID episodes per target")
    parser.add_argument("--num-envs", type=int, help="Override vectorized simulation environment count")
    parser.add_argument("--physics-dt", type=float, help="Override physics integration step [s]")
    parser.add_argument("--control-dt", type=float, help="Override control interval [s]")
    parser.add_argument("--record-dt", type=float, help="Override recorded state sampling interval [s]")
    parser.add_argument("--seed", type=int, help="Override simulation/controller seed")
    parser.add_argument("--log-every", type=int, help="Override progress logging interval in control steps")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    result = generate_datasets(
        args.config,
        split=args.split,
        targets=args.targets,
        offsets=args.offsets,
        device=args.device,
        policy=args.policy,
        mjcf=args.mjcf,
        motions=args.motions,
        duration_s=args.duration_s,
        max_control_steps=args.max_control_steps,
        episodes_per_config=args.episodes_per_config,
        episodes_per_target=args.episodes_per_target,
        num_envs=args.num_envs,
        physics_dt=args.physics_dt,
        control_dt=args.control_dt,
        record_dt=args.record_dt,
        seed=args.seed,
        log_every=args.log_every,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
