# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Load Isaac Lab / Torch only when physics simulation is requested.

"""Generic Isaac Lab + Newton backend driver for both fixed-base and floating-base systems.

Supports two controller families driven purely by ``sim_cfgs.yaml``:
  1. ``multisine_pd``: deterministic multisine joint targets with Isaac Lab implicit PD
     (for fixed-base manipulators like Franka or any articulated arm).
  2. ``tracking_policy``: pretrained proprioceptive tracking policy + reference motion library
     (for floating-base humanoids like G1).
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from newton_calibration.world_model import USDParameterSpec, collect_world_model_data, compute_loss_stride


def make_multisine_commands(
    controls: int,
    *,
    control_dt: float,
    home: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    ctrl_cfg: Mapping[str, Any],
    seed: int,
) -> np.ndarray:
    """Generate smooth, bounded multisine joint target trajectories ``(controls, NJ)``."""
    nj = len(home)
    rng = np.random.default_rng(seed)
    t = np.arange(controls, dtype=np.float64) * control_dt
    harmonics = int(ctrl_cfg["harmonics"])
    f_lo, f_hi = map(float, ctrl_cfg["freq_range_hz"])
    amp_lo, amp_hi = map(float, ctrl_cfg["amp_scale_range"])
    phases = rng.uniform(-np.pi, np.pi, size=(nj, harmonics))
    freqs = rng.uniform(f_lo, f_hi, size=(nj, harmonics))
    wave = np.sin(2.0 * np.pi * t[:, None, None] * freqs + phases)
    wave = (wave - wave[:1]).mean(axis=-1)
    envelope = 1.0 - np.exp(-t[:, None] / float(ctrl_cfg["ramp_tau_s"]))
    margin = np.minimum(home - lower, upper - home)
    amp = np.minimum(float(ctrl_cfg["amp_limit_rad"]), float(ctrl_cfg["margin_frac"]) * margin) * rng.uniform(
        amp_lo, amp_hi, size=nj
    )
    commands = home + amp * envelope * wave
    safety = float(ctrl_cfg["safety_margin_rad"])
    if np.any(commands <= lower + safety) or np.any(commands >= upper - safety):
        raise ValueError("Generated multisine target exceeds safety_margin_rad")
    return commands.astype(np.float32)


def _apply_batched_physical(
    robot,
    phys: Mapping[str, np.ndarray],
    body_ids: list[int],
    joint_ids: list[int],
    env_ids,
) -> None:
    """Write batched physical parameters (mass, CoM, inertia, armature, friction, damping) into Isaac Lab."""
    import torch

    device = robot.device
    n = len(env_ids)
    eids = torch.as_tensor(env_ids, dtype=torch.long, device=device)
    bids = torch.as_tensor(body_ids, dtype=torch.long, device=device)
    jids = torch.as_tensor(joint_ids, dtype=torch.long, device=device)

    def f32(arr):
        return torch.as_tensor(np.asarray(arr), dtype=torch.float32, device=device)

    robot.set_masses_index(masses=f32(phys["mass"]).reshape(n, -1), body_ids=bids, env_ids=eids)
    robot.set_coms_index(coms=f32(phys["com"]).reshape(n, -1, 3), body_ids=bids, env_ids=eids)
    robot.set_inertias_index(inertias=f32(phys["inertia"]).reshape(n, -1, 9), body_ids=bids, env_ids=eids)

    # Full-joint tensors preserve nominal values on any non-identified (e.g. finger) joints.
    arm_full = robot.data.joint_armature.torch[eids].clone()
    fri_full = robot.data.joint_friction_coeff.torch[eids].clone()
    dmp_full = robot.data.joint_viscous_friction_coeff.torch[eids].clone()
    arm_full[:, jids] = f32(phys["armature"]).reshape(n, -1)
    fri_full[:, jids] = f32(phys["friction"]).reshape(n, -1)
    dmp_full[:, jids] = f32(phys["damping"]).reshape(n, -1)
    robot.write_joint_armature_to_sim_index(armature=arm_full, env_ids=eids)
    robot.write_joint_friction_coefficient_to_sim_index(joint_friction_coeff=fri_full, env_ids=eids)
    robot.write_joint_viscous_friction_coefficient_to_sim_index(joint_viscous_friction_coeff=dmp_full, env_ids=eids)


class MultisineIsaacLabSession:
    """Isaac Lab + Newton batched simulation session for fixed-base PD robots (e.g., Franka)."""

    def __init__(
        self,
        usd_path: str | Path,
        sim_cfg: Mapping[str, Any],
        spec: USDParameterSpec,
        *,
        num_envs: int,
        physics_dt: float,
        control_dt: float,
        device: str,
    ) -> None:
        import isaaclab.sim as sim_utils
        import torch
        from isaaclab.actuators import ImplicitActuatorCfg
        from isaaclab.assets import ArticulationCfg
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.utils import configclass
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
        from isaaclab_newton.sim.schemas import NewtonArticulationCfg
        from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg

        self.spec = spec
        self.num_envs = int(num_envs)
        self.physics_dt = float(physics_dt)
        self.control_dt = float(control_dt)
        self.control_stride = compute_loss_stride(self.physics_dt, self.control_dt)
        self.device = str(device)
        self.torch_device = torch.device(self.device)

        sc = sim_cfg["solver"]
        ac = sim_cfg["actuators"]
        init_q = dict(ac["home_joint_pos"])
        fixed_joints = dict(ac.get("fixed_joints", {}))
        init_q.update(fixed_joints)

        actuators: dict[str, Any] = {
            "active_joints": ImplicitActuatorCfg(
                joint_names_expr=list(spec.joints),
                joint_effort_limit=dict(ac["effort"]),
                stiffness=float(ac["stiffness"]),
                damping=float(ac["damping"]),
                armature=None,
            )
        }
        if fixed_joints:
            actuators["fixed_joints"] = ImplicitActuatorCfg(
                joint_names_expr=list(fixed_joints.keys()),
                joint_effort_limit=float(ac["fixed_joint_effort"]),
                stiffness=float(ac["fixed_joint_stiffness"]),
                damping=float(ac["fixed_joint_damping"]),
            )

        self.sim_ctx = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(
                dt=self.physics_dt,
                device=self.device,
                physics=NewtonCfg(
                    solver_cfg=MJWarpSolverCfg(
                        njmax=int(sc["njmax"]),
                        nconmax=int(sc["nconmax"]),
                        cone=str(sc["cone"]),
                        integrator=str(sc["integrator"]),
                        use_mujoco_contacts=bool(sc["use_mujoco_contacts"]),
                    ),
                    num_substeps=int(sc["num_substeps"]),
                    use_cuda_graph=bool(sc["use_cuda_graph"]),
                ),
            )
        )

        @configclass
        class _SceneCfg(InteractiveSceneCfg):
            robot = ArticulationCfg(
                prim_path="{ENV_REGEX_NS}/Robot",
                spawn=sim_utils.UsdFileCfg(
                    usd_path=str(Path(usd_path).resolve()),
                    activate_contact_sensors=False,
                    rigid_props=PhysxRigidBodyCfg(
                        disable_gravity=False,
                        linear_damping=float(sc["rigid_linear_damping"]),
                        angular_damping=float(sc["rigid_angular_damping"]),
                    ),
                    articulation_props=NewtonArticulationCfg(self_collision_enabled=bool(sc["self_collision_enabled"])),
                ),
                init_state=ArticulationCfg.InitialStateCfg(joint_pos=init_q, joint_vel={".*": 0.0}),
                actuators=actuators,
            )

        self.scene = InteractiveScene(_SceneCfg(num_envs=self.num_envs, env_spacing=float(sc["env_spacing"])))
        self.sim_ctx.reset()
        self.robot = self.scene["robot"]
        self.body_ids = [self.robot.body_names.index(b) for b in spec.bodies]
        self.joint_ids = [self.robot.joint_names.index(j) for j in spec.joints]
        self.joint_ids_t = torch.as_tensor(self.joint_ids, dtype=torch.long, device=self.torch_device)
        self.fixed_joint_ids = [self.robot.joint_names.index(j) for j in fixed_joints]
        self.fixed_joint_vals = torch.as_tensor(
            [float(fixed_joints[j]) for j in fixed_joints], dtype=torch.float32, device=self.torch_device
        )
        self.home_q = torch.as_tensor(
            [float(ac["home_joint_pos"][j]) for j in spec.joints], dtype=torch.float32, device=self.torch_device
        )
        self.lower = torch.as_tensor(ac["joint_lower"], dtype=torch.float32, device=self.torch_device)
        self.upper = torch.as_tensor(ac["joint_upper"], dtype=torch.float32, device=self.torch_device)
        self.limit_tol = float(sc.get("joint_limit_tolerance_rad", 0.1))
        self.offset = torch.zeros((self.num_envs, spec.num_joints), dtype=torch.float32, device=self.torch_device)
        self.env_ids_all = torch.arange(self.num_envs, dtype=torch.long, device=self.torch_device)

    def apply_physical(self, phys: Mapping[str, np.ndarray]) -> None:
        import torch

        _apply_batched_physical(self.robot, phys, self.body_ids, self.joint_ids, self.env_ids_all)
        self.offset.copy_(torch.as_tensor(phys["offset"], dtype=torch.float32, device=self.torch_device))
        # Step once to flush model-change flags into the solver, then callers reset cleanly.
        self.set_state(None)
        self._apply_target(self.home_q.expand(self.num_envs, -1))
        self.scene.write_data_to_sim()
        self.sim_ctx.step(render=False)
        self.scene.update(dt=self.physics_dt)

    def set_state(self, encoder_states: np.ndarray | None = None) -> np.ndarray:
        import torch

        nj = self.spec.num_joints
        q_full = self.robot.data.default_joint_pos.torch.clone()
        dq_full = torch.zeros_like(q_full)
        if encoder_states is None:
            q_enc = self.home_q.expand(self.num_envs, nj)
            dq = torch.zeros((self.num_envs, nj), dtype=torch.float32, device=self.torch_device)
        else:
            st = torch.as_tensor(encoder_states, dtype=torch.float32, device=self.torch_device)
            q_enc, dq = st[:, :nj], st[:, nj:]
        q_full[:, self.joint_ids_t] = q_enc + self.offset
        dq_full[:, self.joint_ids_t] = dq
        if self.fixed_joint_ids:
            fids = torch.as_tensor(self.fixed_joint_ids, dtype=torch.long, device=self.torch_device)
            q_full[:, fids] = self.fixed_joint_vals
        self.robot.write_joint_state_to_sim_index(position=q_full, velocity=dq_full, env_ids=self.env_ids_all)
        self._apply_target(q_enc)
        self.scene.write_data_to_sim()
        return self.get_state()

    def _apply_target(self, q_enc_target) -> None:
        target_full = self.robot.data.default_joint_pos.torch.clone()
        target_full[:, self.joint_ids_t] = q_enc_target + self.offset
        if self.fixed_joint_ids:
            import torch

            fids = torch.as_tensor(self.fixed_joint_ids, dtype=torch.long, device=self.torch_device)
            target_full[:, fids] = self.fixed_joint_vals
        self.robot.actuators.target_command.set_position_index(value=target_full, env_ids=self.env_ids_all)

    def get_state(self) -> np.ndarray:
        import torch

        q_phys = self.robot.data.joint_pos.torch[:, self.joint_ids_t]
        dq = self.robot.data.joint_vel.torch[:, self.joint_ids_t]
        return torch.cat((q_phys - self.offset, dq), dim=-1).detach().cpu().numpy().astype(np.float32)

    def failed(self) -> np.ndarray:
        import torch

        q_phys = self.robot.data.joint_pos.torch[:, self.joint_ids_t]
        dq = self.robot.data.joint_vel.torch[:, self.joint_ids_t]
        bad = (
            ~torch.isfinite(q_phys).all(dim=-1)
            | ~torch.isfinite(dq).all(dim=-1)
            | (q_phys < self.lower - self.limit_tol).any(dim=-1)
            | (q_phys > self.upper + self.limit_tol).any(dim=-1)
        )
        return bad.detach().cpu().numpy().astype(bool)

    def step_control(self, actions_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hold ``actions_np (E, NJ)`` for ``control_stride`` physics steps; return ``(fine [K, E, S], failed [E])``."""
        import torch

        actions_t = torch.as_tensor(actions_np, dtype=torch.float32, device=self.torch_device)
        fine = np.empty((self.control_stride, self.num_envs, 2 * self.spec.num_joints), dtype=np.float32)
        failed = np.zeros(self.num_envs, dtype=bool)
        for k in range(self.control_stride):
            self._apply_target(actions_t)
            self.scene.write_data_to_sim()
            self.sim_ctx.step(render=False)
            self.scene.update(dt=self.physics_dt)
            fine[k] = self.get_state()
            failed |= self.failed()
        return fine, failed

    def close(self) -> None:
        import gc

        import torch

        self.sim_ctx.clear_instance()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@contextlib.contextmanager
def tracking_policy_session(
    usd_path: str | Path,
    sim_cfg: Mapping[str, Any],
    *,
    num_envs: int,
    physics_dt: float,
    control_dt: float,
    seed: int,
    device: str,
    policy_checkpoint: Path,
    mjcf_path: Path,
    motions_dir: Path,
    armature_from_usd: bool = True,
    configure_env: Callable[[Any], None] | None = None,
):
    """Launch Isaac Lab's built-in floating-base tracking environment with its frozen policy."""
    import argparse
    import gc

    import torch
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.utils import update_from_dict
    from isaaclab_rl.entrypoints.common import (
        add_common_play_args,
        apply_env_overrides,
        create_isaaclab_env,
        scoped_torch_backend_flags,
    )
    from isaaclab_rl.supermimic.networks import Policy
    from isaaclab_tasks.contrib.g1_tracking.g1_tracking_env_cfg import TransitionRecorderCfg
    from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

    stride = compute_loss_stride(physics_dt, control_dt)
    parser = argparse.ArgumentParser(conflict_handler="resolve")
    add_common_play_args(parser, agent_default="supermimic_cfg_entry_point", agent_help="Agent cfg")
    add_launcher_args(parser)
    launch_args, _ = setup_preset_cli(parser, ["--headless", "--device", str(device)])
    launch_args.num_envs = int(num_envs)

    checkpoint = torch.load(policy_checkpoint, map_location="cpu", weights_only=True)
    task = checkpoint["task"]
    env_cfg, _ = resolve_task_config(task, None, overrides=[])
    env_cfg.recorders.transition = TransitionRecorderCfg()
    update_from_dict(env_cfg, checkpoint["env_cfg"])
    apply_env_overrides(launch_args, env_cfg)
    env_cfg.scene.robot.spawn.usd_path = str(Path(usd_path).resolve())
    env_cfg.commands.motion.kinematics_path = str(Path(mjcf_path).resolve())
    env_cfg.commands.motion.motion_dir = str(Path(motions_dir).resolve())
    if armature_from_usd:
        env_cfg.scene.robot.actuators["joints"].armature = None
    env_cfg.seed = int(seed)
    env_cfg.decimation = stride
    env_cfg.sim.dt = float(physics_dt)
    env_cfg.sim.render_interval = stride
    env_cfg.sim.physics.num_substeps = int(sim_cfg["solver"]["num_substeps"])
    if configure_env is not None:
        configure_env(env_cfg)
    env_cfg.play_mode()
    torch.manual_seed(int(seed))

    with (
        scoped_torch_backend_flags(
            cuda_matmul_allow_tf32=False, cudnn_allow_tf32=True, cudnn_deterministic=False, cudnn_benchmark=False
        ),
        launch_simulation(env_cfg, launch_args),
    ):
        env = create_isaaclab_env(task, env_cfg, launch_args, convert_marl_to_single_agent=False)
        try:
            native = env.unwrapped
            command = native.command_manager.get_term("motion")
            agent = checkpoint["agent_cfg"]
            dtype = torch.bfloat16 if agent["amp"] == "bf16" else None
            goal_mode = agent.get("actor_goal_mode", "task")
            goal_frames = (
                agent.get("actor_goal_frames", 10) if goal_mode == "reference" else env_cfg.commands.motion.goal_frames
            )
            goal_dim = (
                command.motion.reference_goal_dim if goal_mode == "reference" else command.motion.goal_dim
            ) * goal_frames
            policy = Policy(
                command.mdp.obs_dim, goal_dim, hist=env_cfg.observations.policy.history_length, amp_dtype=dtype
            ).to(native.device)
            policy.load_state_dict(checkpoint["pi"])
            policy.eval()
            yield env, native, policy
        finally:
            env.close()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def apply_tracking_physical(native, spec: USDParameterSpec, phys: Mapping[str, np.ndarray]) -> None:
    """Apply batched physical parameters and joint offsets into an active tracking task scene."""
    import torch

    robot = native.scene["robot"]
    command = native.command_manager.get_term("motion")
    body_ids = [robot.body_names.index(b) for b in spec.bodies]
    joint_ids = [robot.joint_names.index(j) for j in spec.joints]
    env_ids = torch.arange(native.num_envs, dtype=torch.long, device=native.device)
    _apply_batched_physical(robot, phys, body_ids, joint_ids, env_ids)
    jids = torch.as_tensor(joint_ids, dtype=torch.long, device=native.device)
    xi_offsets = command.xi[env_ids, 1 : 1 + len(robot.joint_names)].clone()
    xi_offsets[:, jids] = torch.as_tensor(phys["offset"], dtype=torch.float32, device=native.device).reshape(
        native.num_envs, -1
    )
    command.xi[env_ids, 1 : 1 + len(robot.joint_names)] = xi_offsets


def capture_tracking_state(native):
    """Read floating-base flat state ``[p3, q_xyzw4, v3, w3, qJ, dqJ]`` in clip-origin frame."""
    import torch

    robot = native.scene["robot"]
    command = native.command_manager.get_term("motion")
    d = robot.data
    pose = d.root_link_pose_w.torch.clone()
    pose[:, :3] -= command.origins
    return torch.cat((pose, d.root_link_vel_w.torch, d.joint_pos.torch, d.joint_vel.torch), dim=-1)


def write_tracking_state(native, states) -> None:
    """Write floating-base flat states ``(E, 13+2J)`` directly into the active tracking scene."""
    import torch

    robot = native.scene["robot"]
    command = native.command_manager.get_term("motion")
    nj = len(robot.joint_names)
    ids = torch.arange(native.num_envs, dtype=torch.long, device=native.device)
    s = torch.as_tensor(states, dtype=torch.float32, device=native.device)
    pose = s[:, :7].clone()
    pose[:, :3] += command.origins
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim_index(root_velocity=s[:, 7:13].contiguous(), env_ids=ids)
    robot.write_joint_state_to_sim_index(
        position=s[:, 13 : 13 + nj].contiguous(), velocity=s[:, 13 + nj : 13 + 2 * nj].contiguous(), env_ids=ids
    )


def step_tracking_open_loop(native, actions) -> None:
    """Advance one control step with recorded actions without auto-resets."""
    native.action_manager.process_action(actions)
    for _ in range(native.cfg.decimation):
        native.action_manager.apply_action()
        native.scene.write_data_to_sim()
        native.sim.step(render=False)
        native.scene.update(dt=native.physics_dt)


def play_tracking_fine(
    env,
    native,
    policy,
    *,
    offset: int,
    physics_dt: float,
    control_dt: float,
    max_control_steps: int | None = None,
    record_stride: int = 1,
    clip_tail_steps: int = 2,
    log_every: int = 1000,
) -> dict[str, Any]:
    """Play all clips from frame 0, capturing every ``record_stride`` physics step via ``collect_world_model_data``."""
    import torch

    command = native.command_manager.get_term("motion")
    capture = native.recorder_manager.get_term("transition")
    command.cfg.evaluation_clip_offset = int(offset)
    e_count, device, k = native.num_envs, native.device, native.cfg.decimation
    stride = int(record_stride)
    if stride < 1 or k % stride != 0:
        raise ValueError(f"record_stride ({stride}) must divide control_stride ({k})")
    obs_per_ctrl = k // stride

    obs, _ = env.reset()
    env.step(torch.zeros(e_count, len(native.scene["robot"].joint_names), device=device))
    obs, _ = env.reset()
    clips = (torch.arange(e_count, device=device) + offset) % len(command.motion.names)
    max_steps = int(command.motion.clip_len[clips].max().item()) + int(clip_tail_steps)
    if max_control_steps is not None:
        max_steps = min(max_steps, int(max_control_steps))

    state0 = capture_tracking_state(native).detach().cpu().numpy().astype(np.float32)
    s_dim = state0.shape[1]
    a_dim = len(native.scene["robot"].joint_names)
    states = np.empty((max_steps * obs_per_ctrl + 1, e_count, s_dim), dtype=np.float32)
    actions = np.empty((max_steps, e_count, a_dim), dtype=np.float32)
    states[0] = state0

    sub = torch.empty(k, e_count, s_dim, device=device)
    counter = {"i": 0}
    original_update = native.scene.update

    def hooked_update(dt):
        original_update(dt)
        if counter["i"] < k:
            sub[counter["i"]] = capture_tracking_state(native)
        counter["i"] += 1

    native.scene.update = hooked_update
    started = time.perf_counter()

    def step_fn(control, active):
        nonlocal obs
        with torch.no_grad():
            action = policy(obs["policy"], obs["goal"])
            counter["i"] = 0
            obs, _, _, _, _ = env.step(action)
        tr = capture.latest
        return {
            "states": sub.detach().cpu().numpy(),
            "actions": action.float().detach().cpu().numpy() if tr["a"] is None else tr["a"].detach().cpu().numpy(),
            "done": tr["done"].detach().cpu().numpy(),
            "failed": tr["term"].detach().cpu().numpy(),
        }

    def write_fn(control, packet, active, terminal, finite_states):
        sub_states = packet["states"][stride - 1 :: stride]
        states[control * obs_per_ctrl + 1 : (control + 1) * obs_per_ctrl + 1] = sub_states
        actions[control] = packet["actions"]
        if log_every and (control + 1) % log_every == 0:
            done_n = int((~active | packet["done"]).sum())
            print(f"[tracking] step {control + 1}/{max_steps}, {done_n}/{e_count} done", flush=True)

    try:
        trace = collect_world_model_data(
            step_fn,
            write_fn,
            physics_dt=physics_dt,
            control_dt=control_dt,
            max_control_steps=max_steps,
            num_envs=e_count,
        )
    finally:
        native.scene.update = original_update
    t = trace["control_steps"]
    return {
        "states": states[: t * obs_per_ctrl + 1],
        "actions": actions[:t],
        "length": np.asarray(trace["length"], dtype=np.int64),
        "failed": np.asarray(trace["failed"], dtype=bool),
        "clips": clips.detach().cpu().numpy(),
        "clip_names": list(command.motion.names),
        "substeps": k,
        "obs_per_ctrl": obs_per_ctrl,
        "seconds": time.perf_counter() - started,
    }


def resolve_controller_paths(
    sim_cfg: Mapping[str, Any],
    cfg_dir: Path,
    *,
    policy: Path | None = None,
    mjcf: Path | None = None,
    motions: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve tracking-policy checkpoint, kinematics MJCF, and reference motions directory."""
    ctrl = sim_cfg["controller"]

    def _pick(override, key):
        val = override or ctrl.get(key)
        if not val:
            raise ValueError(f"tracking_policy controller requires {key} (in sim_cfgs.yaml or CLI)")
        p = Path(val).expanduser()
        return p.resolve() if p.is_absolute() else (cfg_dir / p).resolve()

    return _pick(policy, "policy_checkpoint"), _pick(mjcf, "mjcf_path"), _pick(motions, "motions_dir")
