# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Record the G1 motion splits with frozen SuperMimic and the optional OvPhysX reference robot."""

from __future__ import annotations

# ruff: noqa: PLC0415 -- Keep the simulator and GPU runtime optional.
import argparse
import tempfile
from pathlib import Path

import numpy as np

from examples.wm_calibration.common import load_yaml, read_json, sha256_file, write_json
from examples.wm_calibration.sim_isaaclab import capture_tracking_state, tracking_policy_session
from newton_calibration.world_model import USDParameterSpec, export_perturbed_usd, flatten_base_usd, read_usd_physical

from .recordings import CONTROL_DT, MOTIONS, controller_paths, load_plan

_PHYSICS_DT = 0.001


def _prepare_motions(case: Path, motions: Path, library: Path) -> dict:
    """Build one temporary motion library containing only the declared CSVs."""
    clips = {}
    library.mkdir()
    for split in ("train", "eval"):
        _, _, folder = controller_paths(case, motions, split)
        for clip in load_plan(case, motions, split):
            name = clip["name"]
            count = clip["collection_controls"]
            if (
                name in clips
                or Path(name).name != name
                or clip["file"] != f"{name}.csv"
                or clip["start_control"] != 0
                or count < 1
                or clip["reference_controls"] != count + (10 if split == "train" else 0)
            ):
                raise ValueError(f"Invalid motion or collection interval for {name}")
            path = folder / clip["file"]
            (library / path.name).symlink_to(path.resolve())
            clips[name] = {**clip, "split": split}
    return clips


def _configure_physics(env_cfg, cfg, ground: Path):
    """Install the OvPhysX solver before launching the tracking task."""
    from isaaclab.sim import RigidBodyMaterialBaseCfg
    from isaaclab_ov.physics import OvPhysxCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg

    solver = cfg["physx_solver"]
    env_cfg.sim.physics = OvPhysxCfg(
        enable_enhanced_determinism=solver["enable_enhanced_determinism"],
        enable_external_forces_every_iteration=solver["enable_external_forces_every_iteration"],
    )
    env_cfg.sim.use_newton_actuators = False
    env_cfg.scene.ground.spawn.usd_path = str(ground)
    robot = env_cfg.scene.robot
    robot.spawn.variants = None
    robot.joint_ordering = cfg["system"]["joints"]
    robot.spawn.articulation_props = PhysxArticulationCfg(
        enabled_self_collisions=cfg["solver"]["self_collision_enabled"],
        solver_position_iteration_count=solver["solver_position_iteration_count"],
        solver_velocity_iteration_count=solver["solver_velocity_iteration_count"],
    )
    robot.spawn.physics_material = RigidBodyMaterialBaseCfg(
        static_friction=solver["robot_friction"],
        dynamic_friction=solver["robot_friction"],
        restitution=solver["robot_restitution"],
    )
    # The checkpoint's startup randomizer accesses the Newton model directly.
    env_cfg.events.context = None


def _apply_physics(native, spec, target):
    """Apply the joint parameters at runtime and check all physical values against the target."""
    import torch

    robot = native.scene["robot"]
    command = native.command_manager.get_term("motion")
    if list(robot.joint_names) != list(spec.joints):
        raise ValueError("Simulator joint order differs from the model")
    env_ids = torch.arange(native.num_envs, device=native.device)

    def joint(key):
        return torch.as_tensor(target[key], device=native.device, dtype=torch.float32).repeat(native.num_envs, 1)

    robot.write_joint_armature_to_sim_index(armature=joint("armature"), env_ids=env_ids)
    friction = joint("friction")
    robot.write_joint_friction_coefficient_to_sim_index(
        joint_friction_coeff=friction, joint_dynamic_friction_coeff=friction, env_ids=env_ids
    )
    robot.write_joint_viscous_friction_coefficient_to_sim_index(
        joint_viscous_friction_coeff=joint("damping"), env_ids=env_ids
    )
    command.xi[:, 1:30] = joint("offset")
    bodies = [robot.body_names.index(name) for name in spec.bodies]
    data = robot.data
    observed = {
        "mass": data.body_mass.torch[:, bodies],
        "com": data.body_com_pos_b.torch[:, bodies],
        "diag": data.body_inertia.torch[:, bodies],
        "armature": data.joint_armature.torch,
        "friction": data.joint_friction_coeff.torch,
        "damping": data.joint_viscous_friction_coeff.torch,
        "offset": command.xi[:, 1:30],
    }
    for key, tensor in observed.items():
        value = tensor.cpu().numpy()
        reference = target[key]
        if key == "diag":
            # Principal moments are independent of the simulator's inertia frame.
            value = np.linalg.eigvalsh(value.astype(np.float64).reshape(native.num_envs, -1, 3, 3))
            reference = np.sort(reference, axis=-1)
        np.testing.assert_allclose(value, np.broadcast_to(reference, value.shape), rtol=2e-4, atol=2e-7, err_msg=key)


def _record_step(states, actions, transition, step, starts, counts, reference):
    """Accept only continuous, phase-aligned transitions through the requested endpoint."""
    active = step < counts
    if (
        transition["term"][active].any()
        or not np.array_equal(transition["done"][active], step + 1 == reference[active])
        or not np.array_equal(transition["f"][active], starts[active] + step)
        or not np.isfinite(transition["s"][active]).all()
        or not np.allclose(transition["s"][active], states[step, active], atol=2e-5)
        or not np.isfinite(transition["s1"][active]).all()
        or not np.isfinite(transition["a"][active]).all()
    ):
        raise ValueError(f"Invalid transition, phase or termination at control {step}")
    states[step + 1, active] = transition["s1"][active]
    actions[step, active] = transition["a"][active]


def _save(path: Path, states: np.ndarray, actions: np.ndarray, joints):
    """Store the measured state at each control boundary and the raw policy output for each interval."""
    np.savez(
        path,
        time_s=np.arange(len(states), dtype=np.float64) * CONTROL_DT,
        joint_position=states[:, 13:42],
        joint_velocity=states[:, 42:71],
        orientation_xyzw=states[:, 3:7],
        angular_velocity=states[:, 10:13],
        base_position=states[:, :3],
        linear_velocity=states[:, 7:10],
        actions=actions,
        joint_names=np.asarray(joints),
    )


def _record(env, native, policy, clips, out: Path) -> dict:
    """Run one parallel episode per CSV, saving each when its requested control count is reached."""
    import torch

    command = native.command_manager.get_term("motion")
    command.cfg.evaluation_clip_offset = 0
    recorder = native.recorder_manager.get_term("transition")
    motion = command.motion
    names = sorted(clips)
    counts = np.array([clips[name]["collection_controls"] for name in names])
    reference = np.array([clips[name]["reference_controls"] for name in names])
    if (
        not command.cfg.evaluation
        or command.cfg.source_fps != 30
        or command.cfg.goal_frames != 10
        or native.cfg.decimation != 20
        or not np.isclose(native.physics_dt, _PHYSICS_DT)
        or list(motion.names) != names
        or not np.array_equal(motion.clip_len.cpu().numpy() - 1, reference)
    ):
        raise ValueError("Tracking configuration or resampled motions differ from the collection plan")

    # Prime the scene once. The second reset supplies the recorded initial state.
    env.reset()
    env.step(torch.zeros((len(names), 29), device=native.device))
    obs, _ = env.reset()
    if not torch.equal(command.start_frame, motion.clip_start):
        raise ValueError("Expected every motion to start at frame zero")
    starts = motion.clip_start.cpu().numpy()
    states = np.empty((counts.max() + 1, len(names), 71), dtype=np.float32)
    actions = np.empty((counts.max(), len(names), 29), dtype=np.float32)
    states[0] = capture_tracking_state(native).cpu().numpy()
    receipt = {}
    for step in range(counts.max()):
        action = policy(obs["policy"], obs["goal"])
        obs, *_ = env.step(action)
        # The task recorder takes s1 before Isaac Lab's same-step autoreset.
        transition = {key: recorder.latest[key].cpu().numpy() for key in ("s", "s1", "a", "f", "done", "term")}
        if not np.array_equal(transition["a"][step < counts], action.float().cpu().numpy()[step < counts]):
            raise ValueError(f"Recorded command differs from policy output at control {step}")
        _record_step(states, actions, transition, step, starts, counts, reference)
        for i in np.flatnonzero(counts == step + 1):
            name = names[i]
            path = out / clips[name]["split"] / f"{name}.npz"
            _save(path, states[: step + 2, i], actions[: step + 1, i], native.scene["robot"].joint_names)
            receipt[name] = {"controls": step + 1, "sha256": sha256_file(path), "motion_sha256": clips[name]["sha256"]}
            print(f"Saved {path.name} ({step + 1} controls)", flush=True)
        if (step + 1) % 1000 == 0:
            print(f"Captured {step + 1}/{counts.max()} steps", flush=True)
    return receipt


def collect(case: Path, out: Path, motions: Path, target_usd: Path, ground: Path):
    """Generate fresh 50 Hz episodes for the short G1 SysID recipe."""
    import torch

    reference = read_json(Path(__file__).with_name("reference.json"))
    assets = {**reference["case_files"], **reference["simulation_files"]}
    hashes = {
        "cfgs/sim_cfgs.yaml": sha256_file(case / "cfgs/sim_cfgs.yaml"),
        "cfgs/robot/ideal.json": sha256_file(case / "cfgs/robot/ideal.json"),
        "cfgs/robot/real_cfgs/g1_0.usd": sha256_file(target_usd),
        "assets/default_ground_plane.usda": sha256_file(ground),
        "assets/g1_description/g1_29dof.xml": sha256_file(case / "assets/g1_description/g1_29dof.xml"),
    }
    for name, digest in hashes.items():
        if digest != assets[name]["sha256"]:
            raise ValueError(f"Unexpected OvPhysX input {name}")
    cfg = load_yaml(case / "cfgs/sim_cfgs.yaml")
    spec = USDParameterSpec.load(case / "cfgs/robot/ideal.json")
    policy_path, mjcf_path, _ = controller_paths(case, motions, "train")
    policy_sha256 = sha256_file(policy_path)
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp) / "motions"
        clips = _prepare_motions(case, motions, library)
        target = read_usd_physical(target_usd, spec)
        system = cfg["system"]
        base = (case / "cfgs" / system["base_usd"]).resolve()
        layer = flatten_base_usd(base, variants=system["physx_usd_variants"])
        usd = export_perturbed_usd(layer, spec, spec.normalize(target), Path(tmp) / "robot.usd")
        out.mkdir(parents=True, exist_ok=False)
        for split in ("train", "eval"):
            (out / split).mkdir()
        with (
            tracking_policy_session(
                usd,
                cfg,
                num_envs=len(clips),
                physics_dt=_PHYSICS_DT,
                control_dt=CONTROL_DT,
                seed=0,
                device="cuda:0",
                policy_checkpoint=policy_path,
                mjcf_path=mjcf_path,
                motions_dir=library,
                armature_from_usd=False,
                configure_env=lambda env_cfg: _configure_physics(env_cfg, cfg, ground),
            ) as (env, native, policy),
            torch.no_grad(),
        ):
            _apply_physics(native, spec, target)
            episodes = _record(env, native, policy, clips, out)
        write_json(
            out / "collection.json",
            {
                "backend": "ovphysx",
                "device": torch.cuda.get_device_name(),
                "physics_dt_s": _PHYSICS_DT,
                "control_dt_s": CONTROL_DT,
                "policy_sha256": policy_sha256,
                "target_usd_sha256": hashes["cfgs/robot/real_cfgs/g1_0.usd"],
                "ground_sha256": hashes["assets/default_ground_plane.usda"],
                "episodes": episodes,
            },
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--motions", type=Path, default=MOTIONS)
    parser.add_argument("--target-usd", type=Path)
    parser.add_argument("--ground", type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Use a new --out directory")
    case = args.case.resolve()
    collect(
        case,
        args.out.resolve(),
        args.motions.resolve(),
        (args.target_usd or case / "cfgs/robot/real_cfgs/g1_0.usd").resolve(),
        (args.ground or case / "assets/default_ground_plane.usda").resolve(),
    )


if __name__ == "__main__":
    main()
