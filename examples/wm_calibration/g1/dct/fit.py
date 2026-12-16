# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional training backends lazy.

"""Jointly fit the LAFAN E8 world model and the G1 physical parameters.

Run with the frozen 20 ms case. The default uses 32 SysID motions and leaves
four additional complete motions for evaluation. See README.md for the
distinct development split and the meaning of the two horizons.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from copy import copy
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PROTOCOL = "1ab56001a9274d0423bda520f508a08772de2619cdbad7535ed80d33e2361c48"
SEED = 101
UPDATES = 1000
BATCH = 1024
MARGIN = 1e-9
HOLDOUT = ("dance2_subject3", "jumps1_subject5", "run2_subject1", "walk1_subject2")
EXPECTED_STARTS = {
    (36, 101): "3ac80094aa6d6e29ec319a6ab64a39221fd99a2c5a131f431a86dbbc11e3cb85",
    (36, 102): "a6ff93ea3ceec2eb859bd68d92d57ce0cb6094a1e11d88c7e2ccef0366bdb3e9",
    (36, 103): "deb9869c4ac4f7581db379921a0051f0dc6523321ebfb429719a006c93ca4b09",
    (32, 101): "db1684a05089d48f578195cf11d19f68bc00af3044735a9ccd27b9816bbdc8fe",
    (32, 102): "ff1efa15d1046d968fda604fdb42460d385f93818f56a9a301f427d0a4242873",
    (32, 103): "0554db1af0effc86c4c7b6744b0b85bb824a18d990d646ea14994198747bf871",
}


def _args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="Root of the archived G1 20 ms input case.")
    parser.add_argument("--out", type=Path, help="New output directory outside the case.")
    parser.add_argument("--check-inputs", action="store_true", help="Verify inputs without loading training backends.")
    parser.add_argument("--split", type=int, choices=(32, 36), default=32, help="Number of eligible SysID motions.")
    parser.add_argument("--horizon", type=int, choices=(33, 32), default=33, help="Scored open-loop steps.")
    parser.add_argument("--seed", type=int, choices=(101, 102, 103), default=SEED)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path, help="Matching restart.pt from a saved training milestone.")
    parser.add_argument(
        "--smoke-steps", type=int, default=0, help="Exercise both branches on eight rows from step one."
    )
    args = parser.parse_args(argv)
    if not 0 <= args.smoke_steps < UPDATES or (args.smoke_steps and args.resume):
        parser.error("A smoke run requires 1 to 999 steps and a fresh start")
    if not args.check_inputs and args.out is None:
        parser.error("Training requires --out")
    args.case = args.case.resolve()
    if args.out is not None:
        args.out = args.out.resolve()
        if args.out.is_relative_to(args.case):
            parser.error("Keep the input case read-only")
    args.graph = args.device.startswith("cuda")
    if not args.graph and not (args.smoke_steps or args.check_inputs):
        parser.error("The full recipe requires CUDA. Use --smoke-steps 1 for a CPU diagnostic.")
    args.batch = args.micro = 8 if args.smoke_steps else BATCH
    args.closed_batch = args.closed_micro = args.batch // 8
    args.open_burnin, args.gamma = 24, 1.0
    args.closed_horizon, args.tbptt = 128, 40
    args.closed_mode, args.burnin, args.stop_action_grad = "policy", 0, False
    args.wm_lr, args.theta_lr = 5e-5, 0.01
    return args


def _weight(update: int) -> float:
    """Ramp the policy term over the first 100 updates after open-only training."""
    return 0.5 * min(1.0, max(0.0, (update - 300) / 100))


def _lr(update: int) -> float:
    """Warm up AdamW for 50 updates, then decay it to one tenth of its peak."""
    if update <= 50:
        return 5e-5 * float(update) / 50.0
    progress = (update - 50) / (UPDATES - 50)
    return 5e-6 + (5e-5 - 5e-6) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify(path, expected):
    if _sha(path) != expected:
        raise ValueError(f"Input hash mismatch for {path.name}")


def _inputs(args):
    case = args.case
    _verify(case / "protocol.json", PROTOCOL)
    protocol = json.loads((case / "protocol.json").read_text())
    # This manifest identifies the original case. The packaged implementation
    # is versioned independently and its file digests are recorded on export.
    _verify(case / "code_sha256.json", protocol["source_sha256"])
    _verify(case / "target.json", protocol["target_sha256"])
    target = json.loads((case / "target.json").read_text())
    for name, digest in target["target"]["sha256"].items():
        _verify(case / "datasets/sysid_ovphysx/r0" / name, digest)
    _verify(case / "cfgs/robot/ideal.json", "c787ba3789c05be71fbbc2d3ce336cdb5c2cdaf1b98a6c3da0305c8e53b769d5")
    _verify(case / "cfgs/robot/ideal.usd", "83d6e64c74f908de00d2e8a03ee19ebafa0a47ff6df42bb2a4efc610a456d0f6")
    for key in ("E8", "E0"):
        _verify(case / "models" / f"pre_{key}" / "world_model.pt", protocol["parents"][key][0])
        config = json.loads((case / "models" / f"pre_{key}" / "model_config.json").read_text())
        if config.get("checkpoint", "world_model.pt") != "world_model.pt":
            raise ValueError(f"Unexpected {key} checkpoint path")
    _verify(case / "cfgs/sim_cfgs.yaml", protocol["config_sha256"])
    _verify(case / "schedule.json", target["target"]["schedule_sha256"])
    schedule = json.loads((case / "schedule.json").read_text())
    for asset in ("assets/policy.pt", "assets/g1_description/g1_29dof.xml"):
        _verify(case / asset, schedule["inputs"][asset])
    for key, digest in {
        "E0": "9720d14577ba0b5dbc0c708d8fd683deae0ef03586bc18def2ee69adf85bef95",
        "E8": "03df11a4d2d858457b739ae8206c922152469a5dd15e4b713152423d43f17bc7",
    }.items():
        _verify(case / "models" / f"pre_{key}" / "model_config.json", digest)
    motions = case / "assets/lafan1_g1"
    recorded = {
        p.relative_to(motions).with_suffix("").as_posix(): _sha(p)
        for p in (*motions.rglob("*.csv"), *motions.rglob("*.npy"))
    }
    if recorded != schedule["motion_sha256"]:
        raise ValueError("Motion files differ from the frozen schedule")
    return protocol, target["coverage"]


def _split(windows, split):
    """Filter complete footprints, preserving the original corpus row and clip IDs."""
    if split == 36:
        return []
    names = windows.corpus.episode_names
    keep = np.array([name not in HOLDOUT for name in names])
    if keep.sum() != 32 or not set(HOLDOUT).issubset(names):
        raise ValueError("Could not locate the four fixed holdouts")
    windows.train = windows.train[keep[windows.train[:, 0]]]
    windows.dev = windows.dev[keep[windows.dev[:, 0]]]
    windows.clips = [clip for clip in windows.clips if clip["clip"] not in HOLDOUT]

    def digest(rows):
        coord = np.column_stack((windows.corpus.table[rows[:, 0], 2], rows[:, 1]))
        return hashlib.sha256(coord.astype("<i8", copy=False).tobytes()).hexdigest()

    windows.train_sha256, windows.dev_sha256 = digest(windows.train), digest(windows.dev)
    if (
        windows.train_sha256 != "7e6b35f4bf21d5df3e1a26b49eba18fc89ec0bb75fa472cf9ad6303f613efdb1"
        or windows.dev_sha256 != "c0e1f265fefe6aedd452eabcea65bf16aa1de154b3b08a21c01588ba26f87698"
        or len(windows.clips) != 32
    ):
        raise ValueError("Incorrect 32-clip split")
    return list(HOLDOUT)


def _primary(fit, trajectories, starts, theta, args, update, graph):
    """Backpropagate the weighted open-loop terms before the independent feedback branch."""
    if not args.open_burnin or (update <= 300 and not args.smoke_steps):
        loss = fit.backward(trajectories, starts, theta) if graph is None else graph.primary(trajectories, starts)
        return {"open_loss": loss}
    if len(starts) != args.batch or len(trajectories) != args.batch or args.batch % 8 or args.micro != args.batch:
        raise ValueError("Expected a full paired batch divisible into eighths")

    def block(sl, burnin, scale):
        rows, times = trajectories[sl], starts[sl]
        if graph is not None:
            return graph.primary(rows, times, burnin=burnin, scale=scale)
        import torch

        from .capture import open_loss

        source = fit.windows.gather(rows, times, fit.window + burnin)
        states, actions = (torch.as_tensor(x, device=fit.device) for x in source)
        value, valid = open_loss(fit, states, actions, theta, burnin)
        if not (valid & torch.isfinite(value.detach())):
            raise FloatingPointError("Nonfinite open-loop prediction or sensor loss")
        (value * scale).backward()
        return float(value.detach())

    cut = 7 * args.batch // 8
    main = block(slice(None, cut), 0, 7 / 8)
    late = block(slice(cut, None), args.open_burnin, 1 / 8)
    return {"open_loss": (7 * main + late) / 8, "open_main_loss": main, "open_late_loss": late}


def _feedback(theta, trajectories, starts, args, branch, update, graph):
    """Score all policy steps, normalizing the final partial chunk by the full horizon."""
    weight = 0.5 if args.smoke_steps else _weight(update)
    horizon = args.closed_horizon
    closed = 0.0
    if weight:
        rows = trajectories[: args.closed_batch]
        times = starts[: args.closed_batch]
        if graph is not None:
            closed = graph.feedback(rows, times, horizon, weight)
        else:
            for loss in branch.loss_chunks(rows, times, theta, horizon, tbptt=args.tbptt):
                closed += float(loss.detach())
                (weight * loss).backward()
    if not math.isfinite(closed):
        raise FloatingPointError(f"Nonfinite policy loss at step {update}")
    return {"closed_loss": closed, "closed_weight": weight, "closed_horizon": horizon}


def _branch(fit, case):
    from examples.wm_calibration import evaluate

    from .closed import ClosedLoop

    cfg = case / "cfgs/sim_cfgs.yaml"
    paths = evaluate.resolve_controller_paths(evaluate.load_yaml(cfg), cfg.parent)
    return ClosedLoop(fit, paths, offset_scale=0.02)


def _restore(args, fit, theta, opts, rng, settings):
    import torch

    saved = torch.load(args.resume, map_location="cpu", weights_only=True)
    step = saved["update"]
    old = saved["settings"].copy()
    # Prior to update 301 no gradient depends on the policy or the open delay.
    allowed = {"closed_weight", "closed_horizon", "burnin", "tbptt", "open_burnin"} if step <= 300 else set()
    mismatch = [k for k, v in settings.items() if k not in allowed and old.get(k) != v]
    if not 0 < step < fit.max_updates or mismatch:
        raise ValueError(f"Incompatible restart at update {step}, changed prefix fields {mismatch}")
    for _ in range(step):
        fit.windows.record(*fit.windows.sample(args.batch, rng))
    if (
        fit.windows.sampled.hexdigest() != saved["sampled_starts_sha256"]
        or rng.bit_generator.state != saved["starts_rng"]
    ):
        raise ValueError("Restart does not match paired sampling sequence")
    fit.model.load_state_dict(saved["model"], strict=True)
    with torch.no_grad():
        theta.copy_(saved["theta"])
    for opt, state in zip(opts, saved["optimizers"], strict=True):
        opt.load_state_dict(state)
    torch.set_rng_state(saved["cpu_rng"])
    if fit.device.type == "cuda":
        torch.cuda.set_rng_state(saved["cuda_rng"], fit.device)
    return step


def _gradient_metrics(params, before):
    """Measure the primary and weighted extra gradients before clipping, without another backward."""
    import torch

    if not before:
        return None
    sums = []
    for p, main in zip(params, before, strict=True):
        if p.grad is None:
            continue
        aux = p.grad - main
        sums.append(torch.stack((main.square().sum(), aux.square().sum(), (main * aux).sum())))
    if not sums:
        return None
    main_sq, aux_sq, dot = torch.stack(sums).double().sum(0).tolist()
    a, b = math.sqrt(main_sq), math.sqrt(aux_sq)
    cosine = max(-1.0, min(1.0, dot / (a * b))) if a and b else None
    return {
        "open_norm": a,
        "weighted_extra_norm": b,
        "cosine": cosine,
        "angle_deg": math.degrees(math.acos(cosine)) if cosine is not None else None,
    }


def _snapshot(params):
    import torch

    return [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in params]


def _save(args, fit, spec, theta, opts, rng, row, settings, protocol, *, metadata=None):
    import torch
    from pxr import Usd

    from examples.wm_calibration.common import write_json
    from newton_calibration.world_model import export_perturbed_usd, flatten_base_usd, read_usd_physical, triangle_ok

    step = row["update"]
    score = row["dev_joint_rmse_deg"]
    final = metadata is not None
    folder = args.out / ("final" if final else f"step{step:04d}")
    tmp = folder.with_name("." + folder.name + ".tmp")
    tmp.mkdir()
    state = fit.model.state_dict()
    model_config = fit.model.model_config()
    # The frozen G1 checkpoints record gyro inclusion explicitly.
    model_config["include_gyro"] = True
    torch.save(
        {
            "version": 2,
            "model": state,
            "model_config": model_config,
            "update": step,
            "metrics": {"loss": score, "dev_joint_rmse_deg": score},
        },
        tmp / "world_model.pt",
    )
    if not final:
        torch.save(
            {
                "update": step,
                "model": state,
                "theta": theta.detach().cpu(),
                "settings": settings,
                "optimizers": [opt.state_dict() for opt in opts],
                "starts_rng": rng.bit_generator.state,
                "sampled_starts_sha256": fit.windows.sampled.hexdigest(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(fit.device) if fit.device.type == "cuda" else None,
            },
            tmp / "restart.pt",
        )
    cfg = theta.detach().cpu().numpy()
    np.save(tmp / "theta_final.npy", cfg, allow_pickle=False)
    usd = tmp / "calibrated.usd"
    export_perturbed_usd(flatten_base_usd(args.case / "cfgs/robot/ideal.usd"), spec, cfg, usd, store_theta=True)
    stage = Usd.Stage.Open(str(usd))
    np.testing.assert_array_equal(cfg, stage.GetDefaultPrim().GetAttribute("sysid:theta").Get())
    values = read_usd_physical(usd, spec)
    err = float(np.max(np.abs(spec.normalize(values) - cfg)))
    if not triangle_ok(values["diag"], margin=0).all() or not err <= 1e-5:
        raise ValueError("USD does not represent the saved physical parameters")
    hashes = {name: _sha(tmp / name) for name in ("world_model.pt", "calibrated.usd", "theta_final.npy")}
    if not final:
        partial = copy(fit)
        partial.max_updates = step
        metadata = partial.metadata(step)
        metadata["saved_update"] = metadata.pop("best_update")
    meta = {
        **model_config,
        "checkpoint": "world_model.pt",
        "checkpoint_sha256": hashes["world_model.pt"],
        "completed_updates": step,
        "saved_update": step,
        "selection": "final_only" if final else "fixed_update",
        "initial_sha256": protocol["parents"]["E8"][0],
        "pretrained_update": 30000,
        "joint_optimization": settings,
        "fit_metadata": metadata,
        "elapsed_seconds": row["elapsed_s"],
        "paired_sha256": hashes,
        "usd_roundtrip_max_abs": err,
    }
    write_json(tmp / "model_config.json", meta)
    tmp.rename(folder)
    return hashes


def _run(args):
    protocol, coverage = _inputs(args)
    if args.check_inputs:
        print(f"Verified G1 case inputs for protocol {PROTOCOL}")
        return
    import torch

    from examples.wm_calibration.common import TrajectoryCorpus, load_trained_world_model, write_json
    from examples.wm_calibration.dense_rollout import DenseRollout, project_dense_theta
    from newton_calibration.world_model import USDParameterSpec

    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError("Supply a fresh training output directory")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    model, _ = load_trained_world_model(args.case / "models/pre_E8", device=args.device)
    spec = USDParameterSpec.load(args.case / "cfgs/robot/ideal.json")
    corpus = TrajectoryCorpus(
        args.case / "datasets/sysid_ovphysx/r0", include_heldout=False, step_dt=0.02, preload=False
    )
    fit = DenseRollout(
        model,
        corpus,
        loss_scale_model=args.case / "models/pre_E0",
        window=args.horizon,
        batch_size=args.batch,
        micro_batch_size=args.micro,
        max_updates=args.smoke_steps or UPDATES,
        eval_every=100,
        eval_batch=args.batch,
        # The archived constructor checks the original split and seed. All
        # actual sampling below uses the requested RNG, including restarts.
        seed=SEED,
        rollout_discount=args.gamma,
    )
    if (
        model.theta_dim != spec.dim
        or spec.dim != 326
        or fit.k != 1
        or fit.windows.train_sha256 != coverage["train_split_sha256"]
        or fit.windows.dev_sha256 != coverage["dev_split_sha256"]
        or fit.normalizer_before != protocol["normalizers_sha256"]
        or (fit.scale_sha256 != protocol["loss_scale_sha256"] and not args.smoke_steps)
        or fit.scale_checkpoint != protocol["parents"]["E0"][0]
    ):
        raise ValueError("Unexpected G1 dimensions, splits, loss scale or normalization")
    excluded = _split(fit.windows, args.split)
    fit.seed = args.seed
    expected = EXPECTED_STARTS[args.split, args.seed]
    if args.smoke_steps:
        fit.windows.dev = fit.windows.dev[: args.batch]
    params = list(model.trainable_parameters())
    optimizer = torch.optim.AdamW(params, lr=args.wm_lr, weight_decay=0.01)
    theta = torch.nn.Parameter(torch.as_tensor(spec.nominal_theta(), device=fit.device, dtype=torch.float32))
    theta_opt = torch.optim.Adam([theta], lr=args.theta_lr)
    opts = (optimizer, theta_opt)
    rng = np.random.default_rng(args.seed)
    settings = {
        "protocol_sha256": PROTOCOL,
        "window": args.horizon,
        "open_burnin": args.open_burnin,
        "sample_window": 256,
        "dev_window": 32,
        "batch_size": args.batch,
        "micro_batch_size": args.micro,
        "seed": args.seed,
        "split": args.split,
        "excluded_clips": excluded,
        "freeze_theta": False,
        "freeze_theta_after": UPDATES,
        "freeze_wm": False,
        "smoke": bool(args.smoke_steps),
        "one_weight": 0.0,
        "closed_weight": 0.5,
        "closed_wm_scale": 1.0,
        "closed_offsets_only": False,
        "closed_horizon": args.closed_horizon,
        "closed_curriculum": False,
        "closed_mode": args.closed_mode,
        "burnin": args.burnin,
        "tbptt": args.tbptt,
        "closed_batch": args.closed_batch,
        "closed_micro": args.closed_micro,
        "stop_action_grad": args.stop_action_grad,
        "closed_balance": 0.0,
        "closed_selection": "batch prefix",
        "closed_ramp": "constant" if args.smoke_steps else "clip((update - 300) / 100, 0, 1)",
        "rollout_discount": args.gamma,
        "rollout_loss_type": "huber",
        "rollout_huber_delta": 2.0,
        "wm_optimizer": "AdamW",
        "wm_lr": args.wm_lr,
        "wm_min_lr": args.wm_lr / 10.0,
        "warmup_updates": 50,
        "wm_lr_schedule": "linear_warmup_cosine",
        "wm_weight_decay": 0.01,
        "wm_grad_clip": 1.0,
        "theta_optimizer": "Adam",
        "theta_lr": args.theta_lr,
        "theta_grad_clip": 10.0,
        "initial_theta": "nominal",
        "inertia_triangle_margin": MARGIN,
        "lr_budget": UPDATES,
    }
    branch = _branch(fit, args.case)
    start = _restore(args, fit, theta, opts, rng, settings) if args.resume else 0
    config = {
        **settings,
        "graph": args.graph,
        "start_update": start,
        "max_updates": fit.max_updates,
        "train_split_sha256": fit.windows.train_sha256,
        "dev_split_sha256": fit.windows.dev_sha256,
        "expected_sampled_starts_sha256": expected if not args.smoke_steps else None,
        "loss_scale_source": "pre_E0 frozen, common to both splits",
        "loss_scale_checkpoint_sha256": fit.scale_checkpoint,
        "normalizer_sha256": fit.normalizer_before,
        "loss_scale_sha256": fit.scale_sha256,
        "implementation_sha256": {
            p.relative_to(ROOT.parents[1]).as_posix(): _sha(p)
            for p in [*sorted(ROOT.glob("*.py")), ROOT.parents[1] / "dense_rollout.py", ROOT.parents[1] / "evaluate.py"]
        },
        "fit_sha256": _sha(Path(__file__)),
        "closed_sha256": _sha(ROOT / "closed.py"),
        "restart_sha256": _sha(args.resume) if args.resume else None,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": str(fit.device),
        "gpu": torch.cuda.get_device_name(fit.device) if fit.device.type == "cuda" else None,
    }
    write_json(args.out / "config.json", config)
    print(json.dumps(config), flush=True)
    t0 = time.perf_counter()
    if fit.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(fit.device)
    graph = None
    if args.graph:
        if fit.device.type != "cuda":
            raise ValueError("CUDA graph requires GPU")
        from .capture import Steps

        graph = Steps(fit, theta, args, branch)
    clip_counts = [0, 0]
    period = 0
    with (args.out / "log.jsonl").open("x") as stream:
        for update in range(start, fit.max_updates + 1):
            row = {"update": update}
            if update > start:
                lr = _lr(update)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                model.net.train()
                for opt in opts:
                    opt.zero_grad(set_to_none=True)
                trajectories, starts = fit.windows.sample(args.batch, rng)
                fit.windows.record(trajectories, starts)
                row.update(_primary(fit, trajectories, starts, theta, args, update, graph))
                diag = (update % 100 == 0 and update > 300) or bool(args.smoke_steps)
                if diag:
                    saved_wm = _snapshot(params)
                    saved_theta = _snapshot([theta])
                extra = _feedback(theta, trajectories, starts, args, branch, update, graph)
                if diag:
                    row["wm_branch_grad"] = _gradient_metrics(params, saved_wm)
                    row["theta_branch_grad"] = _gradient_metrics([theta], saved_theta)
                    del saved_theta, saved_wm
                row.update(extra)
                row.update(wm_lr=lr, theta_lr=args.theta_lr)
                row["train_loss"] = row["open_loss"] + extra["closed_weight"] * extra["closed_loss"]
                if not any(p.grad is not None for p in params) or theta.grad is None:
                    raise RuntimeError(f"Missing joint gradients at update {update}")
                row["wm_grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
                row["theta_grad_norm"] = float(torch.nn.utils.clip_grad_norm_([theta], 10.0, error_if_nonfinite=True))
                theta_opt.step()
                with torch.no_grad():
                    raw = theta.detach().cpu().numpy()
                    if not np.isfinite(raw).all():
                        raise FloatingPointError(f"Nonfinite theta at update {update}")
                    projected = project_dense_theta(spec, raw, triangle_margin=MARGIN)
                    if not np.isfinite(projected).all():
                        raise FloatingPointError(f"Nonfinite projected theta at update {update}")
                    theta.copy_(torch.as_tensor(projected, device=fit.device, dtype=theta.dtype))
                optimizer.step()
                if not torch.stack([torch.isfinite(p).all() for p in params]).all():
                    raise FloatingPointError(f"Nonfinite WM at update {update}")
                clip_counts[0] += row["wm_grad_norm"] > 1.0
                clip_counts[1] += row["theta_grad_norm"] > 10.0
                period += 1
            last = update == fit.max_updates
            milestone = update in (300, 600, 800) or (args.smoke_steps and update == 1)
            if update == start or update % 100 == 0 or last or milestone:
                row["dev_joint_rmse_deg"] = fit.development(theta)
                row["sampled_starts_sha256"] = fit.windows.sampled.hexdigest()
                row["theta_boundary_fraction"] = float(np.mean(np.abs(theta.detach().cpu().numpy()) >= 1 - 1e-6))
                if period:
                    row.update(
                        clip_rate_interval=period,
                        wm_clip_rate=clip_counts[0] / period,
                        theta_clip_rate=clip_counts[1] / period,
                    )
                    period = 0
                    clip_counts = [0, 0]
            row["elapsed_s"] = time.perf_counter() - t0
            if fit.device.type == "cuda":
                row["peak_allocated_gib"] = torch.cuda.max_memory_allocated(fit.device) / 2**30
                row["peak_reserved_gib"] = torch.cuda.max_memory_reserved(fit.device) / 2**30
            line = json.dumps(row, allow_nan=False)
            print(line, file=stream, flush=True)
            if update % 10 == 0 or update <= start + 2 or last or args.smoke_steps:
                print(line, flush=True)
            if milestone and not last and update != start:
                _save(args, fit, spec, theta, opts, rng, row, settings, protocol)
    counts = (fit.max_updates, fit.max_updates)
    for opt, count in zip(opts, counts, strict=True):
        if bool(opt.state) != bool(count) or any(int(s["step"]) != count for s in opt.state.values()):
            raise RuntimeError("Optimizer step count mismatch")
    metadata = fit.metadata(fit.max_updates)
    metadata["saved_update"] = metadata.pop("best_update")
    metadata.update(wm_updates=counts[0], theta_updates=counts[1], split=args.split, excluded_clips=excluded)
    if not args.smoke_steps and metadata["sampled_starts_sha256"] != expected:
        raise RuntimeError("Unpaired main training starts")
    hashes = _save(args, fit, spec, theta, opts, rng, row, settings, protocol, metadata=metadata)
    receipt = {"config": config, "final": row, "paired_sha256": hashes, "fit_metadata": metadata}
    write_json(args.out / "receipt.json", receipt)
    print("Complete", json.dumps(hashes), flush=True)


if __name__ == "__main__":
    _run(_args())
