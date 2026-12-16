# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep training dependencies optional for input validation.

"""Fit the LAFAN E8 world model and G1 physical parameters to 50 Hz sensor recordings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from examples.wm_calibration.common import load_trained_world_model, read_json, sha256_file, write_json
from examples.wm_calibration.dense_rollout import (
    HISTORY,
    TRAIN_FOOTPRINT,
    DenseRollout,
    DenseWindows,
    normalizer_fingerprint,
    project_dense_theta,
)
from newton_calibration.world_model import USDParameterSpec

from .recordings import CONTROL_DT, MOTIONS, controller_paths, load_split

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Recipe:
    """Specify the selected E25 schedule in 20 ms control ticks and optimizer updates."""

    seed: int = 101
    updates: int = 700
    batch_size: int = 1024
    window: int = 40
    open_burnin: int = 24
    closed_horizon: int = 64
    closed_batch: int = 128
    tbptt: int = 32
    closed_weight: float = 0.5
    open_only_updates: int = 300
    ramp_updates: int = 100
    warmup_updates: int = 50
    wm_lr: float = 3.5e-5
    wm_weight_decay: float = 0.01
    wm_grad_clip: float = 1.0
    theta_lr: float = 0.01
    theta_grad_clip: float = 10.0
    inertia_triangle_margin: float = 1e-9


RECIPE = Recipe()


def _weight(update: int) -> float:
    """Ramp the policy term after open-only training."""
    progress = (update - RECIPE.open_only_updates) / RECIPE.ramp_updates
    return RECIPE.closed_weight * min(1.0, max(0.0, progress))


def _lr(update: int) -> float:
    """Warm up AdamW linearly, then decay to one tenth of the peak."""
    peak, warmup = RECIPE.wm_lr, RECIPE.warmup_updates
    if update <= warmup:
        return peak * update / warmup
    progress = (update - warmup) / (RECIPE.updates - warmup)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak / 10 + (peak - peak / 10) * cosine


def _backward(rows, starts, update, graph):
    """Delay scoring for the last eighth and apply feedback to the first eighth."""
    weight = _weight(update)
    if not weight:
        return {"open_loss": graph.primary(rows, starts), "closed_loss": 0.0, "closed_weight": 0.0}
    cut = 7 * RECIPE.batch_size // 8
    main = graph.primary(rows[:cut], starts[:cut], scale=7 / 8)
    late = graph.primary(rows[cut:], starts[cut:], burnin=RECIPE.open_burnin, scale=1 / 8)
    count = RECIPE.closed_batch
    closed = graph.feedback(rows[:count], starts[:count], weight)
    return {"open_loss": (7 * main + late) / 8, "closed_loss": closed, "closed_weight": weight}


def _save(args, fit, spec, theta, config, row):
    """Export a paired model and USD after checking the physical parameter round trip."""
    import torch
    from pxr import Usd

    from newton_calibration.world_model import export_perturbed_usd, flatten_base_usd, read_usd_physical, triangle_ok

    if normalizer_fingerprint(fit.model) != fit.normalizer_before:
        raise RuntimeError("Running normalizers changed during fitting")
    tmp = args.out / ".final.tmp"
    tmp.mkdir()
    model_config = fit.model.model_config()
    model_config["include_gyro"] = True
    torch.save(
        {
            "version": 2,
            "model": fit.model.state_dict(),
            "model_config": model_config,
            "update": row["update"],
            "metrics": {"loss": row["train_loss"]},
        },
        tmp / "world_model.pt",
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
    hashes = {name: sha256_file(tmp / name) for name in ("world_model.pt", "calibrated.usd", "theta_final.npy")}
    meta = {
        **model_config,
        "checkpoint": "world_model.pt",
        "checkpoint_sha256": hashes["world_model.pt"],
        "completed_updates": row["update"],
        "saved_update": row["update"],
        "selection": "final_only",
        "initial_sha256": config["initial_sha256"],
        "pretrained_update": 30000,
        "joint_optimization": config["recipe"],
        "fit_metadata": {
            **config["data"],
            "sample_count": row["update"] * RECIPE.batch_size,
            "sampled_starts_sha256": fit.windows.sampled.hexdigest(),
            "normalizer_sha256": fit.normalizer_before,
        },
        "elapsed_seconds": row["elapsed_s"],
        "paired_sha256": hashes,
        "usd_roundtrip_max_abs": err,
    }
    write_json(tmp / "model_config.json", meta)
    tmp.rename(args.out / "final")
    return hashes


def _train(args, fit, spec, config):
    import torch

    from .capture import Steps
    from .closed import ClosedLoop

    device = fit.device
    recipe = RECIPE
    params = list(fit.model.trainable_parameters())
    optimizer = torch.optim.AdamW(params, lr=recipe.wm_lr, weight_decay=recipe.wm_weight_decay)
    theta = torch.nn.Parameter(torch.as_tensor(spec.nominal_theta(), device=device, dtype=torch.float32))
    theta_opt = torch.optim.Adam([theta], lr=recipe.theta_lr)
    rng = np.random.default_rng(recipe.seed)
    branch = ClosedLoop(fit, controller_paths(args.case, args.motions, "train"))
    graph = Steps(fit, theta, branch, recipe)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", config)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    fit.model.net.train()
    with (args.out / "log.jsonl").open("x") as stream:
        for update in range(1, recipe.updates + 1):
            lr = _lr(update)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            theta_opt.zero_grad(set_to_none=True)
            rows, starts = fit.windows.sample(recipe.batch_size, rng)
            row = _backward(rows, starts, update, graph)
            row.update(update=update, wm_lr=lr, train_loss=row["open_loss"] + row["closed_weight"] * row["closed_loss"])
            if not any(p.grad is not None for p in params) or theta.grad is None:
                raise RuntimeError(f"Missing joint gradients at update {update}")
            row["wm_grad_norm"] = float(
                torch.nn.utils.clip_grad_norm_(params, recipe.wm_grad_clip, error_if_nonfinite=True)
            )
            row["theta_grad_norm"] = float(
                torch.nn.utils.clip_grad_norm_([theta], recipe.theta_grad_clip, error_if_nonfinite=True)
            )
            theta_opt.step()
            with torch.no_grad():
                raw = theta.detach().cpu().numpy()
                if not np.isfinite(raw).all():
                    raise FloatingPointError(f"Nonfinite theta at update {update}")
                projected = project_dense_theta(spec, raw, triangle_margin=recipe.inertia_triangle_margin)
                if not np.isfinite(projected).all():
                    raise FloatingPointError(f"Nonfinite projected theta at update {update}")
                theta.copy_(torch.as_tensor(projected, device=device, dtype=theta.dtype))
            optimizer.step()
            if not torch.stack([torch.isfinite(p).all() for p in params]).all():
                raise FloatingPointError(f"Nonfinite world model at update {update}")
            row["elapsed_s"] = time.perf_counter() - t0
            row["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
            line = json.dumps(row, allow_nan=False)
            print(line, file=stream, flush=True)
            if update % 10 == 0 or update in (1, 301):
                print(line, flush=True)

    for opt in (optimizer, theta_opt):
        if not opt.state or any(int(state["step"]) != recipe.updates for state in opt.state.values()):
            raise RuntimeError("Optimizer step count mismatch")
    hashes = _save(args, fit, spec, theta, config, row)
    write_json(args.out / "receipt.json", {"config": config, "final": row, "paired_sha256": hashes})
    print("Complete", json.dumps(hashes), flush=True)


def _run(args):
    reference = read_json(ROOT / "reference.json")
    for path, entry in reference["case_files"].items():
        if sha256_file(args.case / path) != entry["sha256"]:
            raise ValueError(f"Input hash mismatch for {path}")
    episodes = load_split(args.case, args.recordings, args.motions, "train")
    data = {
        "clips": [
            {
                "clip": ep.name,
                "controls": len(ep.actions),
                "control_grid_sha256": hashlib.sha256(ep.states.tobytes() + ep.actions.tobytes()).hexdigest(),
                "reference_sha256": sha256_file(ep.reference),
            }
            for ep in episodes
        ],
        "history": HISTORY,
        "sample_window": TRAIN_FOOTPRINT,
        "coordinates": "little-endian int64 (zero-based train manifest index, control tick)",
        "control_dt": CONTROL_DT,
        "manifest_sha256": reference["motion_manifests_sha256"]["train"],
        "policy_sha256": reference["case_files"]["assets/policy.pt"]["sha256"],
    }
    if args.check_inputs:
        print(json.dumps({**data, "train_starts": len(DenseWindows(episodes).train)}, indent=2))
        return
    import torch

    torch.cuda.set_device(args.device)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(RECIPE.seed)
    model, _ = load_trained_world_model(args.case / "models/pre_E8", device=args.device)
    spec = USDParameterSpec.load(args.case / "cfgs/robot/ideal.json")
    fit = DenseRollout(model, episodes, reference)
    config = {
        "recipe": {
            **asdict(RECIPE),
            "wm_optimizer": "AdamW",
            "theta_optimizer": "Adam",
            "wm_min_lr": RECIPE.wm_lr / 10,
            "rollout_discount": 1.0,
            "loss": "mean Huber (delta 2) on scaled body gyro and joint positions and velocities",
            "initial_theta": "nominal",
        },
        "data": {**data, "train_starts": len(fit.windows.train)},
        "initial_sha256": reference["case_files"]["models/pre_E8/world_model.pt"]["sha256"],
        "loss_scale_sha256": reference["loss_scale"]["float32_le_sha256"],
        "normalizer_sha256": fit.normalizer_before,
        "implementation_sha256": {
            p.name: sha256_file(p)
            for p in [ROOT / name for name in ("fit.py", "closed.py", "capture.py", "recordings.py", "reference.json")]
            + [ROOT.parents[1] / "dense_rollout.py"]
        },
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(fit.device),
    }
    _train(args, fit, spec, config)


def main(argv=None):
    """Validate a recording directory or train a fresh E25 model."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True, help="G1 assets and pretrained model.")
    parser.add_argument("--recordings", type=Path, required=True, help="Parent of train/ and eval/ NPZ directories.")
    parser.add_argument("--motions", type=Path, default=MOTIONS, help="Parent of the prepared reference directories.")
    parser.add_argument("--out", type=Path, help="New training output directory.")
    parser.add_argument("--check-inputs", action="store_true", help="Validate assets and sensor logs using NumPy.")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    if not args.check_inputs and (args.out is None or args.out.exists()):
        parser.error("Training requires a new --out directory")
    _run(args)


if __name__ == "__main__":
    main()
