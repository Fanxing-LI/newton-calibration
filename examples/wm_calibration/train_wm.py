# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Load Torch only when training starts.

"""Step 3: Train a generic parameter-conditioned FlashNeRD world model.

Reads ``cfgs/sim_cfgs.yaml`` and ``datasets/wm/``, fits per-channel normalizers,
runs 50 Hz (default ``model_dt = 0.02 s``) one-step noisy L1 + Muon training
(single-GPU or multi-GPU ``torchrun`` DDP), and saves ``world_model.pt``,
``model_config.json``, and ``log.json`` under
``examples/wm_calibration/<case>/models/<name>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from newton_calibration.world_model import (
    USDParameterSpec,
    create_world_model,
    evaluate_world_model,
    fit_world_model_normalizers,
    run_world_model_training,
    world_model_evaluation_sets,
)

from .common import (
    TrajectoryCorpus,
    build_state_space,
    case_paths,
    extract_usd_contact_kinematics,
    load_yaml,
    sha256_file,
    write_json,
)


def _resolve_error_floor(wm_cfg: dict[str, Any], *, floating_base: bool, num_joints: int) -> list[float]:
    if "error_floor" in wm_cfg and wm_cfg["error_floor"] is not None:
        return [float(x) for x in wm_cfg["error_floor"]]
    if floating_base:
        root = [float(x) for x in wm_cfg["error_floor_root"]]
        q_floor = [float(wm_cfg["error_floor_joint_pos"])] * num_joints
        dq_floor = [float(wm_cfg["error_floor_joint_vel"])] * num_joints
        return root + q_floor + dq_floor
    return [float(wm_cfg["error_floor_joint_pos"])] * num_joints + [float(wm_cfg["error_floor_joint_vel"])] * num_joints


def train_world_model(
    sim_cfg_path: str | Path,
    *,
    model_name: str,
    dataset_dir: str | Path | None = None,
    device: str | None = None,
    model_dt: float | None = None,
    max_updates: int | None = None,
    batch_size: int | None = None,
    window: int | None = None,
    optimizer: str | None = None,
    lr: float | None = None,
    weight_decay: float | None = None,
    lr_schedule: str | None = None,
    warmup_updates: int | None = None,
    min_lr_ratio: float | None = None,
    noise: float | None = None,
    grad_clip_norm: float | None = None,
    floor_scale: float | None = None,
    eval_every: int | None = None,
    eval_batch: int | None = None,
    patience: int | None = None,
    min_improvement: float | None = None,
    prefetch_workers: int | None = None,
    norm_samples: int | None = None,
    amp_dtype: str | None = None,
    fixed_steps: bool | None = None,
    seed: int | None = None,
    smoke: bool = False,
) -> dict[str, Any]:
    """Train a parameter-conditioned FlashNeRD world model and publish its checkpoint."""
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        run_device = f"cuda:{local_rank}"
    else:
        rank, world_size, local_rank = 0, 1, 0

    paths = case_paths(sim_cfg_path)
    sim_cfg = load_yaml(paths["sim_cfg"])
    spec = USDParameterSpec.load(paths["ideal_json"])
    wm_cfg = dict(sim_cfg["world_model"])
    sys_cfg = sim_cfg["system"]

    if not ddp:
        run_device = str(device or sim_cfg["wm_sim"]["device"])

    out_dir = paths["models"] / model_name
    if rank == 0:
        if (out_dir / "world_model.pt").exists() or (out_dir / "model_config.json").exists():
            raise FileExistsError(f"Model directory already has artifacts: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
    if ddp:
        dist.barrier()

    eff_window = int(wm_cfg["window"] if window is None else window)
    global_batch = int(wm_cfg["batch_size"] if batch_size is None else batch_size)
    if global_batch % world_size != 0:
        raise ValueError(f"batch_size ({global_batch}) must be divisible by world_size ({world_size})")
    per_rank_batch = global_batch // world_size

    eff_opt = str(wm_cfg.get("optimizer", "muon") if optimizer is None else optimizer)
    eff_mode = str(wm_cfg.get("training_mode", "one_step"))
    eff_lr = float(wm_cfg["lr"] if lr is None else lr)
    eff_wd = float(wm_cfg.get("weight_decay", 0.01) if weight_decay is None else weight_decay)
    eff_lr_schedule = str(wm_cfg["lr_schedule"] if lr_schedule is None else lr_schedule)
    eff_warmup = int(wm_cfg["warmup_updates"] if warmup_updates is None else warmup_updates)
    eff_min_lr = float(wm_cfg["min_lr_ratio"] if min_lr_ratio is None else min_lr_ratio)
    eff_noise = float(wm_cfg.get("noise", 0.1) if noise is None else noise)
    eff_error_kind = str(wm_cfg.get("error_kind", "absolute"))
    eff_grad_clip = float(wm_cfg["grad_clip_norm"] if grad_clip_norm is None else grad_clip_norm)
    eff_floor_scale = float(wm_cfg["floor_scale"] if floor_scale is None else floor_scale)
    eff_updates = int(wm_cfg["max_updates"] if max_updates is None else max_updates)
    eff_fixed_steps = bool(wm_cfg["fixed_steps"] if fixed_steps is None else fixed_steps)
    eff_eval_every = int(wm_cfg["eval_every"] if eval_every is None else eval_every)
    eff_eval_batch = int(wm_cfg["eval_batch"] if eval_batch is None else eval_batch)
    eff_patience = int(wm_cfg["patience"] if patience is None else patience)
    eff_min_imp = float(wm_cfg["min_improvement"] if min_improvement is None else min_improvement)
    eff_prefetch = int(wm_cfg["prefetch_workers"] if prefetch_workers is None else prefetch_workers)
    eff_norm_samples = int(wm_cfg["norm_samples"] if norm_samples is None else norm_samples)
    eff_amp = wm_cfg["amp_dtype"] if amp_dtype is None else amp_dtype
    eff_seed = int(wm_cfg["seed"] if seed is None else seed)
    preload_limit_bytes = int(float(wm_cfg["preload_limit_gb"]) * 1024**3)
    target_model_dt = float(wm_cfg.get("model_dt", sim_cfg["wm_sim"]["control_dt"]) if model_dt is None else model_dt)

    wm_root = Path(dataset_dir).resolve() if dataset_dir else paths["wm_dataset"]
    cfg_npz = paths["rand_cfgs"] / "configs.npz"
    train_data = TrajectoryCorpus(
        wm_root,
        configs_npz=cfg_npz,
        splits=("train",),
        load_theta=True,
        step_dt=target_model_dt,
        preload_limit_bytes=preload_limit_bytes,
    )
    val_data = (
        TrajectoryCorpus(
            wm_root,
            configs_npz=cfg_npz,
            splits=("val", "test", "dev"),
            load_theta=True,
            step_dt=target_model_dt,
            preload_limit_bytes=preload_limit_bytes,
        )
        if rank == 0
        else None
    )
    if train_data.theta is None or (rank == 0 and val_data.theta is None):
        raise ValueError("WM training requires theta supervision in rand_cfgs/configs.npz")

    floating_base = bool(sys_cfg["floating_base"])
    error_floor = _resolve_error_floor(wm_cfg, floating_base=floating_base, num_joints=spec.num_joints)
    space = build_state_space(
        floating_base=floating_base,
        num_joints=spec.num_joints,
        error_floor=error_floor,
        sensor_only=bool(sim_cfg["sysid"]["sensor_only"]),
    )
    contact_kin = (
        extract_usd_contact_kinematics(paths["ideal_usd"], spec, wm_cfg.get("contact_probes"))
        if floating_base and wm_cfg.get("contact_probes")
        else None
    )

    torch.set_float32_matmul_precision("high")
    torch.manual_seed(eff_seed)
    model = create_world_model(
        space,
        action_dim=train_data.action_dim,
        parameter_dim=spec.dim,
        floor_scale=eff_floor_scale,
        amp_dtype=eff_amp,
        physics_dt=train_data.step_dt,
        control_dt=train_data.control_dt,
        temporal_attention_spans=wm_cfg["temporal_attention_spans"],
        head_count=int(wm_cfg.get("head_count", 8)),
        head_dim=int(wm_cfg.get("head_dim", 64)),
        ffn_dim=int(wm_cfg.get("ffn_dim", 1024)),
        readout_hidden_dim=int(wm_cfg.get("readout_hidden_dim", 256)),
        contact_kinematics=contact_kin,
        in_norm_eps=float(wm_cfg["in_norm_eps"]),
        out_norm_eps=float(wm_cfg["out_norm_eps"]),
        norm_max_count=float(wm_cfg["norm_max_count"]),
        feature_limit=float(wm_cfg.get("feature_limit", 10.0)),
        system_name=str(sys_cfg["name"]),
    ).to(run_device)

    theta_all = torch.as_tensor(train_data.theta, dtype=torch.float32, device=run_device)
    if rank == 0:
        fit_world_model_normalizers(
            model,
            train_data,
            theta_for_configs=lambda c: theta_all[torch.from_numpy(c).to(run_device)],
            device=run_device,
            samples=eff_norm_samples,
            chunk=int(wm_cfg["norm_chunk"]),
            seed=int(wm_cfg["norm_seed"]),
        )
    if ddp:
        for buf in model.buffers():
            dist.broadcast(buf, src=0)
        dist.barrier()

    eval_sets = None
    if rank == 0:
        eval_plan = {int(h): int(cnt) for h, cnt in wm_cfg["eval_horizons"].items()}
        eval_plan[eff_window] = int(wm_cfg["eval_window_count"])
        eval_sets = world_model_evaluation_sets(
            val_data,
            eff_window,
            seed=int(wm_cfg["eval_seed"]),
            smoke=smoke,
            eval_plan=eval_plan,
            min_stride=int(wm_cfg["eval_min_stride"]),
            smoke_windows=int(wm_cfg["smoke_eval_windows"]),
        )

    class _ForwardWrapper(torch.nn.Module):
        def __init__(self, inner: Any) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, states_seq: Any, actions_seq: Any, theta: Any) -> Any:
            return self.inner.forward_window(states_seq, actions_seq, theta)

    forward_mod = DistributedDataParallel(_ForwardWrapper(model), device_ids=[local_rank]) if ddp else None

    settings = {
        "window": eff_window,
        "batch": per_rank_batch,
        "global_batch": global_batch,
        "world_size": world_size,
        "training_mode": eff_mode,
        "optimizer": eff_opt,
        "lr": eff_lr,
        "weight_decay": eff_wd,
        "lr_schedule": eff_lr_schedule,
        "warmup_updates": eff_warmup,
        "min_lr_ratio": eff_min_lr,
        "noise": eff_noise,
        "error_kind": eff_error_kind,
        "grad_clip_norm": eff_grad_clip,
        "max_updates": eff_updates,
        "fixed_steps": eff_fixed_steps,
        "eval_every": eff_eval_every,
        "progress_every": int(wm_cfg["progress_every"]),
        "patience": eff_patience,
        "min_improvement": eff_min_imp,
        "seed": eff_seed + rank * 997,
        "prefetch_workers": eff_prefetch,
        "prefetch_queue_size": int(wm_cfg["prefetch_queue_size"]),
    }

    ckpt_path = out_dir / "world_model.pt"

    def _eval_callback() -> dict[str, float]:
        if ddp:
            dist.barrier()
        if rank == 0:
            ev = evaluate_world_model(
                model,
                val_data,
                eval_sets,
                theta_for_configs=lambda c: theta_all[torch.from_numpy(c).to(run_device)],
                device=run_device,
                window=eff_window,
                batch=eff_eval_batch,
            )
            loss_tensor = torch.tensor([ev["loss"]], dtype=torch.float64, device=run_device)
        else:
            ev = {}
            loss_tensor = torch.zeros(1, dtype=torch.float64, device=run_device)
        if ddp:
            dist.broadcast(loss_tensor, src=0)
            if rank != 0:
                ev = {"loss": float(loss_tensor.item())}
        return ev

    def save_best(metrics: dict[str, float], at_update: int, skipped: int) -> None:
        if rank != 0:
            return
        tmp = out_dir / "world_model.pt.tmp"
        torch.save(
            {
                "version": 2,
                "model": model.state_dict(),
                "model_config": model.model_config(),
                "update": at_update,
                "metrics": metrics,
                "skipped_total": skipped,
            },
            tmp,
        )
        tmp.replace(ckpt_path)

    def record_history(log: list[dict[str, Any]], entry: dict[str, Any]) -> None:
        if rank != 0:
            return
        write_json(out_dir / "log.json", log)
        print(json.dumps(entry), flush=True)

    started = time.perf_counter()
    try:
        result = run_world_model_training(
            model,
            train_data,
            theta_for_configs=lambda config_ids: theta_all[config_ids],
            evaluate=_eval_callback,
            save_checkpoint=save_best,
            record_history=record_history,
            settings=settings,
            device=run_device,
            sample_lock=False,
            progress=(
                (lambda upd, skip: print(json.dumps({"event": "progress", "update": upd, "skipped": skip}), flush=True))
                if rank == 0
                else None
            ),
            forward_module=forward_mod,
        )
        if rank == 0:
            model_meta = {
                **model.model_config(),
                "num_joints": spec.num_joints,
                "num_bodies": spec.num_bodies,
                "checkpoint": ckpt_path.name,
                "checkpoint_sha256": sha256_file(ckpt_path),
                "training": settings,
                "completed_updates": result["completed_updates"],
                "best_development_loss": result["best_development_loss"],
                "elapsed_seconds": time.perf_counter() - started,
                "dataset_dir": str(wm_root),
                "ideal_json": str(paths["ideal_json"]),
            }
            write_json(out_dir / "model_config.json", model_meta)
            return model_meta
        return {"status": "complete", "rank": rank}
    finally:
        if ddp:
            dist.destroy_process_group()


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to cfgs/sim_cfgs.yaml")
    parser.add_argument("--name", type=str, required=True, help="Model subfolder name under models/<name>/")
    parser.add_argument("--dataset", type=Path, help="Optional override path to WM dataset directory")
    parser.add_argument("--device", type=str, help="Override Torch device (e.g., cuda:0)")
    parser.add_argument("--model-dt", type=float, help="Override world-model frame step [s] (default: 0.02)")
    parser.add_argument("--max-updates", type=int, help="Override total optimizer updates")
    parser.add_argument("--batch-size", type=int, help="Override global batch size")
    parser.add_argument("--window", type=int, help="Override training window length in model steps")
    parser.add_argument("--optimizer", choices=("muon", "adamw", "adam"), help="Override optimizer")
    parser.add_argument("--lr", type=float, help="Override peak learning rate")
    parser.add_argument("--weight-decay", type=float, help="Override decoupled weight decay")
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), help="Override LR schedule")
    parser.add_argument("--warmup-updates", type=int, help="Override linear LR warmup updates")
    parser.add_argument("--min-lr-ratio", type=float, help="Override cosine minimum LR ratio")
    parser.add_argument("--noise", type=float, help="Override one-step Gaussian state-noise scale")
    parser.add_argument("--grad-clip-norm", type=float, help="Override gradient norm clip threshold")
    parser.add_argument("--floor-scale", type=float, help="Override error-floor scale multiplier")
    parser.add_argument("--eval-every", type=int, help="Override development evaluation cadence")
    parser.add_argument("--eval-batch", type=int, help="Override development evaluation batch size")
    parser.add_argument("--patience", type=int, help="Override early-stopping patience (when --early-stop)")
    parser.add_argument("--min-improvement", type=float, help="Override relative development loss improvement")
    parser.add_argument("--prefetch-workers", type=int, help="Override dataloader prefetch worker count")
    parser.add_argument("--norm-samples", type=int, help="Override normalizer transition sample count")
    parser.add_argument("--amp-dtype", choices=("bfloat16", "float16", "float32"), help="Override CUDA AMP dtype")
    parser.add_argument("--fixed-steps", dest="fixed_steps", action="store_true", default=None)
    parser.add_argument("--early-stop", dest="fixed_steps", action="store_false")
    parser.add_argument("--seed", type=int, help="Override training seed")
    parser.add_argument("--smoke", action="store_true", help="Allow reduced evaluation horizons for smoke runs")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    meta = train_world_model(
        args.config,
        model_name=args.name,
        dataset_dir=args.dataset,
        device=args.device,
        model_dt=args.model_dt,
        max_updates=args.max_updates,
        batch_size=args.batch_size,
        window=args.window,
        optimizer=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        lr_schedule=args.lr_schedule,
        warmup_updates=args.warmup_updates,
        min_lr_ratio=args.min_lr_ratio,
        noise=args.noise,
        grad_clip_norm=args.grad_clip_norm,
        floor_scale=args.floor_scale,
        eval_every=args.eval_every,
        eval_batch=args.eval_batch,
        patience=args.patience,
        min_improvement=args.min_improvement,
        prefetch_workers=args.prefetch_workers,
        norm_samples=args.norm_samples,
        amp_dtype=args.amp_dtype,
        fixed_steps=args.fixed_steps,
        seed=args.seed,
        smoke=args.smoke,
    )
    if meta.get("checkpoint"):
        print(json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
