# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0


"""Step 4: Identify physical parameters with a frozen FlashNeRD world model and export a USD.

Runs constant-LR Huber Adam updates inside ``Tuning.run()`` and exports the calibrated
standalone USD to ``examples/wm_calibration/<case>/outputs/<out>.usd``. Optional L2
prior shrinkage toward nominal parameters can be enabled via ``--prior-blocks`` and
``--prior-weight`` (default weight ``1.0``, empty ``prior_blocks`` disables the prior).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from newton_calibration.world_model import (
    USDParameterSpec,
    dense_world_model_loss,
    export_perturbed_usd,
    fit_world_model_parameters,
    flatten_base_usd,
)

from .common import (
    TrajectoryCorpus,
    build_prior_mask,
    case_paths,
    load_trained_world_model,
    load_yaml,
    resolve_error_config,
)


def _allowed_intervals(n_starts: int, reserved_starts: list[int], num_obs: int) -> list[tuple[int, int]]:
    """Return half-open fit start intervals whose state footprints ``[f, f + num_obs]`` do not overlap dev windows."""
    if n_starts <= 0:
        return []
    forbidden = sorted((max(0, d - num_obs), min(n_starts, d + num_obs + 1)) for d in reserved_starts)
    cursor = 0
    intervals: list[tuple[int, int]] = []
    for lo, hi in forbidden:
        if cursor < lo:
            intervals.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < n_starts:
        intervals.append((cursor, n_starts))
    return intervals


class _StridedFitView:
    """Window-disjoint fit view using all non-heldout episodes while excluding dev-window state footprints."""

    def __init__(
        self,
        corpus: TrajectoryCorpus,
        intervals_by_ep: list[list[tuple[int, int]]],
        imagine_steps: int,
        loss_stride: int,
    ) -> None:
        self.corpus = corpus
        self.imagine_steps = int(imagine_steps)
        self.loss_stride = int(loss_stride)
        self.intervals = [np.asarray(ivs, dtype=np.int64).reshape(-1, 2) for ivs in intervals_by_ep]
        self.cumulative = [
            np.cumsum(ivs[:, 1] - ivs[:, 0], dtype=np.int64) if len(ivs) else np.zeros(0, dtype=np.int64)
            for ivs in self.intervals
        ]
        self.counts = np.asarray([int(c[-1]) if len(c) else 0 for c in self.cumulative], dtype=np.int64)
        if int(self.counts.sum()) <= 0:
            raise ValueError("No legal fit windows available for SysID after excluding development footprints")

    def map_starts(self, trajectories: np.ndarray, ranks: np.ndarray) -> np.ndarray:
        """Map compact per-episode fit ranks to actual observation-grid start coordinates."""
        traj = np.asarray(trajectories, dtype=np.int64)
        rk = np.asarray(ranks, dtype=np.int64)
        actual = np.empty_like(rk)
        for ep in np.unique(traj):
            mask = traj == ep
            r = rk[mask]
            cum = self.cumulative[int(ep)]
            idx = np.searchsorted(cum, r, side="right")
            prev = np.where(idx > 0, cum[np.maximum(idx - 1, 0)], 0)
            actual[mask] = self.intervals[int(ep)][idx, 0] + (r - prev)
        return actual

    def gather(self, trajectories: np.ndarray, starts: np.ndarray, window: int):
        actual = self.map_starts(trajectories, starts)
        return self.corpus.gather(trajectories, actual, window, loss_stride=self.loss_stride)

    def gather_with_history(self, trajectories: np.ndarray, starts: np.ndarray, window: int, history_len: int):
        actual = self.map_starts(trajectories, starts)
        return self.corpus.gather_with_history(trajectories, actual, window, history_len, loss_stride=self.loss_stride)


def _sample_uniform_windows(fit_view: _StridedFitView, batch: int, _window: int, rng) -> tuple[np.ndarray, np.ndarray]:
    cum = np.cumsum(fit_view.counts)
    ranks = rng.integers(int(cum[-1]), size=batch)
    traj = np.searchsorted(cum, ranks, side="right")
    prev = np.r_[0, cum[:-1]][traj]
    return traj.astype(np.int64), (ranks - prev).astype(np.int64)


def _build_disjoint_split(
    corpus: TrajectoryCorpus,
    *,
    imagine_steps: int,
    loss_stride: int,
    dev_windows_target: int,
    dev_grid_step: int,
    seed: int,
) -> tuple[_StridedFitView, np.ndarray]:
    """Select balanced grid-spaced dev windows across all non-heldout episodes and carve out only their footprints."""
    counts = corpus.starts(imagine_steps, loss_stride=loss_stride)
    available = [i for i in range(len(counts)) if counts[i] > 0]
    if not available:
        raise ValueError("No legal trajectories available for SysID")

    num_obs = imagine_steps // loss_stride
    grid_step = max(num_obs + 1, int(dev_grid_step) // loss_stride)
    rng = np.random.default_rng(seed)

    per_ep_base = max(1, int(dev_windows_target) // len(available))
    remainder = max(0, int(dev_windows_target) - per_ep_base * len(available))
    chosen_rows: list[tuple[int, int]] = []
    reserved_by_ep: dict[int, list[int]] = {ep: [] for ep in range(len(counts))}

    for idx_in_avail, ep in enumerate(available):
        n_starts = int(counts[ep])
        grid = np.arange(0, n_starts, grid_step, dtype=np.int64)
        max_for_ep = max(1, (n_starts // (2 * num_obs + 1)) // 2)
        quota = min(len(grid), max_for_ep, per_ep_base + (1 if idx_in_avail < remainder else 0))
        if quota <= 0:
            continue
        picks = np.sort(rng.choice(grid, size=quota, replace=False))
        for s in picks:
            s_int = int(s)
            chosen_rows.append((ep, s_int))
            reserved_by_ep[ep].append(s_int)

    if not chosen_rows:
        raise ValueError("No legal development windows available for SysID")
    chosen = np.asarray(chosen_rows, dtype=np.int64).reshape(-1, 2)
    chosen = chosen[np.lexsort((chosen[:, 1], chosen[:, 0]))]

    intervals_by_ep = [_allowed_intervals(int(counts[ep]), reserved_by_ep[ep], num_obs) for ep in range(len(counts))]
    return _StridedFitView(corpus, intervals_by_ep, imagine_steps, loss_stride), chosen


def run_sysid(
    sim_cfg_path: str | Path,
    *,
    model_dir: str | Path,
    target: int = 0,
    output_usd: str | Path | None = None,
    dataset_dir: str | Path | None = None,
    device: str | None = None,
    steps: int | None = None,
    imagine_steps: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    loss_type: str | None = None,
    huber_delta: float | None = None,
    grad_clip_norm: float | None = None,
    prior_weight: float | None = None,
    prior_blocks: list[str] | tuple[str, ...] | None = None,
    eval_every: int | None = None,
    development_windows: int | None = None,
    dev_grid_step: int | None = None,
    chunk_size: int | None = None,
    adam_epsilon: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run frozen-WM SysID and export a calibrated USD."""
    paths = case_paths(sim_cfg_path)
    sim_cfg = load_yaml(paths["sim_cfg"])
    spec = USDParameterSpec.load(paths["ideal_json"])
    sysid_cfg = dict(sim_cfg["sysid"])
    name = str(sim_cfg["system"]["name"])

    run_device = str(device or sim_cfg["sysid_sim"]["device"])
    model, model_meta = load_trained_world_model(model_dir, device=run_device)
    model_dt = float(model_meta["physics_dt"])

    target_dir = Path(dataset_dir).resolve() if dataset_dir else (paths["sysid_dataset"] / f"r{target}")
    preload_limit_bytes = int(float(sim_cfg["world_model"]["preload_limit_gb"]) * 1024**3)
    corpus = TrajectoryCorpus(
        target_dir,
        include_heldout=False,
        load_theta=False,
        step_dt=model_dt,
        preload_limit_bytes=preload_limit_bytes,
    )

    data_dt = float(corpus.record_dt)
    loss_stride = corpus.record_stride

    eff_steps = int(sysid_cfg["steps"] if steps is None else steps)
    eff_imagine = int(sysid_cfg["imagine_steps"] if imagine_steps is None else imagine_steps)
    eff_batch = int(sysid_cfg["batch_size"] if batch_size is None else batch_size)
    eff_lr = float(sysid_cfg["lr"] if lr is None else lr)
    eff_loss_type = str(sysid_cfg.get("loss_type", "huber") if loss_type is None else loss_type)
    eff_huber_delta = float(sysid_cfg.get("huber_delta", 2.0) if huber_delta is None else huber_delta)
    raw_clip = sysid_cfg.get("grad_clip_norm", 10.0) if grad_clip_norm is None else grad_clip_norm
    eff_grad_clip = None if raw_clip is None or float(raw_clip) <= 0 else float(raw_clip)
    eff_prior_weight = float(sysid_cfg.get("prior_weight", 1.0) if prior_weight is None else prior_weight)
    eff_prior_blocks = list(sysid_cfg.get("prior_blocks") or [] if prior_blocks is None else prior_blocks)
    prior_mask = build_prior_mask(spec, eff_prior_blocks) if eff_prior_weight > 0 else None

    eff_eval_every = int(sysid_cfg["eval_every"] if eval_every is None else eval_every)
    eff_dev_windows = int(sysid_cfg["development_windows"] if development_windows is None else development_windows)
    eff_dev_grid = int(sysid_cfg["dev_grid_step"] if dev_grid_step is None else dev_grid_step)
    eff_chunk = int(sysid_cfg["chunk_size"] if chunk_size is None else chunk_size)
    eff_eps = float(sysid_cfg["adam_epsilon"] if adam_epsilon is None else adam_epsilon)
    eff_seed = int(sysid_cfg["seed"] if seed is None else seed)

    fit_view, dev_windows = _build_disjoint_split(
        corpus,
        imagine_steps=eff_imagine,
        loss_stride=loss_stride,
        dev_windows_target=eff_dev_windows,
        dev_grid_step=eff_dev_grid,
        seed=eff_seed,
    )

    out_usd_path = Path(output_usd).resolve() if output_usd else (paths["outputs"] / f"{name}_r{target}.usd")
    fit_dir = out_usd_path.with_name(f"{out_usd_path.stem}_fit")
    if fit_dir.exists():
        raise FileExistsError(f"Fit artifact directory already exists: {fit_dir}")

    class _DevDataWrapper:
        """Bind loss_stride for development evaluation calls."""

        def __init__(self, base: TrajectoryCorpus, stride: int) -> None:
            self.base = base
            self.stride = stride
            self.data_sha256 = base.data_sha256

        def gather(self, trajectories, starts, window):
            return self.base.gather(trajectories, starts, window, loss_stride=self.stride)

        def gather_with_history(self, trajectories, starts, window, history_len):
            return self.base.gather_with_history(trajectories, starts, window, history_len, loss_stride=self.stride)

    def _loss_fn(
        m,
        d,
        trajs,
        starts,
        theta,
        dev,
        *,
        window=eff_imagine,
        loss_stride=loss_stride,
        loss_type=eff_loss_type,
        huber_delta=eff_huber_delta,
        grad=False,
    ):
        return dense_world_model_loss(
            m,
            d,
            trajs,
            starts,
            theta,
            dev,
            window=window,
            loss_stride=loss_stride,
            loss_type=loss_type,
            huber_delta=huber_delta,
            grad=grad,
            chunk=eff_chunk,
        )

    profile = {
        "schema_version": 1,
        "system": {
            "name": name,
            "state_dim": int(model_meta["state_dim"]),
            "action_dim": int(model_meta["action_dim"]),
            "parameter_dim": spec.dim,
            "observation_channels": int(model_meta["observation_channels"]),
            "loss_denominator": int(model_meta["loss_denominator"]),
        },
        "timing": {"physics_dt": model_dt, "control_dt": float(model_meta["control_dt"])},
        "dataset": {"development_windows": len(dev_windows)},
        "identification": {
            "steps": eff_steps,
            "batch_size": eff_batch,
            "window": eff_imagine,
            "loss_stride": loss_stride,
            "loss_type": eff_loss_type,
            "huber_delta": eff_huber_delta,
            "grad_clip_norm": eff_grad_clip,
            "prior_weight": eff_prior_weight,
            "learning_rate": eff_lr,
            "adam_betas": [float(b) for b in sysid_cfg["adam_betas"]],
            "adam_epsilon": eff_eps,
            "seed": eff_seed,
            "eval_every": eff_eval_every,
        },
    }
    error_cfg = resolve_error_config(sim_cfg, load_yaml(paths["error_cfg"]))
    tri_margin = float(error_cfg["inertia_triangle_margin"])
    floating_base = bool(model_meta["floating_base"])
    ref_steps = list(range(loss_stride, eff_imagine + 1, loss_stride))
    case: dict[str, Any] = {
        "model": model,
        "data": _DevDataWrapper(corpus, loss_stride),
        "fit": fit_view,
        "windows": dev_windows,
        "initial": spec.nominal_theta().astype(np.float32),
        "paths": {
            "model": Path(model_dir).resolve() / model_meta.get("checkpoint", "world_model.pt"),
            "ideal": paths["ideal_json"],
            "sim_cfg": paths["sim_cfg"],
        },
        "dense_loss": _loss_fn,
        "sample": _sample_uniform_windows,
        "map_starts": lambda fv, traj, starts, _w: fv.map_starts(traj, starts),
        "project_theta": lambda th: spec.project_valid(th, triangle_margin=tri_margin),
        "data_identity": corpus.data_sha256,
        "reference_steps": ref_steps,
        "uses_privileged_window_initial_state": floating_base,
        "sensor_observations_only": bool(sysid_cfg["sensor_only"]),
        "source_paths": [Path(__file__)],
    }
    if prior_mask is not None:
        case["prior_mask"] = prior_mask

    receipt = fit_world_model_parameters(
        case, fit_dir, settings=profile["identification"], device=run_device, profile=profile
    )
    theta_best = np.load(fit_dir / "theta_best.npy", allow_pickle=False)

    flat_layer = flatten_base_usd(paths["ideal_usd"])
    export_perturbed_usd(flat_layer, spec, theta_best, out_usd_path, store_theta=True)

    return {
        "system": name,
        "target": target,
        "model_dt": model_dt,
        "data_dt": data_dt,
        "loss_stride": loss_stride,
        "loss_type": eff_loss_type,
        "prior_weight": eff_prior_weight,
        "prior_blocks": eff_prior_blocks,
        "imagine_steps": eff_imagine,
        "supervised_steps": ref_steps,
        "optimizer_updates": receipt["optimizer_updates"],
        "best_iteration": receipt["best_iteration"],
        "initial_eval_loss": receipt["initial_eval_loss"],
        "best_eval_loss": receipt["best_eval_loss"],
        "final_eval_loss": receipt["final_eval_loss"],
        "output_usd": str(out_usd_path),
        "fit_dir": str(fit_dir),
    }


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to cfgs/sim_cfgs.yaml")
    parser.add_argument("--model", type=Path, required=True, help="Path to models/<name>/ directory")
    parser.add_argument("--target", type=int, default=0, help="Target index in datasets/sysid/r<target>/")
    parser.add_argument(
        "--output", type=Path, help="Output calibrated USD path (default: outputs/<name>_r<target>.usd)"
    )
    parser.add_argument("--dataset", type=Path, help="Optional override path to SysID target dataset directory")
    parser.add_argument("--device", type=str, help="Override Torch device (e.g., cuda:0)")
    parser.add_argument("--steps", type=int, help="Override Adam optimization steps")
    parser.add_argument("--imagine-steps", type=int, help="Override WM imagination horizon in model steps")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--lr", type=float, help="Override Adam learning rate")
    parser.add_argument("--loss-type", choices=("huber", "l2"), help="Override SysID residual penalty")
    parser.add_argument("--huber-delta", type=float, help="Override Huber threshold [std devs]")
    parser.add_argument("--grad-clip-norm", type=float, help="Override theta gradient norm clip (<=0 disables)")
    parser.add_argument("--prior-weight", type=float, help="Override L2 prior shrinkage weight (default: 1.0)")
    parser.add_argument(
        "--prior-blocks",
        type=str,
        nargs="*",
        help="Parameter blocks to regularize toward nominal values (default: empty, no prior)",
    )
    parser.add_argument("--eval-every", type=int, help="Override development evaluation interval")
    parser.add_argument("--development-windows", type=int, help="Override development window budget")
    parser.add_argument("--dev-grid-step", type=int, help="Override step grid spacing for dev windows")
    parser.add_argument("--chunk-size", type=int, help="Override forward/backward evaluation chunk size")
    parser.add_argument("--adam-epsilon", type=float, help="Override Adam epsilon")
    parser.add_argument("--seed", type=int, help="Override random seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    result = run_sysid(
        args.config,
        model_dir=args.model,
        target=args.target,
        output_usd=args.output,
        dataset_dir=args.dataset,
        device=args.device,
        steps=args.steps,
        imagine_steps=args.imagine_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        loss_type=args.loss_type,
        huber_delta=args.huber_delta,
        grad_clip_norm=args.grad_clip_norm,
        prior_weight=args.prior_weight,
        prior_blocks=args.prior_blocks,
        eval_every=args.eval_every,
        development_windows=args.development_windows,
        dev_grid_step=args.dev_grid_step,
        chunk_size=args.chunk_size,
        adam_epsilon=args.adam_epsilon,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
