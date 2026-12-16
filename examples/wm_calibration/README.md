<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# World-Model SysID Examples (Franka & G1)

A single robot-agnostic 5-step pipeline driven entirely by USD assets, one shared `examples/wm_calibration/error.yaml`, and per-robot `cfgs/sim_cfgs.yaml`. Every concrete numerical setting lives in YAML and can be overridden via CLI flags.

For G1 identification from 50 Hz onboard logs, use the [LAFAN E8 recipe](g1/dct/README.md).
It fits the world model and 326 physical parameters together. The recipe includes
13 short training motions, two evaluation motions and an optional OvPhysX collector.

## Pipeline Overview

| Step | Script | Inputs | Outputs |
| --- | --- | --- | --- |
| 1 | `generate_cfgs.py` | Base `.usd` + shared `error.yaml` + `cfgs/sim_cfgs.yaml` | `cfgs/robot/ideal.usd`, `ideal.json`, 5 `real_cfgs/<name>_i.usd`, 1024(+64) `rand_cfgs/<name>_i.usd` |
| 2 | `generate_datasets.py` | `cfgs/sim_cfgs.yaml` + generated USDs | Isaac Lab (Newton, 500 Hz physics) shards at 50 Hz in `datasets/wm/` and `datasets/sysid/r0..r4/` |
| 3 | `train_wm.py` | `cfgs/sim_cfgs.yaml` + `datasets/wm/` | 50 Hz `FlashNeRD` (`BackboneFlash` + `Muon` + noisy one-step L1): `models/<run>/world_model.pt`, `model_config.json`, `log.json` |
| 4 | `sysID.py` | `models/<run>/` + `datasets/sysid/r<i>/` + `cfgs/sim_cfgs.yaml` | Huber SysID -> calibrated `outputs/<name>.usd` + `<name>_fit/` |
| 5 | `evaluate.py` | `outputs/<name>.usd` + `ideal.usd` + optional truth USD | Isaac Lab + Newton evaluation report `outputs/<name>.md` and `outputs/<name>.json` |

## Prerequisites

Run all commands below from the repository root inside a Python environment with `newton-calibration`, `pyyaml`, `scipy`, `pxr` (OpenUSD), `torch`, and Isaac Lab + Newton installed (GPU required for Steps 2–5).

For **Franka**, no extra local files are needed (`FRANKA_PANDA_CFG` is loaded directly from `isaaclab_assets`). For **G1**, place its USD, tracking policy, kinematics MJCF, and motion clips in `examples/wm_calibration/g1/assets/` (already referenced by `examples/wm_calibration/g1/cfgs/sim_cfgs.yaml` and gitignored):

```text
examples/wm_calibration/g1/assets/
├── g1_usd/g1_29dof/g1_29dof.usda
├── g1_description/g1_29dof.xml
├── lafan1_g1/
└── policy.pt
```

---

## Step 1: Generate Standalone Perturbed USDs (`generate_cfgs.py`)

Reads the base USD (from `system.base_usd` in `sim_cfgs.yaml` or `--base-usd`) and perturbation bounds from the shared `examples/wm_calibration/error.yaml`, checks principal-inertia triangle inequalities, and writes self-contained full-copy binary `.usd` files.

```bash
# Franka
python -m examples.wm_calibration.generate_cfgs \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --overwrite

# G1
python -m examples.wm_calibration.generate_cfgs \
  --config examples/wm_calibration/g1/cfgs/sim_cfgs.yaml \
  --overwrite
```

- **Outputs**: `cfgs/robot/ideal.usd`, `cfgs/robot/ideal.json`, `cfgs/robot/real_cfgs/<name>_0..4.usd`, `cfgs/robot/rand_cfgs/<name>_0..1087.usd` (1024 train + 64 validation), plus `manifest.json` and `configs.npz`.

---

## Step 2: Generate WM and SysID Datasets (`generate_datasets.py`)

Simulates trajectories in Isaac Lab + Newton at 500 Hz physics (`physics_dt = 0.002 s`) and records control-boundary transitions at 50 Hz (`record_dt = control_dt = 0.02 s`; fine-rate `0.002 s` shards are also supported seamlessly by `train_wm.py` and `sysID.py` via automatic subsampling).

```bash
# Franka
python -m examples.wm_calibration.generate_datasets \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --split all \
  --device cuda:0

# G1
python -m examples.wm_calibration.generate_datasets \
  --config examples/wm_calibration/g1/cfgs/sim_cfgs.yaml \
  --split all \
  --device cuda:0
```

- **Outputs**: contiguous `states.npy`, `actions.npy`, `index.npy`, `metadata.json` shards under `datasets/wm/shard_*/` and `datasets/sysid/r0..r4/`.

---

## Step 3: Train the 50 Hz FlashNeRD World Model (`train_wm.py`)

Fits FP64-accumulated input, contact-probe, and output normalizers, then trains a 50 Hz (`model_dt = 0.02 s`) parameter-conditioned `FlashNeRD` (`BackboneFlash(spans=(4, 4, 4, 4))`, differentiable 8-sphere foot contact probes for G1, noisy one-step L1 loss with `noise = 0.1`, and `Muon + AdamW` with cosine annealing for `30,000` updates). Supports both single-GPU execution and multi-GPU `torchrun` DDP.

```bash
# Single GPU (Franka or G1)
python -m examples.wm_calibration.train_wm \
  --config examples/wm_calibration/g1/cfgs/sim_cfgs.yaml \
  --name g1_50hz \
  --device cuda:0

# Multi-GPU DDP (e.g. 8 GPUs)
torchrun --standalone --nproc_per_node=8 -m examples.wm_calibration.train_wm \
  --config examples/wm_calibration/g1/cfgs/sim_cfgs.yaml \
  --name g1_50hz
```

- **Outputs**: `examples/wm_calibration/<robot>/models/<name>/world_model.pt`, `model_config.json`, `log.json`.

---

## Step 4: Run World-Model SysID (`sysID.py`)

Loads the frozen 50 Hz `FlashNeRD` model, warms up causal attention history on observed frames, runs `800` constant-LR (`lr = 0.01`) Huber Adam updates inside `Tuning.run()`, and exports the best-development-loss standalone `.usd`.

```bash
python -m examples.wm_calibration.sysID \
  --config examples/wm_calibration/g1/cfgs/sim_cfgs.yaml \
  --model examples/wm_calibration/g1/models/g1_50hz \
  --target 0 \
  --output examples/wm_calibration/g1/outputs/g1_r0.usd \
  --device cuda:0
```

- **Outputs**: standalone calibrated USD at `outputs/<name>.usd` plus full `Tuning` receipts (`theta_best.npy`, `theta_last.npy`, `history.json`, `fit_receipt.json`) in `outputs/<name>_fit/`.

---

## Step 5: Evaluate the Calibrated USD (`evaluate.py`)

Evaluates open-loop (`2 s` / 100 control steps) and closed-loop tracking in Isaac Lab + Newton physics on the 4 held-out trajectories and writes `outputs/<name>.md` and `outputs/<name>.json`.

```bash
python -m examples.wm_calibration.evaluate \
  --config examples/wm_calibration/g1/cfgs/sim_cfgs.yaml \
  --usd examples/wm_calibration/g1/outputs/g1_r0.usd \
  --target 0 \
  --output examples/wm_calibration/g1/outputs/g1_r0_eval.md \
  --device cuda:0
```

---

## Fast End-to-End Smoke Test (Optional, ~1–2 Minutes on 1 GPU)

```bash
# 1. Generate 1 real + 2 train + 1 val USDs
python -m examples.wm_calibration.generate_cfgs \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --num-real 1 --num-rand 2 --num-val 1 --overwrite

# 2. Collect short 2 s episodes at 50 Hz
python -m examples.wm_calibration.generate_datasets \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --split all --targets 0 --episodes-per-config 2 --episodes-per-target 6 --duration-s 2.0 --device cuda:0

# 3. Train a tiny smoke 50 Hz FlashNeRD WM (10 updates)
python -m examples.wm_calibration.train_wm \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --name franka_smoke --max-updates 10 --batch-size 32 --window 16 --eval-every 5 --norm-samples 500 --smoke --device cuda:0

# 4. Run 10 SysID updates and export outputs/franka_smoke_r0.usd
python -m examples.wm_calibration.sysID \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --model examples/wm_calibration/franka/models/franka_smoke \
  --target 0 --steps 10 --imagine-steps 10 --batch-size 16 \
  --output examples/wm_calibration/franka/outputs/franka_smoke_r0.usd --device cuda:0

# 5. Evaluate in Isaac Lab + Newton physics
python -m examples.wm_calibration.evaluate \
  --config examples/wm_calibration/franka/cfgs/sim_cfgs.yaml \
  --usd examples/wm_calibration/franka/outputs/franka_smoke_r0.usd \
  --target 0 --rotations 1 --open-window-control-steps 40 --open-score-control-steps 20 \
  --output examples/wm_calibration/franka/outputs/franka_smoke_eval.md --device cuda:0
```

## Add Another Robot

Create `examples/wm_calibration/<my_robot>/cfgs/sim_cfgs.yaml` pointing `system.base_usd` to an Isaac Lab asset (`module:ATTR`) or local `.usd` file (reusing the shared `examples/wm_calibration/error.yaml`, with optional `error_overrides:` if needed) and run the same five commands—no Python edits are required.
