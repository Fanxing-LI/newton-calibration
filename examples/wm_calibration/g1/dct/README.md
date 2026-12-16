<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# G1 identification from 50 Hz onboard recordings

Fit the 20 ms LAFAN E8 world model and 326 physical parameters together.
[Training](fit.py) reads the 13 recordings in `train/`. [Evaluation](evaluate.py)
reads the two recordings in `eval/`. Both accept the same [NPZ format](#record-one-motion).
A robot logger can write these files directly. [OvPhysX collection](collect.py)
is an optional way to generate a simulated target.

| Split | Motions | Actions at 50 Hz | Recorded time |
| --- | ---: | ---: | ---: |
| [Train](../sysid_datasets_train/manifest.json) | 13 independent prefixes | 24,000 | 8 min |
| [Test](../sysid_datasets_eval/manifest.json) | Complete walk and run | 24,955 | 8 min 19.1 s |

The two test motions were excluded from SysID gradients. They informed the
choice of the short motion set and training settings. Use additional unseen
motions and policies to measure generalization.

## Prepare the inputs

Run the commands below from the repository root. Set `G1_CASE` to the case
directory and `G1_PYTHON` to a Python interpreter with the tracking dependencies.
The [reference file](reference.json) lists asset fingerprints, runtime versions,
source revisions and the 61 frozen loss scales. The required fit assets are

```text
case/
  assets/policy.pt
  assets/g1_description/g1_29dof.xml  (with the referenced meshes)
  cfgs/robot/ideal.json
  cfgs/robot/ideal.usd
  models/pre_E8/model_config.json
  models/pre_E8/world_model.pt
```

Use the physics-conditioned E8 checkpoint at update 30,000. The nominal USD
defines the physical parameterization and supplies the export geometry.
All target observations come from the recordings. The E0 checkpoint supplied
only the frozen loss scales, which are included in the reference file.
Robot assets, weights and motion data remain external inputs under their
source licenses.

Use an existing prepared motion directory, or run [prepare](prepare.py)
with the 15 full G1-retargeted LAFAN1 CSVs named in the manifests.
The exporter checks the SHA-256 of each source and each output. It writes
`collection.csv` and two directories, `sysid_datasets_train/` and
`sysid_datasets_eval/`. Keep only the corresponding motion CSVs and manifest
inside each split. The policy scans all CSV and NumPy files recursively.

```bash
export G1_MOTIONS="$PWD/runs/g1-motions"
export G1_LOGS="$PWD/runs/g1-recordings"
uv run python -m examples.wm_calibration.g1.dct.prepare \
  --source "$G1_CASE/assets/lafan1_g1" --out "$G1_MOTIONS"
```

Each CSV row contains root position in meters, an xyzw quaternion, then
29 joint angles in radians at 30 Hz. Start every clip at reference frame
zero after an independent reset. Stop at the sheet's exclusive control
index. The final 0.2 s per training reference provides future goals only.
The policy resamples the reference at 50 Hz. Keep the entire CSV available
to the policy. Reset time and transitions between clips are excluded.

### Load the policy without simulator tasks

Training uses PyTorch with CUDA graphs, NumPy, MuJoCo kinematics, OpenUSD
Python bindings, Isaac Lab core utilities and the pinned SuperMimic tracking
modules. The full task package registers simulation environments at import.
To avoid that dependency, use the supplied standalone policy directory or
stage it from the matching Isaac Lab source tree with [policy_runtime](policy_runtime.py).
The helper checks the four source hashes and copies the license notices.
The revision alone may lack the tracking modules. Use the sources matching
`runtime.tracking_source` in the reference file.

```bash
export G1_POLICY="$PWD/runs/g1-policy"
uv run python -m examples.wm_calibration.g1.dct.policy_runtime \
  --source "$ISAACLAB_ROOT" --out "$G1_POLICY"
```

Use the standalone directory on `PYTHONPATH` only for NeRD fitting and
evaluation. Simulation commands need the complete tracking environment.

## Record one motion

For a clip with `T` actions, save `$G1_LOGS/train/<name>.npz` or
`$G1_LOGS/eval/<name>.npz`. Record state zero immediately before the first
action. Action `i` takes state `i` to state `i+1`. Save the last state
before any reset. Synchronize to the policy clock before export. The loader
rejects missing samples, nonfinite values, shape or joint order mismatches,
and clock deviations above 0.1 ms from the 20 ms grid. It cannot verify
which controller ran or the reference phase from the file name.

| Key | Shape | Convention |
| --- | --- | --- |
| `time_s` | `(T+1,)` | Seconds, float64, arbitrary initial time |
| `joint_names` | `(29,)` | Unicode strings in the exact `ideal.json` joint order |
| `joint_position` | `(T+1,29)` | Estimated physical angles in radians, aligned with the model joint zeros |
| `joint_velocity` | `(T+1,29)` | Angular rates in rad/s |
| `orientation_xyzw` | `(T+1,4)` | Unit quaternion rotating pelvis link vectors into the reference-aligned world frame |
| `base_height` or `base_position` | `(T+1,)` or `(T+1,3)` | Pelvis origin height above the flat floor or world position in meters |
| `linear_velocity_body` or `linear_velocity` | `(T+1,3)` | Pelvis origin velocity in pelvis or world axes, m/s |
| `gyro` or `angular_velocity` | `(T+1,3)` | Pelvis angular velocity in pelvis or world axes, rad/s |
| `actions` | `(T,29)` | Raw SuperMimic outputs in policy order before scaling, clipping and PD target conversion |

Supply exactly one field from each alternative pair. Use float32 signals
and numeric arrays that load with `allow_pickle=False`. For example, a
synchronized onboard logger can export a training episode as follows.

```python
import json
from pathlib import Path

import numpy as np

joints = json.loads((Path(case) / "cfgs/robot/ideal.json").read_text())["joints"]
assert list(logger_joint_names) == joints
path = Path(logs) / "train" / f"{motion_name}.npz"
path.parent.mkdir(parents=True, exist_ok=True)
np.savez(
    path,
    time_s=np.asarray(sample_times_s, dtype=np.float64),
    joint_names=np.asarray(joints),
    joint_position=q_rad,
    joint_velocity=dq_rad_s,
    orientation_xyzw=pelvis_xyzw,
    base_height=height_m,
    linear_velocity_body=pelvis_velocity_m_s,
    gyro=pelvis_gyro_rad_s,
    actions=raw_policy_actions,
)
```

Keep the pelvis heading aligned with the reference. Transform any sensor
mounted on another link to the pelvis link, accounting for relative motion
and the velocity of the measurement point. Use onboard estimates of height
and velocity. The model needs them for its history and foot contact features.
It can use zero horizontal coordinates on flat terrain. Only body gyro,
joint angles and joint rates enter the supervised residual.

Use angles in the mechanical joint convention. The feedback policy computes
`q - default_q - offset` internally. Passing centered policy observations as
joint angles would subtract these terms twice. Correct known encoder zero
errors consistently before export. The simulated benchmark does not establish
that unknown encoder offsets can be separated from biased sensor readings.

## Train and evaluate

Use new output directories. Validate each training dataset with NumPy first.
Training reads neither the test logs nor simulator target parameters.

```bash
uv run python -m examples.wm_calibration.g1.dct.fit \
  --case "$G1_CASE" --motions "$G1_MOTIONS" --recordings "$G1_LOGS" --check-inputs

PYTHONPATH="$G1_POLICY" uv run --no-project --python "$G1_PYTHON" python \
  -m examples.wm_calibration.g1.dct.fit --case "$G1_CASE" \
  --motions "$G1_MOTIONS" --recordings "$G1_LOGS" --out runs/g1-fit

PYTHONPATH="$G1_POLICY" uv run --no-project --python "$G1_PYTHON" python \
  -m examples.wm_calibration.g1.dct.evaluate --case "$G1_CASE" \
  --motions "$G1_MOTIONS" --recordings "$G1_LOGS" \
  --model runs/g1-fit/final --out runs/g1-eval
```

Keep `world_model.pt`, `model_config.json`, `theta_final.npy` and
`calibrated.usd` together in `final/`. Evaluation checks their identity
and reads back the physical parameters from USD. `receipt.json` records
coverage, failures, input fingerprints and joint RMSE in degrees. A failed
or incomplete rollout invalidates the benchmark.

### E25 training settings

| Parameter | Setting |
| --- | --- |
| Initialization | LAFAN E8, nominal USD vector, frozen normalizers and policy |
| Updates and seed | 700 updates, seed 101, final checkpoint |
| Sampling | 1,024 windows per update, uniform with replacement over 22,817 valid starts |
| History | 28 measured state and action pairs preceding the initial state |
| Open loop | 40 predicted steps, uniform weights, recorded actions |
| Policy feedback | 64 steps, truncate gradients every 32 steps, first 128 windows |
| World model | AdamW, weight decay 0.01, clip norm 1, 50-step linear warmup to 3.5e-5 and cosine decay to 3.5e-6 |
| Physical parameters | Adam, learning rate 0.01, clip norm 10, feasible inertia projection after every step |
| Loss | Mean Huber with delta 2 on 61 scaled sensor channels |

Updates 1–300 use the open loss alone. Starting at 301, the last 128 open
windows first roll forward for 24 unscored steps and detach the resulting
state and history. Feedback weight rises linearly from zero at update 300 to
0.5 at 400. Both branches fit the network and physical parameters. Every
training footprint stays within one reset. The sampling digest encodes pairs
of zero-based training manifest index and local start tick as little-endian
int64. GPU hardware and numerical kernels can affect long closed trajectories.

## Optional simulation and video

The [collector](collect.py) needs the full Isaac Lab tracking environment,
OvPhysX, the `simulation_files` listed in the reference file and
`assets/g1_usd/` with its USD payloads. It checks physical parameter
readback and saves 50 Hz states and actions with 1 ms physics substeps.
The [renderer](render.py) needs the MJCF, MuJoCo, Pillow, DejaVu fonts and
FFmpeg with libx264. Its native-speed videos show reference kinematics.
They exclude the terminal sample and lookahead frames.

```bash
uv run --no-project --python "$G1_PYTHON" python \
  -m examples.wm_calibration.g1.dct.collect --case "$G1_CASE" \
  --motions "$G1_MOTIONS" --out "$G1_LOGS"

MUJOCO_GL=egl uv run --no-project --python "$G1_PYTHON" python \
  -m examples.wm_calibration.g1.dct.render --case "$G1_CASE" \
  --motions "$G1_MOTIONS" --out runs/g1-videos
```

### Compare against Newton Ideal

The [Ideal runner](ideal.py) uses the nominal Newton robot, 1.25 ms physics
steps, the same frozen policy and the same recording files. It requires the
full Newton tracking task and the local ground USD. It averages per-motion
RMSE over three slot rotations and pools those averages by frame-weighted
root mean square.

- Open loop scores 100 post-action states per window after the warm history,
  with a stride of 256 controls. The two motions yield 97 windows and 9,700 frames.
- Closed loop scores state 28 through the last pre-action state. The policy
  generates every action after warmup. Both motions together cover 24,899 frames.

For a three-way comparison, evaluate the full-data model with the same
`evaluate` command and pass that replay directory as `G1_FULL_EVAL`.
The [comparison](compare.py) checks matched inputs and full coverage.
It reports the loss of reduction in percentage points as
`100 * (short_RMSE - full_RMSE) / ideal_RMSE`. The corresponding upper bounds
are `full_RMSE + 0.10 * ideal_RMSE` for open loop and
`full_RMSE + 0.05 * ideal_RMSE` for closed loop. Each motion and the pooled
result must pass both checks using the unrounded scores.

```bash
uv run --no-project --python "$G1_PYTHON" python \
  -m examples.wm_calibration.g1.dct.ideal --case "$G1_CASE" \
  --motions "$G1_MOTIONS" --recordings "$G1_LOGS" --out runs/g1-ideal

uv run python -m examples.wm_calibration.g1.dct.compare \
  --ideal runs/g1-ideal --full "$G1_FULL_EVAL" --short runs/g1-eval
```
