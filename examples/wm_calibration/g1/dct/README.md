<!--
SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
SPDX-License-Identifier: CC-BY-4.0
-->

# G1 joint calibration with policy feedback

[Train](fit.py) the LAFAN E8 world model and 326 physical parameters together.
The default reproduces the settings of `R4_DCT33_128_TB40`, selected by the
smaller of the two error reductions on four complete motions withheld from
SysID. This is a research checkpoint. It fell short of the 60% target on
that split. The original four test motions have no acceptance result for
this recipe.

## Run from the repository root

Use a Python environment with the G1 tracking task, SuperMimic, PyTorch,
MuJoCo, PyYAML, NumPy and OpenUSD Python bindings (`pxr`). The
[reference manifest](reference.json) lists the recorded versions, task
source hashes, input identities and original output digests. The recorded
training device was an NVIDIA L40S. The training loop uses CUDA graphs
and requires a single visible CUDA device for the reference settings.

Supply the project's archived `bptt20` input case through `G1_CASE` and
the training interpreter through `G1_PYTHON`. Keep the original case
layout. The required inputs total about 878 MB excluding additional MJCF
assets. Obtain them from the same controlled experiment archive used for
the 20 ms G1 case. Git contains code and fingerprints only.

- `protocol.json`, `code_sha256.json`, `target.json` and `schedule.json`
- `cfgs/sim_cfgs.yaml`, `cfgs/robot/ideal.json` and `cfgs/robot/ideal.usd`
- `models/pre_E8/` and `models/pre_E0/`, each with `model_config.json`
  and `world_model.pt`
- `datasets/sysid_ovphysx/r0/` with `metadata.json`, `index.npy`,
  `states.npy` and `actions.npy`
- `assets/policy.pt`, `assets/g1_description/` with the 29-DOF MJCF and
  its dependencies, and all 40 motion files under `assets/lafan1_g1/`

Check the case before training. The first command only needs the standard
library and NumPy. The second exercises delayed open-loop scoring and the
128-step policy branch on eight CPU rows, including a paired USD export.

```bash
uv run python -m examples.wm_calibration.g1.dct.fit --case "$G1_CASE" --check-inputs
uv run --no-project --python "$G1_PYTHON" python -m examples.wm_calibration.g1.dct.fit \
  --case "$G1_CASE" --device cpu --smoke-steps 1 --out runs/g1-dct-smoke
```

Use a fresh output directory for each run. The default seed is 101.

```bash
# H33, 32 training motions, four complete motions held out from SysID
uv run --no-project --python "$G1_PYTHON" python -m examples.wm_calibration.g1.dct.fit \
  --case "$G1_CASE" --out runs/g1-dct33-holdout

# H32, 36 training motions, central development segments
uv run --no-project --python "$G1_PYTHON" python -m examples.wm_calibration.g1.dct.fit \
  --case "$G1_CASE" --horizon 32 --split 36 --out runs/g1-dct32-dev
```

Use `--horizon 33 --split 36` for the H33 development fit. The
[window sampler](../../dense_rollout.py) reserves the central 10% with a
50-step guard on each side. Both splits exclude the original four test
motions. Split 32 additionally removes `dance2_subject3`, `jumps1_subject5`,
`run2_subject1` and `walk1_subject2` before sampling. E8 pretraining and
earlier development screening included motions with these names.

## Training and outputs

- Load E8 at update 30,000 and initialize physical parameters at nominal
  values. Freeze the E8 normalizers, E0 loss scales and policy weights.
  Use body-frame gyro, 29 joint angles and 29 joint speeds for the Huber
  loss with threshold 2. Initialization uses recorded full state history.
- Sample 1,024 starts per update at a 20 ms control period. Use 28 history
  steps and uniform time weights. The first 300 updates score open loop only.
- From update 301, score 896 starts immediately and roll the last 128 for
  24 extra steps with recorded actions before scoring. Detach the extra
  rollout. The open horizon is 33 steps by default.
- On the first 128 starts, run the [frozen policy](closed.py) continuously
  for 128 scored steps. Detach the state, history and observations between
  chunks of 40, 40, 40 and 8 steps. Keep gradients through policy inputs.
  Ramp the feedback coefficient from 0 at update 300 to 0.5 at update 400.
- Train for 1,000 updates. Use AdamW for E8 with 50 warmup updates,
  peak learning rate 0.00005, cosine decay to 0.000005, weight decay 0.01
  and gradient norm limit 1. Use Adam for physical parameters with learning
  rate 0.01, gradient norm limit 10 and projection to feasible parameters.

Keep `final/world_model.pt`, `final/model_config.json`,
`final/theta_final.npy` and `final/calibrated.usd` together. The trainer
checks USD readback and writes `receipt.json` with the output hashes.
For a matching interrupted job, supply `--resume` with a saved
`step0300/restart.pt`, `step0600/restart.pt` or `step0800/restart.pt`
and choose a new output directory. The sampler verifies the restart prefix
and the entire sequence of training starts.

## Recorded comparisons

Each row uses a separate fit. The reference is the same frozen policy on
Newton Ideal for the indicated split. Values are pooled 29-joint angle
RMSE in degrees. Open loop scores 100 consecutive post-action steps in
each window. Closed loop runs continuously after 28 history steps in
each evaluation segment.

| Recipe | Evaluation | Open RMSE | Closed RMSE | Open reduction | Closed reduction |
|---|---|---:|---:|---:|---:|
| H33, split 32 | Four complete motions | 4.299° | 1.504° | 59.48% | 55.20% |
| H33, split 36 | Central development segments | 4.044° | 1.202° | 64.11% | 61.79% |
| H32, split 36 | Central development segments | 4.099° | 1.154° | 63.63% | 63.31% |

The whole-motion baseline was 10.608578° open and 3.357656° closed.
All 18,900 open and 48,697 closed frames were covered. The development
baseline was 11.267824° open and 3.145644° closed. The trainer reports
a separate 32-step diagnostic. The archived comparisons above require
the original evaluation protocol and cannot be inferred from that diagnostic.
