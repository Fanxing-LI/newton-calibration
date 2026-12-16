# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: PLC0415 -- Keep optional Torch imports at execution boundaries.

"""Generic state spaces, conditional FlashNeRD world models, and strided dense loss.

Nothing in this module assumes a specific robot model or simulator. Fixed-base
and vector-state systems use :class:`EuclideanStateSpace`; floating-base
articulated systems use :class:`FloatingBaseStateSpace`; custom geometries may
subclass :class:`StateSpace`.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def _quat_xyzw_to_mat(q: Any) -> Any:
    """Convert xyzw quaternions ``[..., 4]`` to rotation matrices ``[..., 3, 3]``."""
    import torch

    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    x, y, z, w = q.unbind(-1)
    r00 = 1 - 2 * (y * y + z * z)
    r01 = 2 * (x * y - z * w)
    r02 = 2 * (x * z + y * w)
    r10 = 2 * (x * y + z * w)
    r11 = 1 - 2 * (x * x + z * z)
    r12 = 2 * (y * z - x * w)
    r20 = 2 * (x * z - y * w)
    r21 = 2 * (y * z + x * w)
    r22 = 1 - 2 * (x * x + y * y)
    return torch.stack((r00, r01, r02, r10, r11, r12, r20, r21, r22), dim=-1).reshape(*q.shape[:-1], 3, 3)


def _so3_exp(v: Any) -> Any:
    """Map rotation vectors ``[..., 3]`` to rotation matrices, smooth at zero."""
    import torch

    theta2 = (v * v).sum(-1, keepdim=True)
    theta = torch.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = torch.where(small, 1.0 - theta2 / 6.0, torch.sin(theta) / theta)
    b = torch.where(small, 0.5 - theta2 / 24.0, (1.0 - torch.cos(theta)) / (theta2 + 1e-12))
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).reshape(*v.shape[:-1], 3, 3)
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand_as(skew)
    return eye + a[..., None] * skew + b[..., None] * (skew @ skew)


def _mat_to_quat_xyzw(R: Any) -> Any:
    """Convert rotation matrices ``[..., 3, 3]`` to unit xyzw quaternions."""
    import torch

    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = r00 + r11 + r22

    # Four branch candidates avoid division near zero across all rotation angles.
    s0 = torch.sqrt((tr + 1.0).clamp_min(1e-12)) * 2.0
    q0 = torch.stack(((r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0, 0.25 * s0), dim=-1)

    s1 = torch.sqrt((1.0 + r00 - r11 - r22).clamp_min(1e-12)) * 2.0
    q1 = torch.stack((0.25 * s1, (r01 + r10) / s1, (r02 + r20) / s1, (r21 - r12) / s1), dim=-1)

    s2 = torch.sqrt((1.0 + r11 - r00 - r22).clamp_min(1e-12)) * 2.0
    q2 = torch.stack(((r01 + r10) / s2, 0.25 * s2, (r12 + r21) / s2, (r02 - r20) / s2), dim=-1)

    s3 = torch.sqrt((1.0 + r22 - r00 - r11).clamp_min(1e-12)) * 2.0
    q3 = torch.stack(((r02 + r20) / s3, (r12 + r21) / s3, 0.25 * s3, (r10 - r01) / s3), dim=-1)

    c0 = tr > 0.0
    c1 = (r00 > r11) & (r00 > r22)
    c2 = r11 > r22
    q = torch.where(c0.unsqueeze(-1), q0, torch.where(c1.unsqueeze(-1), q1, torch.where(c2.unsqueeze(-1), q2, q3)))
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _so3_log(R: Any) -> Any:
    """Map rotation matrices ``[..., 3, 3]`` to rotation vectors with finite zero derivative."""
    import torch

    q = _mat_to_quat_xyzw(R)
    xyz, w = q[..., :3], q[..., 3:4]
    sign = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w))
    xyz, w = xyz * sign, w * sign
    norm2 = (xyz * xyz).sum(-1, keepdim=True)
    norm = torch.sqrt(norm2 + 1e-12)
    angle = 2.0 * torch.atan2(norm, w.clamp_min(1e-12))
    small = norm2 < 1e-8
    scale = torch.where(small, 2.0 / w.clamp_min(1e-6), angle / norm)
    return xyz * scale


def _yaw_mat(R: Any) -> Any:
    """Extract heading (yaw-only) rotation from ``R`` via the projected x axis."""
    import torch

    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = torch.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), dim=-1).reshape(*R.shape[:-2], 3, 3)


def _mat_to_6d(R: Any) -> Any:
    """Return the continuous 6D rotation representation (first two columns flattened)."""
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def _slice_prediction(prediction: Any, step_indices: list[int]) -> Any:
    """Select time steps along axis 1 of either a tensor or a tuple of tensors."""
    if isinstance(prediction, tuple):
        return tuple(part[:, step_indices] for part in prediction)
    return prediction[:, step_indices]


def _penalty(norm_residual: Any, *, loss_type: str = "l2", huber_delta: float = 2.0) -> Any:
    """Compute elementwise squared or 2x-scaled Huber penalty matching L2 near zero."""
    import torch.nn.functional as F

    if loss_type == "l2":
        return norm_residual.square()
    if loss_type == "huber":
        if not math.isfinite(huber_delta) or huber_delta <= 0:
            raise ValueError("huber_delta must be finite and positive")
        return 2.0 * F.huber_loss(
            norm_residual, norm_residual.new_zeros(norm_residual.shape), reduction="none", delta=float(huber_delta)
        )
    raise ValueError(f"Unsupported loss_type: {loss_type!r} (expected 'l2' or 'huber')")


class StateSpace(ABC):
    """Abstract state algebra and observation objective for any dynamical system.

    Experimental: this base class may change without a deprecation period.
    """

    state_dim: int
    feature_dim: int
    increment_dim: int
    error_floor: tuple[float, ...]
    observation_channels: int
    loss_denominator: int

    @abstractmethod
    def unflatten(self, flat_state: Any) -> Any:
        """Convert a flat state tensor ``[..., state_dim]`` to the state algebra."""

    @abstractmethod
    def invariant_features(self, state: Any) -> Any:
        """Map a state in the algebra to world-model input features ``[..., feature_dim]``."""

    @abstractmethod
    def state_difference(self, initial: Any, following: Any) -> Any:
        """Return the state increment from ``initial`` to ``following`` ``[..., increment_dim]``."""

    @abstractmethod
    def apply_difference(self, state: Any, difference: Any) -> Any:
        """Integrate ``difference`` ``[..., increment_dim]`` onto ``state``."""

    def observation_errors(
        self,
        prediction: Any,
        reference: Any,
        *,
        output_std: Any,
        error_floor: Any,
        loss_type: str = "l2",
        huber_delta: float = 2.0,
    ) -> Any:
        """Return per-step normalized identification loss over observed channels."""
        import torch

        scale = torch.maximum(output_std.detach(), error_floor.detach())
        diff = self.state_difference(self.unflatten(reference.detach()), prediction)
        return _penalty(diff / scale, loss_type=loss_type, huber_delta=huber_delta).sum(-1) / self.loss_denominator

    def rmse_parts(self, prediction: Any, reference: Any) -> dict[str, Any]:
        """Return named per-step squared errors for training diagnostics."""
        diff = self.state_difference(self.unflatten(reference), prediction)
        return {"state": diff.square().mean(-1)}


class EuclideanStateSpace(StateSpace):
    """Vector-space state algebra for fixed-base arms and generic Euclidean systems.

    Experimental: this class may change without a deprecation period.

    Args:
        state_dim: Total dimension of the flat state vector.
        error_floor: Per-channel minimum normalization floor (length ``state_dim``)
            or a single positive scalar broadcast across all channels.
        observation_indices: Optional integer sequence selecting observed channels
            for SysID scoring. When ``None``, all ``state_dim`` channels are scored.
        loss_denominator: Positive divisor applied to the summed squared normalized
            residuals. Defaults to ``state_dim``.
        metric_slices: Optional mapping from diagnostic metric name to a channel
            slice used by :meth:`rmse_parts`.
    """

    def __init__(
        self,
        state_dim: int,
        *,
        error_floor: float | Sequence[float] = 1e-2,
        observation_indices: Sequence[int] | None = None,
        loss_denominator: int | None = None,
        metric_slices: Mapping[str, slice] | None = None,
    ) -> None:
        if isinstance(state_dim, bool) or not isinstance(state_dim, int) or state_dim < 1:
            raise ValueError("state_dim must be a positive integer")
        if isinstance(error_floor, (int, float)) and not isinstance(error_floor, bool):
            floors = (float(error_floor),) * state_dim
        else:
            floors = tuple(float(value) for value in error_floor)
        if len(floors) != state_dim or any(not math.isfinite(value) or value <= 0 for value in floors):
            raise ValueError("error_floor must provide positive finite values matching state_dim")
        if observation_indices is None:
            indices: tuple[int, ...] | None = None
            obs_count = state_dim
        else:
            indices = tuple(int(i) for i in observation_indices)
            if not indices or any(not 0 <= i < state_dim for i in indices) or len(set(indices)) != len(indices):
                raise ValueError("observation_indices must contain unique indices in [0, state_dim)")
            obs_count = len(indices)
        denom = state_dim if loss_denominator is None else loss_denominator
        if isinstance(denom, bool) or not isinstance(denom, int) or denom < obs_count:
            raise ValueError("loss_denominator must be an integer >= observation_channels")
        self.state_dim = state_dim
        self.feature_dim = state_dim
        self.increment_dim = state_dim
        self.error_floor = floors
        self.observation_indices = indices
        self.observation_channels = obs_count
        self.loss_denominator = denom
        self.metric_slices = dict(metric_slices or {})

    def unflatten(self, flat_state: Any) -> Any:
        if flat_state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected state width {self.state_dim}, got {flat_state.shape}")
        return flat_state

    def invariant_features(self, state: Any) -> Any:
        return state

    def state_difference(self, initial: Any, following: Any) -> Any:
        return following - initial

    def apply_difference(self, state: Any, difference: Any) -> Any:
        if difference.shape[-1] != self.increment_dim:
            raise ValueError(f"Expected increment width {self.increment_dim}, got {difference.shape}")
        return state + difference

    def observation_errors(
        self,
        prediction: Any,
        reference: Any,
        *,
        output_std: Any,
        error_floor: Any,
        loss_type: str = "l2",
        huber_delta: float = 2.0,
    ) -> Any:
        import torch

        residual = prediction - reference.detach()
        scale = torch.maximum(output_std.detach(), error_floor.detach())
        if self.observation_indices is not None:
            index = torch.as_tensor(self.observation_indices, dtype=torch.long, device=residual.device)
            residual = residual.index_select(-1, index)
            scale = scale.index_select(-1, index)
        return _penalty(residual / scale, loss_type=loss_type, huber_delta=huber_delta).sum(-1) / self.loss_denominator

    def rmse_parts(self, prediction: Any, reference: Any) -> dict[str, Any]:
        if not self.metric_slices:
            return super().rmse_parts(prediction, reference)
        diff_sq = (prediction - reference).square()
        return {name: diff_sq[..., region].mean(-1) for name, region in self.metric_slices.items()}


class FloatingBaseStateSpace(StateSpace):
    """Generic SE(3) floating-base articulated state space for any joint count.

    Experimental: this class may change without a deprecation period.
    Flat state layout ``[13 + 2 * num_joints]``:
    ``root_pos(3) [m]``, ``root_quat_xyzw(4)``, ``root_lin_vel_w(3) [m/s]``,
    ``root_ang_vel_w(3) [rad/s]``, ``joint_pos(num_joints) [rad]``,
    ``joint_vel(num_joints) [rad/s]``.

    Args:
        num_joints: Number of articulated joints.
        error_floor: Optional per-increment-channel floor of length
            ``12 + 2 * num_joints``.
        sensor_only: When ``True``, :meth:`observation_errors` supervises only
            onboard-observable channels: body-frame gyro (3), joint positions,
            and joint velocities, divided by ``12 + 2 * num_joints``.
    """

    def __init__(
        self,
        num_joints: int,
        *,
        error_floor: Sequence[float] | None = None,
        sensor_only: bool = True,
    ) -> None:
        if isinstance(num_joints, bool) or not isinstance(num_joints, int) or num_joints < 1:
            raise ValueError("num_joints must be a positive integer")
        self.num_joints = num_joints
        self.state_dim = 13 + 2 * num_joints
        self.feature_dim = 13 + 2 * num_joints
        self.increment_dim = 12 + 2 * num_joints
        self.sensor_only = bool(sensor_only)
        self.observation_channels = (3 + 2 * num_joints) if self.sensor_only else self.increment_dim
        self.loss_denominator = self.increment_dim
        if error_floor is None:
            root_floor = (0.003,) * 3 + (0.005,) * 3 + (0.02,) * 3 + (0.05,) * 3
            floors = root_floor + (0.003,) * num_joints + (0.05,) * num_joints
        else:
            floors = tuple(float(value) for value in error_floor)
        if len(floors) != self.increment_dim or any(not math.isfinite(value) or value <= 0 for value in floors):
            raise ValueError(f"error_floor must have {self.increment_dim} positive finite entries")
        self.error_floor = floors

    def unflatten(self, flat_state: Any) -> tuple[Any, ...]:
        if flat_state.shape[-1] != self.state_dim:
            raise ValueError(f"Expected floating-base state width {self.state_dim}, got {flat_state.shape}")
        nj = self.num_joints
        return (
            flat_state[..., 0:3],
            _quat_xyzw_to_mat(flat_state[..., 3:7]),
            flat_state[..., 7:10],
            flat_state[..., 10:13],
            flat_state[..., 13 : 13 + nj],
            flat_state[..., 13 + nj : 13 + 2 * nj],
        )

    def invariant_features(self, state: Any) -> Any:
        import torch

        p, R, v, w, q, dq = state
        H = _yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                p[..., 2:3],
                _mat_to_6d(H.transpose(-1, -2) @ R),
                (Rt @ v.unsqueeze(-1)).squeeze(-1),
                (Rt @ w.unsqueeze(-1)).squeeze(-1),
                q,
                dq,
            ),
            dim=-1,
        )

    def state_difference(self, initial: Any, following: Any) -> Any:
        import torch

        p, R, v, w, q, dq = initial
        p1, R1, v1, w1, q1, dq1 = following
        Ht = _yaw_mat(R).transpose(-1, -2)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                (Ht @ (p1 - p).unsqueeze(-1)).squeeze(-1),
                _so3_log(Rt @ R1),
                (Rt @ (v1 - v).unsqueeze(-1)).squeeze(-1),
                (Rt @ (w1 - w).unsqueeze(-1)).squeeze(-1),
                q1 - q,
                dq1 - dq,
            ),
            dim=-1,
        )

    def apply_difference(self, state: Any, difference: Any) -> tuple[Any, ...]:
        if difference.shape[-1] != self.increment_dim:
            raise ValueError(f"Expected increment width {self.increment_dim}, got {difference.shape}")
        p, R, v, w, q, dq = state
        nj = self.num_joints
        H = _yaw_mat(R)
        dp, dth, dv, dw, dqj, ddqj = difference.split((3, 3, 3, 3, nj, nj), dim=-1)
        return (
            p + (H @ dp.unsqueeze(-1)).squeeze(-1),
            R @ _so3_exp(dth),
            v + (R @ dv.unsqueeze(-1)).squeeze(-1),
            w + (R @ dw.unsqueeze(-1)).squeeze(-1),
            q + dqj,
            dq + ddqj,
        )

    def observation_errors(
        self,
        prediction: Any,
        reference: Any,
        *,
        output_std: Any,
        error_floor: Any,
        loss_type: str = "l2",
        huber_delta: float = 2.0,
    ) -> Any:
        import torch

        if not self.sensor_only:
            return super().observation_errors(
                prediction,
                reference,
                output_std=output_std,
                error_floor=error_floor,
                loss_type=loss_type,
                huber_delta=huber_delta,
            )
        _, R_hat, _, w_hat, q_hat, dq_hat = prediction
        with torch.no_grad():
            _, R_ref, _, w_ref, q_ref, dq_ref = self.unflatten(reference.detach())
            gyro_obs = (R_ref.transpose(-1, -2) @ w_ref.unsqueeze(-1)).squeeze(-1).detach()
            q_obs, dq_obs = q_ref.detach(), dq_ref.detach()
        gyro_hat = (R_hat.transpose(-1, -2) @ w_hat.unsqueeze(-1)).squeeze(-1)
        residual = torch.cat((gyro_hat - gyro_obs, q_hat - q_obs, dq_hat - dq_obs), dim=-1)
        # The sensor channels are the tail of a full increment or already packed.
        scale = torch.maximum(output_std.detach(), error_floor.detach())[-self.observation_channels :]
        return _penalty(residual / scale, loss_type=loss_type, huber_delta=huber_delta).sum(-1) / self.loss_denominator

    def rmse_parts(self, prediction: Any, reference: Any) -> dict[str, Any]:
        p, R, v, w, q, dq = self.unflatten(reference)
        ph, Rh, vh, wh, qh, dqh = prediction
        return {
            "joint_pos": (qh - q).square().mean(-1),
            "joint_vel": (dqh - dq).square().mean(-1),
            "root_pos": (ph - p).square().sum(-1),
            "root_ori": _so3_log(R.transpose(-1, -2) @ Rh).norm(dim=-1).square(),
            "root_lin_vel": (vh - v).square().sum(-1),
            "root_ang_vel": (wh - w).square().sum(-1),
        }


def compute_loss_stride(model_dt: float, data_dt: float) -> int:
    """Return how many world-model steps occur per observed SysID data sample.

    Experimental: this callable may change without a deprecation period.

    Args:
        model_dt: World-model simulation step interval [s].
        data_dt: Observed SysID dataset sampling interval [s].

    Returns:
        Positive integer ``round(data_dt / model_dt)``.
    """
    for name, value in (("model_dt", model_dt), ("data_dt", data_dt)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    ratio = float(data_dt) / float(model_dt)
    stride = round(ratio)
    if stride < 1 or not math.isclose(ratio, stride, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"data_dt ({data_dt}) must be a positive integer multiple of model_dt ({model_dt})")
    return int(stride)


def _resolve_amp_dtype(amp_dtype: Any) -> Any:
    import torch

    if amp_dtype is None:
        return None
    if isinstance(amp_dtype, str):
        mapping = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        if amp_dtype not in mapping:
            raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")
        return mapping[amp_dtype]
    if amp_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"Unsupported amp_dtype: {amp_dtype}")
    return amp_dtype


def create_world_model(
    state_space: StateSpace,
    *,
    action_dim: int,
    parameter_dim: int,
    floor_scale: float = 1.0,
    amp_dtype: Any = "bfloat16",
    physics_dt: float = 0.02,
    control_dt: float = 0.02,
    temporal_attention_spans: Sequence[int] = (4, 4, 4, 4),
    head_count: int = 8,
    head_dim: int = 64,
    ffn_dim: int = 1024,
    readout_hidden_dim: int = 256,
    contact_kinematics: Mapping[str, Any] | None = None,
    in_norm_eps: float = 1e-6,
    out_norm_eps: float = 1e-6,
    norm_max_count: float = 2e8,
    feature_limit: float = 10.0,
    system_name: str | None = None,
) -> Any:
    """Create an experimental parameter-conditioned FlashNeRD world model.

    Implements the ``newton_neural`` ``FlashNeRD`` architecture (parallel
    multi-query sliding-window attention + SwiGLU ``BackboneFlash``, optional
    differentiable ground-plane sphere contact probes injected at embedding,
    readout, and increment sites, plus FP64-accumulated per-channel normalizers).

    Args:
        state_space: System state algebra and observation scoring contract.
        action_dim: Dimension of the control input vector.
        parameter_dim: Dimension of the normalized physical parameter vector.
        floor_scale: Positive multiplier applied to ``state_space.error_floor``.
        amp_dtype: Optional CUDA autocast dtype (``"bfloat16"``, ``"float16"``,
            ``"float32"``, a ``torch.dtype``, or ``None``).
        physics_dt: World-model frame transition interval [s] (``0.02`` for 50 Hz).
        control_dt: Held-action control period [s], an integer multiple of ``physics_dt``.
        temporal_attention_spans: Causal attention spans per ``BackboneFlash`` block.
        head_count: Number of query attention heads.
        head_dim: Per-head channel width.
        ffn_dim: SwiGLU hidden width per block.
        readout_hidden_dim: Readout MLP hidden width.
        contact_kinematics: Optional JSON-serializable articulated probe chain
            specification for differentiable flat-ground sphere contact sensing.
        in_norm_eps: Minimum standard-deviation floor for input normalizers.
        out_norm_eps: Minimum standard-deviation floor for output normalizers.
        norm_max_count: Maximum sample count accumulated by running normalizers.
        feature_limit: Symmetric clamp bound [std devs] applied to normalized inputs.
        system_name: Optional label recorded in :meth:`model_config`.

    Returns:
        An initialized ``torch.nn.Module`` implementing ``inputs``, ``forward_window``,
        ``step``, ``rollout``, ``history``, ``reset_history``, ``errors``,
        ``observation_errors``, ``trainable_parameters``, ``hidden_weights``,
        and ``model_config``.
    """
    import torch
    import torch.nn.functional as F
    from torch import nn

    if not isinstance(state_space, StateSpace):
        raise TypeError("state_space must be a StateSpace instance")
    for name, value in (("action_dim", action_dim), ("parameter_dim", parameter_dim)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if isinstance(floor_scale, bool) or not math.isfinite(floor_scale) or floor_scale <= 0:
        raise ValueError("floor_scale must be finite and positive")
    compute_loss_stride(physics_dt, control_dt)
    resolved_amp = _resolve_amp_dtype(amp_dtype)
    spans = tuple(int(span) for span in temporal_attention_spans)
    if not spans or any(span < 1 for span in spans):
        raise ValueError("temporal_attention_spans must contain positive integers")

    def _full_precision(x: torch.Tensor) -> torch.Tensor:
        return x if x.dtype in (torch.float32, torch.float64) else x.float()

    class RunningNorm(nn.Module):
        """Accumulate running mean and variance in float64 with optional input clamping."""

        def __init__(self, dim: int, *, max_count: float = 2e8, eps: float = 1e-6) -> None:
            super().__init__()
            self.register_buffer("mean", torch.zeros(dim))
            self.register_buffer("var", torch.ones(dim))
            self.register_buffer("count", torch.zeros((), dtype=torch.float64))
            self.register_buffer("_mean64", torch.zeros(dim, dtype=torch.float64))
            self.register_buffer("_m2_64", torch.zeros(dim, dtype=torch.float64))
            self.max_count = float(max_count)
            self.eps = float(eps)

        @torch.no_grad()
        def update(self, x: torch.Tensor) -> None:
            x64 = x.reshape(-1, x.shape[-1]).double()
            x64 = x64[torch.isfinite(x64).all(-1)]
            if float(self.count.item()) >= self.max_count or not len(x64):
                return
            n = x64.shape[0]
            batch_mean = x64.mean(0)
            total = self.count + n
            delta = batch_mean - self._mean64
            self._m2_64 += (x64 - batch_mean).square().sum(0) + delta.square() * self.count * n / total
            self._mean64 += delta * n / total
            self.count.copy_(total)
            var = (self._m2_64 / total).float()
            self.mean.copy_(self._mean64.float())
            self.var.copy_(torch.where(var > self.eps**2, var, torch.ones_like(var)))

        def std(self) -> torch.Tensor:
            return (self.var + self.eps**2).sqrt()

        def forward(self, x: torch.Tensor, *, limit: float | None = None) -> torch.Tensor:
            normed = (_full_precision(x) - self.mean) / self.std()
            return normed if limit is None else normed.clamp(-limit, limit)

    class _FootProbeFK(nn.Module):
        """Differentiable articulated chain FK computing 8D ground-plane sphere probe features."""

        def __init__(self, kin_spec: Mapping[str, Any]) -> None:
            super().__init__()
            self.touch_distance = float(kin_spec.get("touch_distance", 0.02))
            self.ground_offset = float(kin_spec.get("ground_offset", 0.0))
            self.register_buffer(
                "ground_normal", torch.tensor(kin_spec.get("ground_normal", [0.0, 0.0, 1.0]), dtype=torch.float32)
            )
            chains = list(kin_spec["chains"])
            self._chains_meta: list[dict[str, Any]] = []
            self.probe_count = 0
            for ci, ch in enumerate(chains):
                pts = list(ch["points"])
                rads = list(ch["radii"])
                self.probe_count += len(pts)
                self._chains_meta.append(
                    {
                        "types": list(ch["types"]),
                        "q_idx": [int(i) for i in ch["q_idx"]],
                        "qd_idx": [int(i) for i in ch["qd_idx"]],
                    }
                )
                self.register_buffer(f"c{ci}_parent_p", torch.tensor(ch["parent_p"], dtype=torch.float32))
                self.register_buffer(f"c{ci}_parent_q", torch.tensor(ch["parent_q"], dtype=torch.float32))
                self.register_buffer(f"c{ci}_child_p", torch.tensor(ch["child_p"], dtype=torch.float32))
                self.register_buffer(f"c{ci}_child_q", torch.tensor(ch["child_q"], dtype=torch.float32))
                self.register_buffer(f"c{ci}_axis", torch.tensor(ch["axis"], dtype=torch.float32))
                self.register_buffer(f"c{ci}_points", torch.tensor(pts, dtype=torch.float32))
                self.register_buffer(f"c{ci}_radii", torch.tensor(rads, dtype=torch.float32))

        @staticmethod
        def _rot(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
            R_b, v_b = torch.broadcast_tensors(R, v.unsqueeze(-2))
            return (R_b @ v_b.transpose(-1, -2)).squeeze(-1)

        def forward(self, state: tuple[Any, ...]) -> torch.Tensor:
            p0, R0, v0, w0, qj, dqj = state
            lead = p0.shape[:-1]
            dtype = p0.dtype
            H = _yaw_mat(R0)
            Ht = H.transpose(-1, -2)
            g_normal = self.ground_normal.to(dtype=dtype)

            parts: list[torch.Tensor] = []
            for ci, meta in enumerate(self._chains_meta):
                p, R, v, w = p0, R0, v0, w0
                parent_p = getattr(self, f"c{ci}_parent_p").to(dtype=dtype)
                parent_q = getattr(self, f"c{ci}_parent_q").to(dtype=dtype)
                child_p = getattr(self, f"c{ci}_child_p").to(dtype=dtype)
                child_q = getattr(self, f"c{ci}_child_q").to(dtype=dtype)
                axes = getattr(self, f"c{ci}_axis").to(dtype=dtype)

                for si, jtype in enumerate(meta["types"]):
                    Rp = _quat_xyzw_to_mat(parent_q[si])
                    jp_w = p + (R @ parent_p[si].unsqueeze(-1)).squeeze(-1)
                    jR_w = R @ Rp
                    v_anchor = v + torch.linalg.cross(w, jp_w - p, dim=-1)

                    if jtype == "revolute":
                        ang = qj[..., meta["q_idx"][si]]
                        ang_vel = dqj[..., meta["qd_idx"][si]]
                        ax = axes[si].expand(*lead, 3)
                        jR_after = jR_w @ _so3_exp(ax * ang.unsqueeze(-1))
                        axis_w = (jR_w @ ax.unsqueeze(-1)).squeeze(-1)
                        w_after = w + axis_w * ang_vel.unsqueeze(-1)
                        jp_after, v_after = jp_w, v_anchor
                    elif jtype == "prismatic":
                        disp = qj[..., meta["q_idx"][si]]
                        lin_vel = dqj[..., meta["qd_idx"][si]]
                        ax = axes[si].expand(*lead, 3)
                        axis_w = (jR_w @ ax.unsqueeze(-1)).squeeze(-1)
                        jp_after = jp_w + axis_w * disp.unsqueeze(-1)
                        jR_after, w_after = jR_w, w
                        v_after = (
                            v_anchor + axis_w * lin_vel.unsqueeze(-1) + torch.linalg.cross(w, jp_after - jp_w, dim=-1)
                        )
                    else:
                        jp_after, jR_after, v_after, w_after = jp_w, jR_w, v_anchor, w

                    Rc_t = _quat_xyzw_to_mat(child_q[si]).transpose(-1, -2)
                    cp_inv = -(Rc_t @ child_p[si].unsqueeze(-1)).squeeze(-1)
                    R = jR_after @ Rc_t
                    p = jp_after + (jR_after @ cp_inv.unsqueeze(-1)).squeeze(-1)
                    v = v_after + torch.linalg.cross(w_after, p - jp_after, dim=-1)
                    w = w_after

                pts = getattr(self, f"c{ci}_points").to(dtype=dtype)  # [P, 3]
                rads = getattr(self, f"c{ci}_radii").to(dtype=dtype)  # [P]
                offset_w = torch.einsum("...ij,pj->...pi", R, pts)
                pt_w = p.unsqueeze(-2) + offset_w
                vel_w = v.unsqueeze(-2) + torch.linalg.cross(w.unsqueeze(-2).expand_as(offset_w), offset_w, dim=-1)
                gap = (pt_w * g_normal).sum(-1) - self.ground_offset - rads
                pos_h = torch.einsum("...ij,...pj->...pi", Ht, pt_w - p0.unsqueeze(-2))
                vel_h = torch.einsum("...ij,...pj->...pi", Ht, vel_w)
                touch = (gap < self.touch_distance).to(dtype=dtype)
                parts.append(torch.cat((gap.unsqueeze(-1), pos_h, vel_h, touch.unsqueeze(-1)), dim=-1))

            return torch.cat(parts, dim=-2).flatten(-2)

    class _StreamingAttention(nn.Module):
        """Multi-query causal sliding-window attention matching newton_neural.BackboneFlash."""

        def __init__(self, n_heads: int, d_head: int, span: int) -> None:
            super().__init__()
            self.head_count = n_heads
            self.head_dim = d_head
            self.span = span
            self.query_width = n_heads * d_head
            self.kv_width = d_head
            self.lag_bias = nn.Parameter(torch.zeros(n_heads, span))
            self.register_buffer("slots", torch.arange(span), persistent=False)

        def forward(self, qkv: torch.Tensor) -> torch.Tensor:
            if self.span == 1:
                vals = qkv[..., self.query_width + self.kv_width :]
                lead = vals.shape[:-1]
                return (
                    vals.view(*lead, 1, self.head_dim)
                    .expand(*lead, self.head_count, self.head_dim)
                    .reshape(*lead, self.query_width)
                )
            b, t = qkv.shape[:2]
            g, d = self.head_count, self.head_dim
            q, keys, values = _full_precision(qkv).split((self.query_width, self.kv_width, self.kv_width), dim=-1)
            q = q.reshape(b, t * g, d)
            frame = torch.arange(t, device=qkv.device)
            lag = frame[:, None] - frame
            band = ((lag >= 0) & (lag < self.span))[:, None, :]
            bias = F.embedding(lag.clamp(0, self.span - 1), self.lag_bias.T).permute(0, 2, 1)  # [T, G, T]
            with torch.autocast(qkv.device.type, enabled=False):
                scores = torch.bmm(q, keys.transpose(1, 2)).view(b, t, g, t) * (d**-0.5) + bias
                weights = torch.softmax(torch.where(band, scores, -torch.inf), dim=-1)
                out = torch.bmm(weights.view(b, t * g, t), values)
            return out.view(b, t, self.query_width).to(qkv.dtype)

        def step(self, qkv: torch.Tensor, ring: torch.Tensor, step_idx: torch.Tensor) -> torch.Tensor:
            b = qkv.shape[0]
            g, d, span = self.head_count, self.head_dim, self.span
            q, pair = _full_precision(qkv).split((self.query_width, 2 * self.kv_width), dim=-1)
            ring[torch.arange(b, device=ring.device), step_idx % span] = pair.to(ring.dtype)
            if span == 1:
                vals = qkv[..., self.query_width + self.kv_width :]
                return vals.view(b, 1, d).expand(b, g, d).reshape(b, self.query_width)
            lag = (step_idx[:, None] - self.slots) % span
            valid = (lag <= step_idx[:, None])[:, :, None]
            bias = F.embedding(lag, self.lag_bias.T)  # [B, span, G]
            keys, values = _full_precision(ring).view(b, span, 2, 1, d).unbind(2)
            with torch.autocast(qkv.device.type, enabled=False):
                scores = (keys * q.view(b, 1, g, d)).sum(-1) * (d**-0.5) + bias
                weights = torch.softmax(torch.where(valid, scores, -torch.inf), dim=1)
                out = (weights.unsqueeze(-1) * torch.where(valid.unsqueeze(-1), values, 0.0)).sum(1)
            return out.reshape(b, self.query_width).to(qkv.dtype)

    class _FlashBlock(nn.Module):
        def __init__(self, n_heads: int, d_head: int, d_ffn: int, span: int, depth: int) -> None:
            super().__init__()
            width = n_heads * d_head
            self.attention = _StreamingAttention(n_heads, d_head, span)
            self.widths = (width + 2 * d_head, d_ffn, d_ffn)
            self.norm = nn.RMSNorm(width, eps=1e-6)
            self.inp = nn.Linear(width, sum(self.widths), bias=False)
            self.out = nn.Linear(width + d_ffn, width, bias=False)
            nn.init.normal_(self.inp.weight, std=0.02)
            nn.init.normal_(self.out.weight, std=0.02 / math.sqrt(2 * depth))

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            qkv, gate, up = self.inp(self.norm(h)).split(self.widths, dim=-1)
            return h + self.out(torch.cat((self.attention(qkv), F.silu(gate) * up), dim=-1))

        def step(self, h: torch.Tensor, ring: torch.Tensor, step_idx: torch.Tensor) -> torch.Tensor:
            qkv, gate, up = self.inp(self.norm(h)).split(self.widths, dim=-1)
            return h + self.out(torch.cat((self.attention.step(qkv, ring, step_idx), F.silu(gate) * up), dim=-1))

    class _FlashNeRDNet(nn.Module):
        """FlashNeRD network shell with 3-site contact injection and streaming ring-buffer step."""

        def __init__(self, feat_dim: int, out_dim: int, code_dim: int) -> None:
            super().__init__()
            width = head_count * head_dim
            self.width = width
            self.code_dim = code_dim
            self.embed = nn.Linear(feat_dim, width)
            self.blocks = nn.ModuleList(_FlashBlock(head_count, head_dim, ffn_dim, sp, len(spans)) for sp in spans)
            self.norm = nn.RMSNorm(width, eps=1e-6)
            self.readout_hidden = nn.Linear(width + feat_dim, readout_hidden_dim)
            self.readout_out = nn.Linear(readout_hidden_dim, out_dim)
            self.direct = nn.Linear(feat_dim, out_dim)
            nn.init.normal_(self.embed.weight, std=0.02)
            nn.init.zeros_(self.embed.bias)
            nn.init.zeros_(self.direct.weight)
            nn.init.zeros_(self.direct.bias)
            nn.init.zeros_(self.readout_out.weight)
            nn.init.zeros_(self.readout_out.bias)

            if code_dim > 0:
                self.inj_widths = (width, readout_hidden_dim, out_dim)
                self.contact_proj = nn.Linear(code_dim, sum(self.inj_widths), bias=False)
                nn.init.zeros_(self.contact_proj.weight[-out_dim:])
            else:
                self.inj_widths = ()
                self.contact_proj = None

        def hidden_weights(self) -> list[nn.Parameter]:
            weights = [self.readout_hidden.weight]
            for blk in self.blocks:
                weights.extend((blk.inp.weight, blk.out.weight))
            return weights

        def _inject(self, code: torch.Tensor | None):
            if self.contact_proj is None or code is None:
                return None, None, None
            return self.contact_proj(code).split(self.inj_widths, dim=-1)

        def _readout(self, h: torch.Tensor, x: torch.Tensor, c_r: torch.Tensor | None, c_i: torch.Tensor | None):
            p = self.readout_hidden(torch.cat((self.norm(_full_precision(h)), x), dim=-1))
            if c_r is not None:
                p = p + c_r
            y = self.readout_out(torch.relu(p)) + self.direct(x)
            if c_i is not None:
                y = y + c_i
            return _full_precision(y)

        def forward(self, x: torch.Tensor, code: torch.Tensor | None = None) -> torch.Tensor:
            c_e, c_r, c_i = self._inject(code)
            h = self.embed(x)
            if c_e is not None:
                h = h + c_e
            h = _full_precision(h)
            for blk in self.blocks:
                h = blk(h)
            return self._readout(h, x, c_r, c_i)

        def step(
            self, x: torch.Tensor, history: dict[str, torch.Tensor], code: torch.Tensor | None = None
        ) -> torch.Tensor:
            c_e, c_r, c_i = self._inject(code)
            h = self.embed(x)
            if c_e is not None:
                h = h + c_e
            h = _full_precision(h)
            step_idx = history["step"]
            for idx, blk in enumerate(self.blocks):
                h = blk.step(h, history[f"ring{idx}"], step_idx)
            step_idx.add_(1)
            return self._readout(h, x, c_r, c_i)

        def history(self, batch_size: int, *, device: torch.device, dtype: torch.dtype = torch.float32):
            bufs = {
                f"ring{i}": torch.zeros(batch_size, sp, 2 * head_dim, device=device, dtype=dtype)
                for i, sp in enumerate(spans)
            }
            bufs["step"] = torch.zeros(batch_size, device=device, dtype=torch.long)
            return bufs

        def reset_history(self, history: dict[str, torch.Tensor], mask: torch.Tensor) -> None:
            for key, buf in history.items():
                if key == "step":
                    buf.masked_fill_(mask, 0)
                else:
                    buf.masked_fill_(mask[:, None, None], 0.0)

    class ConditionalFlashNeRD(nn.Module):
        """Parameter-conditioned FlashNeRD transition model with streaming attention history."""

        def __init__(self) -> None:
            super().__init__()
            self.state_space = state_space
            self.system_name = system_name
            self.state_dim = state_space.state_dim
            self.action_dim = action_dim
            self.theta_dim = parameter_dim
            self.input_dim = state_space.feature_dim + action_dim + parameter_dim
            self.output_dim = state_space.increment_dim
            self.floor_scale = float(floor_scale)
            self.amp_dtype = resolved_amp
            self.physics_dt = float(physics_dt)
            self.control_dt = float(control_dt)
            self.architecture = "flashnerd"
            self.temporal_attention_spans = spans
            self.receptive_field = 1 + sum(sp - 1 for sp in spans)
            self.head_count = int(head_count)
            self.head_dim = int(head_dim)
            self.ffn_dim = int(ffn_dim)
            self.readout_hidden_dim = int(readout_hidden_dim)
            self.feature_limit = float(feature_limit)
            self.in_norm_eps = float(in_norm_eps)
            self.out_norm_eps = float(out_norm_eps)
            self.norm_max_count = float(norm_max_count)
            self.contact_kinematics = dict(contact_kinematics) if contact_kinematics is not None else None

            if self.contact_kinematics is not None and self.contact_kinematics.get("chains"):
                self.probe_fk: _FootProbeFK | None = _FootProbeFK(self.contact_kinematics)
                self.contact_dim = 8 * self.probe_fk.probe_count
                self.contact_norm: RunningNorm | None = RunningNorm(
                    self.contact_dim, max_count=self.norm_max_count, eps=self.in_norm_eps
                )
            else:
                self.probe_fk = None
                self.contact_dim = 0
                self.contact_norm = None

            self.net = _FlashNeRDNet(self.input_dim, self.output_dim, self.contact_dim)
            self.in_norm = RunningNorm(self.input_dim, max_count=self.norm_max_count, eps=self.in_norm_eps)
            self.out_norm = RunningNorm(self.output_dim, max_count=self.norm_max_count, eps=self.out_norm_eps)
            self.register_buffer(
                "error_floor",
                torch.tensor(state_space.error_floor, dtype=torch.float32) * self.floor_scale,
            )

        def model_config(self) -> dict[str, Any]:
            dtype = None if self.amp_dtype is None else str(self.amp_dtype).removeprefix("torch.")
            config: dict[str, Any] = {
                "architecture": self.architecture,
                "floating_base": isinstance(self.state_space, FloatingBaseStateSpace),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "input_dim": self.input_dim,
                "output_dim": self.output_dim,
                "contact_dim": self.contact_dim,
                "theta_dim": self.theta_dim,
                "observation_channels": self.state_space.observation_channels,
                "loss_denominator": self.state_space.loss_denominator,
                "error_floor": list(self.state_space.error_floor),
                "amp_dtype": dtype,
                "floor_scale": self.floor_scale,
                "in_norm_eps": self.in_norm_eps,
                "out_norm_eps": self.out_norm_eps,
                "norm_max_count": self.norm_max_count,
                "feature_limit": self.feature_limit,
                "physics_dt": self.physics_dt,
                "control_dt": self.control_dt,
                "temporal_attention_spans": list(self.temporal_attention_spans),
                "receptive_field": self.receptive_field,
                "head_count": self.head_count,
                "head_dim": self.head_dim,
                "ffn_dim": self.ffn_dim,
                "readout_hidden_dim": self.readout_hidden_dim,
            }
            if self.contact_kinematics is not None:
                config["contact_kinematics"] = self.contact_kinematics
            if isinstance(self.state_space, FloatingBaseStateSpace):
                config["num_joints"] = self.state_space.num_joints
                config["sensor_only"] = self.state_space.sensor_only
            if self.system_name is not None:
                config["system"] = self.system_name
            return config

        def trainable_parameters(self):
            yield from self.net.parameters()

        def hidden_weights(self):
            return self.net.hidden_weights()

        def history(self, batch_size: int) -> dict[str, torch.Tensor]:
            return self.net.history(batch_size, device=self.error_floor.device)

        def reset_history(self, history: dict[str, torch.Tensor], mask: torch.Tensor) -> None:
            self.net.reset_history(history, mask)

        def inputs(self, state: Any, action: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
            features = self.state_space.invariant_features(state)
            if (
                features.shape[-1] != self.state_space.feature_dim
                or action.shape[-1] != self.action_dim
                or theta.shape[-1] != self.theta_dim
            ):
                raise ValueError("World-model state/action/parameter dimensional mismatch")
            return torch.cat((features, action, theta), dim=-1)

        def contact_features(self, state: Any) -> torch.Tensor | None:
            if self.probe_fk is None:
                return None
            return self.probe_fk(state)

        def _normalized_pair(self, state: Any, action: torch.Tensor, theta: torch.Tensor):
            x = self.in_norm(self.inputs(state, action, theta), limit=self.feature_limit)
            raw_c = self.contact_features(state)
            c = (
                None
                if (raw_c is None or self.contact_norm is None)
                else self.contact_norm(raw_c, limit=self.feature_limit)
            )
            return x, c

        def forward_window(self, states_seq: Any, actions_seq: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
            """Predict normalized increments ``[B, T, output_dim]`` over a teacher-forced window."""
            t_len = actions_seq.shape[1]
            th_seq = theta.unsqueeze(1).expand(-1, t_len, -1) if theta.ndim == 2 else theta
            x, c = self._normalized_pair(states_seq, actions_seq, th_seq)
            if self.amp_dtype in (None, torch.float32) or x.device.type != "cuda":
                return self.net(x, c).float()
            with torch.autocast("cuda", dtype=self.amp_dtype):
                return self.net(x, c).float()

        def predict_increment(
            self,
            state: Any,
            action: torch.Tensor,
            theta: torch.Tensor,
            history: dict[str, torch.Tensor] | None = None,
        ) -> torch.Tensor:
            """Predict one-step physical-unit increment and update ``history`` in place."""
            x, c = self._normalized_pair(state, action, theta)
            hist = self.history(x.shape[0]) if history is None else history
            if self.amp_dtype in (None, torch.float32) or x.device.type != "cuda":
                norm_pred = self.net.step(x, hist, c).float()
            else:
                with torch.autocast("cuda", dtype=self.amp_dtype):
                    norm_pred = self.net.step(x, hist, c).float()
            return norm_pred * self.out_norm.std() + self.out_norm.mean

        def step(
            self,
            state: Any,
            action: torch.Tensor,
            theta: torch.Tensor,
            history: dict[str, torch.Tensor] | None = None,
        ) -> Any:
            inc = self.predict_increment(state, action, theta, history=history)
            return self.state_space.apply_difference(state, inc)

        def rollout(
            self,
            initial: torch.Tensor,
            actions: torch.Tensor,
            theta: torch.Tensor,
            *,
            history_states: torch.Tensor | None = None,
            history_actions: torch.Tensor | None = None,
            valid_history: torch.Tensor | None = None,
        ) -> Any:
            """Autoregressively roll out ``actions`` ``(B, W, action_dim)`` with optional causal history warm-up."""
            if actions.ndim != 3 or actions.shape[1] < 1 or actions.shape[-1] != self.action_dim:
                raise ValueError(f"Rollout requires (batch, positive time, {self.action_dim}) actions")
            bsz = actions.shape[0]
            th = theta.expand(bsz, -1) if theta.ndim == 1 else theta
            hist = self.history(bsz)
            need_clone = torch.is_grad_enabled()

            if history_states is not None and history_actions is not None and history_states.shape[1] > 0:
                h_len = history_states.shape[1]
                for h_i in range(h_len):
                    hist_next = {k: v.clone() for k, v in hist.items()} if need_clone else hist
                    if valid_history is not None:
                        reset_mask = (h_len - h_i) >= valid_history
                        if bool(reset_mask.any()):
                            self.reset_history(hist_next, reset_mask)
                    s_h = self.state_space.unflatten(history_states[:, h_i])
                    _ = self.predict_increment(s_h, history_actions[:, h_i], th, history=hist_next)
                    hist = hist_next
                if valid_history is not None:
                    zero_mask = valid_history == 0
                    if bool(zero_mask.any()):
                        if need_clone:
                            hist = {k: v.clone() for k, v in hist.items()}
                        self.reset_history(hist, zero_mask)

            state = self.state_space.unflatten(initial)
            predictions = []
            for step_index in range(actions.shape[1]):
                hist_next = {k: v.clone() for k, v in hist.items()} if need_clone else hist
                state = self.step(state, actions[:, step_index], th, history=hist_next)
                hist = hist_next
                predictions.append(state)
            if isinstance(predictions[0], tuple):
                return tuple(torch.stack([item[i] for item in predictions], dim=1) for i in range(len(predictions[0])))
            return torch.stack(predictions, dim=1)

        def forward(self, initial: torch.Tensor, actions: torch.Tensor, theta: torch.Tensor) -> Any:
            return self.rollout(initial, actions, theta)

        def errors(self, prediction: Any, target: torch.Tensor) -> torch.Tensor:
            scale = torch.maximum(self.out_norm.std(), self.error_floor)
            diff = self.state_space.state_difference(self.state_space.unflatten(target), prediction)
            return (diff / scale).square().mean(-1)

        def observation_errors(
            self,
            prediction: Any,
            reference: torch.Tensor,
            *,
            loss_type: str = "l2",
            huber_delta: float = 2.0,
        ) -> torch.Tensor:
            return self.state_space.observation_errors(
                prediction,
                reference,
                output_std=self.out_norm.std(),
                error_floor=self.error_floor,
                loss_type=loss_type,
                huber_delta=huber_delta,
            )

    return ConditionalFlashNeRD()


def dense_world_model_loss(
    model: Any,
    data: Any,
    trajectories: Any,
    starts: Any,
    theta: Any,
    device: Any,
    *,
    window: int = 32,
    loss_stride: int = 1,
    loss_type: str = "l2",
    huber_delta: float = 2.0,
    grad: bool = False,
    chunk: int = 512,
) -> float:
    """Evaluate a chunked rollout loss at every ``loss_stride`` WM steps.

    Experimental: this callable may change without a deprecation period.
    Supports both legacy 3-tuple ``gather`` datasets and causal-history
    ``gather_with_history(trajectories, starts, window, history_len)`` datasets.

    Args:
        model: Frozen world model exposing ``rollout`` and ``observation_errors``
            (or ``errors``).
        data: Dataset exposing ``gather(trajectories, starts, window)`` (and
            optionally ``gather_with_history`` for attention history warm-up).
        trajectories: One-dimensional integer trajectory indices.
        starts: One-dimensional integer start step indices.
        theta: Normalized parameter tensor of shape ``(parameter_dim,)``.
        device: Torch execution device.
        window: Number of imagined world-model steps per window.
        loss_stride: Number of world-model steps between loss evaluations.
        loss_type: Per-channel residual penalty (``"l2"`` or ``"huber"``).
        huber_delta: Threshold [std devs] for ``loss_type="huber"``.
        grad: When ``True``, accumulate gradients into ``theta``.
        chunk: Maximum number of windows evaluated simultaneously.

    Returns:
        Mean summed normalized loss across the requested windows.
    """
    import inspect

    import torch

    trajectories = np.asarray(trajectories)
    starts = np.asarray(starts)
    if len(trajectories) == 0 or starts.shape != trajectories.shape or chunk < 1:
        raise ValueError("A nonempty window batch and positive chunk size are required")
    if isinstance(loss_stride, bool) or not isinstance(loss_stride, int) or loss_stride < 1:
        raise ValueError("loss_stride must be a positive integer")
    if loss_type not in ("l2", "huber"):
        raise ValueError(f"Unsupported loss_type: {loss_type!r}")
    step_indices = list(range(loss_stride - 1, window, loss_stride))
    if not step_indices:
        raise ValueError(f"window ({window}) must be at least loss_stride ({loss_stride})")

    obs_fn = getattr(model, "observation_errors", None)
    accepts_loss_type = False
    if obs_fn is not None:
        sig = inspect.signature(obs_fn)
        accepts_loss_type = "loss_type" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    receptive = int(getattr(model, "receptive_field", 1) or 1)
    hist_len = max(0, receptive - 1)
    gather_hist = getattr(data, "gather_with_history", None) if hist_len > 0 else None

    total = 0.0
    with torch.set_grad_enabled(grad):
        for first in range(0, len(trajectories), chunk):
            bt = trajectories[first : first + chunk]
            bs = starts[first : first + chunk]
            if gather_hist is not None:
                h_states, h_actions, v_hist, states, actions, _ = gather_hist(bt, bs, window, hist_len)
                h_states_t = torch.from_numpy(np.ascontiguousarray(h_states)).to(device)
                h_actions_t = torch.from_numpy(np.ascontiguousarray(h_actions)).to(device)
                v_hist_t = torch.from_numpy(np.ascontiguousarray(v_hist)).to(device)
                states_t = torch.from_numpy(np.ascontiguousarray(states)).to(device)
                actions_t = torch.from_numpy(np.ascontiguousarray(actions)).to(device)
                prediction = model.rollout(
                    states_t[:, 0],
                    actions_t,
                    theta.expand(len(states_t), -1),
                    history_states=h_states_t,
                    history_actions=h_actions_t,
                    valid_history=v_hist_t,
                )
            else:
                states, actions, _ = data.gather(bt, bs, window)
                states_t = torch.from_numpy(np.ascontiguousarray(states)).to(device)
                actions_t = torch.from_numpy(np.ascontiguousarray(actions)).to(device)
                prediction = model.rollout(states_t[:, 0], actions_t, theta.expand(len(states_t), -1))

            if loss_stride == 1:
                pred_eval = prediction
                ref_eval = states_t[:, 1:]
            else:
                pred_eval = _slice_prediction(prediction, step_indices)
                if states_t.shape[1] == window + 1:
                    ref_eval = states_t[:, [idx + 1 for idx in step_indices]]
                elif states_t.shape[1] == len(step_indices) + 1:
                    ref_eval = states_t[:, 1:]
                else:
                    raise ValueError(
                        f"Reference states length {states_t.shape[1]} matches neither dense ({window + 1}) "
                        f"nor strided ({len(step_indices) + 1}) alignment"
                    )

            if obs_fn is not None and accepts_loss_type:
                step_vals = obs_fn(pred_eval, ref_eval, loss_type=loss_type, huber_delta=huber_delta)
            elif obs_fn is not None:
                step_vals = obs_fn(pred_eval, ref_eval)
            else:
                step_vals = model.errors(pred_eval, ref_eval)
            values = step_vals.sum(1)
            if grad:
                (values.sum() / len(trajectories)).backward()
            total += float(values.detach().sum())
    result = total / len(trajectories)
    if not math.isfinite(result):
        raise FloatingPointError("Nonfinite dense world-model loss")
    return result
