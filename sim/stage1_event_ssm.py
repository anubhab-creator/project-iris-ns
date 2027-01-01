"""Project IRIS-NS v2 (Stage 1) — Pure-NumPy Causal Continuous-Time Event-SSM.

Strictly causal, zero-``torch``-dependency inference engine implementing:
  1. ``build_causal_event_voxel``:
     Kept events in ``(t_k - dt, t_k]`` -> causal IMU gyro derotation
     (``R_cam_imu = diag(-1, -1, +1)`` already applied by ``evimo2_loader``) ->
     ``128x128`` voxel grid with ``5`` sub-time bins x ``2`` polarities
     (``10`` ``log1p`` channels) + ``3`` normalized IMU gyro planes -> ``(13, 128, 128)``.
  2. Compact causal backbone (~163K params, <200 KB INT8, ZERO BatchNorm):
     - Stage 1: Depthwise-separable Conv2d ``13x128x128 -> 24x64x64`` + GN(4) + SiLU
     - Stage 2: Depthwise-separable Conv2d ``24x64x64 -> 48x32x32`` + GN(8) + SiLU
     - Stage 3: Depthwise-separable Conv2d ``48x32x32 -> 64x16x16`` + GN(8) + SiLU
     - Spatial mixer: 2x residual ``Conv3x3(64->64)`` + GN(8) + SiLU at ``16x16``
     - Continuous-time diagonal SSM (``DiagonalS5Step``, ``D=64, N=32``) per
       ``(y, x)`` cell with exact Zero-Order Hold (ZOH) discretization and
       strictly negative real eigenvalues ``A = -exp(log_neg_a)`` (BIBO-stable
       for all ``dt > 0``) + Residual + LayerNorm(64) + pointwise ``64->64`` + FFN
       (``64->256->64``).
     - Multi-task physics head: ``Conv3x3(64->64)`` + GN(8) + SiLU + ``Conv1x1(64->6)``
       emitting ``(logit_imo, s_raw, vx_comp, vy_comp, horiz_edge, vert_edge)``.
  3. Bridge to untouched frozen ``VftEncoder`` + ``WfstParser`` via ``Stage1GridObs``:
     ``div_map = sigmoid(logit_imo) * clip(softplus(s_raw), 0.0, 5.0)``.
  4. Per-tensor INT8 weight quantization (``.npz``) keeping biases & SSM
     eigenvalues ``log_neg_a`` in ``float32`` for numerical stability.

Strict CI rule: ZERO ``torch`` import at module top-level.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from sim.event_gen import pinhole_rotational_flow
from sim.iris_types import (
    IRIS_GRID_H,
    IRIS_GRID_W,
    IRIS_SENSOR_H,
    IRIS_SENSOR_W,
    IRIS_TTC_MAX_MS,
    IRIS_TTC_MIN_MS,
    IRIS_TTC_NONE,
)
from sim.relational_scenarios import Stage1GridObs

VOXEL_SIZE = 128
VOXEL_TBINS = 5
VOXEL_CHANNELS = VOXEL_TBINS * 2 + 3  # 13
BACKBONE_D = 64
SSM_STATE_N = 32
GYRO_NORM_RAD_S = 3.5  # ~200 deg/s scaling for IMU planes


@dataclass(frozen=True)
class EventSsmConfig:
    """Architecture and physics-head configuration for IRIS-NS v2 Event-SSM."""

    voxel_size: int = VOXEL_SIZE
    t_bins: int = VOXEL_TBINS
    in_channels: int = VOXEL_CHANNELS
    c1: int = 24
    c2: int = 48
    d_model: int = BACKBONE_D
    ssm_n: int = SSM_STATE_N
    ffn_hidden: int = 256
    gn1_groups: int = 4
    gn2_groups: int = 8
    gn_d_groups: int = 8
    tau_div: float = 0.65
    p_imo_gate: float = 0.35
    max_div: float = 5.0
    eps_norm: float = 1e-5


def validate_evimo2_train_paths(seq_dirs: Sequence[str | Path]) -> None:
    """Hard zero-leakage guard: reject any path containing an ``eval`` split."""
    for p in seq_dirs:
        path = Path(p)
        parts_lower = [part.lower() for part in path.parts]
        s_lower = str(path).replace("\\", "/").lower()
        if "eval" in parts_lower or "/eval/" in s_lower or s_lower.endswith("/eval"):
            raise ValueError(f"ZERO-LEAK VIOLATION: eval sequence path rejected for training/val: {path}")


def build_causal_event_voxel(
    ev_x: np.ndarray,
    ev_y: np.ndarray,
    ev_t_s: np.ndarray,
    ev_p: np.ndarray,
    t_now_s: float,
    dt_s: float,
    wx_rad_s: float = 0.0,
    wy_rad_s: float = 0.0,
    wz_rad_s: float = 0.0,
    f_px: float = 250.0,
    cx_cam: float = 160.0,
    cy_cam: float = 160.0,
    use_imu_comp: bool = True,
    voxel_size: int = VOXEL_SIZE,
    t_bins: int = VOXEL_TBINS,
) -> np.ndarray:
    """Build strictly causal ``(13, 128, 128)`` ``float32`` event voxel + IMU planes."""
    if dt_s <= 0.0:
        raise ValueError(f"dt_s must be positive, got {dt_s}")
    vox = np.zeros((t_bins * 2 + 3, voxel_size, voxel_size), dtype=np.float32)

    if ev_x.size > 0:
        t0 = t_now_s - dt_s
        in_win = (ev_t_s > t0) & (ev_t_s <= t_now_s)
        if np.any(in_win):
            xf = ev_x[in_win].astype(np.float64)
            yf = ev_y[in_win].astype(np.float64)
            tf = ev_t_s[in_win].astype(np.float64)
            pf = ev_p[in_win]

            if use_imu_comp and (wx_rad_s != 0.0 or wy_rad_s != 0.0 or wz_rad_s != 0.0):
                vrx, vry = pinhole_rotational_flow(
                    xf, yf, wx_rad_s, wy_rad_s, wz_rad_s, f=f_px, cx=cx_cam, cy=cy_cam
                )
                age = np.maximum(0.0, t_now_s - tf)
                xf = xf - vrx * age
                yf = yf - vry * age

            scale_x = float(voxel_size) / float(IRIS_SENSOR_W)
            scale_y = float(voxel_size) / float(IRIS_SENSOR_H)
            gx = np.floor(xf * scale_x).astype(np.int32)
            gy = np.floor(yf * scale_y).astype(np.int32)
            ok = (gx >= 0) & (gx < voxel_size) & (gy >= 0) & (gy < voxel_size)
            if np.any(ok):
                gx = gx[ok]
                gy = gy[ok]
                tf = tf[ok]
                pf = pf[ok]
                u_t = np.clip((tf - t0) / dt_s, 0.0, 1.0 - 1e-6)
                tb = (u_t * t_bins).astype(np.int32)
                pol_off = np.where(pf > 0, 0, t_bins).astype(np.int32)
                ch = pol_off + tb
                np.add.at(vox, (ch, gy, gx), 1.0)
                vox[: t_bins * 2] = np.log1p(vox[: t_bins * 2])

    # Normalized IMU gyro planes
    vox[t_bins * 2 + 0].fill(np.float32(np.clip(wx_rad_s / GYRO_NORM_RAD_S, -2.0, 2.0)))
    vox[t_bins * 2 + 1].fill(np.float32(np.clip(wy_rad_s / GYRO_NORM_RAD_S, -2.0, 2.0)))
    vox[t_bins * 2 + 2].fill(np.float32(np.clip(wz_rad_s / GYRO_NORM_RAD_S, -2.0, 2.0)))
    return vox


# ---------------------------------------------------------------------------
# Pure-NumPy neural primitives (matched exactly to PyTorch nn.Module)
# ---------------------------------------------------------------------------
def _silu(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return (x / (1.0 + np.exp(-x_c))).astype(np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -40.0, 40.0)
    return (1.0 / (1.0 + np.exp(-x_c))).astype(np.float32)


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.clip(x, -40.0, 20.0)))).astype(np.float32)


def _group_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, num_groups: int, eps: float = 1e-5) -> np.ndarray:
    """GroupNorm over ``[C, H, W]`` (zero cross-frame batch statistics)."""
    c, h, w = x.shape
    xg = x.reshape(num_groups, c // num_groups, h, w)
    mean = xg.mean(axis=(1, 2, 3), keepdims=True)
    var = xg.var(axis=(1, 2, 3), keepdims=True)
    xn = (xg - mean) / np.sqrt(var + eps)
    return (xn.reshape(c, h, w) * weight[:, None, None] + bias[:, None, None]).astype(np.float32)


def _layer_norm_last(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """LayerNorm over the last axis ``[..., D]``."""
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    xn = (x - mean) / np.sqrt(var + eps)
    return (xn * weight + bias).astype(np.float32)


def _conv2d_3x3(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    stride: int = 1,
    padding: int = 1,
    groups: int = 1,
) -> np.ndarray:
    """Vectorized 3x3 Conv2d over ``[C_in, H, W]`` (supports depthwise via ``groups``)."""
    c_in, h, w = x.shape
    c_out, c_g, kh, kw = weight.shape
    assert kh == 3 and kw == 3
    if padding > 0:
        xp = np.pad(x, ((0, 0), (padding, padding), (padding, padding)), mode="constant")
    else:
        xp = x
    h_out = (h + 2 * padding - 3) // stride + 1
    w_out = (w + 2 * padding - 3) // stride + 1
    if groups == c_in and c_out == c_in and c_g == 1:
        # Fast depthwise 3x3 path
        out = np.zeros((c_out, h_out, w_out), dtype=np.float32)
        for dy in range(3):
            ys = slice(dy, dy + h_out * stride, stride)
            for dx in range(3):
                xs = slice(dx, dx + w_out * stride, stride)
                out += xp[:, ys, xs] * weight[:, 0, dy, dx][:, None, None]
    else:
        # im2col GEMM for dense 3x3 matching PyTorch (c_out, c_in, dy, dx) layout
        cols = np.empty((c_in, 3, 3, h_out * w_out), dtype=np.float32)
        for dy in range(3):
            ys = slice(dy, dy + h_out * stride, stride)
            for dx in range(3):
                xs = slice(dx, dx + w_out * stride, stride)
                cols[:, dy, dx, :] = xp[:, ys, xs].reshape(c_in, -1)
        out = (weight.reshape(c_out, -1) @ cols.reshape(c_in * 9, -1)).reshape(c_out, h_out, w_out)
    if bias is not None:
        out = out + bias[:, None, None]
    return out.astype(np.float32)


def _conv2d_1x1(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None) -> np.ndarray:
    c_in, h, w = x.shape
    c_out = weight.shape[0]
    w2 = weight.reshape(c_out, c_in)
    out = (w2 @ x.reshape(c_in, h * w)).reshape(c_out, h, w)
    if bias is not None:
        out = out + bias[:, None, None]
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Continuous-time Diagonal SSM (exact ZOH discretization, BIBO-stable)
# ---------------------------------------------------------------------------
def zoh_discretize_diagonal(
    log_neg_a: np.ndarray,
    B: np.ndarray,
    dt_s: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Zero-Order Hold discretization for strictly negative real diagonal A.

    Uses ``A = -exp(log_neg_a) < 0``, guaranteeing ``0 < exp(dt * A) < 1``
    (BIBO-stable) for all ``dt > 0``. Uses ``expm1`` for cancellation-free
    precision even at small ``dt = 1e-4 s``.
    """
    a = -np.exp(log_neg_a.astype(np.float64))  # [N] < 0
    dt_a = float(dt_s) * a
    a_bar = np.exp(dt_a)                       # [N] in (0, 1)
    coeff = np.expm1(dt_a) / a                 # [N] = (exp(dt*A) - 1) / A > 0
    b_bar = coeff[:, None] * B.astype(np.float64)  # [N, D]
    return a_bar, b_bar


class DiagonalS5Step:
    """Stateless-parameter, stateful-recurrent diagonal SSM cell (float64 state)."""

    def __init__(self, log_neg_a: np.ndarray, B: np.ndarray, C: np.ndarray, D_skip: np.ndarray) -> None:
        self.log_neg_a = log_neg_a.astype(np.float64)  # [N]
        self.B = B.astype(np.float64)                  # [N, D]
        self.C = C.astype(np.float64)                  # [D, N]
        self.D_skip = D_skip.astype(np.float64)        # [D]

    def step(self, u: np.ndarray, x_prev: np.ndarray, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
        """Advance state one causal step ``dt_s`` over ``u [..., D]`` and ``x_prev [..., N]``."""
        a_bar, b_bar = zoh_discretize_diagonal(self.log_neg_a, self.B, dt_s)
        u64 = u.astype(np.float64)
        x_next = x_prev * a_bar + u64 @ b_bar.T
        y = x_next @ self.C.T + u64 * self.D_skip
        return y.astype(np.float32), x_next


# ---------------------------------------------------------------------------
# Weight initialization, INT8 quantization, and budget reporting
# ---------------------------------------------------------------------------
def init_random_weights_fp32(cfg: EventSsmConfig | None = None, seed: int = 2027) -> dict[str, np.ndarray]:
    """Create deterministically initialized FP32 parameter dict matching PyTorch."""
    c = cfg or EventSsmConfig()
    rng = np.random.default_rng(seed)

    def _k_dw(ch: int) -> np.ndarray:
        return rng.normal(0.0, 1.0 / np.sqrt(9.0), size=(ch, 1, 3, 3)).astype(np.float32)

    def _k_pw(co: int, ci: int) -> np.ndarray:
        return rng.normal(0.0, 1.0 / np.sqrt(ci), size=(co, ci, 1, 1)).astype(np.float32)

    def _k_3x3(co: int, ci: int) -> np.ndarray:
        return rng.normal(0.0, 1.0 / np.sqrt(ci * 9.0), size=(co, ci, 3, 3)).astype(np.float32)

    w: dict[str, np.ndarray] = {}
    # 3 Depthwise-Separable Conv2d stages
    for idx, (ci, co) in enumerate(((c.in_channels, c.c1), (c.c1, c.c2), (c.c2, c.d_model)), start=1):
        w[f"s{idx}.dw.w"] = _k_dw(ci)
        w[f"s{idx}.dw.b"] = np.zeros(ci, dtype=np.float32)
        w[f"s{idx}.pw.w"] = _k_pw(co, ci)
        w[f"s{idx}.pw.b"] = np.zeros(co, dtype=np.float32)
        w[f"s{idx}.gn.w"] = np.ones(co, dtype=np.float32)
        w[f"s{idx}.gn.b"] = np.zeros(co, dtype=np.float32)

    # 2x residual 3x3 spatial mixer at 16x16
    for idx in (1, 2):
        w[f"mix{idx}.w"] = _k_3x3(c.d_model, c.d_model)
        w[f"mix{idx}.b"] = np.zeros(c.d_model, dtype=np.float32)
        w[f"mix{idx}.gn.w"] = np.ones(c.d_model, dtype=np.float32)
        w[f"mix{idx}.gn.b"] = np.zeros(c.d_model, dtype=np.float32)

    # Diagonal continuous-time SSM (time constants ~5 ms .. 500 ms -> A in [-200, -2])
    w["ssm.log_neg_a"] = np.linspace(np.log(2.0), np.log(120.0), c.ssm_n, dtype=np.float32)
    w["ssm.B"] = rng.normal(0.0, 1.0 / np.sqrt(c.d_model), size=(c.ssm_n, c.d_model)).astype(np.float32)
    w["ssm.C"] = rng.normal(0.0, 1.0 / np.sqrt(c.ssm_n), size=(c.d_model, c.ssm_n)).astype(np.float32)
    w["ssm.D"] = np.ones(c.d_model, dtype=np.float32)
    w["ssm.ln.w"] = np.ones(c.d_model, dtype=np.float32)
    w["ssm.ln.b"] = np.zeros(c.d_model, dtype=np.float32)
    w["ssm.proj.w"] = _k_pw(c.d_model, c.d_model)
    w["ssm.proj.b"] = np.zeros(c.d_model, dtype=np.float32)

    # Pointwise FFN (64 -> 256 -> 64)
    w["ffn.w1"] = _k_pw(c.ffn_hidden, c.d_model)
    w["ffn.b1"] = np.zeros(c.ffn_hidden, dtype=np.float32)
    w["ffn.w2"] = _k_pw(c.d_model, c.ffn_hidden)
    w["ffn.b2"] = np.zeros(c.d_model, dtype=np.float32)
    w["ffn.ln.w"] = np.ones(c.d_model, dtype=np.float32)
    w["ffn.ln.b"] = np.zeros(c.d_model, dtype=np.float32)

    # Multi-task physics head (64 -> 64 -> 6)
    w["head.c1.w"] = _k_3x3(c.d_model, c.d_model)
    w["head.c1.b"] = np.zeros(c.d_model, dtype=np.float32)
    w["head.gn.w"] = np.ones(c.d_model, dtype=np.float32)
    w["head.gn.b"] = np.zeros(c.d_model, dtype=np.float32)
    w["head.out.w"] = _k_pw(6, c.d_model)
    w["head.out.b"] = np.array([-1.0, -0.5, 0.0, 0.0, -1.0, -1.0], dtype=np.float32)
    return w


def _should_keep_fp32(name: str) -> bool:
    return (
        name.endswith(".b")
        or name.endswith(".b1")
        or name.endswith(".b2")
        or ".gn." in name
        or ".ln." in name
        or name in ("ssm.log_neg_a", "ssm.D")
    )


def save_quantized_npz(
    weights_fp32: dict[str, np.ndarray],
    path: str | Path,
    p_imo_thr: float = 0.50,
) -> int:
    """Save per-tensor INT8 quantized weights + float32 scales/biases/eigenvalues + metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        "meta::p_imo_thr": np.array([float(p_imo_thr)], dtype=np.float32),
    }
    for k, arr in weights_fp32.items():
        a = np.asarray(arr, dtype=np.float32)
        if _should_keep_fp32(k):
            payload[f"f32::{k}"] = a
        else:
            amax = float(np.max(np.abs(a)))
            scale = np.float32(amax / 127.0) if amax > 0.0 else np.float32(1.0)
            q = np.clip(np.round(a / scale), -127, 127).astype(np.int8)
            payload[f"q8::{k}"] = q
            payload[f"sc::{k}"] = np.array([scale], dtype=np.float32)
    np.savez_compressed(str(out_path), **payload)
    return int(out_path.stat().st_size)


def load_quantized_npz_with_meta(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Load dequantized weights plus checkpoint metadata (e.g. val-calibrated ``p_imo_thr``)."""
    data = np.load(str(path), allow_pickle=False)
    weights: dict[str, np.ndarray] = {}
    meta: dict[str, float] = {}
    for key in data.files:
        if key.startswith("f32::"):
            weights[key[5:]] = data[key].astype(np.float32)
        elif key.startswith("q8::"):
            name = key[4:]
            sc = float(data[f"sc::{name}"][0])
            weights[name] = (data[key].astype(np.float32) * sc).astype(np.float32)
        elif key.startswith("meta::"):
            meta[key[6:]] = float(data[key][0])
    return weights, meta


def load_quantized_npz(path: str | Path) -> dict[str, np.ndarray]:
    """Load and dequantize an INT8 ``.npz`` checkpoint back into FP32 tensors."""
    weights, _meta = load_quantized_npz_with_meta(path)
    return weights


def event_ssm_budget_report(cfg: EventSsmConfig | None = None) -> dict[str, int | float | str]:
    """Report exact parameter count, FP32/INT8 bytes, and MACs/frame."""
    c = cfg or EventSsmConfig()
    w = init_random_weights_fp32(c)
    params = int(sum(arr.size for arr in w.values()))
    fp32_bytes = params * 4
    int8_bytes = 0
    for k, arr in w.items():
        if _should_keep_fp32(k):
            int8_bytes += arr.size * 4
        else:
            int8_bytes += arr.size + 4  # INT8 + 1 f32 scale

    # MACs/frame at 128->64->32->16:
    mac_s1 = (c.in_channels * 9 + c.in_channels * c.c1) * 64 * 64
    mac_s2 = (c.c1 * 9 + c.c1 * c.c2) * 32 * 32
    mac_s3 = (c.c2 * 9 + c.c2 * c.d_model) * 16 * 16
    mac_mix = 2 * (c.d_model * c.d_model * 9) * 16 * 16
    mac_ssm = (c.ssm_n * c.d_model + c.d_model * c.ssm_n + c.d_model * c.d_model) * 16 * 16
    mac_ffn = (c.d_model * c.ffn_hidden * 2) * 16 * 16
    mac_head = (c.d_model * c.d_model * 9 + c.d_model * 6) * 16 * 16
    total_macs = int(mac_s1 + mac_s2 + mac_s3 + mac_mix + mac_ssm + mac_ffn + mac_head)

    return {
        "param_count": params,
        "fp32_bytes": fp32_bytes,
        "int8_bytes": int8_bytes,
        "macs_per_frame": total_macs,
        "mmacs_per_frame": round(total_macs / 1e6, 2),
        "target_hw": "Kria KV260 DPU / Orin Nano (Stage 1) + iCE40 UP5K / Zynq (Stage 3)",
    }


# ---------------------------------------------------------------------------
# Pure-NumPy Causal Event-SSM Inference Engine
# ---------------------------------------------------------------------------
class CausalEventSsmNumpy:
    """Strictly causal continuous-time Event-SSM running purely in NumPy."""

    def __init__(
        self,
        weights: dict[str, np.ndarray] | None = None,
        cfg: EventSsmConfig | None = None,
    ) -> None:
        self.cfg = cfg or EventSsmConfig()
        self.w = weights if weights is not None else init_random_weights_fp32(self.cfg)
        self.ssm = DiagonalS5Step(
            self.w["ssm.log_neg_a"],
            self.w["ssm.B"],
            self.w["ssm.C"],
            self.w["ssm.D"],
        )
        # Per-cell hidden state [16, 16, N]
        self.state = np.zeros((IRIS_GRID_H, IRIS_GRID_W, self.cfg.ssm_n), dtype=np.float64)

    def reset(self) -> None:
        self.state.fill(0.0)

    def forward_voxel(
        self,
        voxel: np.ndarray,
        dt_s: float = 0.010,
        return_stages: bool = False,
    ) -> dict[str, np.ndarray]:
        """Run one causal step on ``voxel (13, 128, 128)`` with arbitrary ``dt_s > 0``."""
        c = self.cfg
        w = self.w
        x = np.asarray(voxel, dtype=np.float32)
        stages: dict[str, np.ndarray] = {}

        # 3 depthwise-separable Conv2d stages (GroupNorm + SiLU, zero BatchNorm)
        for idx, ng in ((1, c.gn1_groups), (2, c.gn2_groups), (3, c.gn_d_groups)):
            x = _conv2d_3x3(x, w[f"s{idx}.dw.w"], w[f"s{idx}.dw.b"], stride=2, padding=1, groups=x.shape[0])
            x = _conv2d_1x1(x, w[f"s{idx}.pw.w"], w[f"s{idx}.pw.b"])
            x = _silu(_group_norm(x, w[f"s{idx}.gn.w"], w[f"s{idx}.gn.b"], ng, eps=c.eps_norm))
            if return_stages:
                stages[f"DSConv{idx}"] = x.copy()

        # 2x residual 3x3 spatial mixer at 16x16
        for idx in (1, 2):
            r = _conv2d_3x3(x, w[f"mix{idx}.w"], w[f"mix{idx}.b"], stride=1, padding=1)
            r = _silu(_group_norm(r, w[f"mix{idx}.gn.w"], w[f"mix{idx}.gn.b"], c.gn_d_groups, eps=c.eps_norm))
            x = x + r
            if return_stages:
                stages[f"Mixer{idx}"] = x.copy()

        # Continuous-time diagonal SSM per (y, x) cell
        u = np.transpose(x, (1, 2, 0))  # [16, 16, D]
        y_ssm, self.state = self.ssm.step(u, self.state, dt_s=dt_s)
        y_ln = _layer_norm_last(u + y_ssm, w["ssm.ln.w"], w["ssm.ln.b"], eps=c.eps_norm)
        x = np.transpose(y_ln, (2, 0, 1))
        x = x + _conv2d_1x1(x, w["ssm.proj.w"], w["ssm.proj.b"])
        if return_stages:
            stages["S5"] = x.copy()

        # Pointwise FFN (64 -> 256 -> 64)
        f = _silu(_conv2d_1x1(x, w["ffn.w1"], w["ffn.b1"]))
        f = _conv2d_1x1(f, w["ffn.w2"], w["ffn.b2"])
        x_fn = _layer_norm_last(np.transpose(x + f, (1, 2, 0)), w["ffn.ln.w"], w["ffn.ln.b"], eps=c.eps_norm)
        x = np.transpose(x_fn, (2, 0, 1))
        if return_stages:
            stages["FFN"] = x.copy()

        # Multi-task physics head (16x16 -> 6 channels)
        h = _conv2d_3x3(x, w["head.c1.w"], w["head.c1.b"], stride=1, padding=1)
        h = _silu(_group_norm(h, w["head.gn.w"], w["head.gn.b"], c.gn_d_groups, eps=c.eps_norm))
        out = _conv2d_1x1(h, w["head.out.w"], w["head.out.b"])  # [6, 16, 16]
        if return_stages:
            stages["Head"] = out.copy()

        logit_imo = out[0]
        p_imo = _sigmoid(logit_imo)
        s_hat = np.clip(_softplus(out[1]), 0.0, c.max_div).astype(np.float32)
        vx_comp = (out[2] * 100.0).astype(np.float32)
        vy_comp = (out[3] * 100.0).astype(np.float32)
        horiz_edge = _sigmoid(out[4])
        vert_edge = _sigmoid(out[5])
        # Hard foreground gate eliminates multiplicative p_imo * s_hat under-scaling
        div_map = np.where(p_imo >= c.p_imo_gate, s_hat, np.float32(0.0)).astype(np.float32)
        res = {
            "raw": out,
            "logit_imo": logit_imo,
            "p_imo": p_imo,
            "s_hat": s_hat,
            "div_map": div_map,
            "vx_comp": vx_comp,
            "vy_comp": vy_comp,
            "horiz_edge": horiz_edge,
            "vert_edge": vert_edge,
        }
        if return_stages:
            res["_stages"] = stages  # type: ignore[assignment]
        return res

    def step_to_obs(
        self,
        t_now_s: float,
        dt_s: float,
        ev_x: np.ndarray,
        ev_y: np.ndarray,
        ev_t_s: np.ndarray,
        ev_p: np.ndarray,
        wx_rad_s: float = 0.0,
        wy_rad_s: float = 0.0,
        wz_rad_s: float = 0.0,
        f_px: float = 250.0,
        cx_cam: float = 160.0,
        cy_cam: float = 160.0,
        use_imu_comp: bool = True,
    ) -> tuple[Stage1GridObs, float, dict[str, np.ndarray]]:
        """Build voxel -> step causal Event-SSM -> emit exact ``Stage1GridObs``."""
        vox = build_causal_event_voxel(
            ev_x, ev_y, ev_t_s, ev_p,
            t_now_s=t_now_s, dt_s=dt_s,
            wx_rad_s=wx_rad_s, wy_rad_s=wy_rad_s, wz_rad_s=wz_rad_s,
            f_px=f_px, cx_cam=cx_cam, cy_cam=cy_cam,
            use_imu_comp=use_imu_comp,
            voxel_size=self.cfg.voxel_size, t_bins=self.cfg.t_bins,
        )
        preds = self.forward_voxel(vox, dt_s=dt_s)
        div_map = preds["div_map"]
        p_imo = preds["p_imo"]
        sae_act = np.clip(vox[: self.cfg.t_bins * 2].sum(axis=0).reshape(16, 8, 16, 8).mean(axis=(1, 3)) * 0.5, 0.0, 1.0).astype(np.float32)

        active = div_map[p_imo >= self.cfg.p_imo_gate]
        if active.size >= 4:
            k_top = min(4, active.size)
            pk = float(np.mean(np.partition(active, -k_top)[-k_top:]))
        else:
            pk = float(np.max(active)) if active.size > 0 else 0.0

        if t_now_s >= 0.030 and pk >= self.cfg.tau_div:
            ttc_ms = int(np.clip(round(1000.0 / max(pk, 1e-6)), IRIS_TTC_MIN_MS, IRIS_TTC_MAX_MS))
        else:
            ttc_ms = IRIS_TTC_NONE

        obs = Stage1GridObs(
            t_s=float(t_now_s),
            div_map=div_map,
            vx_comp=preds["vx_comp"],
            vy_comp=preds["vy_comp"],
            sae_act=np.maximum(sae_act, (p_imo >= self.cfg.p_imo_gate).astype(np.float32) * 0.35),
            horiz_edge=preds["horiz_edge"],
            vert_edge=preds["vert_edge"],
            ttc_est_ms=ttc_ms,
        )
        return obs, pk, preds


def extract_event_ssm_observations(
    seq: Any,
    model: CausalEventSsmNumpy,
    eval_dt_s: float = 0.010,
    use_imu_comp: bool = True,
) -> tuple[list[Stage1GridObs], np.ndarray, np.ndarray]:
    """Run ``CausalEventSsmNumpy`` causally across an ``Evimo2Sequence``."""
    from sim.evimo2_loader import interpolate_gyro_to_windows

    model.reset()
    f_scaled = 0.5 * (seq.intrinsics.fx + seq.intrinsics.fy)
    cx_scaled = seq.intrinsics.cx
    cy_scaled = seq.intrinsics.cy
    ev_t_s = seq.t_us.astype(np.float64) * 1e-6
    eval_times = np.arange(eval_dt_s, seq.duration_s + 0.5 * eval_dt_s, eval_dt_s)
    wx_w, wy_w, wz_w = interpolate_gyro_to_windows(eval_times, seq.imu_t_s, seq.wx, seq.wy, seq.wz)
    gyro_deg = np.rad2deg(np.sqrt(wx_w * wx_w + wy_w * wy_w + wz_w * wz_w))

    obs_list: list[Stage1GridObs] = []
    pk_arr = np.zeros(eval_times.size, dtype=np.float64)
    i0 = 0
    for wi, t_now in enumerate(eval_times):
        t_now_f = float(t_now)
        i1 = int(np.searchsorted(ev_t_s, t_now_f, side="right"))
        obs, pk, _ = model.step_to_obs(
            t_now_s=t_now_f,
            dt_s=eval_dt_s,
            ev_x=seq.x[i0:i1],
            ev_y=seq.y[i0:i1],
            ev_t_s=ev_t_s[i0:i1],
            ev_p=seq.p[i0:i1],
            wx_rad_s=float(wx_w[wi]),
            wy_rad_s=float(wy_w[wi]),
            wz_rad_s=float(wz_w[wi]),
            f_px=f_scaled,
            cx_cam=cx_scaled,
            cy_cam=cy_scaled,
            use_imu_comp=use_imu_comp and seq.has_real_imu,
        )
        i0 = i1
        obs_list.append(obs)
        pk_arr[wi] = pk
    return obs_list, pk_arr, gyro_deg
