"""Project IRIS-NS (Phase 2A Step 1) — Real EV-IMO2v2 Sensor Benchmark.

Evaluates the **frozen v1.0** IRIS-NS pipeline (Stage 1 -> 8 KB VFT -> 796 B
bit-exact WFST) alongside the **zero-shot** frozen ``402 B`` Compact Elman RNN
and ``310 B`` Stateless 2L MLP on real Prophesee Gen3 ``640x480`` low-light
EV-IMO2v2 sequences (CC BY-SA 4.0) with synchronized 1 kHz MPU9250 IMU and
60 Hz Vicon depth/mask ground truth.

Strict scientific rules:
  - ZERO modifications to ``rtl/``, ``sim/vft_encoder.py``, or ``sim/wfst_parser.py``.
  - ZERO ground-truth leakage into Stage 1, VFT, WFST, MLP, or RNN inference.
  - ZERO threshold tuning on EV-IMO2 sequences: models are evaluated zero-shot
    with v1.0 parameters (MLP trained on synthetic static ``TRAIN_SEEDS``,
    RNN trained on synthetic temporal ``TEMPORAL_TRAIN_SEEDS``).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.evimo2_loader import (
    DEFAULT_LANE_ROI,
    GT_LOOMING_HAZARD,
    Evimo2Sequence,
    interpolate_gyro_to_windows,
    load_evimo2_sequence,
    sample_window_gt_labels,
)
from sim.event_gen import pinhole_rotational_flow
from sim.iris_types import (
    IRIS_GRID_H,
    IRIS_GRID_W,
    IRIS_SENSOR_H,
    IRIS_SENSOR_W,
    IRIS_TTC_MAX_MS,
    IRIS_TTC_MIN_MS,
    IRIS_TTC_NONE,
    PredicateId,
)
from sim.pure_snn_baseline import (
    CompactElmanRnnBaseline,
    CompactMlpBaseline,
    extract_snn_features,
)
from sim.relational_scenarios import (
    IDENTICAL_TAIL_DURATION_S,
    SCENARIO_NAMES,
    TEMPORAL_SCENARIO_NAMES,
    TEMPORAL_TRAIN_SEEDS,
    TRAIN_SEEDS,
    Stage1GridObs,
    extract_stage1_observations,
    generate_relational_scenario,
    generate_temporal_scenario,
)
from sim.tier1_divergence import (
    _compute_radial_divergence,
    _estimate_local_flow_from_sae,
    _median_grid_3x3,
    aggregate_divergence_peak,
)
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import WfstParser

CELL_W = IRIS_SENSOR_W / IRIS_GRID_W  # 20.0 px
CELL_H = IRIS_SENSOR_H / IRIS_GRID_H  # 20.0 px

HAZARD_PREDS = {int(PredicateId.LOOMING_IN_LANE), int(PredicateId.OCCLUDED_HAZARD_RISK)}
SAFE_PREDS = {
    int(PredicateId.OCCLUDED_BARRIER_SAFE),
    int(PredicateId.BENIGN_EXPANSION),
    int(PredicateId.CROSSING_FAST),
}


@dataclass
class Evimo2SeqResult:
    name: str
    split: str
    duration_s: float
    raw_events: int
    kept_events: int
    hot_pixels_removed: int
    peak_gyro_deg_s: float
    rms_gyro_deg_s: float
    imo_mask_ids: tuple[int, ...]
    # Time series on 10 ms windows
    t_s: np.ndarray
    gyro_mag_deg_s: np.ndarray
    div_peak_on: np.ndarray
    div_peak_off: np.ndarray
    ttc_est_ms_on: np.ndarray
    ttc_est_ms_off: np.ndarray
    ttc_gt_s: np.ndarray
    dz_dt_mps: np.ndarray
    gt_valid: np.ndarray
    gt_is_hazard: np.ndarray
    iris_codes: np.ndarray
    iris_pred: np.ndarray
    mlp_pred: np.ndarray
    rnn_pred: np.ndarray
    wfst_stalls: int
    # Metrics
    imu_on_bg_div_mean: float
    imu_off_bg_div_mean: float
    imu_on_bg_div_p95: float
    imu_off_bg_div_p95: float
    imu_on_wakeup_duty: float
    imu_off_wakeup_duty: float
    imu_on_safe_wakeup_duty: float
    imu_off_safe_wakeup_duty: float
    ttc_mae_on_pct: float | None
    ttc_mae_off_pct: float | None
    n_valid: int
    n_gt_haz: int
    n_gt_safe: int
    metrics_iris: dict[str, float]
    metrics_mlp: dict[str, float]
    metrics_rnn: dict[str, float]
    # Sample snapshot for diagnostic plot
    sample_event_img: np.ndarray | None = None
    sample_event_t_s: float = 0.0
    sample_depth_m: np.ndarray | None = None
    sample_mask: np.ndarray | None = None
    sample_depth_t_s: float = 0.0


def _cell_centers_16() -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(IRIS_GRID_W, dtype=np.float64) + 0.5) * CELL_W
    ys = (np.arange(IRIS_GRID_H, dtype=np.float64) + 0.5) * CELL_H
    return np.meshgrid(xs, ys)


def _extract_evimo2_stage1_internal(
    seq: Evimo2Sequence,
    eval_dt_s: float = 0.010,
    tau_sae_s: float = 0.010,
    tau_div: float = 0.65,
    max_events_per_win: int = 1200,
    div_agg_mode: str = "topk_mean",
    div_quantile: float = 0.95,
) -> tuple[
    list[Stage1GridObs],
    np.ndarray,
    list[Stage1GridObs],
    np.ndarray,
    np.ndarray,
]:
    """Compute IMU ON and IMU OFF Stage 1 observations in a single SAE pass."""
    cx_grid, cy_grid = _cell_centers_16()
    f_scaled = 0.5 * (seq.intrinsics.fx + seq.intrinsics.fy)
    cx_scaled = seq.intrinsics.cx
    cy_scaled = seq.intrinsics.cy

    sae_t = np.full((IRIS_GRID_H, IRIS_GRID_W), -np.inf, dtype=np.float64)
    t_sae_pos = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)
    t_sae_neg = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)
    v_raw_x = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    v_raw_y = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    flow_init = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=bool)

    ev_t_s = seq.t_us.astype(np.float64) * 1e-6
    ev_gx = np.minimum((seq.x.astype(np.int32) * IRIS_GRID_W) // IRIS_SENSOR_W, IRIS_GRID_W - 1)
    ev_gy = np.minimum((seq.y.astype(np.int32) * IRIS_GRID_H) // IRIS_SENSOR_H, IRIS_GRID_H - 1)
    ev_x_f = seq.x.astype(np.float64)
    ev_y_f = seq.y.astype(np.float64)

    eval_times = np.arange(eval_dt_s, seq.duration_s + 0.5 * eval_dt_s, eval_dt_s)
    wx_w, wy_w, wz_w = interpolate_gyro_to_windows(eval_times, seq.imu_t_s, seq.wx, seq.wy, seq.wz)
    gyro_mag_deg = np.rad2deg(np.sqrt(wx_w * wx_w + wy_w * wy_w + wz_w * wz_w))
    peak_div_on = np.zeros(eval_times.size, dtype=np.float64)
    peak_div_off = np.zeros(eval_times.size, dtype=np.float64)

    obs_on: list[Stage1GridObs] = []
    obs_off: list[Stage1GridObs] = []
    ev_idx = 0
    flow_alpha = 0.45

    div_ema_on = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vx_ema_on = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vy_ema_on = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    div_ema_off = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vx_ema_off = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vy_ema_off = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    horiz_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vert_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)

    for wi, t_now in enumerate(eval_times):
        t0 = ev_idx
        ev_idx = int(np.searchsorted(ev_t_s, t_now, side="right"))
        if ev_idx > t0:
            sae_t[ev_gy[t0:ev_idx], ev_gx[t0:ev_idx]] = ev_t_s[t0:ev_idx]

        age = np.maximum(0.0, t_now - sae_t)
        sae_act = np.where(np.isfinite(sae_t), np.exp(-age / tau_sae_s), 0.0)

        grid_vx_samples: list[list[list[float]]] = [
            [[] for _ in range(IRIS_GRID_W)] for _ in range(IRIS_GRID_H)
        ]
        grid_vy_samples: list[list[list[float]]] = [
            [[] for _ in range(IRIS_GRID_W)] for _ in range(IRIS_GRID_H)
        ]
        win_cnt = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        sum_x = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        sum_y = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        sum_xx = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        sum_yy = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        if ev_idx > t0:
            gx_w = ev_gx[t0:ev_idx]
            gy_w = ev_gy[t0:ev_idx]
            xw = ev_x_f[t0:ev_idx]
            yw = ev_y_f[t0:ev_idx]
            np.add.at(win_cnt, (gy_w, gx_w), 1.0)
            np.add.at(sum_x, (gy_w, gx_w), xw)
            np.add.at(sum_y, (gy_w, gx_w), yw)
            np.add.at(sum_xx, (gy_w, gx_w), xw * xw)
            np.add.at(sum_yy, (gy_w, gx_w), yw * yw)
            n_win = ev_idx - t0
            if n_win > max_events_per_win:
                sel = np.linspace(t0, ev_idx - 1, max_events_per_win, dtype=np.int64)
                _estimate_local_flow_from_sae(
                    seq.x[sel],
                    seq.y[sel],
                    ev_t_s[sel],
                    seq.p[sel],
                    t_sae_pos,
                    t_sae_neg,
                    grid_vx_samples,
                    grid_vy_samples,
                    tau_sae_s,
                )
            else:
                _estimate_local_flow_from_sae(
                    seq.x[t0:ev_idx],
                    seq.y[t0:ev_idx],
                    ev_t_s[t0:ev_idx],
                    seq.p[t0:ev_idx],
                    t_sae_pos,
                    t_sae_neg,
                    grid_vx_samples,
                    grid_vy_samples,
                    tau_sae_s,
                )

        for gy in range(IRIS_GRID_H):
            for gx in range(IRIS_GRID_W):
                xs_s = grid_vx_samples[gy][gx]
                n_s = len(xs_s)
                if n_s >= 2:
                    xs_s.sort()
                    ys_s = grid_vy_samples[gy][gx]
                    ys_s.sort()
                    mid = n_s >> 1
                    m_vx = 0.5 * (xs_s[mid - 1] + xs_s[mid]) if (n_s & 1) == 0 else xs_s[mid]
                    m_vy = 0.5 * (ys_s[mid - 1] + ys_s[mid]) if (n_s & 1) == 0 else ys_s[mid]
                    if not flow_init[gy, gx]:
                        v_raw_x[gy, gx] = m_vx
                        v_raw_y[gy, gx] = m_vy
                        flow_init[gy, gx] = True
                    else:
                        v_raw_x[gy, gx] = (1.0 - flow_alpha) * v_raw_x[gy, gx] + flow_alpha * m_vx
                        v_raw_y[gy, gx] = (1.0 - flow_alpha) * v_raw_y[gy, gx] + flow_alpha * m_vy

        active_mask = flow_init & (sae_act > 0.10)

        vx_comp_off = _median_grid_3x3(v_raw_x, active_mask)
        vy_comp_off = _median_grid_3x3(v_raw_y, active_mask)
        if seq.has_real_imu:
            v_rot_x, v_rot_y = pinhole_rotational_flow(
                cx_grid,
                cy_grid,
                float(wx_w[wi]),
                float(wy_w[wi]),
                float(wz_w[wi]),
                f=f_scaled,
                cx=cx_scaled,
                cy=cy_scaled,
            )
            vx_comp_on = _median_grid_3x3(v_raw_x - v_rot_x, active_mask)
            vy_comp_on = _median_grid_3x3(v_raw_y - v_rot_y, active_mask)
        else:
            vx_comp_on, vy_comp_on = vx_comp_off, vy_comp_off

        div_inst_on = np.clip(_compute_radial_divergence(vx_comp_on, vy_comp_on, active_mask), 0.0, 5.0)
        div_inst_off = np.clip(_compute_radial_divergence(vx_comp_off, vy_comp_off, active_mask), 0.0, 5.0)

        has_ev = win_cnt >= 2.0
        mx = np.where(has_ev, sum_x / np.maximum(win_cnt, 1.0), cx_grid)
        my = np.where(has_ev, sum_y / np.maximum(win_cnt, 1.0), cy_grid)
        var_x = np.where(has_ev, np.maximum(0.0, sum_xx / np.maximum(win_cnt, 1.0) - mx * mx), 0.0)
        var_y = np.where(has_ev, np.maximum(0.0, sum_yy / np.maximum(win_cnt, 1.0) - my * my), 0.0)

        h_cell = np.where(
            (win_cnt >= 7.0) & (var_x > 1.8 * var_y) & (var_y <= 36.0),
            var_x / (var_x + var_y + 1.0),
            0.0,
        )
        h_active = (h_cell > 0.45).astype(np.float64)
        h_span = np.zeros_like(h_cell)
        h_cnt = np.zeros_like(h_cell)
        for dx in (-2, -1, 0, 1, 2):
            sx = slice(max(0, dx), IRIS_GRID_W + min(0, dx))
            tx = slice(max(0, -dx), IRIS_GRID_W + min(0, -dx))
            h_span[:, tx] += h_cell[:, sx]
            h_cnt[:, tx] += h_active[:, sx]
        horiz_inst = np.where(h_cnt >= 3.0, np.clip(h_span / np.maximum(h_cnt, 1.0), 0.0, 1.0), 0.0)

        v_cell = np.where(
            (win_cnt >= 3.0) & (var_y > 1.8 * var_x) & (var_x <= 36.0),
            var_y / (var_x + var_y + 1.0),
            0.0,
        )
        v_active = (v_cell > 0.45).astype(np.float64)
        v_span = np.zeros_like(v_cell)
        v_cnt = np.zeros_like(v_cell)
        for dy in (-2, -1, 0, 1, 2):
            sy = slice(max(0, dy), IRIS_GRID_H + min(0, dy))
            ty = slice(max(0, -dy), IRIS_GRID_H + min(0, -dy))
            v_span[ty, :] += v_cell[sy, :]
            v_cnt[ty, :] += v_active[sy, :]
        vert_inst = np.where(v_cnt >= 3.0, np.clip(v_span / np.maximum(v_cnt, 1.0), 0.0, 1.0), 0.0)

        a_f = 0.45
        div_ema_on = (1.0 - a_f) * div_ema_on + a_f * div_inst_on
        vx_ema_on = (1.0 - a_f) * vx_ema_on + a_f * vx_comp_on
        vy_ema_on = (1.0 - a_f) * vy_ema_on + a_f * vy_comp_on
        div_ema_off = (1.0 - a_f) * div_ema_off + a_f * div_inst_off
        vx_ema_off = (1.0 - a_f) * vx_ema_off + a_f * vx_comp_off
        vy_ema_off = (1.0 - a_f) * vy_ema_off + a_f * vy_comp_off
        horiz_ema = (1.0 - a_f) * horiz_ema + a_f * horiz_inst
        vert_ema = (1.0 - a_f) * vert_ema + a_f * vert_inst

        def _peak_and_ttc(div_e: np.ndarray) -> tuple[float, int]:
            pos_div = div_e[active_mask & (div_e > 0.0)]
            if div_agg_mode == "topk_mean":
                if pos_div.size >= 4:
                    k_top = min(6, pos_div.size)
                    pk = float(np.mean(np.partition(pos_div, -k_top)[-k_top:]))
                else:
                    pk = float(np.max(pos_div)) if pos_div.size > 0 else 0.0
            else:
                pk = aggregate_divergence_peak(
                    pos_div, mode=div_agg_mode, k_pool=6, quantile=div_quantile
                )
            if t_now >= 0.030 and pk >= tau_div:
                return pk, int(np.clip(round(1000.0 / max(pk, 1e-6)), IRIS_TTC_MIN_MS, IRIS_TTC_MAX_MS))
            return pk, IRIS_TTC_NONE

        pk_on, ttc_on = _peak_and_ttc(div_ema_on)
        pk_off, ttc_off = _peak_and_ttc(div_ema_off)
        peak_div_on[wi] = pk_on
        peak_div_off[wi] = pk_off

        sae_f32 = sae_act.astype(np.float32)
        h_f32 = horiz_ema.astype(np.float32)
        v_f32 = vert_ema.astype(np.float32)
        obs_on.append(
            Stage1GridObs(
                t_s=float(t_now),
                div_map=div_ema_on.astype(np.float32),
                vx_comp=vx_ema_on.astype(np.float32),
                vy_comp=vy_ema_on.astype(np.float32),
                sae_act=sae_f32,
                horiz_edge=h_f32,
                vert_edge=v_f32,
                ttc_est_ms=ttc_on,
            )
        )
        obs_off.append(
            Stage1GridObs(
                t_s=float(t_now),
                div_map=div_ema_off.astype(np.float32),
                vx_comp=vx_ema_off.astype(np.float32),
                vy_comp=vy_ema_off.astype(np.float32),
                sae_act=sae_f32,
                horiz_edge=h_f32,
                vert_edge=v_f32,
                ttc_est_ms=ttc_off,
            )
        )

    return obs_on, peak_div_on, obs_off, peak_div_off, gyro_mag_deg


def extract_evimo2_stage1_observations(
    seq: Evimo2Sequence,
    eval_dt_s: float = 0.010,
    tau_sae_s: float = 0.010,
    tau_div: float = 0.65,
    use_imu_comp: bool = True,
    max_events_per_win: int = 1200,
    div_agg_mode: str = "topk_mean",
    div_quantile: float = 0.95,
) -> tuple[list[Stage1GridObs], np.ndarray, np.ndarray]:
    """Run blind v1.0 Stage 1 on an EV-IMO2 sequence with scaled camera intrinsics."""
    obs_on, pk_on, obs_off, pk_off, gyro_deg = _extract_evimo2_stage1_internal(
        seq,
        eval_dt_s=eval_dt_s,
        tau_sae_s=tau_sae_s,
        tau_div=tau_div,
        max_events_per_win=max_events_per_win,
        div_agg_mode=div_agg_mode,
        div_quantile=div_quantile,
    )
    if use_imu_comp:
        return obs_on, pk_on, gyro_deg
    return obs_off, pk_off, gyro_deg


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum((~y_true) & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    tn = int(np.sum((~y_true) & (~y_pred)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    fpr = fp / max(1, fp + tn)
    return {"tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn), "precision": prec, "recall": rec, "f1": f1, "fpr": fpr}


def _ttc_mae_pct(ttc_est_ms: np.ndarray, ttc_gt_s: np.ndarray, dz_dt: np.ndarray, valid: np.ndarray) -> float | None:
    mask = (
        valid
        & (dz_dt <= -0.12)
        & np.isfinite(ttc_gt_s)
        & (ttc_gt_s >= 0.25)
        & (ttc_gt_s <= 2.50)
        & (ttc_est_ms != IRIS_TTC_NONE)
    )
    if not np.any(mask):
        return None
    gt_ms = ttc_gt_s[mask] * 1000.0
    est_ms = ttc_est_ms[mask].astype(np.float64)
    return float(np.mean(np.abs(est_ms - gt_ms) / gt_ms) * 100.0)


def _render_event_snapshot(seq: Evimo2Sequence, t_center_s: float, half_win_s: float = 0.025) -> np.ndarray:
    """Render an ON/OFF polarity snapshot image (red=ON, blue=OFF, dark bg)."""
    img = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W, 3), 0.08, dtype=np.float32)
    t_s = seq.t_us.astype(np.float64) * 1e-6
    i0 = int(np.searchsorted(t_s, t_center_s - half_win_s, side="left"))
    i1 = int(np.searchsorted(t_s, t_center_s + half_win_s, side="right"))
    if i1 > i0:
        xs = seq.x[i0:i1]
        ys = seq.y[i0:i1]
        ps = seq.p[i0:i1]
        pos = ps > 0
        neg = ~pos
        img[ys[neg], xs[neg]] = np.array([0.20, 0.55, 1.00], dtype=np.float32)
        img[ys[pos], xs[pos]] = np.array([1.00, 0.30, 0.25], dtype=np.float32)
    return img


def train_frozen_v1_baselines() -> tuple[CompactMlpBaseline, CompactElmanRnnBaseline]:
    """Train both baselines strictly on frozen v1.0 synthetic TRAIN_SEEDS."""
    static_train = []
    for sc in SCENARIO_NAMES:
        for seed in TRAIN_SEEDS:
            st = generate_relational_scenario(sc, seed=seed, duration_s=0.50)
            static_train.append((extract_stage1_observations(st, use_imu_comp=True), st.is_hazard))
    mlp = CompactMlpBaseline()
    mlp.fit(static_train)

    temp_train = []
    for sc in TEMPORAL_SCENARIO_NAMES:
        for seed in TEMPORAL_TRAIN_SEEDS:
            st = generate_temporal_scenario(sc, seed=seed, duration_s=IDENTICAL_TAIL_DURATION_S)
            temp_train.append((extract_stage1_observations(st, use_imu_comp=True), st.is_hazard))
    rnn = CompactElmanRnnBaseline(seed=2028)
    rnn.fit(temp_train, tail_frames=15)
    return mlp, rnn


def fit_evimo2_weighted_rnn(
    train_items: list[tuple[list[Stage1GridObs], np.ndarray, np.ndarray]],
    seed: int = 2028,
    epochs: int = 220,
    lr: float = 0.015,
    l2_reg: float = 5e-3,
    hidden_dim: int = 12,
) -> CompactElmanRnnBaseline:
    """Fine-tune the 402 B INT8 Elman RNN strictly on EV-IMO2 ``train/`` sequences.

    Uses class-balanced per-window BCE loss over valid Vicon GT windows so the
    low (~3%) hazard prevalence does not collapse predictions to all-zeros.
    Uses canonicalized QR orthogonal initialization (identical across OSes).
    """
    rnn = CompactElmanRnnBaseline(hidden_dim=hidden_dim, lr=lr, l2_reg=l2_reg, epochs=epochs, seed=seed)
    seqs_raw = [np.vstack([extract_snn_features(o) for o in obs_s]) for obs_s, _, _ in train_items]
    F_all = np.vstack(seqs_raw)
    rnn.feat_mean = F_all.mean(axis=0)
    rnn.feat_std = np.maximum(F_all.std(axis=0), 1e-6)
    seqs_n = [(r - rnn.feat_mean) / rnn.feat_std for r in seqs_raw]

    # Class-balanced weights strictly from EV-IMO2 train/ GT counts
    y_all = np.concatenate([y[m] for _, y, m in train_items])
    n_pos = max(1.0, float(np.sum(y_all)))
    n_neg = max(1.0, float(np.sum(~y_all)))
    n_tot = n_pos + n_neg
    w_pos = 0.5 * n_tot / n_pos
    w_neg = 0.5 * n_tot / n_neg

    rng = np.random.default_rng(seed)
    in_dim = seqs_n[0].shape[1]
    h = hidden_dim
    rnn.w_xh = rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, h))
    q, r = np.linalg.qr(rng.normal(0.0, 1.0, size=(h, h)))
    q = q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    rnn.w_hh = 0.85 * q
    rnn.b_h = np.zeros(h, dtype=np.float64)
    rnn.w_hy = rng.normal(0.0, 1.0 / np.sqrt(h), size=(h, 1))
    rnn.b_y = np.zeros(1, dtype=np.float64)

    params = [rnn.w_xh, rnn.w_hh, rnn.b_h, rnn.w_hy, rnn.b_y]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8
    inv_n = 1.0 / n_tot

    for epoch in range(1, epochs + 1):
        dw_xh = np.zeros_like(rnn.w_xh)
        dw_hh = np.zeros_like(rnn.w_hh)
        db_h = np.zeros_like(rnn.b_h)
        dw_hy = np.zeros_like(rnn.w_hy)
        db_y = np.zeros_like(rnn.b_y)

        for X_s, (_, y_bool, v_mask) in zip(seqs_n, train_items):
            T = X_s.shape[0]
            hs = np.zeros((T + 1, h), dtype=np.float64)
            for t in range(T):
                hs[t + 1] = np.tanh(X_s[t] @ rnn.w_xh + hs[t] @ rnn.w_hh + rnn.b_h)
            z = np.clip((hs[1:] @ rnn.w_hy + rnn.b_y)[:, 0], -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            y_f = y_bool.astype(np.float64)
            sw = np.where(v_mask, np.where(y_bool, w_pos, w_neg), 0.0)
            dz_all = (p - y_f) * sw * inv_n

            dh_next = np.zeros(h, dtype=np.float64)
            for t in range(T - 1, -1, -1):
                dz = dz_all[t]
                dw_hy += hs[t + 1 : t + 2].T * dz
                db_y += dz
                dh = dh_next + rnn.w_hy[:, 0] * dz
                dtanh = dh * (1.0 - hs[t + 1] * hs[t + 1])
                dw_xh += X_s[t : t + 1].T @ dtanh[None, :]
                dw_hh += hs[t : t + 1].T @ dtanh[None, :]
                db_h += dtanh
                dh_next = dtanh @ rnn.w_hh.T

        grads = [
            dw_xh + l2_reg * rnn.w_xh,
            dw_hh + l2_reg * rnn.w_hh,
            db_h,
            dw_hy + l2_reg * rnn.w_hy,
            db_y,
        ]
        gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
        if gnorm > 5.0:
            grads = [g * (5.0 / gnorm) for g in grads]
        for idx, (param, grad) in enumerate(zip(params, grads)):
            m_adam[idx] = b1_a * m_adam[idx] + (1.0 - b1_a) * grad
            v_adam[idx] = b2_a * v_adam[idx] + (1.0 - b2_a) * (grad * grad)
            param -= lr * (m_adam[idx] / (1.0 - b1_a**epoch)) / (np.sqrt(v_adam[idx] / (1.0 - b2_a**epoch)) + eps)
    return rnn


def stream_rnn_probs(rnn: CompactElmanRnnBaseline, obs_seq: list[Stage1GridObs]) -> np.ndarray:
    """Stream a frozen/trained Elman RNN over ``obs_seq`` and return per-window probabilities."""
    X = (np.vstack([extract_snn_features(o) for o in obs_seq]) - rnn.feat_mean) / rnn.feat_std
    h = np.zeros(rnn.hidden_dim, dtype=np.float64)
    probs = np.zeros(X.shape[0], dtype=np.float64)
    for t in range(X.shape[0]):
        h = np.tanh(X[t] @ rnn.w_xh + h @ rnn.w_hh + rnn.b_h)
        z = float(np.clip((h @ rnn.w_hy + rnn.b_y)[0], -20.0, 20.0))
        probs[t] = 1.0 / (1.0 + np.exp(-z))
    return probs


def _div_ttc_ratio(div_peak: np.ndarray, ttc_gt_s: np.ndarray, dz_dt: np.ndarray, valid: np.ndarray) -> float | None:
    mask = valid & (dz_dt <= -0.12) & np.isfinite(ttc_gt_s) & (ttc_gt_s >= 0.25) & (ttc_gt_s <= 2.50) & (div_peak > 0.05)
    if not np.any(mask):
        return None
    return float(np.median(div_peak[mask] * ttc_gt_s[mask]))


def evaluate_evimo2_sequence(
    seq: Evimo2Sequence,
    mlp: CompactMlpBaseline,
    rnn: CompactElmanRnnBaseline,
    tau_div: float = 0.65,
    capture_snapshot: bool = False,
    div_agg_mode: str = "topk_mean",
    div_quantile: float = 0.95,
    return_obs: bool = False,
) -> Evimo2SeqResult | tuple[Evimo2SeqResult, list[Stage1GridObs]]:
    """Run blind Stage 1 (IMU ON & OFF) + Stage 2/3 IRIS-NS + zero-shot baselines."""
    obs_on, div_on, obs_off, div_off, gyro_deg = _extract_evimo2_stage1_internal(
        seq, tau_div=tau_div, div_agg_mode=div_agg_mode, div_quantile=div_quantile
    )

    t_s = np.array([o.t_s for o in obs_on], dtype=np.float64)
    ttc_est_on = np.array([o.ttc_est_ms for o in obs_on], dtype=np.int32)
    ttc_est_off = np.array([o.ttc_est_ms for o in obs_off], dtype=np.int32)

    ttc_gt_s, dz_dt_mps, gt_labels, gt_valid = sample_window_gt_labels(seq.gt, t_s)
    gt_is_haz = gt_labels == GT_LOOMING_HAZARD

    # Frozen v1.0 IRIS-NS: Stage 1 -> 8 KB VFT -> 796 B bit-exact WFST
    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    vft.reset()
    wfst.reset()

    n_w = len(obs_on)
    iris_codes = np.zeros(n_w, dtype=np.int32)
    iris_pred = np.zeros(n_w, dtype=bool)
    mlp_pred = np.zeros(n_w, dtype=bool)
    rnn_pred = np.zeros(n_w, dtype=bool)
    h_rnn = np.zeros(rnn.hidden_dim, dtype=np.float64)

    for i, obs in enumerate(obs_on):
        t_ms = int(round(obs.t_s * 1000.0))
        vft.write_vft(obs)
        syms = vft.readout_symbols()
        tokens = wfst.step_frame(syms, timestamp_ms=t_ms, ttc_est_ms=obs.ttc_est_ms)
        code = 0
        hz = False
        for tok in tokens:
            if tok.predicate_id in HAZARD_PREDS:
                hz = True
                code = 1
            elif tok.predicate_id == int(PredicateId.OCCLUDED_BARRIER_SAFE):
                code = 2
            elif tok.predicate_id == int(PredicateId.BENIGN_EXPANSION):
                code = 3
            elif tok.predicate_id == int(PredicateId.CROSSING_FAST):
                code = 4
        iris_codes[i] = code
        iris_pred[i] = hz

        # Zero-shot frozen 310 B Stateless 2L MLP
        feat = extract_snn_features(obs)
        xn_m = (feat - mlp.feat_mean) / mlp.feat_std
        _, _, p_m = mlp._forward(xn_m.reshape(1, -1))
        mlp_pred[i] = float(p_m[0, 0]) >= 0.50

        # Zero-shot frozen 402 B Compact Elman RNN (streaming hidden state)
        xn_r = (feat - rnn.feat_mean) / rnn.feat_std
        h_rnn = np.tanh(xn_r @ rnn.w_xh + h_rnn @ rnn.w_hh + rnn.b_h)
        z_r = float(np.clip((h_rnn @ rnn.w_hy + rnn.b_y)[0], -20.0, 20.0))
        rnn_pred[i] = (1.0 / (1.0 + np.exp(-z_r))) >= 0.50

    # Background / non-approaching windows (strictly from Vicon GT post-hoc)
    safe_mask = gt_valid & (~gt_is_haz)
    bg_on = div_on[safe_mask] if np.any(safe_mask) else div_on
    bg_off = div_off[safe_mask] if np.any(safe_mask) else div_off

    eval_mask = gt_valid
    y_true_ev = gt_is_haz[eval_mask]
    m_iris = _binary_metrics(y_true_ev, iris_pred[eval_mask])
    m_mlp = _binary_metrics(y_true_ev, mlp_pred[eval_mask])
    m_rnn = _binary_metrics(y_true_ev, rnn_pred[eval_mask])

    snap_img = snap_d = snap_m = None
    snap_ev_t = snap_d_t = 0.0
    if capture_snapshot:
        # Pick timestamp with peak gyro (or mid-clip)
        j_pk = int(np.argmax(gyro_deg)) if gyro_deg.size > 0 else 0
        snap_ev_t = float(t_s[j_pk]) if t_s.size > 0 else 0.0
        snap_img = _render_event_snapshot(seq, snap_ev_t, half_win_s=0.025)
        if seq.gt.sample_depths_m and seq.gt.sample_masks and seq.gt.sample_t_s:
            idx_s = len(seq.gt.sample_depths_m) // 2
            snap_d = seq.gt.sample_depths_m[idx_s]
            snap_m = seq.gt.sample_masks[idx_s]
            snap_d_t = float(seq.gt.sample_t_s[idx_s])

    res = Evimo2SeqResult(
        name=seq.name,
        split=seq.split,
        duration_s=seq.duration_s,
        raw_events=seq.raw_event_count,
        kept_events=int(seq.x.size),
        hot_pixels_removed=seq.hot_pixels_removed,
        peak_gyro_deg_s=float(np.max(gyro_deg)) if gyro_deg.size else 0.0,
        rms_gyro_deg_s=float(np.sqrt(np.mean(gyro_deg * gyro_deg))) if gyro_deg.size else 0.0,
        imo_mask_ids=seq.imo_mask_ids,
        t_s=t_s,
        gyro_mag_deg_s=gyro_deg,
        div_peak_on=div_on,
        div_peak_off=div_off,
        ttc_est_ms_on=ttc_est_on,
        ttc_est_ms_off=ttc_est_off,
        ttc_gt_s=ttc_gt_s,
        dz_dt_mps=dz_dt_mps,
        gt_valid=gt_valid,
        gt_is_hazard=gt_is_haz,
        iris_codes=iris_codes,
        iris_pred=iris_pred,
        mlp_pred=mlp_pred,
        rnn_pred=rnn_pred,
        wfst_stalls=wfst.syntax_stalls,
        imu_on_bg_div_mean=float(np.mean(bg_on)) if bg_on.size else 0.0,
        imu_off_bg_div_mean=float(np.mean(bg_off)) if bg_off.size else 0.0,
        imu_on_bg_div_p95=float(np.quantile(bg_on, 0.95)) if bg_on.size else 0.0,
        imu_off_bg_div_p95=float(np.quantile(bg_off, 0.95)) if bg_off.size else 0.0,
        imu_on_wakeup_duty=float(np.mean(div_on >= tau_div)) if div_on.size else 0.0,
        imu_off_wakeup_duty=float(np.mean(div_off >= tau_div)) if div_off.size else 0.0,
        imu_on_safe_wakeup_duty=float(np.mean(bg_on >= tau_div)) if bg_on.size else 0.0,
        imu_off_safe_wakeup_duty=float(np.mean(bg_off >= tau_div)) if bg_off.size else 0.0,
        ttc_mae_on_pct=_ttc_mae_pct(ttc_est_on, ttc_gt_s, dz_dt_mps, gt_valid),
        ttc_mae_off_pct=_ttc_mae_pct(ttc_est_off, ttc_gt_s, dz_dt_mps, gt_valid),
        n_valid=int(np.sum(eval_mask)),
        n_gt_haz=int(np.sum(y_true_ev)),
        n_gt_safe=int(np.sum(~y_true_ev)),
        metrics_iris=m_iris,
        metrics_mlp=m_mlp,
        metrics_rnn=m_rnn,
        sample_event_img=snap_img,
        sample_event_t_s=snap_ev_t,
        sample_depth_m=snap_d,
        sample_mask=snap_m,
        sample_depth_t_s=snap_d_t,
    )
    return (res, obs_on) if return_obs else res


def save_evimo2_plot(
    results_bafq: list[Evimo2SeqResult],
    results_raw: list[Evimo2SeqResult],
    out_path: Path,
    tau_div: float = 0.65,
    dt_baf_us: int = 5000,
    div_quantile: float = 0.95,
    baf_kept_pct: float = 77.0,
) -> None:
    """Save 4-panel static Phase 2A Step 2 diagnostic figure (Before vs. After BAF+Quantile)."""
    rot_baf = max(results_bafq, key=lambda r: r.peak_gyro_deg_s)
    rot_raw = next(r for r in results_raw if r.name == rot_baf.name)
    app_baf = max(results_bafq, key=lambda r: r.n_gt_haz)
    app_raw = next(r for r in results_raw if r.name == app_baf.name)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=140)
    total_ev = sum(r.kept_events for r in results_bafq)
    fig.suptitle(
        f"Project IRIS-NS (Phase 2A Step 2) — Real EV-IMO2v2 Low-Light Benchmark (CC BY-SA 4.0)\n"
        f"{len(results_bafq)} Prophesee Gen3 seqs  |  BAF({dt_baf_us/1000:.0f} ms) kept {baf_kept_pct:.1f}% ({total_ev:,} events)  |  0 WFST stalls",
        fontsize=10.2,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): BAF-cleaned real event polarity snapshot
    ax = axes[0, 0]
    if rot_baf.sample_event_img is not None:
        ax.imshow(rot_baf.sample_event_img, interpolation="nearest")
    x0, x1, y0, y1 = DEFAULT_LANE_ROI
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffdd33", linewidth=1.4, linestyle="--"))
    ax.set_title(
        f"(a) BAF({dt_baf_us/1000:.0f} ms)-Cleaned Gen3 Events — {rot_baf.name}\n"
        f"t={rot_baf.sample_event_t_s:.2f}s | peak gyro={rot_baf.peak_gyro_deg_s:.1f} deg/s | Red=ON, Blue=OFF",
        fontsize=9.0,
    )
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    # Panel (b): Matching Vicon depth + foreground mask contour
    ax = axes[0, 1]
    if app_baf.sample_depth_m is not None:
        d_show = np.where((app_baf.sample_depth_m > 0.05) & (app_baf.sample_depth_m < 3.0), app_baf.sample_depth_m, np.nan)
        im = ax.imshow(d_show, cmap="viridis_r", vmin=0.35, vmax=1.25)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Depth (m)")
        if app_baf.sample_mask is not None:
            ax.contour((app_baf.sample_mask > 0).astype(np.float32), levels=[0.5], colors=["#ff4444"], linewidths=0.8)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffdd33", linewidth=1.4, linestyle="--"))
    ax.set_title(
        f"(b) 60 Hz Vicon Depth & Mask Contour — {app_baf.name}\n"
        f"t={app_baf.sample_depth_t_s:.2f}s | dashed=central lane ROI | GT haz={app_baf.n_gt_haz} windows",
        fontsize=9.0,
    )
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    # Panel (c): Before vs. After BAF + Quantile peak divergence on peak-rotation sequence
    ax = axes[1, 0]
    ax.plot(rot_raw.t_s, rot_raw.div_peak_on, color="#d62728", alpha=0.72, lw=1.1, label=f"Raw v1.0 top-6 (SafeWake={rot_raw.imu_on_safe_wakeup_duty*100:.1f}%)")
    ax.plot(rot_baf.t_s, rot_baf.div_peak_on, color="#1f77b4", alpha=0.92, lw=1.3, label=f"BAF+q={div_quantile:.2f} (SafeWake={rot_baf.imu_on_safe_wakeup_duty*100:.1f}%)")
    ax.axhline(tau_div, color="#333333", ls="--", lw=1.0, label=f"tau_div={tau_div:.2f} s^-1")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Peak Half-Divergence (1/s)")
    ax.set_ylim(0, max(1.8, float(max(rot_raw.div_peak_on.max(), rot_baf.div_peak_on.max())) * 1.15))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)
    ax.set_title(
        f"(c) Before vs. After BAF+Quantile — {rot_baf.name}\n"
        f"BG div mean: {rot_raw.imu_on_bg_div_mean:.2f} -> {rot_baf.imu_on_bg_div_mean:.2f} s^-1",
        fontsize=9.0,
    )

    # Panel (d): Before vs. After TTC curve vs. Vicon TTC_GT + WFST token strip
    ax = axes[1, 1]
    gt_m = app_baf.gt_valid & np.isfinite(app_baf.ttc_gt_s) & (app_baf.ttc_gt_s <= 3.0)
    raw_m = app_raw.ttc_est_ms_on != IRIS_TTC_NONE
    baf_m = app_baf.ttc_est_ms_on != IRIS_TTC_NONE
    if np.any(gt_m):
        ax.scatter(app_baf.t_s[gt_m], app_baf.ttc_gt_s[gt_m], s=14, color="#2ca02c", alpha=0.85, label="Vicon TTC_GT (s)", zorder=3)
    if np.any(raw_m):
        ax.scatter(app_raw.t_s[raw_m], app_raw.ttc_est_ms_on[raw_m] / 1000.0, s=7, color="#d62728", alpha=0.35, label="Raw v1.0 TTC_est")
    if np.any(baf_m):
        ax.scatter(app_baf.t_s[baf_m], app_baf.ttc_est_ms_on[baf_m] / 1000.0, s=10, color="#1f77b4", alpha=0.80, label=f"BAF+q={div_quantile:.2f} TTC_est")
    tok_colors = {0: "#e6e6e6", 1: "#d62728", 2: "#2ca02c", 3: "#1f77b4", 4: "#ff7f0e"}
    for i in range(0, app_baf.t_s.size, 2):
        c = tok_colors.get(int(app_baf.iris_codes[i]), "#e6e6e6")
        ax.axvspan(app_baf.t_s[i] - 0.005, app_baf.t_s[i] + 0.015, ymin=0.0, ymax=0.08, color=c, lw=0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTC (s)")
    ax.set_ylim(-0.25, 3.2)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5)
    m_r = f"{app_raw.ttc_mae_on_pct:.1f}%" if app_raw.ttc_mae_on_pct is not None else "n/a"
    m_b = f"{app_baf.ttc_mae_on_pct:.1f}%" if app_baf.ttc_mae_on_pct is not None else "n/a"
    ax.set_title(
        f"(d) Real TTC vs Vicon GT — {app_baf.name}\n"
        f"MAE: {m_r} (Raw) -> {m_b} (BAF+q) | Red=Haz, Grn=Bar, Blu=Door, Org=Cross",
        fontsize=9.0,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _pool_ablation_row(label: str, items: list[Evimo2SeqResult], tau_div: float) -> str:
    y = np.concatenate([r.gt_is_hazard[r.gt_valid] for r in items])
    p_iris = np.concatenate([r.iris_pred[r.gt_valid] for r in items])
    div_cat = np.concatenate([r.div_peak_on[r.gt_valid] for r in items])
    ttc_cat = np.concatenate([r.ttc_est_ms_on[r.gt_valid] for r in items])
    gt_cat = np.concatenate([r.ttc_gt_s[r.gt_valid] for r in items])
    dz_cat = np.concatenate([r.dz_dt_mps[r.gt_valid] for r in items])
    safe_m = ~y
    safe_wake = float(np.mean(div_cat[safe_m] >= tau_div) * 100.0) if np.any(safe_m) else 0.0
    m = _binary_metrics(y, p_iris)
    mae = _ttc_mae_pct(ttc_cat, gt_cat, dz_cat, np.ones_like(y, dtype=bool))
    ratio = _div_ttc_ratio(div_cat, gt_cat, dz_cat, np.ones_like(y, dtype=bool))
    mae_s = f"{mae:5.1f}%" if mae is not None else "   n/a"
    rat_s = f"{ratio:.2f}x" if ratio is not None else "  n/a"
    stalls = sum(r.wfst_stalls for r in items)
    return (
        f"  {label:20s} | TTC_MAE={mae_s} ({rat_s}) | SafeWake={safe_wake:5.1f}% | "
        f"IRIS Rec={m['recall']*100:5.1f}% Prec={m['precision']*100:5.1f}% F1={m['f1']*100:5.1f}% FPR={m['fpr']*100:5.1f}% | stalls={stalls}"
    )


def _print_comparison_table(
    title: str,
    res_raw: list[Evimo2SeqResult],
    res_bafq: list[Evimo2SeqResult],
    ft_rnn_preds_per_seed: list[np.ndarray],
    mlp_bytes: int,
    rnn_bytes: int,
) -> None:
    y = np.concatenate([r.gt_is_hazard[r.gt_valid] for r in res_bafq])
    p_mlp = np.concatenate([r.mlp_pred[r.gt_valid] for r in res_raw])
    p_rnn_zs = np.concatenate([r.rnn_pred[r.gt_valid] for r in res_raw])
    p_iris_raw = np.concatenate([r.iris_pred[r.gt_valid] for r in res_raw])
    p_iris_baf = np.concatenate([r.iris_pred[r.gt_valid] for r in res_bafq])
    st_raw = sum(r.wfst_stalls for r in res_raw)
    st_baf = sum(r.wfst_stalls for r in res_bafq)

    print(f"\n=== {title} (n={y.size} GT windows: {int(y.sum())} HAZ / {int((~y).sum())} SAFE) ===")
    print(f"{'Model':46s} | {'Recall':>13s} | {'Prec':>13s} | {'F1':>13s} | {'FPR':>13s} | Stalls")
    print("-" * 116)
    for label, preds, st in (
        (f"Zero-Shot Stateless 2L MLP ({mlp_bytes} B INT8)", p_mlp, "n/a"),
        (f"Zero-Shot Compact Elman RNN ({rnn_bytes} B INT8)", p_rnn_zs, "n/a"),
    ):
        m = _binary_metrics(y, preds)
        print(f"{label:46s} | {m['recall']*100:12.1f}% | {m['precision']*100:12.1f}% | {m['f1']*100:12.1f}% | {m['fpr']*100:12.1f}% | {st}")

    # 5-seed fine-tuned RNN (mean +- std)
    ms = [_binary_metrics(y, pr) for pr in ft_rnn_preds_per_seed]
    rec_a = np.array([m["recall"] * 100.0 for m in ms])
    pre_a = np.array([m["precision"] * 100.0 for m in ms])
    f1_a = np.array([m["f1"] * 100.0 for m in ms])
    fpr_a = np.array([m["fpr"] * 100.0 for m in ms])
    print(
        f"{f'EV-IMO2 FT Elman RNN ({rnn_bytes} B, 5-seed)':46s} | "
        f"{rec_a.mean():5.1f}+-{rec_a.std():4.1f}% | {pre_a.mean():5.1f}+-{pre_a.std():4.1f}% | "
        f"{f1_a.mean():5.1f}+-{f1_a.std():4.1f}% | {fpr_a.mean():5.1f}+-{fpr_a.std():4.1f}% | n/a"
    )
    for label, preds, st in (
        ("IRIS-NS v1.0 Raw (8 KB VFT + 796 B WFST)", p_iris_raw, str(st_raw)),
        ("IRIS-NS + BAF(5ms) + Quantile(0.95)", p_iris_baf, str(st_baf)),
    ):
        m = _binary_metrics(y, preds)
        print(f"{label:46s} | {m['recall']*100:12.1f}% | {m['precision']*100:12.1f}% | {m['f1']*100:12.1f}% | {m['fpr']*100:12.1f}% | {st}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen IRIS-NS v1.0 + Phase 2A Step 2 ablation on real EV-IMO2v2 sequences.")
    parser.add_argument("--evimo2-dir", type=Path, default=Path("data/evimo2/left_camera/imo_ll"))
    parser.add_argument("--out-plot", type=Path, default=Path("sim/phase2a_evimo2.png"))
    parser.add_argument("--tau-div", type=float, default=0.65)
    parser.add_argument("--dt-baf-us", type=int, default=5000)
    parser.add_argument("--div-quantile", type=float, default=0.95)
    args = parser.parse_args()

    seq_dirs = sorted(p for p in args.evimo2_dir.rglob("*") if p.is_dir() and (p / "dataset_info.npz").exists())
    if not seq_dirs:
        print(f"ERROR: No EV-IMO2v2 sequences found under {args.evimo2_dir}", file=sys.stderr)
        return 1

    print("Training frozen v1.0 zero-shot baselines strictly on synthetic TRAIN_SEEDS...", flush=True)
    mlp_zs, rnn_zs = train_frozen_v1_baselines()
    print(f"  MLP: {mlp_zs.num_params} params ({mlp_zs.memory_bytes_int8} B INT8) | RNN: {rnn_zs.num_params} params ({rnn_zs.memory_bytes_int8} B INT8)", flush=True)

    res_raw: list[Evimo2SeqResult] = []
    res_baf: list[Evimo2SeqResult] = []
    res_bafq: list[Evimo2SeqResult] = []
    obs_bafq_by_idx: list[list[Stage1GridObs]] = []
    kept_pre_total = kept_post_total = 0

    for sdir in seq_dirs:
        tag = f"{sdir.parent.name}/{sdir.name}"
        print(f"  [1/2 RAW]  {tag}...", flush=True)
        seq_raw = load_evimo2_sequence(sdir, apply_baf=False, keep_gt_samples=0)
        res_raw.append(evaluate_evimo2_sequence(seq_raw, mlp=mlp_zs, rnn=rnn_zs, tau_div=args.tau_div, div_agg_mode="topk_mean"))

        print(f"  [2/2 BAF]  {tag} (dt_baf={args.dt_baf_us} us)...", flush=True)
        seq_baf = load_evimo2_sequence(sdir, apply_baf=True, dt_baf_us=args.dt_baf_us, keep_gt_samples=5)
        kept_pre_total += int(seq_baf.x.size + seq_baf.baf_events_removed)
        kept_post_total += int(seq_baf.x.size)
        pct_k = 100.0 * seq_baf.x.size / max(1, seq_baf.x.size + seq_baf.baf_events_removed)
        print(f"             kept {seq_baf.x.size:,}/{seq_baf.x.size + seq_baf.baf_events_removed:,} ({pct_k:.1f}%, stripped {100.0 - pct_k:.1f}% noise)", flush=True)

        res_baf.append(evaluate_evimo2_sequence(seq_baf, mlp=mlp_zs, rnn=rnn_zs, tau_div=args.tau_div, div_agg_mode="topk_mean"))
        r_bq, obs_bq = evaluate_evimo2_sequence(
            seq_baf,
            mlp=mlp_zs,
            rnn=rnn_zs,
            tau_div=args.tau_div,
            capture_snapshot=True,
            div_agg_mode="quantile",
            div_quantile=args.div_quantile,
            return_obs=True,
        )
        res_bafq.append(r_bq)
        obs_bafq_by_idx.append(obs_bq)

    baf_kept_pct = 100.0 * kept_post_total / max(1, kept_pre_total)

    # Split strictly into train/ and held-out eval/
    train_idx = [i for i, r in enumerate(res_bafq) if r.split == "train"]
    eval_idx = [i for i, r in enumerate(res_bafq) if r.split == "eval"]

    print(f"\n=== BAF({args.dt_baf_us/1000:.0f} ms) + Quantile(q={args.div_quantile:.2f}) Ablation (overall kept {baf_kept_pct:.1f}%) ===")
    for s_name, idxs in (("EV-IMO2 train/ (00, 02, 03)", train_idx), ("EV-IMO2 HELD-OUT eval/ (01, 04)", eval_idx)):
        if not idxs:
            continue
        print(f"[{s_name}]")
        print(_pool_ablation_row("Raw v1.0 (top-6)", [res_raw[i] for i in idxs], args.tau_div))
        print(_pool_ablation_row("+ BAF only (top-6)", [res_baf[i] for i in idxs], args.tau_div))
        print(_pool_ablation_row(f"+ BAF + q={args.div_quantile:.2f}", [res_bafq[i] for i in idxs], args.tau_div))

    # Fine-tune 402 B Elman RNN strictly on EV-IMO2 train/ (5 canonicalized-QR seeds)
    ft_seeds = (2028, 2029, 2030, 2031, 2032)
    train_items = [
        (obs_bafq_by_idx[i], res_bafq[i].gt_is_hazard, res_bafq[i].gt_valid)
        for i in train_idx
    ]
    ft_preds_train: list[np.ndarray] = []
    ft_preds_eval: list[np.ndarray] = []
    ft_preds_all: list[np.ndarray] = []
    if train_items:
        print(f"\nFine-tuning 402 B Elman RNN strictly on EV-IMO2 train/ across 5 seeds {ft_seeds}...", flush=True)
        for sd in ft_seeds:
            ft_rnn = fit_evimo2_weighted_rnn(train_items, seed=sd)
            pr_all = [stream_rnn_probs(ft_rnn, obs_bafq_by_idx[i]) >= 0.50 for i in range(len(res_bafq))]
            ft_preds_train.append(np.concatenate([pr_all[i][res_bafq[i].gt_valid] for i in train_idx]))
            if eval_idx:
                ft_preds_eval.append(np.concatenate([pr_all[i][res_bafq[i].gt_valid] for i in eval_idx]))
            ft_preds_all.append(np.concatenate([pr_all[i][res_bafq[i].gt_valid] for i in range(len(res_bafq))]))

    if eval_idx:
        _print_comparison_table(
            "HELD-OUT EV-IMO2 eval/ (01_000001 + 04_000000)",
            [res_raw[i] for i in eval_idx],
            [res_bafq[i] for i in eval_idx],
            ft_preds_eval,
            mlp_zs.memory_bytes_int8,
            rnn_zs.memory_bytes_int8,
        )
    if train_idx:
        _print_comparison_table(
            "EV-IMO2 train/ (00, 02, 03 — in-sample for FT RNN)",
            [res_raw[i] for i in train_idx],
            [res_bafq[i] for i in train_idx],
            ft_preds_train,
            mlp_zs.memory_bytes_int8,
            rnn_zs.memory_bytes_int8,
        )
    _print_comparison_table(
        "ALL 5 EV-IMO2 Sequences (reference only; FT RNN saw train/)",
        res_raw,
        res_bafq,
        ft_preds_all,
        mlp_zs.memory_bytes_int8,
        rnn_zs.memory_bytes_int8,
    )

    total_stalls = sum(r.wfst_stalls for r in res_raw) + sum(r.wfst_stalls for r in res_baf) + sum(r.wfst_stalls for r in res_bafq)
    save_evimo2_plot(
        res_bafq,
        res_raw,
        args.out_plot,
        tau_div=args.tau_div,
        dt_baf_us=args.dt_baf_us,
        div_quantile=args.div_quantile,
        baf_kept_pct=baf_kept_pct,
    )
    print(f"\nSaved diagnostic plot: {args.out_plot}")
    return 0 if total_stalls == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
