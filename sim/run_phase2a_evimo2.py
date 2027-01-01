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
    estimate_bilateral_foe_bg,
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
    regime: str = "imo_ll"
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


def _estimate_full_sae_flow(
    ev_x: np.ndarray,
    ev_y: np.ndarray,
    ev_t_s: np.ndarray,
    ev_p: np.ndarray,
    t_sae_pos: np.ndarray,
    t_sae_neg: np.ndarray,
    grid_vx_samples: list[list[list[float]]],
    grid_vy_samples: list[list[list[float]]],
    tau_sae_s: float,
    max_queries: int = 1200,
    eig_ratio_min: float = 0.0,
) -> None:
    """Stamp 100% of events onto the SAE, then regress r=4 trail flow from query points.

    When ``eig_ratio_min > 0``, computes the centered 2x2 spatial scatter /
    structure tensor ``S`` over each valid ``r=4`` neighborhood and rejects
    collinear 1D stripe patches (``lambda_min / lambda_max < eig_ratio_min``)
    that suffer from aperture-problem normal-flow ambiguity.
    """
    n_ev = int(ev_t_s.size)
    if n_ev == 0:
        return

    # 1. Stamp 100% of events in the window (chronological order -> newest wins)
    pos_m = ev_p > 0
    neg_m = ~pos_m
    if np.any(pos_m):
        t_sae_pos[ev_y[pos_m], ev_x[pos_m]] = ev_t_s[pos_m]
    if np.any(neg_m):
        t_sae_neg[ev_y[neg_m], ev_x[neg_m]] = ev_t_s[neg_m]

    # 2. Select query positions *after* full SAE stamping (zero broken trails)
    if n_ev > max_queries:
        q_idx = np.linspace(0, n_ev - 1, max_queries, dtype=np.int64)
        qx = ev_x[q_idx].astype(np.int32)
        qy = ev_y[q_idx].astype(np.int32)
        qt = ev_t_s[q_idx].astype(np.float64)
        qp = ev_p[q_idx]
    else:
        qx = ev_x.astype(np.int32)
        qy = ev_y.astype(np.int32)
        qt = ev_t_s.astype(np.float64)
        qp = ev_p

    h, w = IRIS_SENSOR_H, IRIS_SENSOR_W
    r = 4
    max_dt = tau_sae_s
    max_speed_sq = 1800.0 * 1800.0
    qp_pos = qp > 0
    qp_neg = ~qp_pos
    check_eig = eig_ratio_min > 0.0

    for is_pos, sae in ((True, t_sae_pos), (False, t_sae_neg)):
        m_pol = qp_pos if is_pos else qp_neg
        if not np.any(m_pol):
            continue
        pad = np.pad(sae, r, mode="constant", constant_values=-np.inf)
        xs = qx[m_pol]
        ys = qy[m_pol]
        ts = qt[m_pol]
        n_p = ts.size
        cnt = np.zeros(n_p, dtype=np.float64)
        st = np.zeros(n_p, dtype=np.float64)
        sx = np.zeros(n_p, dtype=np.float64)
        sy = np.zeros(n_p, dtype=np.float64)
        stt = np.zeros(n_p, dtype=np.float64)
        sxt = np.zeros(n_p, dtype=np.float64)
        syt = np.zeros(n_p, dtype=np.float64)
        if check_eig:
            sxx = np.zeros(n_p, dtype=np.float64)
            syy = np.zeros(n_p, dtype=np.float64)
            sxy = np.zeros(n_p, dtype=np.float64)
        xs_p = xs + r
        ys_p = ys + r
        for dy in range(-r, r + 1):
            y_idx = ys_p + dy
            dy_f = float(dy)
            for dx in range(-r, r + 1):
                dt = pad[y_idx, xs_p + dx] - ts
                ok = (dt >= -max_dt) & (dt <= 0.0)
                if not np.any(ok):
                    continue
                ok_f = ok.astype(np.float64)
                dt_v = np.where(ok, dt, 0.0)
                dx_f = float(dx)
                cnt += ok_f
                st += dt_v
                if dx != 0:
                    sx += ok_f * dx_f
                    sxt += dt_v * dx_f
                    if check_eig:
                        sxx += ok_f * (dx_f * dx_f)
                if dy != 0:
                    sy += ok_f * dy_f
                    syt += dt_v * dy_f
                    if check_eig:
                        syy += ok_f * (dy_f * dy_f)
                if check_eig and dx != 0 and dy != 0:
                    sxy += ok_f * (dx_f * dy_f)
                stt += dt_v * dt_v

        inv_n = 1.0 / np.maximum(cnt, 1.0)
        denom = stt - st * st * inv_n
        good = (cnt >= 3.0) & (denom > 1e-7)
        if check_eig:
            cxx = np.maximum(0.0, sxx - sx * sx * inv_n)
            cyy = np.maximum(0.0, syy - sy * sy * inv_n)
            cxy = sxy - sx * sy * inv_n
            tr = cxx + cyy
            disc = np.sqrt(np.maximum(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy))
            lam_max = 0.5 * (tr + disc)
            lam_min = np.maximum(0.0, 0.5 * (tr - disc))
            r_eig = lam_min / np.maximum(lam_max, 1e-9)
            good = good & (cnt >= 5.0) & (r_eig >= eig_ratio_min)
        if not np.any(good):
            continue
        inv_d = 1.0 / denom[good]
        vx = (sxt[good] - sx[good] * st[good] * inv_n[good]) * inv_d
        vy = (syt[good] - sy[good] * st[good] * inv_n[good]) * inv_d
        ok_sp = (vx * vx + vy * vy) <= max_speed_sq
        if not np.any(ok_sp):
            continue
        gx_ok = (xs[good][ok_sp] * IRIS_GRID_W) // w
        gy_ok = (ys[good][ok_sp] * IRIS_GRID_H) // h
        for vx_v, vy_v, gx_v, gy_v in zip(vx[ok_sp].tolist(), vy[ok_sp].tolist(), gx_ok.tolist(), gy_ok.tolist()):
            grid_vx_samples[gy_v][gx_v].append(vx_v)
            grid_vy_samples[gy_v][gx_v].append(vy_v)


def _extract_evimo2_stage1_internal(
    seq: Evimo2Sequence,
    eval_dt_s: float = 0.010,
    tau_sae_s: float = 0.010,
    tau_div: float = 0.65,
    max_events_per_win: int = 1200,
    div_agg_mode: str = "topk_mean",
    div_quantile: float = 0.95,
    use_full_sae: bool = False,
    eig_ratio_min: float = 0.0,
    use_foe_sub: bool = False,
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
            if use_full_sae:
                _estimate_full_sae_flow(
                    seq.x[t0:ev_idx],
                    seq.y[t0:ev_idx],
                    ev_t_s[t0:ev_idx],
                    seq.p[t0:ev_idx],
                    t_sae_pos,
                    t_sae_neg,
                    grid_vx_samples,
                    grid_vy_samples,
                    tau_sae_s,
                    max_queries=max_events_per_win,
                    eig_ratio_min=eig_ratio_min,
                )
            elif n_win > max_events_per_win:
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

        div_raw_on = _compute_radial_divergence(vx_comp_on, vy_comp_on, active_mask)
        div_raw_off = _compute_radial_divergence(vx_comp_off, vy_comp_off, active_mask)
        if use_foe_sub:
            foe_on = estimate_bilateral_foe_bg(vx_comp_on, div_raw_on, active_mask)
            foe_off = estimate_bilateral_foe_bg(vx_comp_off, div_raw_off, active_mask)
            div_inst_on = np.clip(div_raw_on - foe_on, 0.0, 5.0)
            div_inst_off = np.clip(div_raw_off - foe_off, 0.0, 5.0)
        else:
            div_inst_on = np.clip(div_raw_on, 0.0, 5.0)
            div_inst_off = np.clip(div_raw_off, 0.0, 5.0)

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


def wilson_ci_95(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval (returned in percent [0, 100])."""
    if n <= 0:
        return (0.0, 0.0)
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n))) / denom
    return (100.0 * max(0.0, center - half), 100.0 * min(1.0, center + half))


def _weighted_bce_loss(probs: np.ndarray, y_bool: np.ndarray, v_mask: np.ndarray, w_pos: float, w_neg: float) -> float:
    if not np.any(v_mask):
        return 0.0
    p = np.clip(probs[v_mask], 1e-7, 1.0 - 1e-7)
    y = y_bool[v_mask].astype(np.float64)
    sw = np.where(y_bool[v_mask], w_pos, w_neg)
    return float(np.sum(sw * (-(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))) / max(np.sum(sw), 1e-9))


def fit_evimo2_weighted_rnn(
    train_items: list[tuple[list[Stage1GridObs], np.ndarray, np.ndarray]],
    seed: int = 2028,
    epochs: int = 220,
    lr: float = 0.012,
    l2_reg: float = 2e-2,
    in_drop: float = 0.20,
    hid_drop: float = 0.20,
    patience: int = 35,
    val_idx: int = -1,
    hidden_dim: int = 12,
) -> tuple[CompactElmanRnnBaseline, int]:
    """Fine-tune the 402 B INT8 Elman RNN strictly on EV-IMO2 ``train/`` sequences.

    Regularization against few-sequence memorization (zero ``eval/`` peeking):
      - L2 weight decay (``l2_reg``)
      - Inverted input & hidden dropout (``in_drop``, ``hid_drop``)
      - Internal validation early stopping holding out 1 ``train/`` sequence
        (default ``val_idx=-1`` -> ``train/03_000000``, 14 HAZ / 583 SAFE).
      - Class-balanced per-window BCE loss + canonicalized QR init.
    Returns ``(best_rnn, best_epoch)``.
    """
    n_seq = len(train_items)
    use_val = n_seq >= 2
    if use_val:
        vi = val_idx if val_idx >= 0 else n_seq - 1
        fit_list = [train_items[i] for i in range(n_seq) if i != vi]
        val_item = train_items[vi]
    else:
        fit_list = list(train_items)
        val_item = train_items[0]

    rnn = CompactElmanRnnBaseline(hidden_dim=hidden_dim, lr=lr, l2_reg=l2_reg, epochs=epochs, seed=seed)
    fit_raw = [np.vstack([extract_snn_features(o) for o in obs_s]) for obs_s, _, _ in fit_list]
    F_all = np.vstack(fit_raw)
    rnn.feat_mean = F_all.mean(axis=0)
    rnn.feat_std = np.maximum(F_all.std(axis=0), 1e-6)
    fit_n = [(r - rnn.feat_mean) / rnn.feat_std for r in fit_raw]
    val_n = (np.vstack([extract_snn_features(o) for o in val_item[0]]) - rnn.feat_mean) / rnn.feat_std

    y_fit = np.concatenate([y[m] for _, y, m in fit_list])
    n_pos = max(1.0, float(np.sum(y_fit)))
    n_neg = max(1.0, float(np.sum(~y_fit)))
    n_tot = n_pos + n_neg
    w_pos = 0.5 * n_tot / n_pos
    w_neg = 0.5 * n_tot / n_neg

    # Separate class-balanced weights for internal val loss reporting
    yv = val_item[1][val_item[2]]
    vp = max(1.0, float(np.sum(yv)))
    vn = max(1.0, float(np.sum(~yv)))
    vw_pos = 0.5 * (vp + vn) / vp
    vw_neg = 0.5 * (vp + vn) / vn

    rng = np.random.default_rng(seed)
    in_dim = fit_n[0].shape[1]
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

    best_val_loss = float("inf")
    best_epoch = 1
    best_state = [p.copy() for p in params]
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        dw_xh = np.zeros_like(rnn.w_xh)
        dw_hh = np.zeros_like(rnn.w_hh)
        db_h = np.zeros_like(rnn.b_h)
        dw_hy = np.zeros_like(rnn.w_hy)
        db_y = np.zeros_like(rnn.b_y)

        for X_s, (_, y_bool, v_mask) in zip(fit_n, fit_list):
            T = X_s.shape[0]
            if in_drop > 0.0:
                in_m = (rng.random(X_s.shape) >= in_drop) / (1.0 - in_drop)
                X_in = X_s * in_m
            else:
                X_in = X_s
            hs = np.zeros((T + 1, h), dtype=np.float64)
            h_masks = np.ones((T, h), dtype=np.float64)
            if hid_drop > 0.0:
                h_masks = (rng.random((T, h)) >= hid_drop) / (1.0 - hid_drop)
            for t in range(T):
                ht = np.tanh(X_in[t] @ rnn.w_xh + hs[t] @ rnn.w_hh + rnn.b_h)
                hs[t + 1] = ht * h_masks[t]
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
                dh = (dh_next + rnn.w_hy[:, 0] * dz) * h_masks[t]
                raw_h = hs[t + 1] / np.maximum(h_masks[t], 1e-9) if hid_drop > 0.0 else hs[t + 1]
                dtanh = dh * (1.0 - raw_h * raw_h)
                dw_xh += X_in[t : t + 1].T @ dtanh[None, :]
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

        if use_val and epoch >= 5:
            h_v = np.zeros(h, dtype=np.float64)
            pv = np.zeros(val_n.shape[0], dtype=np.float64)
            for t in range(val_n.shape[0]):
                h_v = np.tanh(val_n[t] @ rnn.w_xh + h_v @ rnn.w_hh + rnn.b_h)
                zv = float(np.clip((h_v @ rnn.w_hy + rnn.b_y)[0], -20.0, 20.0))
                pv[t] = 1.0 / (1.0 + np.exp(-zv))
            vl = _weighted_bce_loss(pv, val_item[1], val_item[2], vw_pos, vw_neg)
            if vl + 1e-4 < best_val_loss:
                best_val_loss = vl
                best_epoch = epoch
                best_state = [p.copy() for p in params]
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    break

    if use_val:
        for param, saved in zip(params, best_state):
            param[...] = saved
    return rnn, best_epoch


def fit_evimo2_weighted_mlp(
    train_items: list[tuple[list[Stage1GridObs], np.ndarray, np.ndarray]],
    seed: int = 2028,
    epochs: int = 250,
    lr: float = 0.015,
    l2_reg: float = 2e-2,
    hid_drop: float = 0.20,
    patience: int = 35,
    val_idx: int = -1,
) -> tuple[CompactMlpBaseline, int]:
    """Fine-tune the 310 B INT8 2L MLP strictly on EV-IMO2 ``train/`` with L2 + val early stopping."""
    n_seq = len(train_items)
    use_val = n_seq >= 2
    if use_val:
        vi = val_idx if val_idx >= 0 else n_seq - 1
        fit_list = [train_items[i] for i in range(n_seq) if i != vi]
        val_item = train_items[vi]
    else:
        fit_list = list(train_items)
        val_item = train_items[0]

    mlp = CompactMlpBaseline()
    X_fit = np.vstack([extract_snn_features(o) for obs_s, _, _ in fit_list for o in obs_s])
    y_fit = np.concatenate([y for _, y, _ in fit_list])
    m_fit = np.concatenate([m for _, _, m in fit_list])
    X_tr = X_fit[m_fit]
    y_tr = y_fit[m_fit]

    mlp.feat_mean = X_tr.mean(axis=0)
    mlp.feat_std = np.maximum(X_tr.std(axis=0), 1e-6)
    Xn = (X_tr - mlp.feat_mean) / mlp.feat_std
    y_col = y_tr.astype(np.float64).reshape(-1, 1)

    n_pos = max(1.0, float(np.sum(y_tr)))
    n_neg = max(1.0, float(np.sum(~y_tr)))
    sw = np.where(y_tr, 0.5 * y_tr.size / n_pos, 0.5 * y_tr.size / n_neg).reshape(-1, 1)

    Xv = (np.vstack([extract_snn_features(o) for o in val_item[0]]) - mlp.feat_mean) / mlp.feat_std
    yv = val_item[1][val_item[2]]
    vp = max(1.0, float(np.sum(yv)))
    vn = max(1.0, float(np.sum(~yv)))
    vw_pos = 0.5 * (vp + vn) / vp
    vw_neg = 0.5 * (vp + vn) / vn

    rng = np.random.default_rng(seed)
    h = mlp.cfg.hidden_dim
    in_dim = Xn.shape[1]
    mlp.w1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, h))
    mlp.b1 = np.zeros(h, dtype=np.float64)
    mlp.w2 = rng.normal(0.0, np.sqrt(2.0 / h), size=(h, 1))
    mlp.b2 = np.zeros(1, dtype=np.float64)
    params = [mlp.w1, mlp.b1, mlp.w2, mlp.b2]
    m_a = [np.zeros_like(p) for p in params]
    v_a = [np.zeros_like(p) for p in params]
    b1_a, b2_a, eps = 0.9, 0.999, 1e-8
    inv_n = 1.0 / y_tr.size

    best_vl = float("inf")
    best_ep = 1
    best_state = [p.copy() for p in params]
    bad = 0

    for ep in range(1, epochs + 1):
        z1 = Xn @ mlp.w1 + mlp.b1
        a1 = np.maximum(0.0, z1)
        if hid_drop > 0.0:
            dm = (rng.random(a1.shape) >= hid_drop) / (1.0 - hid_drop)
            a1_d = a1 * dm
        else:
            dm = 1.0
            a1_d = a1
        z2 = np.clip(a1_d @ mlp.w2 + mlp.b2, -20.0, 20.0)
        p_hat = 1.0 / (1.0 + np.exp(-z2))

        dz2 = (p_hat - y_col) * sw * inv_n
        dw2 = a1_d.T @ dz2 + l2_reg * mlp.w2
        db2 = dz2.sum(axis=0)
        da1 = (dz2 @ mlp.w2.T) * dm
        dz1 = da1 * (z1 > 0.0)
        dw1 = Xn.T @ dz1 + l2_reg * mlp.w1
        db1 = dz1.sum(axis=0)
        for idx, (param, grad) in enumerate(zip(params, (dw1, db1, dw2, db2))):
            m_a[idx] = b1_a * m_a[idx] + (1.0 - b1_a) * grad
            v_a[idx] = b2_a * v_a[idx] + (1.0 - b2_a) * (grad * grad)
            param -= lr * (m_a[idx] / (1.0 - b1_a**ep)) / (np.sqrt(v_a[idx] / (1.0 - b2_a**ep)) + eps)

        if use_val and ep >= 5:
            _, _, pv = mlp._forward(Xv)
            vl = _weighted_bce_loss(pv[:, 0], val_item[1], val_item[2], vw_pos, vw_neg)
            if vl + 1e-4 < best_vl:
                best_vl = vl
                best_ep = ep
                best_state = [p.copy() for p in params]
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break

    if use_val:
        for param, saved in zip(params, best_state):
            param[...] = saved
    return mlp, best_ep


def stream_mlp_probs(mlp: CompactMlpBaseline, obs_seq: list[Stage1GridObs]) -> np.ndarray:
    X = (np.vstack([extract_snn_features(o) for o in obs_seq]) - mlp.feat_mean) / mlp.feat_std
    _, _, p = mlp._forward(X)
    return p[:, 0]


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
    use_full_sae: bool = False,
    eig_ratio_min: float = 0.0,
    use_foe_sub: bool = False,
    return_obs: bool = False,
) -> Evimo2SeqResult | tuple[Evimo2SeqResult, list[Stage1GridObs]]:
    """Run blind Stage 1 (IMU ON & OFF) + Stage 2/3 IRIS-NS + zero-shot baselines."""
    obs_on, div_on, obs_off, div_off, gyro_deg = _extract_evimo2_stage1_internal(
        seq,
        tau_div=tau_div,
        div_agg_mode=div_agg_mode,
        div_quantile=div_quantile,
        use_full_sae=use_full_sae,
        eig_ratio_min=eig_ratio_min,
        use_foe_sub=use_foe_sub,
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
    results_step4: list[Evimo2SeqResult],
    results_step3: list[Evimo2SeqResult],
    results_step2: list[Evimo2SeqResult],
    results_raw: list[Evimo2SeqResult],
    out_path: Path,
    tau_div: float = 0.65,
    dt_ref_us: int = 600,
    eig_ratio_min: float = 0.22,
    div_quantile: float = 0.95,
    kept_pct: float = 50.0,
) -> None:
    """Save 4-panel Phase 2A Step 4 figure spanning BOTH bright `imo` and low-light `imo_ll`."""
    imo_evals = [r for r in results_step4 if r.regime == "imo" and r.split == "eval"]
    bright_s4 = max(imo_evals, key=lambda r: r.n_gt_haz) if imo_evals else max(results_step4, key=lambda r: r.peak_gyro_deg_s)
    bright_s3 = next(r for r in results_step3 if r.name == bright_s4.name)
    bright_s2 = next(r for r in results_step2 if r.name == bright_s4.name)
    bright_rw = next(r for r in results_raw if r.name == bright_s4.name)

    app_s4 = max(results_step4, key=lambda r: r.n_gt_haz)
    app_rw = next(r for r in results_raw if r.name == app_s4.name)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8), dpi=140)
    total_ev = sum(r.kept_events for r in results_step4)
    fig.suptitle(
        f"Project IRIS-NS (Phase 2A Step 4) — Real EV-IMO2v2 Low- & Standard-Light Benchmark (CC BY-SA 4.0)\n"
        f"{len(results_step4)} Gen3 seqs  |  Ref({dt_ref_us}us)+AdapBAF kept {kept_pct:.1f}% ({total_ev:,} events)  |  r_eig>={eig_ratio_min:.2f}+FOE  |  0 stalls",
        fontsize=10.0,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Step 4 cleaned real events on bright standard-light imo/eval clip
    ax = axes[0, 0]
    if bright_s4.sample_event_img is not None:
        ax.imshow(bright_s4.sample_event_img, interpolation="nearest")
    x0, x1, y0, y1 = DEFAULT_LANE_ROI
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffdd33", linewidth=1.4, linestyle="--"))
    ax.set_title(
        f"(a) Step 4 Gen3 Events ({bright_s4.regime}/{bright_s4.name})\n"
        f"t={bright_s4.sample_event_t_s:.2f}s | GT={bright_s4.n_gt_haz}H/{bright_s4.n_gt_safe}S | Red=ON, Blue=OFF",
        fontsize=9.0,
    )
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    # Panel (b): Matching 60 Hz Vicon depth + mask contour
    ax = axes[0, 1]
    if app_s4.sample_depth_m is not None:
        d_show = np.where((app_s4.sample_depth_m > 0.05) & (app_s4.sample_depth_m < 3.0), app_s4.sample_depth_m, np.nan)
        im = ax.imshow(d_show, cmap="viridis_r", vmin=0.35, vmax=1.25)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Depth (m)")
        if app_s4.sample_mask is not None:
            ax.contour((app_s4.sample_mask > 0).astype(np.float32), levels=[0.5], colors=["#ff4444"], linewidths=0.8)
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffdd33", linewidth=1.4, linestyle="--"))
    ax.set_title(
        f"(b) 60 Hz Vicon Depth & Mask ({app_s4.regime}/{app_s4.name})\n"
        f"t={app_s4.sample_depth_t_s:.2f}s | dashed=central lane ROI | GT haz={app_s4.n_gt_haz} windows",
        fontsize=9.0,
    )
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    # Panel (c): 4-stage divergence comparison on bright imo/eval clip
    ax = axes[1, 0]
    ax.plot(bright_rw.t_s, bright_rw.div_peak_on, color="#d62728", alpha=0.45, lw=0.9, label=f"Raw v1.0 (SafeW={bright_rw.imu_on_safe_wakeup_duty*100:.0f}%)")
    ax.plot(bright_s2.t_s, bright_s2.div_peak_on, color="#ff7f0e", alpha=0.55, lw=1.0, label=f"S2.1 BAF5+q (SafeW={bright_s2.imu_on_safe_wakeup_duty*100:.0f}%)")
    ax.plot(bright_s3.t_s, bright_s3.div_peak_on, color="#9467bd", alpha=0.65, lw=1.0, label=f"S3 Ref1.5+Adap (SafeW={bright_s3.imu_on_safe_wakeup_duty*100:.0f}%)")
    ax.plot(bright_s4.t_s, bright_s4.div_peak_on, color="#1f77b4", alpha=0.95, lw=1.35, label=f"S4 ST+FOE (SafeW={bright_s4.imu_on_safe_wakeup_duty*100:.0f}%)")
    ax.axhline(tau_div, color="#333333", ls="--", lw=1.0, label=f"tau_div={tau_div:.2f} s^-1")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Peak Half-Divergence (1/s)")
    y_top = max(1.8, float(max(bright_rw.div_peak_on.max(), bright_s2.div_peak_on.max(), bright_s3.div_peak_on.max(), bright_s4.div_peak_on.max())) * 1.15)
    ax.set_ylim(0, min(6.0, y_top))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=6.7, frameon=True)
    ax.set_title(
        f"(c) 4-Stage Divergence — {bright_s4.regime}/{bright_s4.name}\n"
        f"BG div: {bright_rw.imu_on_bg_div_mean:.2f} -> {bright_s2.imu_on_bg_div_mean:.2f} -> {bright_s3.imu_on_bg_div_mean:.2f} -> {bright_s4.imu_on_bg_div_mean:.2f} s^-1",
        fontsize=8.8,
    )

    # Panel (d): Raw vs Step 4 TTC curve vs Vicon TTC_GT + WFST strip
    ax = axes[1, 1]
    gt_m = app_s4.gt_valid & np.isfinite(app_s4.ttc_gt_s) & (app_s4.ttc_gt_s <= 3.0)
    raw_m = app_rw.ttc_est_ms_on != IRIS_TTC_NONE
    s4_m = app_s4.ttc_est_ms_on != IRIS_TTC_NONE
    if np.any(gt_m):
        ax.scatter(app_s4.t_s[gt_m], app_s4.ttc_gt_s[gt_m], s=14, color="#2ca02c", alpha=0.85, label="Vicon TTC_GT (s)", zorder=3)
    if np.any(raw_m):
        ax.scatter(app_rw.t_s[raw_m], app_rw.ttc_est_ms_on[raw_m] / 1000.0, s=7, color="#d62728", alpha=0.35, label="Raw v1.0 TTC_est")
    if np.any(s4_m):
        ax.scatter(app_s4.t_s[s4_m], app_s4.ttc_est_ms_on[s4_m] / 1000.0, s=10, color="#1f77b4", alpha=0.80, label=f"Step 4 TTC_est (q={div_quantile:.2f})")
    tok_colors = {0: "#e6e6e6", 1: "#d62728", 2: "#2ca02c", 3: "#1f77b4", 4: "#ff7f0e"}
    for i in range(0, app_s4.t_s.size, 2):
        c = tok_colors.get(int(app_s4.iris_codes[i]), "#e6e6e6")
        ax.axvspan(app_s4.t_s[i] - 0.005, app_s4.t_s[i] + 0.015, ymin=0.0, ymax=0.08, color=c, lw=0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTC (s)")
    ax.set_ylim(-0.25, 3.2)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5)
    m_r = f"{app_rw.ttc_mae_on_pct:.1f}%" if app_rw.ttc_mae_on_pct is not None else "n/a"
    m_4 = f"{app_s4.ttc_mae_on_pct:.1f}%" if app_s4.ttc_mae_on_pct is not None else "n/a"
    ax.set_title(
        f"(d) Real TTC vs Vicon GT — {app_s4.regime}/{app_s4.name}\n"
        f"MAE: {m_r} (Raw) -> {m_4} (Step 4) | Red=Haz, Grn=Bar, Blu=Door, Org=Cross",
        fontsize=9.0,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def _pool_ablation_row(label: str, items: list[Evimo2SeqResult], tau_div: float, kept_pct: float | None = None) -> str:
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
    kp_s = f"{kept_pct:5.1f}%" if kept_pct is not None else "100.0%"
    stalls = sum(r.wfst_stalls for r in items)
    return (
        f"  {label:28s} | kept={kp_s} | TTC_MAE={mae_s} ({rat_s}) | SafeWake={safe_wake:5.1f}% | "
        f"IRIS Rec={m['recall']*100:5.1f}% Prec={m['precision']*100:5.1f}% F1={m['f1']*100:5.1f}% FPR={m['fpr']*100:5.1f}% | stalls={stalls}"
    )


def _fmt_single_row(label: str, y: np.ndarray, preds: np.ndarray, stalls: str) -> str:
    m = _binary_metrics(y, preds)
    tp = int(m["tp"])
    p_tot = int(np.sum(y))
    fp = int(m["fp"])
    n_tot = int(np.sum(~y))
    rlo, rhi = wilson_ci_95(tp, p_tot)
    flo, fhi = wilson_ci_95(fp, n_tot)
    return (
        f"{label:48s} | {tp:3d}/{p_tot:<3d} {m['recall']*100:5.1f}% [{rlo:4.1f},{rhi:4.1f}] "
        f"| {m['precision']*100:5.1f}% | {m['f1']*100:5.1f}% "
        f"| {fp:4d}/{n_tot:<4d} {m['fpr']*100:5.1f}% [{flo:4.1f},{fhi:4.1f}] | {stalls}"
    )


def _fmt_seed_row(label: str, y: np.ndarray, preds_per_seed: list[np.ndarray]) -> str:
    ms = [_binary_metrics(y, pr) for pr in preds_per_seed]
    p_tot = int(np.sum(y))
    n_tot = int(np.sum(~y))
    rec_a = np.array([m["recall"] * 100.0 for m in ms])
    pre_a = np.array([m["precision"] * 100.0 for m in ms])
    f1_a = np.array([m["f1"] * 100.0 for m in ms])
    fpr_a = np.array([m["fpr"] * 100.0 for m in ms])
    tp_m = float(np.mean([m["tp"] for m in ms]))
    fp_m = float(np.mean([m["fp"] for m in ms]))
    return (
        f"{label:48s} | {tp_m:3.0f}/{p_tot:<3d} {rec_a.mean():4.1f}+-{rec_a.std():4.1f}%       "
        f"| {pre_a.mean():4.1f}+-{pre_a.std():3.1f}% | {f1_a.mean():4.1f}+-{f1_a.std():3.1f}% "
        f"| {fp_m:4.0f}/{n_tot:<4d} {fpr_a.mean():4.1f}+-{fpr_a.std():4.1f}%       | n/a"
    )


def _print_comparison_table(
    title: str,
    res_raw: list[Evimo2SeqResult],
    res_step4: list[Evimo2SeqResult],
    ft_mlp_preds_per_seed: list[np.ndarray],
    ft_rnn_preds_per_seed: list[np.ndarray],
    mlp_bytes: int,
    rnn_bytes: int,
) -> None:
    y = np.concatenate([r.gt_is_hazard[r.gt_valid] for r in res_step4])
    p_mlp_raw = np.concatenate([r.mlp_pred[r.gt_valid] for r in res_raw])
    p_rnn_raw = np.concatenate([r.rnn_pred[r.gt_valid] for r in res_raw])
    p_iris_raw = np.concatenate([r.iris_pred[r.gt_valid] for r in res_raw])
    p_mlp_s4 = np.concatenate([r.mlp_pred[r.gt_valid] for r in res_step4])
    p_rnn_s4 = np.concatenate([r.rnn_pred[r.gt_valid] for r in res_step4])
    p_iris_s4 = np.concatenate([r.iris_pred[r.gt_valid] for r in res_step4])
    st_raw = sum(r.wfst_stalls for r in res_raw)
    st_s4 = sum(r.wfst_stalls for r in res_step4)

    print(f"\n=== {title} (n={y.size} GT windows: {int(y.sum())} HAZ / {int((~y).sum())} SAFE) ===")
    print(f"{'Model (Stream)':48s} | {'TP/P  Recall [95% CI]':26s} | {'Prec':>10s} | {'F1':>10s} | {'FP/N   FPR [95% CI]':28s} | Stalls")
    print("-" * 145)
    print(_fmt_single_row(f"ZS 2L MLP ({mlp_bytes}B) [Raw v1.0]", y, p_mlp_raw, "n/a"))
    print(_fmt_single_row(f"ZS Elman RNN ({rnn_bytes}B) [Raw v1.0]", y, p_rnn_raw, "n/a"))
    print(_fmt_single_row("IRIS-NS v1.0 (8KB+796B) [Raw v1.0]", y, p_iris_raw, str(st_raw)))
    print("-" * 145)
    print(_fmt_single_row(f"ZS 2L MLP ({mlp_bytes}B) [Step 4]", y, p_mlp_s4, "n/a"))
    print(_fmt_single_row(f"ZS Elman RNN ({rnn_bytes}B) [Step 4]", y, p_rnn_s4, "n/a"))
    if ft_mlp_preds_per_seed:
        print(_fmt_seed_row(f"Reg. FT 2L MLP ({mlp_bytes}B, 5-seed) [Step 4]", y, ft_mlp_preds_per_seed))
    if ft_rnn_preds_per_seed:
        print(_fmt_seed_row(f"Reg. FT Elman RNN ({rnn_bytes}B, 5-seed) [Step 4]", y, ft_rnn_preds_per_seed))
    print(_fmt_single_row("IRIS-NS (8KB+796B) [Step 4]", y, p_iris_s4, str(st_s4)))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen IRIS-NS v1.0 + Phase 2A Step 4 benchmark on real EV-IMO2v2 sequences.")
    parser.add_argument("--evimo2-dir", type=Path, default=Path("data/evimo2/left_camera"))
    parser.add_argument("--out-plot", type=Path, default=Path("sim/phase2a_evimo2.png"))
    parser.add_argument("--tau-div", type=float, default=0.65)
    parser.add_argument("--dt-baf-us", type=int, default=5000)
    parser.add_argument("--s3-dt-ref-us", type=int, default=1500)
    parser.add_argument("--s3-baf-p", type=float, default=0.08)
    parser.add_argument("--s4-dt-ref-us", type=int, default=600)
    parser.add_argument("--s4-baf-p", type=float, default=0.20)
    parser.add_argument("--eig-ratio-min", type=float, default=0.22)
    parser.add_argument("--div-quantile", type=float, default=0.95)
    parser.add_argument("--stage1-mode", choices=("default", "cluster_ttc"), default="default")
    args = parser.parse_args()

    seq_dirs = sorted(p for p in args.evimo2_dir.rglob("*") if p.is_dir() and (p / "dataset_info.npz").exists())
    if not seq_dirs:
        print(f"ERROR: No EV-IMO2v2 sequences found under {args.evimo2_dir}", file=sys.stderr)
        return 1

    if args.stage1_mode == "cluster_ttc":
        return _run_cluster_ttc_benchmark(args, seq_dirs)

    print("Training frozen v1.0 zero-shot baselines strictly on synthetic TRAIN_SEEDS...", flush=True)
    mlp_zs, rnn_zs = train_frozen_v1_baselines()
    print(f"  MLP: {mlp_zs.num_params} params ({mlp_zs.memory_bytes_int8} B INT8) | RNN: {rnn_zs.num_params} params ({rnn_zs.memory_bytes_int8} B INT8)", flush=True)

    res_raw: list[Evimo2SeqResult] = []
    res_s2: list[Evimo2SeqResult] = []
    res_s3: list[Evimo2SeqResult] = []
    res_s4: list[Evimo2SeqResult] = []
    obs_s4_by_idx: list[list[Stage1GridObs]] = []
    pre_list: list[int] = []
    s2_kept_list: list[int] = []
    s3_kept_list: list[int] = []
    s4_kept_list: list[int] = []

    for sdir in seq_dirs:
        regime = sdir.parent.parent.name if sdir.parent.name in ("train", "eval") else "custom"
        tag = f"{regime}/{sdir.parent.name}/{sdir.name}"
        print(f"  [1/4 RAW]   {tag}...", flush=True)
        seq_raw = load_evimo2_sequence(sdir, apply_baf=False, keep_gt_samples=0)
        n_pre = int(seq_raw.x.size)
        pre_list.append(n_pre)
        rr = evaluate_evimo2_sequence(seq_raw, mlp=mlp_zs, rnn=rnn_zs, tau_div=args.tau_div, div_agg_mode="topk_mean", use_full_sae=False)
        rr.regime = regime
        res_raw.append(rr)

        print(f"  [2/4 S2.1]  {tag}...", flush=True)
        seq_s2 = load_evimo2_sequence(sdir, apply_baf=True, dt_baf_us=args.dt_baf_us, keep_gt_samples=0)
        s2_kept_list.append(int(seq_s2.x.size))
        r2 = evaluate_evimo2_sequence(seq_s2, mlp=mlp_zs, rnn=rnn_zs, tau_div=args.tau_div, div_agg_mode="quantile", div_quantile=args.div_quantile, use_full_sae=False)
        r2.regime = regime
        res_s2.append(r2)

        print(f"  [3/4 STEP3] {tag}...", flush=True)
        seq_s3 = load_evimo2_sequence(
            sdir,
            apply_refractory=True,
            dt_ref_us=args.s3_dt_ref_us,
            apply_adaptive_baf=True,
            dt_baf_us=args.dt_baf_us,
            baf_p_target=args.s3_baf_p,
            keep_gt_samples=0,
        )
        s3_kept_list.append(int(seq_s3.x.size))
        r3 = evaluate_evimo2_sequence(seq_s3, mlp=mlp_zs, rnn=rnn_zs, tau_div=args.tau_div, div_agg_mode="quantile", div_quantile=args.div_quantile, use_full_sae=True)
        r3.regime = regime
        res_s3.append(r3)

        print(f"  [4/4 STEP4] {tag} (Ref {args.s4_dt_ref_us}us + AdapBAF p={args.s4_baf_p} + r_eig>={args.eig_ratio_min} + FOE)...", flush=True)
        seq_s4 = load_evimo2_sequence(
            sdir,
            apply_refractory=True,
            dt_ref_us=args.s4_dt_ref_us,
            apply_adaptive_baf=True,
            dt_baf_us=args.dt_baf_us,
            baf_p_target=args.s4_baf_p,
            keep_gt_samples=5,
        )
        s4_kept_list.append(int(seq_s4.x.size))
        print(
            f"              kept S2={100*seq_s2.x.size/max(1,n_pre):.1f}% | S3={100*seq_s3.x.size/max(1,n_pre):.1f}% | S4={100*seq_s4.x.size/max(1,n_pre):.1f}% | GT={rr.n_gt_haz}H/{rr.n_gt_safe}S",
            flush=True,
        )
        r4, obs_4 = evaluate_evimo2_sequence(
            seq_s4,
            mlp=mlp_zs,
            rnn=rnn_zs,
            tau_div=args.tau_div,
            capture_snapshot=True,
            div_agg_mode="quantile",
            div_quantile=args.div_quantile,
            use_full_sae=True,
            eig_ratio_min=args.eig_ratio_min,
            use_foe_sub=True,
            return_obs=True,
        )
        r4.regime = regime
        res_s4.append(r4)
        obs_s4_by_idx.append(obs_4)

    s4_kept_tot_pct = 100.0 * sum(s4_kept_list) / max(1, sum(pre_list))

    train_idx = [i for i, r in enumerate(res_s4) if r.split == "train" and r.regime == "imo_ll"]
    if not train_idx:
        train_idx = [i for i, r in enumerate(res_s4) if r.split == "train"]
    eval_idx = [i for i, r in enumerate(res_s4) if r.split == "eval"]
    eval_ll_idx = [i for i in eval_idx if res_s4[i].regime == "imo_ll"]
    eval_std_idx = [i for i in eval_idx if res_s4[i].regime == "imo"]

    def _kp(idxs: list[int], kept_l: list[int]) -> float:
        return 100.0 * sum(kept_l[i] for i in idxs) / max(1, sum(pre_list[i] for i in idxs))

    print(f"\n=== 4-Stage Front-End Ablation (Step 4: Ref={args.s4_dt_ref_us}us, AdapBAF p={args.s4_baf_p}, r_eig>={args.eig_ratio_min}, FOE) ===")
    for s_name, idxs in (
        ("EV-IMO2 imo_ll train/", train_idx),
        ("HELD-OUT imo_ll eval/ (low-light)", eval_ll_idx),
        ("HELD-OUT imo eval/ (standard-light)", eval_std_idx),
        ("HELD-OUT POOLED eval/ (low + standard light)", eval_idx),
    ):
        if not idxs:
            continue
        print(f"[{s_name}]")
        print(_pool_ablation_row("1. Raw v1.0 (top-6)", [res_raw[i] for i in idxs], args.tau_div, 100.0))
        print(_pool_ablation_row("2. Step 2.1 BAF5+q (1200)", [res_s2[i] for i in idxs], args.tau_div, _kp(idxs, s2_kept_list)))
        print(_pool_ablation_row("3. Step 3 Ref1.5+Adap0.08", [res_s3[i] for i in idxs], args.tau_div, _kp(idxs, s3_kept_list)))
        print(_pool_ablation_row("4. Step 4 ST(0.22)+FOE", [res_s4[i] for i in idxs], args.tau_div, _kp(idxs, s4_kept_list)))

    # Regularized 5-seed fine-tuning strictly on imo_ll/train/ (Step 4 stream)
    ft_seeds = (2028, 2029, 2030, 2031, 2032)
    train_items = [
        (obs_s4_by_idx[i], res_s4[i].gt_is_hazard, res_s4[i].gt_valid)
        for i in train_idx
    ]
    val_local_idx = len(train_items) - 1

    def _eval_preds(models_pr: list[list[np.ndarray]], idxs: list[int]) -> list[np.ndarray]:
        if not idxs:
            return []
        return [np.concatenate([pr_s[i][res_s4[i].gt_valid] for i in idxs]) for pr_s in models_pr]

    ft_mlp_all: list[list[np.ndarray]] = []
    ft_rnn_all: list[list[np.ndarray]] = []
    mlp_eps: list[int] = []
    rnn_eps: list[int] = []
    if train_items:
        val_name = res_s4[train_idx[val_local_idx]].name
        print(f"\nTraining regularized FT MLP & RNN strictly on imo_ll/train/ Step 4 stream (val={val_name}, 5 seeds {ft_seeds})...", flush=True)
        for sd in ft_seeds:
            fm, em = fit_evimo2_weighted_mlp(train_items, seed=sd, val_idx=val_local_idx)
            fr, er = fit_evimo2_weighted_rnn(train_items, seed=sd, val_idx=val_local_idx)
            mlp_eps.append(em)
            rnn_eps.append(er)
            ft_mlp_all.append([stream_mlp_probs(fm, obs_s4_by_idx[i]) >= 0.50 for i in range(len(res_s4))])
            ft_rnn_all.append([stream_rnn_probs(fr, obs_s4_by_idx[i]) >= 0.50 for i in range(len(res_s4))])
        print(f"  Early-stop best epochs | FT MLP: {mlp_eps} | FT RNN: {rnn_eps}", flush=True)

    for label, idxs in (
        ("HELD-OUT imo_ll eval/ (low-light)", eval_ll_idx),
        ("HELD-OUT imo eval/ (standard-light)", eval_std_idx),
        ("HELD-OUT POOLED eval/ (low + standard light)", eval_idx),
        ("EV-IMO2 imo_ll train/ (in-sample for FT)", train_idx),
    ):
        if not idxs:
            continue
        _print_comparison_table(
            label,
            [res_raw[i] for i in idxs],
            [res_s4[i] for i in idxs],
            _eval_preds(ft_mlp_all, idxs),
            _eval_preds(ft_rnn_all, idxs),
            mlp_zs.memory_bytes_int8,
            rnn_zs.memory_bytes_int8,
        )

    total_stalls = sum(r.wfst_stalls for r in res_raw) + sum(r.wfst_stalls for r in res_s2) + sum(r.wfst_stalls for r in res_s3) + sum(r.wfst_stalls for r in res_s4)
    save_evimo2_plot(
        res_s4,
        res_s3,
        res_s2,
        res_raw,
        args.out_plot,
        tau_div=args.tau_div,
        dt_ref_us=args.s4_dt_ref_us,
        eig_ratio_min=args.eig_ratio_min,
        div_quantile=args.div_quantile,
        kept_pct=s4_kept_tot_pct,
    )
    print(f"\nSaved diagnostic plot: {args.out_plot}")
    return 0 if total_stalls == 0 else 1


def _eval_obs_with_frozen_iris(
    seq: Evimo2Sequence,
    obs_on: list[Stage1GridObs],
    div_on: np.ndarray,
    gyro_deg: np.ndarray,
    tau_div: float,
    regime: str,
    mlp: CompactMlpBaseline | None = None,
    rnn: CompactElmanRnnBaseline | None = None,
) -> Evimo2SeqResult:
    """Feed Stage1GridObs into untouched frozen VftEncoder+WfstParser + ZS MLP/RNN."""
    t_s = np.array([o.t_s for o in obs_on], dtype=np.float64)
    ttc_est_on = np.array([o.ttc_est_ms for o in obs_on], dtype=np.int32)
    ttc_gt_s, dz_dt_mps, gt_labels, gt_valid = sample_window_gt_labels(seq.gt, t_s)
    gt_is_haz = gt_labels == GT_LOOMING_HAZARD

    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    vft.reset()
    wfst.reset()

    n_w = len(obs_on)
    iris_codes = np.zeros(n_w, dtype=np.int32)
    iris_pred = np.zeros(n_w, dtype=bool)
    mlp_pred = np.zeros(n_w, dtype=bool)
    rnn_pred = np.zeros(n_w, dtype=bool)
    h_rnn = np.zeros(rnn.hidden_dim, dtype=np.float64) if rnn is not None else None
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

        if mlp is not None or rnn is not None:
            feat = extract_snn_features(obs)
            if mlp is not None:
                xn_m = (feat - mlp.feat_mean) / mlp.feat_std
                _, _, p_m = mlp._forward(xn_m.reshape(1, -1))
                mlp_pred[i] = float(p_m[0, 0]) >= 0.50
            if rnn is not None and h_rnn is not None:
                xn_r = (feat - rnn.feat_mean) / rnn.feat_std
                h_rnn = np.tanh(xn_r @ rnn.w_xh + h_rnn @ rnn.w_hh + rnn.b_h)
                z_r = float(np.clip((h_rnn @ rnn.w_hy + rnn.b_y)[0], -20.0, 20.0))
                rnn_pred[i] = (1.0 / (1.0 + np.exp(-z_r))) >= 0.50

    safe_mask = gt_valid & (~gt_is_haz)
    bg_on = div_on[safe_mask] if np.any(safe_mask) else div_on
    m_iris = _binary_metrics(gt_is_haz[gt_valid], iris_pred[gt_valid])
    m_mlp = _binary_metrics(gt_is_haz[gt_valid], mlp_pred[gt_valid])
    m_rnn = _binary_metrics(gt_is_haz[gt_valid], rnn_pred[gt_valid])
    return Evimo2SeqResult(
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
        div_peak_off=div_on,
        ttc_est_ms_on=ttc_est_on,
        ttc_est_ms_off=ttc_est_on,
        ttc_gt_s=ttc_gt_s,
        dz_dt_mps=dz_dt_mps,
        gt_valid=gt_valid,
        gt_is_hazard=gt_is_haz,
        iris_codes=iris_codes,
        iris_pred=iris_pred,
        mlp_pred=mlp_pred,
        rnn_pred=rnn_pred,
        wfst_stalls=int(wfst.syntax_stalls),
        imu_on_bg_div_mean=float(np.mean(bg_on)) if bg_on.size else 0.0,
        imu_off_bg_div_mean=float(np.mean(bg_on)) if bg_on.size else 0.0,
        imu_on_bg_div_p95=float(np.percentile(bg_on, 95)) if bg_on.size else 0.0,
        imu_off_bg_div_p95=float(np.percentile(bg_on, 95)) if bg_on.size else 0.0,
        imu_on_wakeup_duty=float(np.mean(div_on >= tau_div)) if div_on.size else 0.0,
        imu_off_wakeup_duty=float(np.mean(div_on >= tau_div)) if div_on.size else 0.0,
        imu_on_safe_wakeup_duty=float(np.mean(bg_on >= tau_div)) if bg_on.size else 0.0,
        imu_off_safe_wakeup_duty=float(np.mean(bg_on >= tau_div)) if bg_on.size else 0.0,
        ttc_mae_on_pct=_ttc_mae_pct(ttc_est_on, ttc_gt_s, dz_dt_mps, gt_valid),
        ttc_mae_off_pct=_ttc_mae_pct(ttc_est_on, ttc_gt_s, dz_dt_mps, gt_valid),
        n_valid=int(np.sum(gt_valid)),
        n_gt_haz=int(np.sum(gt_is_haz[gt_valid])),
        n_gt_safe=int(np.sum((~gt_is_haz)[gt_valid])),
        metrics_iris=m_iris,
        metrics_mlp=m_mlp,
        metrics_rnn=m_rnn,
        regime=regime,
    )


def _run_cluster_ttc_benchmark(args: argparse.Namespace, seq_dirs: list[Path]) -> int:
    """Symmetric 13-seq comparison: Raw v1.0 vs. Step 4 (4a8491e) vs. Cluster-TTC (exp)."""
    from sim.stage1_cluster_ttc import ClusterTtcConfig, extract_cluster_ttc_observations, hardware_budget_report

    print("Training frozen v1.0 zero-shot baselines strictly on synthetic TRAIN_SEEDS...", flush=True)
    mlp_zs, rnn_zs = train_frozen_v1_baselines()
    cfg_ct = ClusterTtcConfig(tau_div=args.tau_div)
    print(f"Cluster-TTC config (calibrated strictly on imo_ll/train/): {cfg_ct}", flush=True)
    print(f"Hardware budget: {hardware_budget_report(cfg_ct)}", flush=True)

    res_raw: list[Evimo2SeqResult] = []
    res_s4: list[Evimo2SeqResult] = []
    res_ct: list[Evimo2SeqResult] = []
    obs_ct_by_idx: list[list[Stage1GridObs]] = []
    pre_list: list[int] = []
    s4_kept_list: list[int] = []

    for sdir in seq_dirs:
        regime = sdir.parent.parent.name if sdir.parent.name in ("train", "eval") else "custom"
        tag = f"{regime}/{sdir.parent.name}/{sdir.name}"
        print(f"  [RAW / S4 / CLUSTER-TTC] {tag}...", flush=True)
        seq_raw = load_evimo2_sequence(sdir, apply_baf=False, keep_gt_samples=0)
        pre_list.append(int(seq_raw.x.size))
        rr = evaluate_evimo2_sequence(seq_raw, mlp=mlp_zs, rnn=rnn_zs, tau_div=args.tau_div, div_agg_mode="topk_mean", use_full_sae=False)
        rr.regime = regime
        res_raw.append(rr)

        seq_s4 = load_evimo2_sequence(
            sdir,
            apply_refractory=True,
            dt_ref_us=args.s4_dt_ref_us,
            apply_adaptive_baf=True,
            dt_baf_us=args.dt_baf_us,
            baf_p_target=args.s4_baf_p,
            keep_gt_samples=0,
        )
        s4_kept_list.append(int(seq_s4.x.size))
        r4 = evaluate_evimo2_sequence(
            seq_s4, mlp=mlp_zs, rnn=rnn_zs, tau_div=args.tau_div,
            div_agg_mode="quantile", div_quantile=args.div_quantile,
            use_full_sae=True, eig_ratio_min=args.eig_ratio_min, use_foe_sub=True,
        )
        r4.regime = regime
        res_s4.append(r4)

        obs_ct, pk_ct, gyro_ct = extract_cluster_ttc_observations(seq_s4, cfg=cfg_ct, use_imu_comp=True)
        rc = _eval_obs_with_frozen_iris(
            seq_s4, obs_ct, pk_ct, gyro_ct, tau_div=args.tau_div, regime=regime, mlp=mlp_zs, rnn=rnn_zs
        )
        res_ct.append(rc)
        obs_ct_by_idx.append(obs_ct)

    train_idx = [i for i, r in enumerate(res_s4) if r.split == "train" and r.regime == "imo_ll"]
    eval_idx = [i for i, r in enumerate(res_s4) if r.split == "eval"]
    eval_ll_idx = [i for i in eval_idx if res_s4[i].regime == "imo_ll"]
    eval_std_idx = [i for i in eval_idx if res_s4[i].regime == "imo"]

    # Regularized 5-seed fine-tuning strictly on imo_ll/train/ Cluster-TTC stream (val=train/03)
    ft_seeds = (2028, 2029, 2030, 2031, 2032)
    train_items_ct = [
        (obs_ct_by_idx[i], res_ct[i].gt_is_hazard, res_ct[i].gt_valid)
        for i in train_idx
    ]
    ft_mlp_ct_all: list[list[np.ndarray]] = []
    ft_rnn_ct_all: list[list[np.ndarray]] = []
    mlp_eps: list[int] = []
    rnn_eps: list[int] = []
    if train_items_ct:
        val_local = len(train_items_ct) - 1
        val_name = res_ct[train_idx[val_local]].name
        print(f"\nTraining regularized FT MLP & RNN strictly on imo_ll/train/ Cluster-TTC stream (val={val_name}, 5 seeds {ft_seeds})...", flush=True)
        for sd in ft_seeds:
            fm, em = fit_evimo2_weighted_mlp(train_items_ct, seed=sd, val_idx=val_local)
            fr, er = fit_evimo2_weighted_rnn(train_items_ct, seed=sd, val_idx=val_local)
            mlp_eps.append(em)
            rnn_eps.append(er)
            ft_mlp_ct_all.append([stream_mlp_probs(fm, obs_ct_by_idx[i]) >= 0.50 for i in range(len(res_ct))])
            ft_rnn_ct_all.append([stream_rnn_probs(fr, obs_ct_by_idx[i]) >= 0.50 for i in range(len(res_ct))])
        print(f"  Early-stop best epochs | FT MLP: {mlp_eps} | FT RNN: {rnn_eps}", flush=True)

    def _kp(idxs: list[int]) -> float:
        return 100.0 * sum(s4_kept_list[i] for i in idxs) / max(1, sum(pre_list[i] for i in idxs))

    def _eval_preds_ct(models_pr: list[list[np.ndarray]], idxs: list[int]) -> list[np.ndarray]:
        if not idxs:
            return []
        return [np.concatenate([pr_s[i][res_ct[i].gt_valid] for i in idxs]) for pr_s in models_pr]

    print("\n=== Symmetric 13-Seq EV-IMO2v2 Comparison: Raw v1.0 vs Step 4 (4a8491e) vs Cluster-TTC (exp) ===")
    for s_name, idxs in (
        ("EV-IMO2 imo_ll train/ (calibration split)", train_idx),
        ("HELD-OUT imo_ll eval/ (low-light)", eval_ll_idx),
        ("HELD-OUT imo eval/ (standard-light)", eval_std_idx),
        ("HELD-OUT POOLED eval/ (low + standard light)", eval_idx),
    ):
        if not idxs:
            continue
        kp = _kp(idxs)
        print(f"\n[{s_name}]")
        print(_pool_ablation_row("1. Raw v1.0 (top-6)", [res_raw[i] for i in idxs], args.tau_div, 100.0))
        print(_pool_ablation_row("2. Step 4 (4a8491e)", [res_s4[i] for i in idxs], args.tau_div, kp))
        print(_pool_ablation_row("3. Cluster-TTC (exp)", [res_ct[i] for i in idxs], args.tau_div, kp))
        print("-" * 145)
        y_raw = np.concatenate([res_raw[i].gt_is_hazard[res_raw[i].gt_valid] for i in idxs])
        y_s4 = np.concatenate([res_s4[i].gt_is_hazard[res_s4[i].gt_valid] for i in idxs])
        y_ct = np.concatenate([res_ct[i].gt_is_hazard[res_ct[i].gt_valid] for i in idxs])
        print(_fmt_single_row("IRIS-NS [Raw v1.0]", y_raw, np.concatenate([res_raw[i].iris_pred[res_raw[i].gt_valid] for i in idxs]), str(sum(res_raw[i].wfst_stalls for i in idxs))))
        print(_fmt_single_row("IRIS-NS [Step 4 (4a8491e)]", y_s4, np.concatenate([res_s4[i].iris_pred[res_s4[i].gt_valid] for i in idxs]), str(sum(res_s4[i].wfst_stalls for i in idxs))))
        print("-" * 145)
        print(_fmt_single_row(f"ZS 2L MLP ({mlp_zs.memory_bytes_int8}B) [Cluster-TTC]", y_ct, np.concatenate([res_ct[i].mlp_pred[res_ct[i].gt_valid] for i in idxs]), "n/a"))
        print(_fmt_single_row(f"ZS Elman RNN ({rnn_zs.memory_bytes_int8}B) [Cluster-TTC]", y_ct, np.concatenate([res_ct[i].rnn_pred[res_ct[i].gt_valid] for i in idxs]), "n/a"))
        if ft_mlp_ct_all:
            print(_fmt_seed_row(f"Reg. FT 2L MLP ({mlp_zs.memory_bytes_int8}B, 5-seed) [CT]", y_ct, _eval_preds_ct(ft_mlp_ct_all, idxs)))
        if ft_rnn_ct_all:
            print(_fmt_seed_row(f"Reg. FT Elman RNN ({rnn_zs.memory_bytes_int8}B, 5-seed) [CT]", y_ct, _eval_preds_ct(ft_rnn_ct_all, idxs)))
        print(_fmt_single_row("IRIS-NS [Cluster-TTC (exp)]", y_ct, np.concatenate([res_ct[i].iris_pred[res_ct[i].gt_valid] for i in idxs]), str(sum(res_ct[i].wfst_stalls for i in idxs))))

    tot_stalls = sum(r.wfst_stalls for r in res_raw) + sum(r.wfst_stalls for r in res_s4) + sum(r.wfst_stalls for r in res_ct)
    print(f"\nTotal WFST stalls across all 3 pipelines x 13 sequences: {tot_stalls}")
    return 0 if tot_stalls == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
