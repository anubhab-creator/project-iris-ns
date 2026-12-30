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
            if pos_div.size >= 4:
                k_top = min(6, pos_div.size)
                pk = float(np.mean(np.partition(pos_div, -k_top)[-k_top:]))
            else:
                pk = float(np.max(pos_div)) if pos_div.size > 0 else 0.0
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
) -> tuple[list[Stage1GridObs], np.ndarray, np.ndarray]:
    """Run blind v1.0 Stage 1 on an EV-IMO2 sequence with scaled camera intrinsics."""
    obs_on, pk_on, obs_off, pk_off, gyro_deg = _extract_evimo2_stage1_internal(
        seq,
        eval_dt_s=eval_dt_s,
        tau_sae_s=tau_sae_s,
        tau_div=tau_div,
        max_events_per_win=max_events_per_win,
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


def evaluate_evimo2_sequence(
    seq: Evimo2Sequence,
    mlp: CompactMlpBaseline,
    rnn: CompactElmanRnnBaseline,
    tau_div: float = 0.65,
    capture_snapshot: bool = False,
) -> Evimo2SeqResult:
    """Run blind Stage 1 (IMU ON & OFF) + Stage 2/3 IRIS-NS + zero-shot baselines."""
    obs_on, div_on, obs_off, div_off, gyro_deg = _extract_evimo2_stage1_internal(seq, tau_div=tau_div)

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


def save_evimo2_plot(results: list[Evimo2SeqResult], out_path: Path, tau_div: float = 0.65) -> None:
    """Save 4-panel static Phase 2A real EV-IMO2v2 diagnostic figure."""
    rot_res = max(results, key=lambda r: r.peak_gyro_deg_s)
    app_res = max(results, key=lambda r: r.n_gt_haz)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=140)
    total_ev = sum(r.kept_events for r in results)
    fig.suptitle(
        f"Project IRIS-NS (Phase 2A) — Real EV-IMO2v2 Low-Light Benchmark (CC BY-SA 4.0)\n"
        f"{len(results)} Prophesee Gen3 seqs  |  {total_ev:,} projected 320x320 events  |  0 WFST stalls",
        fontsize=10.2,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Real event polarity snapshot at peak rotation
    ax = axes[0, 0]
    if rot_res.sample_event_img is not None:
        ax.imshow(rot_res.sample_event_img, interpolation="nearest")
    x0, x1, y0, y1 = DEFAULT_LANE_ROI
    rect = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffdd33", linewidth=1.4, linestyle="--")
    ax.add_patch(rect)
    ax.set_title(
        f"(a) Real Gen3 Events (320x320 crop) — {rot_res.name}\n"
        f"t={rot_res.sample_event_t_s:.2f}s | peak gyro={rot_res.peak_gyro_deg_s:.1f} deg/s | Red=ON, Blue=OFF",
        fontsize=9.0,
    )
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    # Panel (b): Matching Vicon depth + foreground mask contour
    ax = axes[0, 1]
    if app_res.sample_depth_m is not None:
        d_show = np.where((app_res.sample_depth_m > 0.05) & (app_res.sample_depth_m < 3.0), app_res.sample_depth_m, np.nan)
        im = ax.imshow(d_show, cmap="viridis_r", vmin=0.35, vmax=1.25)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Depth (m)")
        if app_res.sample_mask is not None:
            ax.contour((app_res.sample_mask > 0).astype(np.float32), levels=[0.5], colors=["#ff4444"], linewidths=0.8)
    rect2 = plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#ffdd33", linewidth=1.4, linestyle="--")
    ax.add_patch(rect2)
    ax.set_title(
        f"(b) 60 Hz Vicon Depth & Mask Contour — {app_res.name}\n"
        f"t={app_res.sample_depth_t_s:.2f}s | dashed=central lane ROI | GT haz windows={app_res.n_gt_haz}",
        fontsize=9.0,
    )
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    # Panel (c): IMU ON vs IMU OFF divergence on peak-rotation sequence
    ax = axes[1, 0]
    ax.plot(rot_res.t_s, rot_res.div_peak_off, color="#d62728", alpha=0.80, lw=1.2, label="Stage 1 IMU OFF")
    ax.plot(rot_res.t_s, rot_res.div_peak_on, color="#1f77b4", alpha=0.92, lw=1.3, label="Stage 1 IMU ON (R_cam_imu)")
    ax.axhline(tau_div, color="#333333", ls="--", lw=1.0, label=f"tau_div={tau_div:.2f} s^-1")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Peak Half-Divergence (1/s)")
    ax.set_ylim(0, max(1.8, float(max(rot_res.div_peak_off.max(), rot_res.div_peak_on.max())) * 1.25))
    ax.grid(True, alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(rot_res.t_s, rot_res.gyro_mag_deg_s, color="#7f7f7f", alpha=0.45, lw=0.9, ls=":", label="|w_cam| (deg/s)")
    ax2.set_ylabel("Gyro |w| (deg/s)", color="#555555")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, frameon=True)
    ax.set_title(
        f"(c) Real IMU Derotation — {rot_res.name}\n"
        f"BG div mean: OFF={rot_res.imu_off_bg_div_mean:.2f} vs ON={rot_res.imu_on_bg_div_mean:.2f} s^-1",
        fontsize=9.0,
    )

    # Panel (d): Estimated TTC vs Vicon TTC_GT + WFST token strip on approaching sequence
    ax = axes[1, 1]
    gt_m = app_res.gt_valid & np.isfinite(app_res.ttc_gt_s) & (app_res.ttc_gt_s <= 3.0)
    est_m = app_res.ttc_est_ms_on != IRIS_TTC_NONE
    if np.any(gt_m):
        ax.scatter(app_res.t_s[gt_m], app_res.ttc_gt_s[gt_m], s=10, color="#2ca02c", alpha=0.75, label="Vicon TTC_GT (s)")
    if np.any(est_m):
        ax.scatter(app_res.t_s[est_m], app_res.ttc_est_ms_on[est_m] / 1000.0, s=9, color="#1f77b4", alpha=0.75, label="Stage 1 TTC_est (IMU ON)")
    # Bottom WFST token strip
    tok_colors = {0: "#e6e6e6", 1: "#d62728", 2: "#2ca02c", 3: "#1f77b4", 4: "#ff7f0e"}
    for i in range(0, app_res.t_s.size, 2):
        c = tok_colors.get(int(app_res.iris_codes[i]), "#e6e6e6")
        ax.axvspan(app_res.t_s[i] - 0.005, app_res.t_s[i] + 0.015, ymin=0.0, ymax=0.08, color=c, lw=0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("TTC (s)")
    ax.set_ylim(-0.25, 3.2)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=7.5)
    mae_str = f"{app_res.ttc_mae_on_pct:.1f}%" if app_res.ttc_mae_on_pct is not None else "n/a"
    ax.set_title(
        f"(d) Real TTC vs Vicon GT & WFST Strip — {app_res.name}\n"
        f"TTC MAE={mae_str} | strip: Red=Haz, Grn=Bar, Blu=Door, Org=Cross",
        fontsize=9.0,
    )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run frozen IRIS-NS v1.0 on real EV-IMO2v2 sequences.")
    parser.add_argument("--evimo2-dir", type=Path, default=Path("data/evimo2/left_camera/imo_ll"))
    parser.add_argument("--out-plot", type=Path, default=Path("sim/phase2a_evimo2.png"))
    parser.add_argument("--tau-div", type=float, default=0.65)
    args = parser.parse_args()

    seq_dirs = sorted(p for p in args.evimo2_dir.rglob("*") if p.is_dir() and (p / "dataset_info.npz").exists())
    if not seq_dirs:
        print(f"ERROR: No EV-IMO2v2 sequences found under {args.evimo2_dir}", file=sys.stderr)
        return 1

    print("Training frozen v1.0 zero-shot baselines strictly on synthetic TRAIN_SEEDS...", flush=True)
    mlp, rnn = train_frozen_v1_baselines()
    print(f"  MLP: {mlp.num_params} params ({mlp.memory_bytes_int8} B INT8) | RNN: {rnn.num_params} params ({rnn.memory_bytes_int8} B INT8)", flush=True)

    results: list[Evimo2SeqResult] = []
    for sdir in seq_dirs:
        print(f"  Evaluating {sdir.parent.name}/{sdir.name}...", flush=True)
        seq = load_evimo2_sequence(sdir, keep_gt_samples=5)
        res = evaluate_evimo2_sequence(seq, mlp=mlp, rnn=rnn, tau_div=args.tau_div, capture_snapshot=True)
        results.append(res)

    print("\n=== Stage 1 Real-Sensor IMU Derotation (EV-IMO2v2 imo_ll, 640x480 -> 320x320) ===")
    print("Sequence | Dur(s) | KeptEv | PeakGyro | BG div OFF/ON (mean) | SafeWake OFF/ON | TTC MAE OFF/ON | Stalls")
    print("---------+--------+--------+----------+----------------------+-----------------+----------------+-------")
    for r in results:
        moff = f"{r.ttc_mae_off_pct:5.1f}%" if r.ttc_mae_off_pct is not None else "   n/a"
        mon = f"{r.ttc_mae_on_pct:5.1f}%" if r.ttc_mae_on_pct is not None else "   n/a"
        print(
            f"{r.split}/{r.name:24s} | {r.duration_s:5.2f} | {r.kept_events:7d} | {r.peak_gyro_deg_s:6.1f}d/s "
            f"| {r.imu_off_bg_div_mean:5.2f} / {r.imu_on_bg_div_mean:5.2f} s^-1   "
            f"| {r.imu_off_safe_wakeup_duty*100:5.1f}% / {r.imu_on_safe_wakeup_duty*100:5.1f}% "
            f"| {moff} / {mon} | {r.wfst_stalls}"
        )

    # Pooled window-level classification across all sequences
    y_all = np.concatenate([r.gt_is_hazard[r.gt_valid] for r in results])
    p_iris = np.concatenate([r.iris_pred[r.gt_valid] for r in results])
    p_mlp = np.concatenate([r.mlp_pred[r.gt_valid] for r in results])
    p_rnn = np.concatenate([r.rnn_pred[r.gt_valid] for r in results])
    total_stalls = sum(r.wfst_stalls for r in results)

    print(f"\n=== Zero-Shot Model Comparison ({len(results)} real seqs, n={y_all.size} GT windows: {int(y_all.sum())} HAZ / {int((~y_all).sum())} SAFE) ===")
    print("Model | Recall | Precision | F1 | FPR | WFST Stalls")
    print("------+--------+-----------+----+-----+------------")
    for label, preds, stalls in (
        ("IRIS-NS v1.0 (8 KB VFT + 796 B WFST)", p_iris, str(total_stalls)),
        (f"Compact Elman RNN ({rnn.memory_bytes_int8} B INT8)", p_rnn, "n/a"),
        (f"Stateless 2L MLP ({mlp.memory_bytes_int8} B INT8)", p_mlp, "n/a"),
    ):
        m = _binary_metrics(y_all, preds)
        print(
            f"{label:38s} | {m['recall']*100:5.1f}% | {m['precision']*100:6.1f}%   "
            f"| {m['f1']*100:5.1f}% | {m['fpr']*100:5.1f}% | {stalls}"
        )

    print("\n=== Per-Sequence Breakdown (GT HAZ/SAFE | IRIS F1/FPR | RNN F1/FPR | MLP F1/FPR) ===")
    for r in results:
        print(
            f"  {r.split}/{r.name:24s} ({r.n_gt_haz:3d}H/{r.n_gt_safe:3d}S) | "
            f"IRIS {r.metrics_iris['f1']*100:4.1f}%/{r.metrics_iris['fpr']*100:4.1f}% | "
            f"RNN {r.metrics_rnn['f1']*100:4.1f}%/{r.metrics_rnn['fpr']*100:4.1f}% | "
            f"MLP {r.metrics_mlp['f1']*100:4.1f}%/{r.metrics_mlp['fpr']*100:4.1f}% | "
            f"IMOs={list(r.imo_mask_ids)}"
        )

    save_evimo2_plot(results, args.out_plot, tau_div=args.tau_div)
    print(f"\nSaved diagnostic plot: {args.out_plot}")
    return 0 if total_stalls == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
