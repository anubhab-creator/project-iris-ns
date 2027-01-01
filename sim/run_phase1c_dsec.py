"""Project IRIS-NS (Phase 1C) — Real DSEC-Detection Street Evaluation Runner.

Two modes:
  1. ``--dsec-dir <path>``:
     Loads a real DSEC-Detection sequence (``events/left/events.h5``, optional
     ``object_detections/left/tracks.npy``, optional IMU gyro) and runs the
     blind ``Stage 1 -> Stage 2 (8 KB VFT) -> Stage 3 (12.25 KB WFST)`` pipeline
     alongside the trained ``Pure SNN`` baseline.
  2. ``--synthetic-dsec-format`` (default for CI / offline verification):
     Generates a realistic 640x480 DSEC-format multi-vehicle street clip (with
     refractory jitter, hot pixels, ego pitch/yaw, in-lane braking car, and
     guardrail-occluded oncoming car), ingests it through ``dsec_loader.py``,
     and writes ``sim/phase1c_dsec_demo.png``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.dsec_loader import (
    DSEC_CLASSES,
    DsecSequence,
    estimate_ego_gyro_ransac,
    load_dsec_sequence,
    write_synthetic_dsec_sequence,
)
from sim.ego_corridor import EgoCorridorConfig, apply_ego_corridor, build_ego_corridor_lut_q8
from sim.event_gen import FOCAL_LENGTH_PX, pinhole_rotational_flow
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
from sim.pure_snn_baseline import PureSnnBaseline
from sim.relational_scenarios import (
    SCENARIO_NAMES,
    TRAIN_SEEDS,
    Stage1GridObs,
    extract_stage1_observations,
    generate_relational_scenario,
)
from sim.tier1_divergence import (
    _compute_radial_divergence,
    _estimate_local_flow_from_sae,
    _median_grid_3x3,
    estimate_bilateral_foe_bg,
)
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import WfstParser

CELL_W = IRIS_SENSOR_W / IRIS_GRID_W
CELL_H = IRIS_SENSOR_H / IRIS_GRID_H


@dataclass
class Phase1cResult:
    seq_name: str
    used_ego_fallback: bool
    raw_events: int
    binned_events: int
    hot_pixels_removed: int
    t_s: np.ndarray
    div_peak: np.ndarray
    wakeup: np.ndarray
    wakeup_duty_cycle: float
    ttc_est_ms: np.ndarray
    track_ttc_mae_pct: dict[int, float]
    wfst_stalls: int
    iris_pred_codes: list[int]  # 0=IDLE, 1=LOOM_IN_LANE, 2=BARRIER_SAFE, 3=DOORWAY, 4=CROSSING
    snn_hazard_frames: int
    snn_alert_trace: np.ndarray
    iris_hazard_frames: int
    barrier_safe_frames: int
    doorway_frames: int
    crossing_frames: int
    est_yaw_deg_s: np.ndarray
    event_density_img: np.ndarray
    start_sec: float = 0.0
    end_sec: float = 0.0
    used_ms_to_idx: bool = False
    t_offset_us: int = 0
    tracks_are_absolute: bool = True
    div_maps: np.ndarray | None = None
    beam_costs: np.ndarray | None = None
    beam_states: np.ndarray | None = None
    foe_bg_trace: np.ndarray | None = None
    foe_active_duty: float = 0.0


def _train_pure_snn_for_eval() -> PureSnnBaseline:
    train_data = []
    for sc in SCENARIO_NAMES:
        for seed in TRAIN_SEEDS:
            s = generate_relational_scenario(sc, seed=seed, duration_s=0.40)
            train_data.append((extract_stage1_observations(s), s.is_hazard))
    snn = PureSnnBaseline()
    snn.fit(train_data)
    return snn


def evaluate_dsec_sequence(
    seq: DsecSequence,
    eval_dt_s: float = 0.010,
    tau_div: float = 0.55,
    record_debug_maps: bool = False,
    max_flow_events_per_win: int = 1200,
    use_ego_corridor: bool = False,
    ego_cfg: EgoCorridorConfig | None = None,
) -> Phase1cResult:
    """Run blind Stage 1 -> Stage 2 (VFT) -> Stage 3 (WFST) + Pure SNN on DSEC."""
    xs = (np.arange(IRIS_GRID_W, dtype=np.float64) + 0.5) * CELL_W
    ys = (np.arange(IRIS_GRID_H, dtype=np.float64) + 0.5) * CELL_H
    cx_grid, cy_grid = np.meshgrid(xs, ys)

    eval_times = np.arange(eval_dt_s, max(seq.duration_s, eval_dt_s) + 0.5 * eval_dt_s, eval_dt_s)
    k = eval_times.size
    t_ev_s = seq.t_us.astype(np.float64) * 1e-6
    gx_all = np.minimum((seq.x.astype(np.int32) * IRIS_GRID_W) // IRIS_SENSOR_W, IRIS_GRID_W - 1)
    gy_all = np.minimum((seq.y.astype(np.int32) * IRIS_GRID_H) // IRIS_SENSOR_H, IRIS_GRID_H - 1)

    sae_t = np.full((IRIS_GRID_H, IRIS_GRID_W), -np.inf, dtype=np.float64)
    t_sae_pos = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)
    t_sae_neg = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)
    v_raw_x = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    v_raw_y = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    flow_init = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=bool)
    div_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vx_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vy_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    h_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    v_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)

    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    snn = _train_pure_snn_for_eval()
    vft.reset()
    wfst.reset()
    snn.reset()
    _ego_cfg = ego_cfg or EgoCorridorConfig()
    _ego_lut = build_ego_corridor_lut_q8(_ego_cfg) if use_ego_corridor else None

    div_peak = np.zeros(k, dtype=np.float64)
    wakeup = np.zeros(k, dtype=bool)
    ttc_est_ms = np.full(k, IRIS_TTC_NONE, dtype=np.int32)
    est_yaw_deg_s = np.zeros(k, dtype=np.float64)
    iris_codes: list[int] = []
    snn_alert_trace = np.zeros(k, dtype=bool)
    snn_hz = 0
    iris_hz = 0
    bar_safe = 0
    door_f = 0
    cross_f = 0

    div_maps_buf = np.zeros((k, IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32) if record_debug_maps else None
    beam_costs_buf = np.zeros(k, dtype=np.int32) if record_debug_maps else None
    beam_states_buf = np.zeros(k, dtype=np.int32) if record_debug_maps else None
    foe_bg_trace = np.zeros(k, dtype=np.float64)
    foe_bg_ema = 0.0

    ev_idx = 0
    n_ev = t_ev_s.size
    density = np.zeros((IRIS_SENSOR_H, IRIS_SENSOR_W), dtype=np.float32)
    tau_sae_s = 0.010
    flow_alpha = 0.45

    for i, t_now in enumerate(eval_times):
        t0 = ev_idx
        while ev_idx < n_ev and t_ev_s[ev_idx] <= t_now:
            sae_t[gy_all[ev_idx], gx_all[ev_idx]] = t_ev_s[ev_idx]
            ev_idx += 1

        # Polarity-separated SAE trail regression (reused from Phase 0 Tier 1)
        grid_vx_samples: list[list[list[float]]] = [
            [[] for _ in range(IRIS_GRID_W)] for _ in range(IRIS_GRID_H)
        ]
        grid_vy_samples: list[list[list[float]]] = [
            [[] for _ in range(IRIS_GRID_W)] for _ in range(IRIS_GRID_H)
        ]

        age = np.maximum(0.0, t_now - sae_t)
        sae_act = np.where(np.isfinite(sae_t), np.exp(-age / tau_sae_s), 0.0)

        win_cnt = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        sum_x = np.zeros_like(win_cnt)
        sum_y = np.zeros_like(win_cnt)
        sum_xx = np.zeros_like(win_cnt)
        sum_yy = np.zeros_like(win_cnt)
        if ev_idx > t0:
            gxw, gyw = gx_all[t0:ev_idx], gy_all[t0:ev_idx]
            xw = seq.x[t0:ev_idx].astype(np.float64)
            yw = seq.y[t0:ev_idx].astype(np.float64)
            np.add.at(win_cnt, (gyw, gxw), 1.0)
            np.add.at(sum_x, (gyw, gxw), xw)
            np.add.at(sum_y, (gyw, gxw), yw)
            np.add.at(sum_xx, (gyw, gxw), xw * xw)
            np.add.at(sum_yy, (gyw, gxw), yw * yw)
            if 0.25 <= t_now <= 0.55:
                np.add.at(density, (seq.y[t0:ev_idx], seq.x[t0:ev_idx]), 1.0)
            # Cap Python per-event SAE trail regressions on ultra-dense streams
            # while keeping full event density & SAE timestamps intact.
            n_win = ev_idx - t0
            if max_flow_events_per_win > 0 and n_win > max_flow_events_per_win:
                sel = np.linspace(t0, ev_idx - 1, max_flow_events_per_win, dtype=np.int64)
                _estimate_local_flow_from_sae(
                    seq.x[sel],
                    seq.y[sel],
                    t_ev_s[sel],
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
                    t_ev_s[t0:ev_idx],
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
                if len(xs_s) >= 2:
                    m_vx = float(np.median(xs_s))
                    m_vy = float(np.median(grid_vy_samples[gy][gx]))
                    if not flow_init[gy, gx]:
                        v_raw_x[gy, gx] = m_vx
                        v_raw_y[gy, gx] = m_vy
                        flow_init[gy, gx] = True
                    else:
                        v_raw_x[gy, gx] = (1.0 - flow_alpha) * v_raw_x[gy, gx] + flow_alpha * m_vx
                        v_raw_y[gy, gx] = (1.0 - flow_alpha) * v_raw_y[gy, gx] + flow_alpha * m_vy

        active_mask = flow_init & (sae_act > 0.10)
        has_ev = win_cnt >= 2.0
        mx = np.where(has_ev, sum_x / np.maximum(win_cnt, 1.0), cx_grid)
        my = np.where(has_ev, sum_y / np.maximum(win_cnt, 1.0), cy_grid)
        var_x = np.where(has_ev, np.maximum(0.0, sum_xx / np.maximum(win_cnt, 1.0) - mx * mx), 0.0)
        var_y = np.where(has_ev, np.maximum(0.0, sum_yy / np.maximum(win_cnt, 1.0) - my * my), 0.0)

        # Real IMU gyro or blind RANSAC/median background-flow fallback
        if seq.has_real_imu:
            wx_i = float(np.interp(t_now, seq.imu_t_s, seq.wx))
            wy_i = float(np.interp(t_now, seq.imu_t_s, seq.wy))
            wz_i = float(np.interp(t_now, seq.imu_t_s, seq.wz))
        else:
            wx_i, wy_i, wz_i = estimate_ego_gyro_ransac(
                cx_grid, cy_grid, v_raw_x, v_raw_y, active_mask, f=FOCAL_LENGTH_PX, seed=i
            )
        est_yaw_deg_s[i] = float(np.rad2deg(wy_i))

        vrx, vry = pinhole_rotational_flow(cx_grid, cy_grid, wx_i, wy_i, wz_i, f=FOCAL_LENGTH_PX)
        vx_comp = _median_grid_3x3(v_raw_x - vrx, active_mask)
        vy_comp = _median_grid_3x3(v_raw_y - vry, active_mask)

        # Genuine local radial half-divergence (zero event-density heuristic)
        div_inst = np.clip(_compute_radial_divergence(vx_comp, vy_comp, active_mask), 0.0, 5.0)

        h_cell = np.where((win_cnt >= 2.0) & (var_x > 1.6 * var_y) & (var_y <= 42.0),
                          var_x / (var_x + var_y + 1.0), 0.0)
        h_act = (h_cell > 0.45).astype(np.float64)
        h_span = np.zeros_like(h_cell)
        h_cnt = np.zeros_like(h_cell)
        for dx in (-2, -1, 0, 1, 2):
            sx = slice(max(0, dx), IRIS_GRID_W + min(0, dx))
            tx = slice(max(0, -dx), IRIS_GRID_W + min(0, -dx))
            h_span[:, tx] += h_cell[:, sx]
            h_cnt[:, tx] += h_act[:, sx]
        h_inst = np.where(h_cnt >= 3.0, np.clip(h_span / np.maximum(h_cnt, 1.0), 0.0, 1.0), 0.0)

        v_cell = np.where((win_cnt >= 2.0) & (var_y > 1.6 * var_x) & (var_x <= 36.0),
                          var_y / (var_x + var_y + 1.0), 0.0)
        v_act = (v_cell > 0.45).astype(np.float64)
        v_span = np.zeros_like(v_cell)
        v_cnt = np.zeros_like(v_cell)
        for dy in (-2, -1, 0, 1, 2):
            sy = slice(max(0, dy), IRIS_GRID_H + min(0, dy))
            ty = slice(max(0, -dy), IRIS_GRID_H + min(0, -dy))
            v_span[ty, :] += v_cell[sy, :]
            v_cnt[ty, :] += v_act[sy, :]
        v_inst = np.where(v_cnt >= 3.0, np.clip(v_span / np.maximum(v_cnt, 1.0), 0.0, 1.0), 0.0)

        a = 0.45
        div_ema = (1.0 - a) * div_ema + a * div_inst
        vx_ema = (1.0 - a) * vx_ema + a * vx_comp
        vy_ema = (1.0 - a) * vy_ema + a * vy_comp
        h_ema = (1.0 - a) * h_ema + a * h_inst
        v_ema = (1.0 - a) * v_ema + a * v_inst

        # Bilateral peripheral FOE forward-translation background subtraction
        foe_bg_inst = estimate_bilateral_foe_bg(vx_ema, div_ema, active_mask)
        if foe_bg_inst > 0.0:
            foe_bg_ema = (1.0 - a) * foe_bg_ema + a * foe_bg_inst
        else:
            # Decay smoothly toward 0 when bilateral forward translation ceases
            foe_bg_ema = (1.0 - a) * foe_bg_ema
            if foe_bg_ema < 0.02:
                foe_bg_ema = 0.0
        foe_bg_trace[i] = foe_bg_ema

        div_excess = np.maximum(0.0, div_ema - foe_bg_ema)
        if use_ego_corridor:
            div_excess, _c_in = apply_ego_corridor(div_excess, vx_ema, _ego_cfg, w_ego_lut_q8=_ego_lut)

        # Top-k coherent core cells on excess divergence (matches Phase 0 pooling)
        pos_div = div_excess[active_mask & (div_excess > 0.0)]
        if pos_div.size >= 4:
            k_top = min(6, pos_div.size)
            pk = float(np.mean(np.partition(pos_div, -k_top)[-k_top:]))
        else:
            pk = float(np.max(pos_div)) if pos_div.size > 0 else 0.0
        div_peak[i] = pk
        if t_now >= 0.030 and pk >= tau_div:
            wakeup[i] = True
            # Local object TTC uses unsubtracted half-divergence at validated peak
            pk_y, pk_x = np.unravel_index(int(np.argmax(div_excess)), div_excess.shape)
            local_div_ttc = max(float(div_ema[pk_y, pk_x]), pk)
            ttc_est_ms[i] = int(np.clip(round(1000.0 / max(local_div_ttc, 1e-6)), IRIS_TTC_MIN_MS, IRIS_TTC_MAX_MS))

        obs = Stage1GridObs(
            t_s=float(t_now),
            div_map=div_excess.astype(np.float32),
            vx_comp=vx_ema.astype(np.float32),
            vy_comp=vy_ema.astype(np.float32),
            sae_act=sae_act.astype(np.float32),
            horiz_edge=h_ema.astype(np.float32),
            vert_edge=v_ema.astype(np.float32),
            ttc_est_ms=int(ttc_est_ms[i]),
        )

        if snn.step_frame(obs):
            snn_hz += 1
            snn_alert_trace[i] = True
        syms = vft.encode_frame(obs)
        tokens = wfst.step_frame(syms, int(round(t_now * 1000.0)), int(ttc_est_ms[i]))
        code = 0
        for tok in tokens:
            if tok.predicate_id == int(PredicateId.LOOMING_IN_LANE):
                iris_hz += 1
                code = 1
            elif tok.predicate_id == int(PredicateId.OCCLUDED_BARRIER_SAFE):
                bar_safe += 1
                code = 2
            elif tok.predicate_id == int(PredicateId.BENIGN_EXPANSION):
                door_f += 1
                code = 3
            elif tok.predicate_id == int(PredicateId.CROSSING_FAST):
                cross_f += 1
                code = 4
        iris_codes.append(code)
        if record_debug_maps and div_maps_buf is not None and beam_costs_buf is not None and beam_states_buf is not None:
            div_maps_buf[i] = div_excess.astype(np.float32)
            if wfst._beam:
                top_h = min(wfst._beam, key=lambda h: h.cost)
                beam_costs_buf[i] = int(top_h.cost)
                beam_states_buf[i] = int(top_h.state)

    # Per-track TTC MAE (%) against tracks.npy bbox scale-rate ground truth
    track_mae: dict[int, float] = {}
    for tid, tr in seq.tracks.items():
        gt_interp = np.interp(eval_times, tr.t_s, tr.ttc_gt_s) * 1000.0
        ok = np.isfinite(gt_interp) & (gt_interp >= 200.0) & (gt_interp <= 2000.0) & (ttc_est_ms != IRIS_TTC_NONE)
        if np.any(ok):
            rel = np.abs(ttc_est_ms[ok].astype(np.float64) - gt_interp[ok]) / gt_interp[ok]
            track_mae[tid] = float(np.mean(rel) * 100.0)

    return Phase1cResult(
        seq_name=seq.name,
        used_ego_fallback=not seq.has_real_imu,
        raw_events=seq.raw_event_count,
        binned_events=int(seq.t_us.size),
        hot_pixels_removed=seq.hot_pixels_removed,
        t_s=eval_times,
        div_peak=div_peak,
        wakeup=wakeup,
        wakeup_duty_cycle=float(np.mean(wakeup)) if wakeup.size else 0.0,
        ttc_est_ms=ttc_est_ms,
        track_ttc_mae_pct=track_mae,
        wfst_stalls=wfst.syntax_stalls,
        iris_pred_codes=iris_codes,
        snn_hazard_frames=snn_hz,
        snn_alert_trace=snn_alert_trace,
        iris_hazard_frames=iris_hz,
        barrier_safe_frames=bar_safe,
        doorway_frames=door_f,
        crossing_frames=cross_f,
        est_yaw_deg_s=est_yaw_deg_s,
        event_density_img=density,
        start_sec=seq.start_sec,
        end_sec=seq.end_sec,
        used_ms_to_idx=seq.used_ms_to_idx,
        t_offset_us=seq.t_offset_us,
        tracks_are_absolute=seq.tracks_are_absolute,
        div_maps=div_maps_buf,
        beam_costs=beam_costs_buf,
        beam_states=beam_states_buf,
        foe_bg_trace=foe_bg_trace,
        foe_active_duty=float(np.mean(foe_bg_trace > 0.0)) if foe_bg_trace.size else 0.0,
    )


def _format_class(class_id: int) -> str:
    return DSEC_CLASSES[class_id] if 0 <= class_id < len(DSEC_CLASSES) else f"cls{class_id}"


def make_dsec_plot(seq: DsecSequence, res: Phase1cResult, out_path: Path, is_real: bool = False) -> None:
    """Save 3-panel Phase 1C DSEC street pipeline diagnostic figure."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=140)
    ego_tag = "RANSAC Ego-Fallback" if res.used_ego_fallback else "Real IMU"
    win_tag = f"[{res.start_sec:.2f}, {res.end_sec:.2f}] s"
    kind_tag = "Real DSEC-Detection" if is_real else "DSEC-Format Street Pipeline"
    fig.suptitle(
        f"Project IRIS-NS — Phase 1C {kind_tag} ({res.seq_name} {win_tag}  |  640×480 → 320×320  |  {ego_tag})",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Binned 320x320 event frame + top active tracks.npy bounding boxes
    ax = axes[0]
    ax.imshow(np.log1p(res.event_density_img), cmap="inferno", origin="upper")
    palette = ["#00ff88", "#38bdf8", "#facc15", "#f472b6", "#a78bfa"]
    ranked_tracks = sorted(
        seq.tracks.items(),
        key=lambda kv: int(np.sum(np.isfinite(kv[1].ttc_gt_s))),
        reverse=True,
    )[:5]
    for idx_t, (tid, tr) in enumerate(ranked_tracks):
        mid = len(tr.t_s) // 2
        x0 = tr.cx[mid] - 0.5 * tr.w[mid]
        y0 = tr.cy[mid] - 0.5 * tr.h[mid]
        color = palette[idx_t % len(palette)]
        if not is_real and tid in (1, 2):
            desc = "braking" if tid == 1 else "occluded"
        else:
            desc = _format_class(tr.class_id)
        rect = plt.Rectangle((x0, y0), tr.w[mid], tr.h[mid], fill=False, edgecolor=color, lw=2.0,
                             label=f"Track {tid} ({desc})")
        ax.add_patch(rect)
    ax.set_title(f"(a) Binned 320×320 Events\nHot pixels removed: {res.hot_pixels_removed}")
    ax.set_xlabel("x (binned px)")
    ax.set_ylabel("y (binned px, +40 pad)")
    if ranked_tracks:
        ax.legend(loc="lower right", fontsize=7.0)

    # Panel (b): Stage 1 divergence + wakeup duty cycle + Pure SNN vs IRIS-NS timeline
    ax = axes[1]
    t_abs = res.t_s + res.start_sec
    ax.plot(t_abs, res.div_peak, color="#1f77b4", lw=1.8, label="Peak Half-Divergence (s⁻¹)")
    ax.axhline(0.55, color="#2ca02c", ls="--", lw=1.2, label="Tier 1 τ_div = 0.55 s⁻¹")
    ax.fill_between(t_abs, 0.0, res.div_peak, where=res.wakeup, color="#ff7f0e", alpha=0.22,
                    label=f"Wakeup ({res.wakeup_duty_cycle*100:.0f}% duty)")
    y_top = max(float(np.max(res.div_peak)) * 1.62, 1.0)
    # Compact alert timeline strips cleanly below the legend box
    iris_hz_mask = np.array([c == 1 for c in res.iris_pred_codes], dtype=bool)
    bar_mask = np.array([c == 2 for c in res.iris_pred_codes], dtype=bool)
    if np.any(res.snn_alert_trace):
        ax.scatter(t_abs[res.snn_alert_trace], np.full(int(np.sum(res.snn_alert_trace)), y_top * 0.75),
                   s=6, color="#d62728", marker="s", label=f"Pure SNN ({res.snn_hazard_frames}f)")
    if np.any(iris_hz_mask):
        ax.scatter(t_abs[iris_hz_mask], np.full(int(np.sum(iris_hz_mask)), y_top * 0.70),
                   s=6, color="#111827", marker="|", label=f"IRIS-NS Hazard ({res.iris_hazard_frames}f)")
    if np.any(bar_mask):
        ax.scatter(t_abs[bar_mask], np.full(int(np.sum(bar_mask)), y_top * 0.65),
                   s=6, color="#0284c7", marker="|", label=f"Barrier-Safe ({res.barrier_safe_frames}f)")
    ax.set_title(f"(b) Stage 1 Divergence & Alert Timeline\nWFST stalls: {res.wfst_stalls}")
    ax.set_xlabel("Sequence Time (s)")
    ax.set_ylabel("Half-Divergence (s⁻¹)")
    ax.set_ylim(0.0, y_top)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", fontsize=6.6, ncol=2, framealpha=0.92)

    # Panel (c): Track TTC_gt vs Stage 1 TTC_est (or WFST token breakdown when many tracks)
    ax = axes[2]
    if is_real:
        labels = ["Hazard\n(In-Lane)", "Barrier\nSafe", "Doorway\nBenign", "Crossing\nFast", "Idle"]
        idle_f = max(0, len(res.iris_pred_codes) - sum(c != 0 for c in res.iris_pred_codes))
        vals = [
            sum(c == 1 for c in res.iris_pred_codes),
            sum(c == 2 for c in res.iris_pred_codes),
            sum(c == 3 for c in res.iris_pred_codes),
            sum(c == 4 for c in res.iris_pred_codes),
            idle_f,
        ]
        bar_colors = ["#dc2626", "#0284c7", "#16a34a", "#f59e0b", "#94a3b8"]
        bars = ax.bar(labels, vals, color=bar_colors, edgecolor="#1e293b", lw=0.7)
        y_btop = max(max(vals) * 1.25, 10)
        ax.set_ylim(0, y_btop)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() * 0.5, v + y_btop * 0.02, str(v), ha="center", va="bottom", fontsize=8.5)
        mae_note = (
            f"Median track TTC MAE: {np.median(list(res.track_ttc_mae_pct.values())):.1f}%"
            if res.track_ttc_mae_pct else "No active TTC tracks"
        )
        ax.set_title(f"(c) WFST Token Breakdown ({len(res.iris_pred_codes)} frames)\n{mae_note}")
        ax.set_ylabel("Frame count (10 ms stride)")
        ax.grid(True, axis="y", alpha=0.3)
    else:
        colors = {1: "#d62728", 2: "#1f77b4"}
        for tid, tr in seq.tracks.items():
            ok_gt = np.isfinite(tr.ttc_gt_s) & (tr.ttc_gt_s <= 2.5)
            if np.any(ok_gt):
                mae = res.track_ttc_mae_pct.get(tid)
                lbl = f"Track {tid} GT TTC" + (f" (MAE {mae:.1f}%)" if mae is not None else "")
                ax.plot(tr.t_s[ok_gt] + res.start_sec, tr.ttc_gt_s[ok_gt] * 1000.0, ls="--", lw=2.0,
                        color=colors.get(tid, "#555555"), label=lbl)
        ok_est = res.ttc_est_ms != IRIS_TTC_NONE
        if np.any(ok_est):
            ttc_plot = np.where(ok_est, res.ttc_est_ms.astype(np.float64), np.nan)
            ax.plot(t_abs, ttc_plot, color="#ff7f0e", lw=2.0, label="IRIS-NS TTC est.")
        ax.set_title(
            f"(c) Per-Track TTC & Relational Tokens\n"
            f"Hazard: {res.iris_hazard_frames}f | Barrier-Safe: {res.barrier_safe_frames}f | SNN: {res.snn_hazard_frames}f"
        )
        ax.set_xlabel("Sequence Time (s)")
        ax.set_ylabel("Time-to-Collision (ms)")
        ax.set_ylim(0, 2200)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="IRIS-NS Phase 1C DSEC-Detection Evaluation")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dsec-dir", type=Path, help="Path to real DSEC-Detection sequence directory")
    group.add_argument("--synthetic-dsec-format", action="store_true",
                       help="Generate and run a 640x480 DSEC-format street clip (default)")
    parser.add_argument("--start-sec", type=str, default="auto",
                        help="Start offset in seconds, or 'auto' to pick most active traffic window")
    parser.add_argument("--duration-sec", type=float, default=None,
                        help="Window duration in seconds (default: 5.0 real / 0.80 synthetic)")
    parser.add_argument("--max-duration", type=float, default=None,
                        help="Alias for --duration-sec (kept for backward compatibility)")
    parser.add_argument("--out-plot", type=Path, default=None, help="Output PNG path")
    args = parser.parse_args()

    is_real = args.dsec_dir is not None
    dur = args.duration_sec if args.duration_sec is not None else (
        args.max_duration if args.max_duration is not None else (5.0 if is_real else 0.80)
    )
    start_sec: float | None = None if args.start_sec.lower() == "auto" else float(args.start_sec)

    if is_real:
        seq = load_dsec_sequence(args.dsec_dir, start_sec=start_sec, duration_sec=dur)
        res = evaluate_dsec_sequence(seq)
        out_plot = args.out_plot or (REPO_ROOT / "sim" / f"phase1c_real_{seq.name}.png")
        make_dsec_plot(seq, res, out_plot, is_real=True)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            seq_dir = write_synthetic_dsec_sequence(Path(tmp) / "synthetic_zurich_street", duration_s=dur)
            seq = load_dsec_sequence(seq_dir, start_sec=0.0 if start_sec is None else start_sec, duration_sec=dur)
            res = evaluate_dsec_sequence(seq)
            out_plot = args.out_plot or (REPO_ROOT / "sim" / "phase1c_dsec_demo.png")
            make_dsec_plot(seq, res, out_plot, is_real=False)

    print("=== Project IRIS-NS (Charter v2.2) — Phase 1C DSEC Pipeline ===")
    print(f"Sequence             : {res.seq_name}")
    print(f"Window               : [{res.start_sec:.2f} s, {res.end_sec:.2f} s] (ms_to_idx: {res.used_ms_to_idx})")
    print(f"t_offset_us          : {res.t_offset_us} (tracks absolute: {res.tracks_are_absolute})")
    print(f"Ego-motion mode      : {'RANSAC/median fallback (no IMU)' if res.used_ego_fallback else 'Real IMU gyro'}")
    print(f"Events (raw -> kept) : {res.raw_events:,} -> {res.binned_events:,} (hot pixels removed: {res.hot_pixels_removed})")
    print(f"Tier 1 wakeup duty   : {res.wakeup_duty_cycle * 100:.1f}%")
    print(f"WFST syntax stalls   : {res.wfst_stalls}")
    print(f"Pure SNN hazard frm  : {res.snn_hazard_frames} / {res.t_s.size}")
    print(f"IRIS-NS hazard frm   : {res.iris_hazard_frames} / {res.t_s.size}")
    print(f"IRIS-NS barrier-safe : {res.barrier_safe_frames} / {res.t_s.size}")
    print(f"IRIS-NS doorway/cross: {res.doorway_frames} / {res.crossing_frames}")
    if res.track_ttc_mae_pct:
        for tid, mae in sorted(res.track_ttc_mae_pct.items())[:10]:
            print(f"Track {tid:<3} TTC MAE    : {mae:.1f}%")
    print(f"Saved plot           : {out_plot}")
    return 0 if res.wfst_stalls == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
