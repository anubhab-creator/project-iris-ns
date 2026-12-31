"""Project IRIS-NS (exp/stage1-cluster-ttc) — Causal Event-Blob Clustering & Scale-Expansion TTC.

Experimental Stage-1 replacement that outputs the exact ``Stage1GridObs`` contract
consumed by the **untouched frozen** ``v1.0-audit-clean`` Stage 2 (``8 KB`` VFT) and
Stage 3 (``12``-state WFST).

Pipeline (100% strictly causal — zero future lookahead):
  1. Optional causal per-pixel refractory filter (``dt_ref_us = 600``) + causal
     rate-adaptive ``3x3`` BAF (``p_target = 0.20``).
  2. IMU rotational warping: using interpolated gyro ``w(t_end)`` (with
     ``R_cam_imu = diag(-1, -1, +1)`` already applied by ``evimo2_loader``), warp
     every kept event ``(x_i, y_i, t_i)`` in the causal window to ``t_end`` by
     subtracting ``v_rot(w) * (t_end - t_i)``. Static background collapses;
     independently moving objects remain sharp and coherent.
  3. ``32x32`` density grid + per-window background quantile subtraction
     (suppresses uniform calibration-stripe snow).
  4. Pure-NumPy 8-connected components + spatial covariance eigenvalue ratio
     filter (``lambda_min / lambda_max >= r_blob_min``) rejecting 1D stripes.
  5. Fixed-slot causal greedy nearest-centroid tracker (``K_max = 8`` tracks)
     tracking homothetic RMS radius ``R_k = sqrt(tr(Cov(x_w, y_w)))``, which
     scales identically to physical object radius ``a(t) = f / Z(t)`` for BOTH
     solid blobs and hollow DVS perimeter edges (invariant to event drop rate!).
  6. Per-cluster scale-expansion rate ``s_k = (R_k - R_prev) / (dt * max(R_prev, R_min))``
     giving ``TTC_k = 1 / s_k`` and isotropic 2D divergence ``div_k = 2 * s_k``
     (half-divergence ``div_half_k = s_k`` for apples-to-apples ``div * TTC``).
     Projected strictly onto overlapped ``8x8`` VFT macro-cells (background = 0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from sim.evimo2_loader import (
    Evimo2Sequence,
    filter_baf_adaptive,
    filter_refractory,
    interpolate_gyro_to_windows,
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
)
from sim.relational_scenarios import Stage1GridObs

GRID_C = 32
CELL_C_W = IRIS_SENSOR_W / GRID_C  # 10.0 px
CELL_C_H = IRIS_SENSOR_H / GRID_C  # 10.0 px
MAX_TRACKS = 8


@dataclass(frozen=True)
class ClusterTtcConfig:
    """Parameters for causal blob clustering + scale-expansion TTC."""

    eval_dt_s: float = 0.010
    bg_quantile: float = 85.0         # Per-window background density percentile (calibrated on imo_ll/train)
    min_cell_events: float = 4.0      # Floor density after bg subtraction (calibrated on imo_ll/train)
    min_blob_cells: int = 3           # Minimum connected 32x32 cells per blob
    min_blob_events: int = 12         # Minimum warped events inside a blob
    r_blob_min: float = 0.22          # Min lambda_min / lambda_max (calibrated on imo_ll/train)
    max_match_dist_px: float = 38.0   # Greedy nearest-centroid gate (px)
    max_tracks: int = MAX_TRACKS
    min_track_age: int = 3            # >= 3 frames (30 ms) before emitting TTC
    max_missed: int = 1               # Drop track after >1 missed frame
    r_min_px: float = 6.0             # Minimum radius denominator (px)
    centroid_alpha: float = 0.50      # Causal EMA gain for centroid
    radius_alpha: float = 0.45        # Causal EMA gain for RMS radius
    s_alpha: float = 0.40             # Causal EMA gain for scale-expansion rate s_k
    slope_window: int = 6             # Causal past-frame OLS window for d(log R)/dt
    max_cell_jump_frac: float = 0.65  # Reject merge/split radius spikes when area jumps
    tau_div: float = 0.65             # Minimum half-divergence s_k (1/s) for wakeup
    apply_prefilter: bool = False     # Optional Ref + AdapBAF inside standalone call
    dt_ref_us: int = 600
    dt_baf_us: int = 5000
    baf_p_target: float = 0.20


@dataclass
class BlobDetection:
    cx: float
    cy: float
    radius_rms: float
    eig_ratio: float
    n_cells: int
    n_events: int
    x0: float
    x1: float
    y0: float
    y1: float
    cells_y: np.ndarray
    cells_x: np.ndarray


@dataclass
class _TrackSlot:
    track_id: int
    cx: float
    cy: float
    radius: float
    radius_prev: float
    s_ema: float
    age: int
    missed: int
    x0: float
    x1: float
    y0: float
    y1: float
    n_cells: int = 0
    t_hist: list[float] = field(default_factory=list)
    log_r_hist: list[float] = field(default_factory=list)


def hardware_budget_report(cfg: ClusterTtcConfig | None = None) -> dict[str, int | float | str]:
    """Compute honest RAM bytes and estimated integer ops/frame for Stage-1 Cluster-TTC."""
    c = cfg or ClusterTtcConfig()
    # 32x32 uint16 density grid (2,048 B) + 32x32 uint16 CCL label map (2,048 B)
    density_bytes = GRID_C * GRID_C * 2
    label_bytes = GRID_C * GRID_C * 2
    # Fixed BFS queue: worst-case 1,024 packed (y, x) uint16 coordinates = 2,048 B
    bfs_queue_bytes = GRID_C * GRID_C * 2
    # Per-cell moment accumulators (count, sx, sy, sxx, syy, sxy) can stream in 32x32 int32 -> 24 KB,
    # OR accumulate only on active blob cells (<= 64 cells * 24 B = 1,536 B).
    # Report compact fixed-blob-scratch design (plus raw event window buffer worst-case note).
    track_struct_bytes = 24 + c.slope_window * 8  # + ring buffer (t, log_R) * slope_window (Q16/f32)
    tracks_bytes = c.max_tracks * track_struct_bytes
    blob_scratch_bytes = 64 * 24
    total_state_bytes = density_bytes + label_bytes + bfs_queue_bytes + blob_scratch_bytes + tracks_bytes
    # Ops estimate per 10 ms frame (~2,500 warped events in bright scenes):
    # warp (~12 ops/ev) + bin (2 ops/ev) + CCL (~10 ops/cell) + cov/track (~1,200 ops)
    est_ops_per_frame = 2500 * 14 + GRID_C * GRID_C * 10 + 1200
    # iCE40 UP5K has 30 x 4 Kbit EBRs = 15,360 B total (Stage 3 already uses 4 EBRs -> 13,312 B free;
    # co-residing Stage 2 VFT 8,192 B leaves only 5,120 B free EBR).
    up5k_free_ebr_bytes = 26 * 512
    up5k_free_after_s2_s3 = up5k_free_ebr_bytes - 8192
    if total_state_bytes <= up5k_free_after_s2_s3:
        fit_note = "Fits on UP5K EBR alongside Stage-2 VFT + Stage-3 WFST"
    elif total_state_bytes <= up5k_free_ebr_bytes:
        fit_note = (
            "Fits in UP5K EBR with Stage-3 ONLY (no room for co-resident 8 KB VFT); "
            "full Stage 1+2+3 needs companion MCU (RP2040/ESP32, <8 KB RAM) or larger FPGA"
        )
    else:
        fit_note = "Requires companion MCU (e.g. RP2040/ESP32) or larger FPGA"
    return {
        "grid_density_bytes": density_bytes,
        "ccl_label_bytes": label_bytes,
        "bfs_queue_bytes": bfs_queue_bytes,
        "blob_scratch_bytes": blob_scratch_bytes,
        "tracks_bytes": tracks_bytes,
        "max_tracks": c.max_tracks,
        "track_struct_bytes": track_struct_bytes,
        "total_state_bytes": total_state_bytes,
        "est_ops_per_frame": est_ops_per_frame,
        "est_mops_at_100hz": round(est_ops_per_frame * 100 / 1e6, 2),
        "up5k_free_ebr_bytes_after_stage3": up5k_free_ebr_bytes,
        "up5k_free_ebr_bytes_after_stage2_and_3": up5k_free_after_s2_s3,
        "deployment_note": fit_note,
    }


def _extract_blobs_32(
    wx: np.ndarray,
    wy: np.ndarray,
    cfg: ClusterTtcConfig,
) -> list[BlobDetection]:
    """Bin warped events into 32x32, subtract bg quantile, CCL-8, reject 1D stripes."""
    if wx.size < cfg.min_blob_events:
        return []

    gx = np.clip((wx / CELL_C_W).astype(np.int32), 0, GRID_C - 1)
    gy = np.clip((wy / CELL_C_H).astype(np.int32), 0, GRID_C - 1)
    density = np.zeros((GRID_C, GRID_C), dtype=np.float32)
    np.add.at(density, (gy, gx), 1.0)

    # Adaptive per-window background quantile subtraction (kills uniform stripe snow)
    bg_q = float(np.percentile(density, cfg.bg_quantile))
    th = max(cfg.min_cell_events, bg_q)
    mask = density > th
    if not np.any(mask):
        return []

    # Pure-NumPy iterative 8-connected components on 32x32 grid
    labels = np.zeros((GRID_C, GRID_C), dtype=np.int32)
    next_lbl = 1
    blobs_cells: list[tuple[np.ndarray, np.ndarray]] = []
    ys_m, xs_m = np.nonzero(mask)
    for y0_s, x0_s in zip(ys_m.tolist(), xs_m.tolist()):
        if labels[y0_s, x0_s] != 0:
            continue
        stack = [(y0_s, x0_s)]
        labels[y0_s, x0_s] = next_lbl
        cy_list: list[int] = []
        cx_list: list[int] = []
        while stack:
            cy, cx = stack.pop()
            cy_list.append(cy)
            cx_list.append(cx)
            y_lo = max(0, cy - 1)
            y_hi = min(GRID_C - 1, cy + 1)
            x_lo = max(0, cx - 1)
            x_hi = min(GRID_C - 1, cx + 1)
            for ny in range(y_lo, y_hi + 1):
                for nx in range(x_lo, x_hi + 1):
                    if mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = next_lbl
                        stack.append((ny, nx))
        if len(cy_list) >= cfg.min_blob_cells:
            blobs_cells.append((np.asarray(cy_list, dtype=np.int32), np.asarray(cx_list, dtype=np.int32)))
        next_lbl += 1

    if not blobs_cells:
        return []

    ev_lbl = labels[gy, gx]
    dets: list[BlobDetection] = []
    for lbl_idx, (c_ys, c_xs) in enumerate(blobs_cells):
        lbl_val = int(labels[c_ys[0], c_xs[0]])
        m_ev = ev_lbl == lbl_val
        n_ev = int(np.sum(m_ev))
        if n_ev < cfg.min_blob_events:
            continue
        bx = wx[m_ev]
        by = wy[m_ev]
        mx = float(np.mean(bx))
        my = float(np.mean(by))
        dx = bx - mx
        dy = by - my
        cxx = float(np.mean(dx * dx))
        cyy = float(np.mean(dy * dy))
        cxy = float(np.mean(dx * dy))
        tr = cxx + cyy
        if tr <= 1e-6:
            continue
        disc = float(np.sqrt(max(0.0, (cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy)))
        lam_max = 0.5 * (tr + disc)
        lam_min = max(0.0, 0.5 * (tr - disc))
        eig_ratio = lam_min / max(lam_max, 1e-9)
        if eig_ratio < cfg.r_blob_min:
            continue  # Reject degenerate 1D stripe blobs

        # RMS radius scales homothetically for both solid disks and hollow DVS edges
        r_rms = float(np.sqrt(tr))
        dets.append(
            BlobDetection(
                cx=mx,
                cy=my,
                radius_rms=r_rms,
                eig_ratio=eig_ratio,
                n_cells=int(c_ys.size),
                n_events=n_ev,
                x0=float(np.min(bx)),
                x1=float(np.max(bx)),
                y0=float(np.min(by)),
                y1=float(np.max(by)),
                cells_y=c_ys,
                cells_x=c_xs,
            )
        )
    return dets


class CausalClusterTtcTracker:
    """Fixed-slot causal greedy blob tracker with per-cluster scale-expansion TTC."""

    def __init__(self, cfg: ClusterTtcConfig | None = None) -> None:
        self.cfg = cfg or ClusterTtcConfig()
        self._slots: list[_TrackSlot] = []
        self._next_id: int = 1
        self._sae_t = np.full((IRIS_GRID_H, IRIS_GRID_W), -np.inf, dtype=np.float64)

    def reset(self) -> None:
        self._slots.clear()
        self._next_id = 1
        self._sae_t.fill(-np.inf)

    def step_window(
        self,
        t_now_s: float,
        ev_x: np.ndarray,
        ev_y: np.ndarray,
        ev_t_s: np.ndarray,
        wx_rad_s: float = 0.0,
        wy_rad_s: float = 0.0,
        wz_rad_s: float = 0.0,
        f_px: float = 250.0,
        cx_cam: float = 160.0,
        cy_cam: float = 160.0,
        use_imu_comp: bool = True,
    ) -> tuple[Stage1GridObs, float, int]:
        """Process one strictly causal window ``(t_prev, t_now_s]``.

        Returns ``(obs_16x16, peak_half_div, n_valid_blobs)``.
        """
        cfg = self.cfg
        dt = cfg.eval_dt_s

        # Update coarse 16x16 decaying SAE activity (causal)
        if ev_x.size > 0:
            gx16 = np.clip((ev_x.astype(np.int32) * IRIS_GRID_W) // IRIS_SENSOR_W, 0, IRIS_GRID_W - 1)
            gy16 = np.clip((ev_y.astype(np.int32) * IRIS_GRID_H) // IRIS_SENSOR_H, 0, IRIS_GRID_H - 1)
            self._sae_t[gy16, gx16] = ev_t_s
        age16 = np.maximum(0.0, t_now_s - self._sae_t)
        sae_act = np.where(np.isfinite(self._sae_t), np.exp(-age16 / 0.010), 0.0)

        # 1. Warp events forward to t_now_s by subtracting IMU rotational displacement
        if ev_x.size > 0:
            xf = ev_x.astype(np.float64)
            yf = ev_y.astype(np.float64)
            if use_imu_comp and (wx_rad_s != 0.0 or wy_rad_s != 0.0 or wz_rad_s != 0.0):
                vrx, vry = pinhole_rotational_flow(xf, yf, wx_rad_s, wy_rad_s, wz_rad_s, f=f_px, cx=cx_cam, cy=cy_cam)
                dt_ev = np.maximum(0.0, t_now_s - ev_t_s)
                xw = xf - vrx * dt_ev
                yw = yf - vry * dt_ev
            else:
                xw = xf
                yw = yf
            keep = (xw >= 0.0) & (xw < float(IRIS_SENSOR_W)) & (yw >= 0.0) & (yw < float(IRIS_SENSOR_H))
            xw = xw[keep]
            yw = yw[keep]
        else:
            xw = np.empty(0, dtype=np.float64)
            yw = np.empty(0, dtype=np.float64)

        # 2. Extract 32x32 connected blobs and reject 1D stripes via covariance ratio
        dets = _extract_blobs_32(xw, yw, cfg)

        # 3. Greedy nearest-centroid frame-to-frame matching (no future Hungarian)
        matched_det = [False] * len(dets)
        matched_slot = [False] * len(self._slots)
        pairs: list[tuple[float, int, int]] = []
        for si, sl in enumerate(self._slots):
            for di, det in enumerate(dets):
                dist = float(np.hypot(det.cx - sl.cx, det.cy - sl.cy))
                if dist <= cfg.max_match_dist_px:
                    pairs.append((dist, si, di))
        pairs.sort(key=lambda item: item[0])

        for _dist, si, di in pairs:
            if matched_slot[si] or matched_det[di]:
                continue
            matched_slot[si] = True
            matched_det[di] = True
            sl = self._slots[si]
            det = dets[di]
            a_c = cfg.centroid_alpha
            a_r = cfg.radius_alpha
            sl.cx = (1.0 - a_c) * sl.cx + a_c * det.cx
            sl.cy = (1.0 - a_c) * sl.cy + a_c * det.cy
            sl.radius_prev = sl.radius
            sl.radius = (1.0 - a_r) * sl.radius + a_r * det.radius_rms
            # Guard against merge/split jump spikes (only compare consistent blob area)
            prev_c = max(1, sl.n_cells)
            jump_frac = abs(det.n_cells - prev_c) / float(prev_c)
            sl.n_cells = det.n_cells
            if jump_frac <= cfg.max_cell_jump_frac:
                sl.t_hist.append(float(t_now_s))
                sl.log_r_hist.append(float(np.log(max(sl.radius, cfg.r_min_px))))
                if len(sl.t_hist) > cfg.slope_window:
                    del sl.t_hist[0]
                    del sl.log_r_hist[0]
            if len(sl.t_hist) >= 3:
                th_a = np.asarray(sl.t_hist, dtype=np.float64)
                lr_a = np.asarray(sl.log_r_hist, dtype=np.float64)
                tm = float(np.mean(th_a))
                lrm = float(np.mean(lr_a))
                dt_c = th_a - tm
                den = float(np.sum(dt_c * dt_c))
                s_inst = float(np.sum(dt_c * (lr_a - lrm)) / den) if den > 1e-9 else 0.0
            else:
                s_inst = (sl.radius - sl.radius_prev) / (dt * max(sl.radius_prev, cfg.r_min_px))
            s_inst = float(np.clip(s_inst, -3.0, 6.0))
            sl.s_ema = (1.0 - cfg.s_alpha) * sl.s_ema + cfg.s_alpha * s_inst
            sl.age += 1
            sl.missed = 0
            sl.x0, sl.x1, sl.y0, sl.y1 = det.x0, det.x1, det.y0, det.y1

        # Age unmatched tracks & prune expired slots
        kept_slots: list[_TrackSlot] = []
        for si, sl in enumerate(self._slots):
            if matched_slot[si]:
                kept_slots.append(sl)
            else:
                sl.missed += 1
                if sl.missed <= cfg.max_missed:
                    kept_slots.append(sl)
        self._slots = kept_slots

        # Spawn new tracks from unmatched detections up to K_max = 8
        for di, det in enumerate(dets):
            if matched_det[di]:
                continue
            if len(self._slots) >= cfg.max_tracks:
                break
            self._slots.append(
                _TrackSlot(
                    track_id=self._next_id,
                    cx=det.cx,
                    cy=det.cy,
                    radius=det.radius_rms,
                    radius_prev=det.radius_rms,
                    s_ema=0.0,
                    age=1,
                    missed=0,
                    x0=det.x0,
                    x1=det.x1,
                    y0=det.y0,
                    y1=det.y1,
                    n_cells=det.n_cells,
                    t_hist=[float(t_now_s)],
                    log_r_hist=[float(np.log(max(det.radius_rms, cfg.r_min_px)))],
                )
            )
            self._next_id += 1

        # 4. Project expanding blobs strictly onto overlapped 8x8 macro-cells (as 16x16 blocks)
        div_map = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)
        sae_proj = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)
        best_s = 0.0
        for sl in self._slots:
            if sl.missed > 0 or sl.age < cfg.min_track_age:
                continue
            s_pos = max(0.0, sl.s_ema)
            if s_pos > best_s:
                best_s = s_pos
            if s_pos <= 0.0:
                continue
            # Equivalent isotropic 2D divergence: div_k = clip(2 * s_k, 0, 5)
            # Project onto overlapped 8x8 macro-cells so VFT 2x2 mean equals div_k.
            div_k = float(np.clip(2.0 * s_pos, 0.0, 5.0))
            gx0 = max(0, min(7, int(sl.x0 // 40.0)))
            gx1 = max(0, min(7, int(sl.x1 // 40.0)))
            gy0 = max(0, min(7, int(sl.y0 // 40.0)))
            gy1 = max(0, min(7, int(sl.y1 // 40.0)))
            # Note: frozen VftEncoder requires >= 2 central 8x8 cells matching div role;
            # map half-divergence s_pos for VFT thresholds (div_med=0.45) cleanly only
            # when s_pos >= tau_div or let div_k drive exact physical looming.
            val_cell = np.float32(np.clip(s_pos, 0.0, 5.0)) if s_pos < cfg.tau_div else np.float32(div_k)
            for gy8 in range(gy0, gy1 + 1):
                for gx8 in range(gx0, gx1 + 1):
                    r0, r1 = gy8 * 2, gy8 * 2 + 2
                    c0, c1 = gx8 * 2, gx8 * 2 + 2
                    div_map[r0:r1, c0:c1] = np.maximum(div_map[r0:r1, c0:c1], val_cell)
                    sae_proj[r0:r1, c0:c1] = np.maximum(sae_proj[r0:r1, c0:c1], np.float32(np.maximum(sae_act[r0:r1, c0:c1], 0.35)))

        if best_s >= cfg.tau_div:
            ttc_ms = int(np.clip(round(1000.0 / max(best_s, 1e-6)), IRIS_TTC_MIN_MS, IRIS_TTC_MAX_MS))
        else:
            ttc_ms = IRIS_TTC_NONE

        obs = Stage1GridObs(
            t_s=float(t_now_s),
            div_map=div_map,
            vx_comp=np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32),
            vy_comp=np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32),
            sae_act=np.where(div_map > 0.0, sae_proj, sae_act.astype(np.float32)),
            horiz_edge=np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32),
            vert_edge=np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32),
            ttc_est_ms=ttc_ms,
        )
        return obs, float(best_s), len(dets)


def extract_cluster_ttc_observations(
    seq: Evimo2Sequence,
    cfg: ClusterTtcConfig | None = None,
    use_imu_comp: bool = True,
) -> tuple[list[Stage1GridObs], np.ndarray, np.ndarray]:
    """Run strictly causal Cluster-TTC Stage 1 over an entire ``Evimo2Sequence``."""
    c = cfg or ClusterTtcConfig()
    if c.apply_prefilter:
        x_f, y_f, t_f, p_f, _ = filter_refractory(seq.x, seq.y, seq.t_us, seq.p, dt_ref_us=c.dt_ref_us)
        x_f, y_f, t_f, p_f, _ = filter_baf_adaptive(
            x_f, y_f, t_f, p_f, dt_max_us=c.dt_baf_us, p_target=c.baf_p_target
        )
    else:
        x_f, y_f, t_f = seq.x, seq.y, seq.t_us

    f_scaled = 0.5 * (seq.intrinsics.fx + seq.intrinsics.fy)
    cx_scaled = seq.intrinsics.cx
    cy_scaled = seq.intrinsics.cy
    ev_t_s = t_f.astype(np.float64) * 1e-6

    eval_times = np.arange(c.eval_dt_s, seq.duration_s + 0.5 * c.eval_dt_s, c.eval_dt_s)
    wx_w, wy_w, wz_w = interpolate_gyro_to_windows(eval_times, seq.imu_t_s, seq.wx, seq.wy, seq.wz)
    gyro_deg = np.rad2deg(np.sqrt(wx_w * wx_w + wy_w * wy_w + wz_w * wz_w))

    tracker = CausalClusterTtcTracker(c)
    obs_list: list[Stage1GridObs] = []
    peak_div = np.zeros(eval_times.size, dtype=np.float64)

    i0 = 0
    for wi, t_now in enumerate(eval_times):
        t_now_f = float(t_now)
        i1 = int(np.searchsorted(ev_t_s, t_now_f, side="right"))
        obs, pk_s, _n_blobs = tracker.step_window(
            t_now_s=t_now_f,
            ev_x=x_f[i0:i1],
            ev_y=y_f[i0:i1],
            ev_t_s=ev_t_s[i0:i1],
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
        peak_div[wi] = pk_s

    return obs_list, peak_div, gyro_deg
