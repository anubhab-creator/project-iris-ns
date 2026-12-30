"""Project IRIS-NS — Tier 1 IMU-Compensated Optical-Flow Divergence & TTC Estimator.

Implements the Phase 0 Tier 1 neuromorphic pre-filter (100% blind to ground truth):
1. Coarse ``16x16`` spatial grid of exponential decaying Surface of Active Events
   (SAE, ``tau = 10 ms``).
2. Local raw optical flow ``v_raw(gx, gy)`` estimated directly from incoming
   asynchronous events via longer-baseline SAE timestamp trails with per-cell
   median aggregation (rejects cross-feature outliers and 20% event drop).
3. IMU rotational-flow subtraction using the pinhole camera rotation Jacobian:
   ``v_comp = v_raw - v_rot``.
4. Local 2D radial divergence ``div(v_comp) = dv_x/dx + dv_y/dy`` across the
   ``16x16`` grid (for 2D isotropic expansion ``v = r / TTC``, total divergence
   is ``2 / TTC``, so half-divergence ``0.5 * div = 1 / TTC``).
5. Peak smoothed divergence compared against ``tau_div`` to trigger Tier 2 wakeup,
   with segmentation-free TTC clamped to ``[50 ms, 5000 ms]``.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.event_gen import FOCAL_LENGTH_PX, EventStream, pinhole_rotational_flow
from sim.iris_types import (
    IRIS_GRID_H,
    IRIS_GRID_W,
    IRIS_SENSOR_H,
    IRIS_SENSOR_W,
    IRIS_TTC_MAX_MS,
    IRIS_TTC_MIN_MS,
    IRIS_TTC_NONE,
    PredicateId,
    SceneToken,
)

CELL_W = IRIS_SENSOR_W / IRIS_GRID_W  # 20.0 px
CELL_H = IRIS_SENSOR_H / IRIS_GRID_H  # 20.0 px


@dataclass
class Tier1Config:
    """Configuration for the Tier 1 SAE divergence & looming detector."""

    tau_sae_s: float = 0.010       # Exponential SAE decay constant (10 ms)
    eval_dt_s: float = 0.010       # Diagnostic evaluation stride (10 ms)
    tau_div: float = 1.25          # Wakeup threshold on smoothed half-divergence (1/s)
    smooth_alpha: float = 0.45     # EMA smoothing coefficient for peak divergence
    flow_alpha: float = 0.85       # Fast velocity EMA avoids double-EMA lag on 1/TTC ramp
    flow_pool_k: int = 12          # Top-k coherent hazard cells for divergence core mean
    flow_sub_windows: int = 2      # Split 10 ms stride into 2x5 ms causal SAE sub-windows
    focal_length_px: float = FOCAL_LENGTH_PX
    # Opt-in robust divergence pooling (default "topk_mean" preserves v1.0 bit-exact behavior)
    div_agg_mode: str = "topk_mean"  # {"topk_mean", "quantile", "median", "trimmed_mean"}
    div_quantile: float = 0.75


def aggregate_divergence_peak(
    div_vals: np.ndarray,
    mode: str = "topk_mean",
    k_pool: int = 6,
    quantile: float = 0.75,
) -> float:
    """Aggregate positive divergence cells into a scalar peak estimate (1/s).

    Modes:
      - ``"topk_mean"`` (v1.0 default): mean of top-``k_pool`` cells.
      - ``"quantile"``: spatial quantile (robust to single-cell low-light outliers).
      - ``"median"``: 50th percentile of positive active cells.
      - ``"trimmed_mean"``: mean after discarding top 20% and bottom 20% outliers.
    """
    vals = np.asarray(div_vals, dtype=np.float64)
    if vals.size == 0:
        return 0.0
    if mode == "topk_mean":
        k_top = min(max(1, k_pool), vals.size)
        return float(np.mean(np.partition(vals, -k_top)[-k_top:]))
    if mode == "median":
        return float(np.median(vals))
    if mode == "quantile":
        q = float(np.clip(quantile, 0.0, 1.0))
        return float(np.quantile(vals, q))
    if mode == "trimmed_mean":
        if vals.size < 5:
            return float(np.median(vals))
        s = np.sort(vals)
        trim = max(1, int(round(0.20 * s.size)))
        core = s[trim : s.size - trim]
        return float(np.mean(core)) if core.size > 0 else float(np.median(s))
    raise ValueError(f"Unknown div_agg_mode: {mode!r}")


@dataclass
class Tier1Result:
    """Time-series outputs produced by running Tier 1 on an EventStream."""

    t_s: np.ndarray                # [K] window timestamps in seconds
    div_raw_peak: np.ndarray       # [K] peak smoothed raw half-divergence (1/s)
    div_comp_peak: np.ndarray      # [K] peak smoothed IMU-compensated half-divergence (1/s)
    wakeup: np.ndarray             # [K] bool Tier 2 wakeup signal
    ttc_est_ms: np.ndarray         # [K] estimated TTC in ms (IRIS_TTC_NONE if inactive)
    gt_ttc_ms: np.ndarray          # [K] ground-truth TTC in ms (np.inf if non-colliding)
    tokens: list[SceneToken]       # Emitted 8-byte scene tokens on wakeup windows
    false_wakeup_rate: float       # Fraction of non-looming windows triggering wakeup
    rejection_rate: float          # 1 - false_wakeup_rate
    ttc_mae_pct: float | None      # MAE (%) vs GT in [0.3 s, 1.2 s] window (None if no GT)


def _cell_centers() -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(IRIS_GRID_W, dtype=np.float64) + 0.5) * CELL_W
    ys = (np.arange(IRIS_GRID_H, dtype=np.float64) + 0.5) * CELL_H
    return np.meshgrid(xs, ys)


def _smooth_grid_3x3(
    field: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Hardware-friendly 3x3 weighted smoothing [1 2 1; 2 4 2; 1 2 1] on active cells."""
    k = np.array([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float64)
    val = np.where(active_mask, field, 0.0)
    wt = active_mask.astype(np.float64)
    num = np.zeros_like(val)
    den = np.zeros_like(wt)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = k[dy + 1, dx + 1]
            src_y = slice(max(0, dy), IRIS_GRID_H + min(0, dy))
            dst_y = slice(max(0, -dy), IRIS_GRID_H + min(0, -dy))
            src_x = slice(max(0, dx), IRIS_GRID_W + min(0, dx))
            dst_x = slice(max(0, -dx), IRIS_GRID_W + min(0, -dx))
            num[dst_y, dst_x] += w * val[src_y, src_x]
            den[dst_y, dst_x] += w * wt[src_y, src_x]
    return np.where(den > 0.0, num / np.maximum(den, 1e-12), 0.0)


def _median_grid_3x3(
    field: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Hardware-friendly 3x3 spatial median filter on active cells.

    Preserves linear velocity ramps (``v_loom = r / TTC``) with zero slope
    attenuation while completely rejecting isolated crossing-feature outliers.
    """
    # Vectorized 3x3 spatial median over active cells using a [9, H, W] stack
    pad_f = np.pad(np.where(active_mask, field, np.nan), 1, mode="constant", constant_values=np.nan)
    h, w = field.shape
    stack = np.empty((9, h, w), dtype=np.float64)
    idx = 0
    for dy in range(3):
        for dx in range(3):
            stack[idx] = pad_f[dy : dy + h, dx : dx + w]
            idx += 1
    out = np.zeros_like(field, dtype=np.float64)
    if np.any(active_mask):
        out[active_mask] = np.nanmedian(stack[:, active_mask], axis=0)
    return out


def _compute_radial_divergence(
    vx: np.ndarray,
    vy: np.ndarray,
    active_mask: np.ndarray,
) -> np.ndarray:
    """Compute half-divergence ``0.5 * (dv_x/dx + dv_y/dy)`` (1/s) on 16x16 grid.

    For 2D isotropic radial expansion ``v = r / TTC``, total divergence is
    ``dv_x/dx + dv_y/dy = 2 / TTC``, so half-divergence equals ``1 / TTC``.
    """
    dvx_dx = np.zeros_like(vx)
    dvy_dy = np.zeros_like(vy)
    dvx_dx[:, 1:-1] = (vx[:, 2:] - vx[:, :-2]) / (2.0 * CELL_W)
    dvy_dy[1:-1, :] = (vy[2:, :] - vy[:-2, :]) / (2.0 * CELL_H)
    div_half = 0.5 * (dvx_dx + dvy_dy)

    interior = np.zeros_like(active_mask, dtype=bool)
    interior[1:-1, 1:-1] = (
        active_mask[1:-1, 1:-1]
        & active_mask[1:-1, 2:]
        & active_mask[1:-1, :-2]
        & active_mask[2:, 1:-1]
        & active_mask[:-2, 1:-1]
    )
    return np.where(interior, div_half, 0.0)


def estimate_bilateral_foe_bg(
    vx_comp: np.ndarray,
    div_half: np.ndarray,
    active_mask: np.ndarray,
    v_ego_min_px_s: float = 15.0,
    min_border_cells: int = 3,
    min_border_div: float = 0.25,
    quantile: float = 0.90,
) -> float:
    """Estimate background Focus-of-Expansion (FOE) half-divergence from forward ego-translation.

    Inspects the left outer border (``cols 0..2, rows 2..13``) and right outer
    border (``cols 13..15, rows 2..13``) of the ``16x16`` compensated flow grid.
    Returns ``0.0`` unless BOTH borders simultaneously exhibit coherent outward
    radial velocity (``median(vx_left) < -v_ego_min`` and
    ``median(vx_right) > +v_ego_min``) AND positive peripheral half-divergence,
    preventing attenuation of stationary/rotating cameras or single-sided hazards.
    """
    left_m = active_mask[2:14, 0:3]
    right_m = active_mask[2:14, 13:16]
    if int(np.sum(left_m)) < min_border_cells or int(np.sum(right_m)) < min_border_cells:
        return 0.0

    vx_left_med = float(np.median(vx_comp[2:14, 0:3][left_m]))
    vx_right_med = float(np.median(vx_comp[2:14, 13:16][right_m]))
    if vx_left_med >= -v_ego_min_px_s or vx_right_med <= v_ego_min_px_s:
        return 0.0

    left_d = div_half[2:14, 0:3][left_m]
    right_d = div_half[2:14, 13:16][right_m]
    left_pos = left_d[left_d > 0.0]
    right_pos = right_d[right_d > 0.0]
    if left_pos.size == 0 or right_pos.size == 0:
        return 0.0

    q_left = float(np.quantile(left_pos, quantile))
    q_right = float(np.quantile(right_pos, quantile))
    if q_left < min_border_div or q_right < min_border_div:
        return 0.0

    # Pool positive left, right, and bottom road-plane border cells (rows 13..15)
    bot_m = active_mask[13:16, :]
    bot_pos = div_half[13:16, :][bot_m]
    bot_pos = bot_pos[bot_pos > 0.0]
    if bot_pos.size > 0:
        pool = np.concatenate([left_pos, right_pos, bot_pos])
    else:
        pool = np.concatenate([left_pos, right_pos])
    return float(np.quantile(pool, quantile))


def _estimate_local_flow_from_sae(
    ev_x: np.ndarray,
    ev_y: np.ndarray,
    ev_t_s: np.ndarray,
    ev_p: np.ndarray,
    t_sae_pos: np.ndarray,
    t_sae_neg: np.ndarray,
    grid_vx_samples: list[list[list[float]]],
    grid_vy_samples: list[list[list[float]]],
    tau_sae_s: float,
) -> None:
    """Estimate macro-cell raw optical flow vectors strictly from event trails.

    Maintains separate ON/OFF polarity SAE timestamp buffers (standard in DVS
    cameras) and fits a local linear trail model ``x(t) = x0 + vx*t, y(t) = y0 + vy*t``
    over fresh pixels inside an ``r = 4`` neighborhood with age ``<= tau_sae_s``.
    Linear regression over the trail is unbiased under 20% random event drop and
    avoids single-pixel quantization noise.
    """
    h, w = IRIS_SENSOR_H, IRIS_SENSOR_W
    r = 4
    max_dt = tau_sae_s
    max_speed_sq = 1800.0 * 1800.0
    n_ev = ev_t_s.size
    if n_ev == 0:
        return

    # First stamp incoming events into polarity-separated SAE buffers
    pos_m = ev_p > 0
    neg_m = ~pos_m
    if np.any(pos_m):
        t_sae_pos[ev_y[pos_m], ev_x[pos_m]] = ev_t_s[pos_m]
    if np.any(neg_m):
        t_sae_neg[ev_y[neg_m], ev_x[neg_m]] = ev_t_s[neg_m]

    # Vectorized r=4 neighborhood linear trail regression at each event position.
    # ~30x faster than nested Python patch loops while keeping exact math
    # (shifted dt = t_nb - t_cur avoids float64 cancellation).
    ev_x_i = ev_x.astype(np.int32)
    ev_y_i = ev_y.astype(np.int32)
    ev_t_f = ev_t_s.astype(np.float64)

    for is_pos, sae in ((True, t_sae_pos), (False, t_sae_neg)):
        m_pol = pos_m if is_pos else neg_m
        if not np.any(m_pol):
            continue
        # Pad SAE once with -inf so r=4 offsets never need per-event bounds checks
        pad = np.pad(sae, r, mode="constant", constant_values=-np.inf)
        xs = ev_x_i[m_pol]
        ys = ev_y_i[m_pol]
        ts = ev_t_f[m_pol]
        # Keep only the most recent event per pixel in this window (matches SAE semantics)
        # Note: all events at (x, y) share the window-end SAE patch; evaluate directly.
        n_p = ts.size
        cnt = np.zeros(n_p, dtype=np.float64)
        st = np.zeros(n_p, dtype=np.float64)
        sx = np.zeros(n_p, dtype=np.float64)
        sy = np.zeros(n_p, dtype=np.float64)
        stt = np.zeros(n_p, dtype=np.float64)
        sxt = np.zeros(n_p, dtype=np.float64)
        syt = np.zeros(n_p, dtype=np.float64)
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
                cnt += ok_f
                st += dt_v
                if dx != 0:
                    sx += ok_f * float(dx)
                    sxt += dt_v * float(dx)
                if dy != 0:
                    sy += ok_f * dy_f
                    syt += dt_v * dy_f
                stt += dt_v * dt_v

        inv_n = 1.0 / np.maximum(cnt, 1.0)
        denom = stt - st * st * inv_n
        good = (cnt >= 3.0) & (denom > 1e-7)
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
        vx_ok = vx[ok_sp].tolist()
        vy_ok = vy[ok_sp].tolist()
        gx_l = gx_ok.tolist()
        gy_l = gy_ok.tolist()
        for k in range(len(vx_ok)):
            grid_vx_samples[gy_l[k]][gx_l[k]].append(vx_ok[k])
            grid_vy_samples[gy_l[k]][gx_l[k]].append(vy_ok[k])


def run_tier1_pipeline(
    stream: EventStream,
    cfg: Tier1Config | None = None,
) -> Tier1Result:
    """Process an asynchronous event stream through the blind Tier 1 estimator."""
    if cfg is None:
        cfg = Tier1Config()

    cx_grid, cy_grid = _cell_centers()

    # 16x16 coarse decaying SAE surface (tau = 10 ms)
    sae_grid_t = np.full((IRIS_GRID_H, IRIS_GRID_W), -np.inf, dtype=np.float64)
    # Fine ON/OFF polarity pixel SAE buffers for local event-trail flow estimation
    t_sae_pos = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)
    t_sae_neg = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)

    # Pooled velocity registers on the 16x16 grid (updated strictly by events)
    v_raw_x = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    v_raw_y = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    flow_init = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=bool)

    eval_times = np.arange(cfg.eval_dt_s, stream.duration_s + 0.5 * cfg.eval_dt_s, cfg.eval_dt_s)
    k = eval_times.size

    div_raw_peak = np.zeros(k, dtype=np.float64)
    div_comp_peak = np.zeros(k, dtype=np.float64)
    wakeup = np.zeros(k, dtype=bool)
    ttc_est_ms = np.full(k, IRIS_TTC_NONE, dtype=np.int32)
    gt_ttc_ms = np.interp(eval_times, stream.imu_t_s, stream.gt_ttc_s) * 1000.0
    tokens: list[SceneToken] = []

    ev_t_all = stream.t_us.astype(np.float64) * 1e-6
    ev_gx_all = np.minimum((stream.x.astype(np.int32) * IRIS_GRID_W) // IRIS_SENSOR_W, IRIS_GRID_W - 1)
    ev_gy_all = np.minimum((stream.y.astype(np.int32) * IRIS_GRID_H) // IRIS_SENSOR_H, IRIS_GRID_H - 1)

    n_ev = ev_t_all.size
    ev_idx = 0
    raw_ema = 0.0
    comp_ema = 0.0
    flow_alpha = cfg.flow_alpha
    n_sub = max(1, cfg.flow_sub_windows)
    k_pool = max(4, cfg.flow_pool_k)

    for i, t_now in enumerate(eval_times):
        t_start = ev_idx
        while ev_idx < n_ev and ev_t_all[ev_idx] <= t_now:
            sae_grid_t[ev_gy_all[ev_idx], ev_gx_all[ev_idx]] = ev_t_all[ev_idx]
            ev_idx += 1

        # Estimate local raw optical flow v_raw strictly from event stream & SAE
        # Split into causal sub-windows so later events don't overwrite earlier trails
        grid_vx_samples: list[list[list[float]]] = [
            [[] for _ in range(IRIS_GRID_W)] for _ in range(IRIS_GRID_H)
        ]
        grid_vy_samples: list[list[list[float]]] = [
            [[] for _ in range(IRIS_GRID_W)] for _ in range(IRIS_GRID_H)
        ]
        if ev_idx > t_start:
            edges = np.linspace(t_start, ev_idx, n_sub + 1, dtype=np.int64)
            for s_i in range(n_sub):
                a_i = int(edges[s_i])
                b_i = int(edges[s_i + 1])
                if b_i > a_i:
                    _estimate_local_flow_from_sae(
                        stream.x[a_i:b_i],
                        stream.y[a_i:b_i],
                        ev_t_all[a_i:b_i],
                        stream.p[a_i:b_i],
                        t_sae_pos,
                        t_sae_neg,
                        grid_vx_samples,
                        grid_vy_samples,
                        cfg.tau_sae_s,
                    )

        # Robust per-cell median velocity update (rejects cross-feature jumps)
        for gy in range(IRIS_GRID_H):
            for gx in range(IRIS_GRID_W):
                xs_s = grid_vx_samples[gy][gx]
                n_s = len(xs_s)
                if n_s >= 2:
                    xs_s.sort()
                    ys_s = grid_vy_samples[gy][gx]
                    ys_s.sort()
                    mid = n_s >> 1
                    mx = 0.5 * (xs_s[mid - 1] + xs_s[mid]) if (n_s & 1) == 0 else xs_s[mid]
                    my = 0.5 * (ys_s[mid - 1] + ys_s[mid]) if (n_s & 1) == 0 else ys_s[mid]
                    if not flow_init[gy, gx]:
                        v_raw_x[gy, gx] = mx
                        v_raw_y[gy, gx] = my
                        flow_init[gy, gx] = True
                    else:
                        v_raw_x[gy, gx] = (1.0 - flow_alpha) * v_raw_x[gy, gx] + flow_alpha * mx
                        v_raw_y[gy, gx] = (1.0 - flow_alpha) * v_raw_y[gy, gx] + flow_alpha * my

        # Exponential decaying 16x16 SAE activity mask (tau = 10 ms)
        age = np.maximum(0.0, t_now - sae_grid_t)
        sae_act = np.where(np.isfinite(sae_grid_t), np.exp(-age / cfg.tau_sae_s), 0.0)
        active_mask = flow_init & (sae_act > 0.10)

        # Compute IMU-predicted rotational flow v_rot using pinhole rotation Jacobian
        wx_i = float(np.interp(t_now, stream.imu_t_s, stream.wx))
        wy_i = float(np.interp(t_now, stream.imu_t_s, stream.wy))
        wz_i = float(np.interp(t_now, stream.imu_t_s, stream.wz))
        vx_rot, vy_rot = pinhole_rotational_flow(
            cx_grid, cy_grid, wx_i, wy_i, wz_i, f=cfg.focal_length_px
        )

        # Subtract rotational flow: v_comp = v_raw - v_rot
        # Apply a 3x3 spatial median filter to reject isolated crossing-feature
        # outliers while preserving linear radial looming ramps exactly.
        vx_comp = _median_grid_3x3(v_raw_x - vx_rot, active_mask)
        vy_comp = _median_grid_3x3(v_raw_y - vy_rot, active_mask)
        vx_raw_m = _median_grid_3x3(v_raw_x, active_mask)
        vy_raw_m = _median_grid_3x3(v_raw_y, active_mask)

        # Divergence across 16x16 grid (raw vs. IMU-compensated).
        # The 3x3 median filter on velocity already rejects isolated outliers
        # without attenuating the radial expansion slope; take the top-8 core
        # cells directly without extra spatial blurring across object borders.
        div_raw_map = _compute_radial_divergence(vx_raw_m, vy_raw_m, active_mask)
        div_comp_map = _compute_radial_divergence(vx_comp, vy_comp, active_mask)

        raw_vals = div_raw_map[active_mask]
        comp_vals = div_comp_map[active_mask]
        if t_now >= 0.025 and raw_vals.size >= k_pool:
            # Top-k cell mean (default v1.0) or opt-in robust quantile/median pooling
            if cfg.div_agg_mode == "topk_mean":
                k_top = min(k_pool, raw_vals.size)
                raw_inst = float(np.mean(np.partition(raw_vals, -k_top)[-k_top:]))
                comp_inst = float(np.mean(np.partition(comp_vals, -k_top)[-k_top:]))
            else:
                raw_inst = aggregate_divergence_peak(
                    raw_vals, mode=cfg.div_agg_mode, k_pool=k_pool, quantile=cfg.div_quantile
                )
                comp_inst = aggregate_divergence_peak(
                    comp_vals, mode=cfg.div_agg_mode, k_pool=k_pool, quantile=cfg.div_quantile
                )
            raw_ema = (1.0 - cfg.smooth_alpha) * raw_ema + cfg.smooth_alpha * max(0.0, raw_inst)
            comp_ema = (1.0 - cfg.smooth_alpha) * comp_ema + cfg.smooth_alpha * max(0.0, comp_inst)

        div_raw_peak[i] = raw_ema
        div_comp_peak[i] = comp_ema

        # Tier 2 wakeup trigger
        if t_now >= 0.040 and comp_ema > cfg.tau_div:
            wakeup[i] = True
            ttc_s = 1.0 / max(comp_ema, 1e-6)
            ttc_ms_val = int(np.clip(round(ttc_s * 1000.0), IRIS_TTC_MIN_MS, IRIS_TTC_MAX_MS))
            ttc_est_ms[i] = ttc_ms_val
            tokens.append(
                SceneToken(
                    track_id=1,
                    subject_class=2,
                    predicate_id=int(PredicateId.LOOMING_IN_LANE),
                    sector_id=8,
                    anchor_class=0,
                    urgency_tier=min(15, max(1, int(round(15.0 * 300.0 / ttc_ms_val)))),
                    wfst_conf=12,
                    ttc_ms=ttc_ms_val,
                    timestamp_ms=int(round(t_now * 1000.0)) & 0xFFFF,
                )
            )

    # Metrics
    non_looming_mask = ~np.isfinite(gt_ttc_ms)
    false_wakeup_rate = float(np.mean(wakeup[non_looming_mask])) if np.any(non_looming_mask) else 0.0
    rejection_rate = 1.0 - false_wakeup_rate

    eval_win = (
        np.isfinite(gt_ttc_ms)
        & (gt_ttc_ms >= 300.0)
        & (gt_ttc_ms <= 1200.0)
        & (ttc_est_ms != IRIS_TTC_NONE)
    )
    if np.any(eval_win):
        rel_err = np.abs(ttc_est_ms[eval_win].astype(np.float64) - gt_ttc_ms[eval_win]) / gt_ttc_ms[eval_win]
        ttc_mae_pct = float(np.mean(rel_err) * 100.0)
    else:
        ttc_mae_pct = None

    return Tier1Result(
        t_s=eval_times,
        div_raw_peak=div_raw_peak,
        div_comp_peak=div_comp_peak,
        wakeup=wakeup,
        ttc_est_ms=ttc_est_ms,
        gt_ttc_ms=gt_ttc_ms,
        tokens=tokens,
        false_wakeup_rate=false_wakeup_rate,
        rejection_rate=rejection_rate,
        ttc_mae_pct=ttc_mae_pct,
    )
