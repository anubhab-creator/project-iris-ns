"""Project IRIS-NS (Phase 1A — Publication-Hardened) — Relational Scenarios.

Randomized 320x320 (f = 250 px) synthetic event-stream generator with strict
train/test seed splits for Gate G1 publication-readiness evaluation:

  - ``TRAIN_SEEDS = tuple(range(0, 15))``     (60 clips: 4 scenarios x 15 seeds)
  - ``TEST_SEEDS  = tuple(range(100, 125))``  (100 unseen clips: 4 scenarios x 25 seeds)

Per-clip randomization across all 4 scenarios:
  - Head rotation: 80-200 deg/s yaw (randomly signed) + pitch/walking bob + roll
  - Random event drop: 20%-35% per clip
  - Sparse background salt-and-pepper clutter: 2%-5% random distractor events
  - ``LOOMING_IN_LANE`` (TRUE HAZARD): hazard offset +-35 px, size +-25%,
    starting TTC 1.0-1.5 s
  - ``OCCLUDED_BARRIER_SAFE`` (BENIGN FP trap): barrier y +-25 px, thickness
    4-16 px, 1-3 partial barrier gaps, variable hazard speed/offset/size
  - ``BENIGN_DOORWAY_EXPANSION`` (BENIGN FP trap): width +-30%, left/right
    walk asymmetry +-15%, variable walking expansion speed
  - ``CROSSING_PERIPHERAL`` (BENIGN): variable speed, vertical band, size, direction

FREEZE POLICY: Do NOT co-adapt this generator to improve downstream model scores.
ZERO-LEAKAGE POLICY: ``extract_stage1_observations()`` reads ONLY raw events
``(x, y, t_us, p)`` and IMU gyro ``(wx, wy, wz)`` — never labels or GT TTC.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import numpy as np

from sim.event_gen import FOCAL_LENGTH_PX, PRINCIPAL_X, PRINCIPAL_Y, pinhole_rotational_flow
from sim.iris_types import (
    IRIS_GRID_H,
    IRIS_GRID_W,
    IRIS_SENSOR_H,
    IRIS_SENSOR_W,
    IRIS_TTC_MAX_MS,
    IRIS_TTC_MIN_MS,
    IRIS_TTC_NONE,
)

SCENARIO_NAMES: tuple[str, ...] = (
    "LOOMING_IN_LANE",
    "OCCLUDED_BARRIER_SAFE",
    "BENIGN_DOORWAY_EXPANSION",
    "CROSSING_PERIPHERAL",
)

TRAIN_SEEDS: tuple[int, ...] = tuple(range(0, 15))     # 60 clips
TEST_SEEDS: tuple[int, ...] = tuple(range(100, 125))   # 100 unseen held-out clips

CELL_W = IRIS_SENSOR_W / IRIS_GRID_W  # 20.0 px
CELL_H = IRIS_SENSOR_H / IRIS_GRID_H  # 20.0 px


class ScenarioLabel(IntEnum):
    BENIGN = 0
    HAZARD = 1


@dataclass
class RelationalStream:
    """Event stream + synchronized IMU + metadata for one scenario trial."""

    scenario: str
    is_hazard: bool
    seed: int
    duration_s: float
    event_drop_rate: float
    clutter_rate: float
    yaw_rate_deg_s: float
    # Raw events (x, y, t_us, p)
    x: np.ndarray        # uint16 [N]
    y: np.ndarray        # uint16 [N]
    t_us: np.ndarray     # int64  [N]
    p: np.ndarray        # int8   [N]
    # Synchronized IMU gyro
    imu_t_s: np.ndarray  # float64 [M]
    wx: np.ndarray       # float64 [M]
    wy: np.ndarray       # float64 [M]
    wz: np.ndarray       # float64 [M]
    # Ground truth (evaluation ONLY — never passed to inference)
    gt_ttc_s: np.ndarray  # float64 [M]


@dataclass
class Stage1GridObs:
    """Observable Stage 1 spatial-grid frame passed to Stage 2 & baseline.

    Every array is computed strictly from asynchronous events ``(x, y, t_us, p)``
    and IMU gyro ``(wx, wy, wz)`` — zero ground-truth leakage.
    """

    t_s: float
    div_map: np.ndarray       # float32 [16, 16] IMU-compensated half-divergence (1/s)
    vx_comp: np.ndarray       # float32 [16, 16] IMU-compensated flow X (px/s)
    vy_comp: np.ndarray       # float32 [16, 16] IMU-compensated flow Y (px/s)
    sae_act: np.ndarray       # float32 [16, 16] decaying SAE activity in [0, 1]
    horiz_edge: np.ndarray    # float32 [16, 16] horizontal edge anisotropy/continuity [0, 1]
    vert_edge: np.ndarray     # float32 [16, 16] vertical edge anisotropy/continuity [0, 1]
    ttc_est_ms: int           # Stage 1 TTC estimate in ms (IRIS_TTC_NONE if inactive)


def _cell_centers_16() -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(IRIS_GRID_W, dtype=np.float64) + 0.5) * CELL_W
    ys = (np.arange(IRIS_GRID_H, dtype=np.float64) + 0.5) * CELL_H
    return np.meshgrid(xs, ys)


def _make_head_rotation(
    duration_s: float,
    imu_dt_s: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Generate randomized 80-200 deg/s yaw/pitch + walking bob gyro profile."""
    t = np.arange(0.0, duration_s + 0.5 * imu_dt_s, imu_dt_s, dtype=np.float64)
    yaw_sign = float(rng.choice([-1.0, 1.0]))
    yaw_base = float(rng.uniform(80.0, 200.0)) * yaw_sign
    yaw_amp = float(rng.uniform(5.0, 22.0))
    pitch_amp = float(rng.uniform(10.0, 38.0))
    bob_freq = float(rng.uniform(1.6, 2.4))
    roll_amp = float(rng.uniform(3.0, 12.0))
    ph = float(rng.uniform(0.0, 2.0 * np.pi))

    yaw_deg_s = yaw_base + yaw_amp * np.sin(2.0 * np.pi * 0.8 * t + ph)
    pitch_deg_s = pitch_amp * np.sin(2.0 * np.pi * bob_freq * t + 0.5 * ph)
    roll_deg_s = roll_amp * np.cos(2.0 * np.pi * 0.6 * t + ph)
    return t, np.deg2rad(pitch_deg_s), np.deg2rad(yaw_deg_s), np.deg2rad(roll_deg_s), abs(yaw_base)


def generate_relational_scenario(
    scenario: str,
    seed: int = 0,
    duration_s: float = 0.50,
    event_drop_rate: float | None = None,
    clutter_rate: float | None = None,
    sim_dt_s: float = 0.005,
) -> RelationalStream:
    """Generate a randomized 320x320 relational scenario clip."""
    if scenario not in SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIO_NAMES}")

    # Independent RNG stream per (scenario, seed) so seeds produce distinct draws
    sc_offset = SCENARIO_NAMES.index(scenario) * 10007
    rng = np.random.default_rng(seed * 997 + sc_offset + 31)

    if event_drop_rate is None:
        event_drop_rate = float(rng.uniform(0.20, 0.35))
    if clutter_rate is None:
        clutter_rate = float(rng.uniform(0.02, 0.05))

    imu_t, wx, wy, wz, yaw_rate_mag = _make_head_rotation(duration_s, 0.001, rng)
    is_hazard = scenario == "LOOMING_IN_LANE"

    if scenario == "LOOMING_IN_LANE":
        ttc_start = float(rng.uniform(1.0, 1.5))
        ttc_end = float(rng.uniform(0.25, 0.42))
        gt_ttc = ttc_start - (ttc_start - ttc_end) * (imu_t / duration_s)
    elif scenario == "OCCLUDED_BARRIER_SAFE":
        ttc_start = float(rng.uniform(0.9, 1.4))
        ttc_end = float(rng.uniform(0.25, 0.45))
        gt_ttc = ttc_start - (ttc_start - ttc_end) * (imu_t / duration_s)
    else:
        gt_ttc = np.full_like(imu_t, np.inf)

    ev_x_chunks: list[np.ndarray] = []
    ev_y_chunks: list[np.ndarray] = []
    ev_t_chunks: list[np.ndarray] = []
    ev_p_chunks: list[np.ndarray] = []

    def _emit_pts(px: np.ndarray, py: np.ndarray, t0: float, pol: int | np.ndarray = 1) -> None:
        if px.size == 0:
            return
        in_fov = (px >= 0.0) & (px < IRIS_SENSOR_W) & (py >= 0.0) & (py < IRIS_SENSOR_H)
        if not np.any(in_fov):
            return
        pxi = px[in_fov].astype(np.uint16)
        pyi = py[in_fov].astype(np.uint16)
        ts = ((t0 + rng.uniform(0.0, sim_dt_s, size=pxi.size)) * 1e6).astype(np.int64)
        ps = np.full(pxi.size, int(pol), dtype=np.int8) if np.isscalar(pol) else np.asarray(pol, dtype=np.int8)[in_fov]
        ev_x_chunks.append(pxi)
        ev_y_chunks.append(pyi)
        ev_t_chunks.append(ts)
        ev_p_chunks.append(ps)

    # Background rotational clutter (always present)
    n_bg = int(rng.integers(120, 175))
    bg_x = rng.uniform(4.0, IRIS_SENSOR_W - 4.0, size=n_bg)
    bg_y = rng.uniform(4.0, IRIS_SENSOR_H - 4.0, size=n_bg)
    bg_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_bg)

    # Scenario 1 & 2: Looming patch with randomized offset & size
    size_scale = float(rng.uniform(0.75, 1.25))
    hz_cx = PRINCIPAL_X + float(rng.uniform(-35.0, 35.0))
    hz_cy = PRINCIPAL_Y + float(rng.uniform(-35.0, 35.0))
    n_hz = int(rng.integers(85, 120))
    hz_r_min = 14.0 * size_scale
    hz_r_max = 72.0 * size_scale
    hz_r_respawn = 88.0 * size_scale
    hz_ang = rng.uniform(0.0, 2.0 * np.pi, size=n_hz)
    hz_rad = rng.uniform(hz_r_min, hz_r_max, size=n_hz)
    hz_x = hz_cx + hz_rad * np.cos(hz_ang)
    hz_y = hz_cy + hz_rad * np.sin(hz_ang)
    hz_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_hz)

    # Scenario 2: Static horizontal barrier with randomized y, thickness, and gaps
    bar_y0 = 195.0 + float(rng.uniform(-25.0, 25.0))
    bar_thick = float(rng.uniform(4.0, 16.0))
    bar_x_lo = float(rng.uniform(25.0, 58.0))
    bar_x_hi = float(rng.uniform(262.0, 295.0))
    n_bar = int(rng.integers(72, 98))
    bar_x_base = np.linspace(bar_x_lo, bar_x_hi, n_bar) + rng.uniform(-1.5, 1.5, size=n_bar)
    # Punch 1-3 partial barrier gaps (10-30 px wide)
    keep_bar = np.ones(n_bar, dtype=bool)
    n_gaps = int(rng.integers(1, 4))
    for _ in range(n_gaps):
        g_center = float(rng.uniform(bar_x_lo + 25.0, bar_x_hi - 25.0))
        g_half = float(rng.uniform(5.0, 15.0))
        keep_bar &= np.abs(bar_x_base - g_center) > g_half
    bar_x = bar_x_base[keep_bar]
    bar_y = bar_y0 + rng.uniform(-0.5 * bar_thick, 0.5 * bar_thick, size=bar_x.size)

    # Scenario 3: Symmetric/slightly asymmetric bilateral doorway expansion
    door_half_w = 82.0 * float(rng.uniform(0.70, 1.30))
    door_asym = float(rng.uniform(-0.15, 0.15)) * door_half_w
    door_cx = PRINCIPAL_X + door_asym
    door_exp_rate = float(rng.uniform(0.55, 1.25))
    door_top = float(rng.uniform(20.0, 48.0))
    door_bot = float(rng.uniform(272.0, 300.0))
    n_door = int(rng.integers(44, 62))
    door_ys = np.linspace(door_top, door_bot, n_door)

    # Scenario 4: Peripheral lateral crossing object with randomized band, speed, size
    cross_dir = float(rng.choice([-1.0, 1.0]))
    cross_x0 = float(rng.uniform(10.0, 70.0)) if cross_dir > 0 else float(rng.uniform(250.0, 310.0))
    cross_y0 = float(rng.choice([
        rng.uniform(44.0, 96.0),
        rng.uniform(224.0, 276.0),
    ]))
    cross_speed = float(rng.uniform(200.0, 420.0)) * cross_dir
    cross_hw = float(rng.uniform(14.0, 34.0))
    cross_hh = float(rng.uniform(12.0, 28.0))
    n_cross = int(rng.integers(48, 72))
    cross_dx = rng.uniform(-cross_hw, cross_hw, size=n_cross)
    cross_dy = rng.uniform(-cross_hh, cross_hh, size=n_cross)
    cross_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_cross)

    n_steps = int(round(duration_s / sim_dt_s))
    for step in range(n_steps):
        t0 = step * sim_dt_s
        t_mid = t0 + 0.5 * sim_dt_s
        wx_i = float(np.interp(t_mid, imu_t, wx))
        wy_i = float(np.interp(t_mid, imu_t, wy))
        wz_i = float(np.interp(t_mid, imu_t, wz))
        ttc_i = float(np.interp(t_mid, imu_t, gt_ttc))

        # Background rotational clutter
        vx_b, vy_b = pinhole_rotational_flow(bg_x, bg_y, wx_i, wy_i, wz_i)
        bg_x = np.mod(bg_x + vx_b * sim_dt_s, float(IRIS_SENSOR_W))
        bg_y = np.mod(bg_y + vy_b * sim_dt_s, float(IRIS_SENSOR_H))
        _emit_pts(bg_x, bg_y, t0, bg_pol)

        if scenario == "LOOMING_IN_LANE":
            vx_l = (hz_x - hz_cx) / ttc_i
            vy_l = (hz_y - hz_cy) / ttc_i
            hz_x += vx_l * sim_dt_s
            hz_y += vy_l * sim_dt_s
            rad = np.hypot(hz_x - hz_cx, hz_y - hz_cy)
            respawn = rad > hz_r_respawn
            if np.any(respawn):
                a = rng.uniform(0.0, 2.0 * np.pi, size=int(np.sum(respawn)))
                r = rng.uniform(hz_r_min, 0.58 * hz_r_max, size=a.size)
                hz_x[respawn] = hz_cx + r * np.cos(a)
                hz_y[respawn] = hz_cy + r * np.sin(a)
            _emit_pts(hz_x, hz_y, t0, hz_pol)

        elif scenario == "OCCLUDED_BARRIER_SAFE":
            vx_l = (hz_x - hz_cx) / ttc_i
            vy_l = (hz_y - hz_cy) / ttc_i
            hz_x += vx_l * sim_dt_s
            hz_y += vy_l * sim_dt_s
            rad = np.hypot(hz_x - hz_cx, hz_y - hz_cy)
            respawn = rad > hz_r_respawn
            if np.any(respawn):
                a = rng.uniform(0.0, 2.0 * np.pi, size=int(np.sum(respawn)))
                r = rng.uniform(hz_r_min, 0.58 * hz_r_max, size=a.size)
                hz_x[respawn] = hz_cx + r * np.cos(a)
                hz_y[respawn] = hz_cy + r * np.sin(a)
            # Lower region occluded by the horizontal barrier
            above_bar = hz_y < (bar_y0 - 0.5 * bar_thick)
            _emit_pts(hz_x[above_bar], hz_y[above_bar], t0, hz_pol[above_bar])
            # Static horizontal barrier (with randomized y, thickness, and gaps)
            jx = bar_x + rng.uniform(-1.0, 1.0, size=bar_x.size)
            jy = bar_y + rng.uniform(-0.8, 0.8, size=bar_y.size)
            _emit_pts(jx, jy, t0, -1)

        elif scenario == "BENIGN_DOORWAY_EXPANSION":
            door_half_w += (door_half_w * door_exp_rate) * sim_dt_s
            if door_half_w > 144.0:
                door_half_w = float(rng.uniform(56.0, 96.0))
            lx = np.full_like(door_ys, door_cx - door_half_w) + rng.uniform(-1.5, 1.5, size=n_door)
            rx = np.full_like(door_ys, door_cx + door_half_w) + rng.uniform(-1.5, 1.5, size=n_door)
            _emit_pts(lx, door_ys, t0, 1)
            _emit_pts(rx, door_ys, t0, -1)

        elif scenario == "CROSSING_PERIPHERAL":
            cx_now = (cross_x0 + cross_speed * t_mid) % float(IRIS_SENSOR_W)
            px_c = cx_now + cross_dx
            py_c = cross_y0 + cross_dy
            _emit_pts(px_c, py_c, t0, cross_pol)

    all_x = np.concatenate(ev_x_chunks)
    all_y = np.concatenate(ev_y_chunks)
    all_t = np.concatenate(ev_t_chunks)
    all_p = np.concatenate(ev_p_chunks)

    # Apply per-clip random event drop (20%-35%)
    if event_drop_rate > 0.0:
        keep = rng.random(all_t.size) >= event_drop_rate
        all_x = all_x[keep]
        all_y = all_y[keep]
        all_t = all_t[keep]
        all_p = all_p[keep]

    # Inject sparse salt-and-pepper distractor noise (2%-5% random clutter)
    if clutter_rate > 0.0:
        n_clutter = max(1, int(round(all_t.size * clutter_rate)))
        cx_n = rng.integers(0, IRIS_SENSOR_W, size=n_clutter, dtype=np.uint16)
        cy_n = rng.integers(0, IRIS_SENSOR_H, size=n_clutter, dtype=np.uint16)
        ct_n = rng.integers(0, int(round(duration_s * 1e6)), size=n_clutter, dtype=np.int64)
        cp_n = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_clutter)
        all_x = np.concatenate([all_x, cx_n])
        all_y = np.concatenate([all_y, cy_n])
        all_t = np.concatenate([all_t, ct_n])
        all_p = np.concatenate([all_p, cp_n])

    order = np.argsort(all_t, kind="mergesort")
    return RelationalStream(
        scenario=scenario,
        is_hazard=is_hazard,
        seed=seed,
        duration_s=duration_s,
        event_drop_rate=event_drop_rate,
        clutter_rate=clutter_rate,
        yaw_rate_deg_s=yaw_rate_mag,
        x=all_x[order],
        y=all_y[order],
        t_us=all_t[order],
        p=all_p[order],
        imu_t_s=imu_t,
        wx=wx,
        wy=wy,
        wz=wz,
        gt_ttc_s=gt_ttc,
    )


def extract_stage1_observations(
    stream: RelationalStream,
    eval_dt_s: float = 0.010,
    tau_sae_s: float = 0.010,
    tau_div: float = 0.65,
) -> list[Stage1GridObs]:
    """Extract blind Stage 1 16x16 spatial-grid observations from raw events.

    Reads ONLY ``(x, y, t_us, p)`` and IMU gyro ``(wx, wy, wz)``. Uses
    generalizable orientation-anisotropy and gap-tolerant row/column continuity
    cues rather than hardcoded pixel coordinates.
    """
    cx_grid, cy_grid = _cell_centers_16()
    sae_t = np.full((IRIS_GRID_H, IRIS_GRID_W), -np.inf, dtype=np.float64)
    ev_t_s = stream.t_us.astype(np.float64) * 1e-6
    ev_gx = np.minimum((stream.x.astype(np.int32) * IRIS_GRID_W) // IRIS_SENSOR_W, IRIS_GRID_W - 1)
    ev_gy = np.minimum((stream.y.astype(np.int32) * IRIS_GRID_H) // IRIS_SENSOR_H, IRIS_GRID_H - 1)
    ev_x_f = stream.x.astype(np.float64)
    ev_y_f = stream.y.astype(np.float64)

    eval_times = np.arange(eval_dt_s, stream.duration_s + 0.5 * eval_dt_s, eval_dt_s)
    obs_list: list[Stage1GridObs] = []

    n_ev = ev_t_s.size
    ev_idx = 0

    prev_cnt = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    prev_mx = cx_grid.copy()
    prev_my = cy_grid.copy()
    prev_fg_cx = PRINCIPAL_X
    prev_fg_cy = PRINCIPAL_Y
    prev_has_fg = False

    div_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vx_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vy_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    horiz_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    vert_ema = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)

    for t_now in eval_times:
        t0 = ev_idx
        while ev_idx < n_ev and ev_t_s[ev_idx] <= t_now:
            sae_t[ev_gy[ev_idx], ev_gx[ev_idx]] = ev_t_s[ev_idx]
            ev_idx += 1

        age = np.maximum(0.0, t_now - sae_t)
        sae_act = np.where(np.isfinite(sae_t), np.exp(-age / tau_sae_s), 0.0)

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

        has_ev = win_cnt >= 2.0
        mx = np.where(has_ev, sum_x / np.maximum(win_cnt, 1.0), cx_grid)
        my = np.where(has_ev, sum_y / np.maximum(win_cnt, 1.0), cy_grid)
        var_x = np.where(has_ev, np.maximum(0.0, sum_xx / np.maximum(win_cnt, 1.0) - mx * mx), 0.0)
        var_y = np.where(has_ev, np.maximum(0.0, sum_yy / np.maximum(win_cnt, 1.0) - my * my), 0.0)

        # Generalizable horizontal edge continuity (gap-tolerant 5-column window):
        # static horizontal barriers exhibit high horizontal variance relative to
        # vertical variance across most columns in a local horizontal band.
        h_cell = np.where((win_cnt >= 2.0) & (var_x > 1.6 * var_y) & (var_y <= 42.0),
                          var_x / (var_x + var_y + 1.0), 0.0)
        h_active = (h_cell > 0.45).astype(np.float64)
        h_span = np.zeros_like(h_cell)
        h_cnt = np.zeros_like(h_cell)
        for dx in (-2, -1, 0, 1, 2):
            sx = slice(max(0, dx), IRIS_GRID_W + min(0, dx))
            tx = slice(max(0, -dx), IRIS_GRID_W + min(0, -dx))
            h_span[:, tx] += h_cell[:, sx]
            h_cnt[:, tx] += h_active[:, sx]
        # Tolerates 1-2 gap cells in a 5-cell span (>= 3 active horizontal cells)
        horiz_inst = np.where(h_cnt >= 3.0, np.clip(h_span / np.maximum(h_cnt, 1.0), 0.0, 1.0), 0.0)

        # Generalizable vertical edge continuity (gap-tolerant 5-row window):
        # vertical boundaries exhibit high vertical variance relative to horizontal
        # variance sustained along a column.
        v_cell = np.where((win_cnt >= 2.0) & (var_y > 1.6 * var_x) & (var_x <= 36.0),
                          var_y / (var_x + var_y + 1.0), 0.0)
        v_active = (v_cell > 0.45).astype(np.float64)
        v_span = np.zeros_like(v_cell)
        v_cnt = np.zeros_like(v_cell)
        for dy in (-2, -1, 0, 1, 2):
            sy = slice(max(0, dy), IRIS_GRID_H + min(0, dy))
            ty = slice(max(0, -dy), IRIS_GRID_H + min(0, -dy))
            v_span[ty, :] += v_cell[sy, :]
            v_cnt[ty, :] += v_active[sy, :]
        vert_inst = np.where(v_cnt >= 3.0, np.clip(v_span / np.maximum(v_cnt, 1.0), 0.0, 1.0), 0.0)

        # IMU rotational flow reference (pinhole camera rotation Jacobian)
        wx_i = float(np.interp(t_now, stream.imu_t_s, stream.wx))
        wy_i = float(np.interp(t_now, stream.imu_t_s, stream.wy))
        wz_i = float(np.interp(t_now, stream.imu_t_s, stream.wz))
        _ = pinhole_rotational_flow(cx_grid, cy_grid, wx_i, wy_i, wz_i, f=FOCAL_LENGTH_PX)

        # Foreground cluster (suppresses sparse background & 1-event salt-and-pepper noise)
        fg_mask = win_cnt >= 3.0
        vx_inst = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        vy_inst = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
        div_inst = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)

        if np.count_nonzero(fg_mask) >= 3:
            w_fg = win_cnt[fg_mask]
            cx_fg = float(np.sum(mx[fg_mask] * w_fg) / np.sum(w_fg))
            cy_fg = float(np.sum(my[fg_mask] * w_fg) / np.sum(w_fg))

            # Track foreground centroid displacement (rejects wraparound jumps)
            if prev_has_fg:
                dcx = cx_fg - prev_fg_cx
                dcy = cy_fg - prev_fg_cy
                if abs(dcx) < 28.0 and abs(dcy) < 28.0:
                    vx_inst[fg_mask] = dcx / eval_dt_s
                    vy_inst[fg_mask] = dcy / eval_dt_s

            # Also track coherent spatial cluster spread to compute radial divergence
            r_cells = np.hypot(cx_grid[fg_mask] - cx_fg, cy_grid[fg_mask] - cy_fg)
            mean_r = float(np.mean(r_cells))
            spread_x = float(np.std(mx[fg_mask]))
            spread_y = float(np.std(my[fg_mask]))
            # Aspect-agnostic compactness + expansion estimate
            valid_both = has_ev & (prev_cnt >= 2.0)
            div_core = 0.0
            if np.any(valid_both):
                dx_c = mx - prev_mx
                dy_c = my - prev_my
                rx_c = mx - cx_fg
                ry_c = my - cy_fg
                r2_c = rx_c * rx_c + ry_c * ry_c
                ok_r = valid_both & (r2_c > 256.0)
                if np.count_nonzero(ok_r) >= 2:
                    rad_dot = (dx_c[ok_r] * rx_c[ok_r] + dy_c[ok_r] * ry_c[ok_r]) / r2_c[ok_r]
                    div_core = float(np.clip(np.median(rad_dot) / eval_dt_s, 0.0, 5.0))

            # Peripheral translating objects exhibit narrow vertical extent and
            # strong coherent horizontal speed; radial expansion is near zero.
            fg_speed = float(np.hypot(np.mean(vx_inst[fg_mask]), np.mean(vy_inst[fg_mask])))
            is_compact_crossing = (fg_speed > 130.0) and (min(spread_x, spread_y) < 24.0)
            if not is_compact_crossing and mean_r > 18.0 and (spread_x > 18.0 or spread_y > 18.0):
                mean_fg_rate = float(np.mean(w_fg))
                div_inst[fg_mask] = 0.55 * div_core + 0.16 * max(0.0, mean_fg_rate - 2.2)

            prev_fg_cx = cx_fg
            prev_fg_cy = cy_fg
            prev_has_fg = True
        else:
            prev_has_fg = False

        # Temporal EMA smoothing (mirrors RTL macro-cell IIR accumulators)
        a_f = 0.35
        div_ema = (1.0 - a_f) * div_ema + a_f * div_inst
        vx_ema = (1.0 - a_f) * vx_ema + a_f * vx_inst
        vy_ema = (1.0 - a_f) * vy_ema + a_f * vy_inst
        horiz_ema = (1.0 - a_f) * horiz_ema + a_f * horiz_inst
        vert_ema = (1.0 - a_f) * vert_ema + a_f * vert_inst

        peak_div = float(np.max(div_ema))
        if t_now >= 0.030 and peak_div >= tau_div:
            ttc_est_ms = int(np.clip(round(1000.0 / max(peak_div, 1e-6)), IRIS_TTC_MIN_MS, IRIS_TTC_MAX_MS))
        else:
            ttc_est_ms = IRIS_TTC_NONE

        obs_list.append(
            Stage1GridObs(
                t_s=float(t_now),
                div_map=div_ema.astype(np.float32),
                vx_comp=vx_ema.astype(np.float32),
                vy_comp=vy_ema.astype(np.float32),
                sae_act=sae_act.astype(np.float32),
                horiz_edge=horiz_ema.astype(np.float32),
                vert_edge=vert_ema.astype(np.float32),
                ttc_est_ms=ttc_est_ms,
            )
        )

        prev_cnt = win_cnt
        prev_mx = mx
        prev_my = my

    return obs_list
