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
from sim.tier1_divergence import (
    _compute_radial_divergence,
    _estimate_local_flow_from_sae,
    _median_grid_3x3,
)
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
    sim_dt_s: float = 0.002,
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

    def _emit_pts(
        px: np.ndarray,
        py: np.ndarray,
        t0: float,
        pol: int | np.ndarray = 1,
        vx: np.ndarray | None = None,
        vy: np.ndarray | None = None,
        prev_px: np.ndarray | None = None,
        prev_py: np.ndarray | None = None,
    ) -> None:
        if px.size == 0:
            return
        in_fov = (px >= 0.0) & (px < IRIS_SENSOR_W) & (py >= 0.0) & (py < IRIS_SENSOR_H)
        if not np.any(in_fov):
            return
        pxi = px[in_fov].astype(np.uint16)
        pyi = py[in_fov].astype(np.uint16)
        if vx is not None and vy is not None and prev_px is not None and prev_py is not None:
            vxm = vx[in_fov]
            vym = vy[in_fov]
            spd = np.hypot(vxm, vym)
            ox = px[in_fov] - vxm * sim_dt_s
            oy = py[in_fov] - vym * sim_dt_s
            dist = np.hypot(np.rint(px[in_fov]) - ox, np.rint(py[in_fov]) - oy)
            frac = np.clip(dist / np.maximum(spd * sim_dt_s, 1e-6), 0.0, 1.0)
            ts = np.clip(
                np.rint((t0 + frac * sim_dt_s) * 1e6).astype(np.int64),
                0,
                int(round(duration_s * 1e6)),
            )
        else:
            ts = ((t0 + rng.uniform(0.0, sim_dt_s, size=pxi.size)) * 1e6).astype(np.int64)
        ps = np.full(pxi.size, int(pol), dtype=np.int8) if np.isscalar(pol) else np.asarray(pol, dtype=np.int8)[in_fov]
        ev_x_chunks.append(pxi)
        ev_y_chunks.append(pyi)
        ev_t_chunks.append(ts)
        ev_p_chunks.append(ps)

    # Background textured feature grid (stratified across 320x320 like Phase 0,
    # avoiding random dot collisions while keeping per-seed jitter & density)
    n_bg_axis = int(rng.integers(9, 12))
    xs_g = np.linspace(12.0, IRIS_SENSOR_W - 12.0, n_bg_axis)
    ys_g = np.linspace(12.0, IRIS_SENSOR_H - 12.0, n_bg_axis)
    gxx, gyy = np.meshgrid(xs_g, ys_g)
    bg_x = np.clip(gxx.ravel() + rng.uniform(-5.0, 5.0, size=gxx.size), 2.0, IRIS_SENSOR_W - 2.0)
    bg_y = np.clip(gyy.ravel() + rng.uniform(-5.0, 5.0, size=gyy.size), 2.0, IRIS_SENSOR_H - 2.0)
    bg_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=bg_x.size)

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
    # Track last emitted integer pixel per feature for realistic trail events
    bg_last_px = np.rint(bg_x).astype(np.int32)
    bg_last_py = np.rint(bg_y).astype(np.int32)
    hz_last_px = np.rint(hz_x).astype(np.int32)
    hz_last_py = np.rint(hz_y).astype(np.int32)
    bar_last_px = np.rint(bar_x).astype(np.int32)
    bar_last_py = np.rint(bar_y).astype(np.int32)
    door_lx = np.full_like(door_ys, door_cx - door_half_w)
    door_rx = np.full_like(door_ys, door_cx + door_half_w)
    door_ly = door_ys.copy()
    door_ry = door_ys.copy()
    dl_last_px = np.rint(door_lx).astype(np.int32)
    dl_last_py = np.rint(door_ly).astype(np.int32)
    dr_last_px = np.rint(door_rx).astype(np.int32)
    dr_last_py = np.rint(door_ry).astype(np.int32)
    cross_px = (cross_x0 + cross_dx).copy()
    cross_py = (cross_y0 + cross_dy).copy()
    cr_last_px = np.rint(cross_px).astype(np.int32)
    cr_last_py = np.rint(cross_py).astype(np.int32)
    cross_cx = cross_x0

    for step in range(n_steps):
        t0 = step * sim_dt_s
        t_mid = t0 + 0.5 * sim_dt_s
        wx_i = float(np.interp(t_mid, imu_t, wx))
        wy_i = float(np.interp(t_mid, imu_t, wy))
        wz_i = float(np.interp(t_mid, imu_t, wz))
        ttc_i = float(np.interp(t_mid, imu_t, gt_ttc))

        # --- Background: true pinhole rotational flow v_rot(x, y) ---
        vx_b, vy_b = pinhole_rotational_flow(bg_x, bg_y, wx_i, wy_i, wz_i)
        bg_x += vx_b * sim_dt_s
        bg_y += vy_b * sim_dt_s
        oob_b = (bg_x < 0.0) | (bg_x >= IRIS_SENSOR_W) | (bg_y < 0.0) | (bg_y >= IRIS_SENSOR_H)
        if np.any(oob_b):
            bg_x[oob_b] = np.mod(bg_x[oob_b], float(IRIS_SENSOR_W))
            bg_y[oob_b] = np.mod(bg_y[oob_b], float(IRIS_SENSOR_H))
            bg_last_px[oob_b] = np.rint(bg_x[oob_b]).astype(np.int32)
            bg_last_py[oob_b] = np.rint(bg_y[oob_b]).astype(np.int32)
        px_b = np.clip(np.rint(bg_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
        py_b = np.clip(np.rint(bg_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
        moved_b = (px_b != bg_last_px) | (py_b != bg_last_py)
        if scenario in ("LOOMING_IN_LANE", "OCCLUDED_BARRIER_SAFE"):
            occl = np.hypot(px_b - hz_cx, py_b - hz_cy) < hz_r_respawn
            moved_b &= ~occl
        if np.any(moved_b):
            _emit_pts(bg_x[moved_b], bg_y[moved_b], t0, bg_pol[moved_b], vx_b[moved_b], vy_b[moved_b], bg_last_px[moved_b], bg_last_py[moved_b])
            bg_last_px[moved_b] = px_b[moved_b]
            bg_last_py[moved_b] = py_b[moved_b]

        if scenario == "LOOMING_IN_LANE":
            # Hazard features physically move at EXACT v_rot(x, y) + v_loom(x, y)
            vx_rh, vy_rh = pinhole_rotational_flow(hz_x, hz_y, wx_i, wy_i, wz_i)
            vx_l = (hz_x - hz_cx) / ttc_i
            vy_l = (hz_y - hz_cy) / ttc_i
            vxh = vx_rh + vx_l
            vyh = vy_rh + vy_l
            hz_x += vxh * sim_dt_s
            hz_y += vyh * sim_dt_s
            in_fov = (hz_x >= 0.0) & (hz_x < IRIS_SENSOR_W) & (hz_y >= 0.0) & (hz_y < IRIS_SENSOR_H)
            px_h = np.clip(np.rint(hz_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_h = np.clip(np.rint(hz_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            moved_h = in_fov & ((px_h != hz_last_px) | (py_h != hz_last_py))
            if np.any(moved_h):
                _emit_pts(hz_x[moved_h], hz_y[moved_h], t0, hz_pol[moved_h], vxh[moved_h], vyh[moved_h], hz_last_px[moved_h], hz_last_py[moved_h])
                hz_last_px[moved_h] = px_h[moved_h]
                hz_last_py[moved_h] = py_h[moved_h]
            rad = np.hypot(hz_x - hz_cx, hz_y - hz_cy)
            respawn = (~in_fov) | (rad > hz_r_respawn)
            if np.any(respawn):
                a = rng.uniform(0.0, 2.0 * np.pi, size=int(np.sum(respawn)))
                r = rng.uniform(hz_r_min, 0.58 * hz_r_max, size=a.size)
                hz_x[respawn] = hz_cx + r * np.cos(a)
                hz_y[respawn] = hz_cy + r * np.sin(a)
                hz_last_px[respawn] = np.rint(hz_x[respawn]).astype(np.int32)
                hz_last_py[respawn] = np.rint(hz_y[respawn]).astype(np.int32)

        elif scenario == "OCCLUDED_BARRIER_SAFE":
            # Hazard features move at EXACT v_rot(x, y) + v_loom(x, y)
            vx_rh, vy_rh = pinhole_rotational_flow(hz_x, hz_y, wx_i, wy_i, wz_i)
            vx_l = (hz_x - hz_cx) / ttc_i
            vy_l = (hz_y - hz_cy) / ttc_i
            vxh = vx_rh + vx_l
            vyh = vy_rh + vy_l
            hz_x += vxh * sim_dt_s
            hz_y += vyh * sim_dt_s
            in_fov = (hz_x >= 0.0) & (hz_x < IRIS_SENSOR_W) & (hz_y >= 0.0) & (hz_y < IRIS_SENSOR_H)
            above_bar = in_fov & (hz_y < (bar_y0 - 0.5 * bar_thick))
            px_h = np.clip(np.rint(hz_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_h = np.clip(np.rint(hz_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            moved_h = above_bar & ((px_h != hz_last_px) | (py_h != hz_last_py))
            if np.any(moved_h):
                _emit_pts(hz_x[moved_h], hz_y[moved_h], t0, hz_pol[moved_h], vxh[moved_h], vyh[moved_h], hz_last_px[moved_h], hz_last_py[moved_h])
                hz_last_px[moved_h] = px_h[moved_h]
                hz_last_py[moved_h] = py_h[moved_h]
            rad = np.hypot(hz_x - hz_cx, hz_y - hz_cy)
            respawn = (~in_fov) | (rad > hz_r_respawn)
            if np.any(respawn):
                a = rng.uniform(0.0, 2.0 * np.pi, size=int(np.sum(respawn)))
                r = rng.uniform(hz_r_min, 0.58 * hz_r_max, size=a.size)
                hz_x[respawn] = hz_cx + r * np.cos(a)
                hz_y[respawn] = hz_cy + r * np.sin(a)
                hz_last_px[respawn] = np.rint(hz_x[respawn]).astype(np.int32)
                hz_last_py[respawn] = np.rint(hz_y[respawn]).astype(np.int32)

            # World-static horizontal barrier rotates at EXACT v_rot(x, y) in camera frame
            vx_rb, vy_rb = pinhole_rotational_flow(bar_x, bar_y, wx_i, wy_i, wz_i)
            bar_x = bar_x + vx_rb * sim_dt_s
            bar_y = bar_y + vy_rb * sim_dt_s
            in_bar_x = (bar_x >= bar_x_lo) & (bar_x <= bar_x_hi) & (bar_y >= 0.0) & (bar_y < IRIS_SENSOR_H)
            oob_bar = ~in_bar_x
            if np.any(oob_bar):
                bar_x[oob_bar] = rng.uniform(bar_x_lo, bar_x_hi, size=int(np.sum(oob_bar)))
                bar_y[oob_bar] = bar_y0 + rng.uniform(-0.5 * bar_thick, 0.5 * bar_thick, size=int(np.sum(oob_bar)))
                bar_last_px[oob_bar] = np.rint(bar_x[oob_bar]).astype(np.int32)
                bar_last_py[oob_bar] = np.rint(bar_y[oob_bar]).astype(np.int32)
            far_y = np.abs(bar_y - bar_y0) > max(12.0, bar_thick)
            if np.any(far_y):
                bar_y[far_y] = bar_y0 + rng.uniform(-0.5 * bar_thick, 0.5 * bar_thick, size=int(np.sum(far_y)))
                bar_last_py[far_y] = np.rint(bar_y[far_y]).astype(np.int32)
            px_br = np.clip(np.rint(bar_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_br = np.clip(np.rint(bar_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            moved_br = (px_br != bar_last_px) | (py_br != bar_last_py)
            if np.any(moved_br):
                _emit_pts(bar_x[moved_br], bar_y[moved_br], t0, -1, vx_rb[moved_br], vy_rb[moved_br], bar_last_px[moved_br], bar_last_py[moved_br])
                bar_last_px[moved_br] = px_br[moved_br]
                bar_last_py[moved_br] = py_br[moved_br]

        elif scenario == "BENIGN_DOORWAY_EXPANSION":
            door_half_w += (door_half_w * door_exp_rate) * sim_dt_s
            if door_half_w > 144.0:
                door_half_w = float(rng.uniform(56.0, 96.0))
            v_exp = door_half_w * door_exp_rate
            vx_rl, vy_rl = pinhole_rotational_flow(door_lx, door_ly, wx_i, wy_i, wz_i)
            vx_rr, vy_rr = pinhole_rotational_flow(door_rx, door_ry, wx_i, wy_i, wz_i)
            vxl = vx_rl - v_exp
            vxr = vx_rr + v_exp
            door_lx += vxl * sim_dt_s
            door_ly += vy_rl * sim_dt_s
            door_rx += vxr * sim_dt_s
            door_ry += vy_rr * sim_dt_s
            in_l = (door_lx >= 0.0) & (door_lx < IRIS_SENSOR_W) & (door_ly >= 0.0) & (door_ly < IRIS_SENSOR_H)
            in_r = (door_rx >= 0.0) & (door_rx < IRIS_SENSOR_W) & (door_ry >= 0.0) & (door_ry < IRIS_SENSOR_H)
            px_l = np.clip(np.rint(door_lx).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_l = np.clip(np.rint(door_ly).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            px_r = np.clip(np.rint(door_rx).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_r = np.clip(np.rint(door_ry).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            mv_l = in_l & ((px_l != dl_last_px) | (py_l != dl_last_py))
            mv_r = in_r & ((px_r != dr_last_px) | (py_r != dr_last_py))
            if np.any(mv_l):
                _emit_pts(door_lx[mv_l], door_ly[mv_l], t0, 1, vxl[mv_l], vy_rl[mv_l], dl_last_px[mv_l], dl_last_py[mv_l])
                dl_last_px[mv_l] = px_l[mv_l]
                dl_last_py[mv_l] = py_l[mv_l]
            if np.any(mv_r):
                _emit_pts(door_rx[mv_r], door_ry[mv_r], t0, -1, vxr[mv_r], vy_rr[mv_r], dr_last_px[mv_r], dr_last_py[mv_r])
                dr_last_px[mv_r] = px_r[mv_r]
                dr_last_py[mv_r] = py_r[mv_r]
            bad_l = (door_lx < 2.0) | (door_lx > IRIS_SENSOR_W - 2.0) | (np.abs(door_lx - (door_cx - door_half_w)) > 10.0)
            bad_r = (door_rx < 2.0) | (door_rx > IRIS_SENSOR_W - 2.0) | (np.abs(door_rx - (door_cx + door_half_w)) > 10.0)
            if np.any(bad_l):
                door_lx[bad_l] = (door_cx - door_half_w) + rng.uniform(-1.5, 1.5, size=int(np.sum(bad_l)))
                door_ly[bad_l] = rng.uniform(door_top, door_bot, size=int(np.sum(bad_l)))
                dl_last_px[bad_l] = np.rint(door_lx[bad_l]).astype(np.int32)
                dl_last_py[bad_l] = np.rint(door_ly[bad_l]).astype(np.int32)
            if np.any(bad_r):
                door_rx[bad_r] = (door_cx + door_half_w) + rng.uniform(-1.5, 1.5, size=int(np.sum(bad_r)))
                door_ry[bad_r] = rng.uniform(door_top, door_bot, size=int(np.sum(bad_r)))
                dr_last_px[bad_r] = np.rint(door_rx[bad_r]).astype(np.int32)
                dr_last_py[bad_r] = np.rint(door_ry[bad_r]).astype(np.int32)

        elif scenario == "CROSSING_PERIPHERAL":
            vx_rc, vy_rc = pinhole_rotational_flow(cross_px, cross_py, wx_i, wy_i, wz_i)
            vxc = vx_rc + cross_speed
            cross_px += vxc * sim_dt_s
            cross_py += vy_rc * sim_dt_s
            oob_c = (cross_px < 0.0) | (cross_px >= IRIS_SENSOR_W)
            if np.any(oob_c):
                cross_px[oob_c] = np.mod(cross_px[oob_c], float(IRIS_SENSOR_W))
                cr_last_px[oob_c] = np.rint(cross_px[oob_c]).astype(np.int32)
            off_y = np.abs(cross_py - cross_y0) > max(20.0, 1.2 * cross_hh)
            if np.any(off_y):
                cross_py[off_y] = cross_y0 + rng.uniform(-cross_hh, cross_hh, size=int(np.sum(off_y)))
                cr_last_py[off_y] = np.rint(cross_py[off_y]).astype(np.int32)
            px_c = np.clip(np.rint(cross_px).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_c = np.clip(np.rint(cross_py).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            mv_c = (px_c != cr_last_px) | (py_c != cr_last_py)
            if np.any(mv_c):
                _emit_pts(cross_px[mv_c], cross_py[mv_c], t0, cross_pol[mv_c], vxc[mv_c], vy_rc[mv_c], cr_last_px[mv_c], cr_last_py[mv_c])
                cr_last_px[mv_c] = px_c[mv_c]
                cr_last_py[mv_c] = py_c[mv_c]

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
    use_imu_comp: bool = True,
) -> list[Stage1GridObs]:
    """Extract blind Stage 1 16x16 spatial-grid observations from raw events.

    Wires Phase 0's exact Tier 1 IMU-compensated optical-flow pipeline directly
    into Phase 1A (zero discarded gyro results, zero centroid shortcuts):
      1. Polarity-separated fine SAE timestamp trail flow estimation (``v_raw``)
      2. Pinhole camera rotation Jacobian flow subtraction (``v_comp = v_raw - v_rot``)
         when ``use_imu_comp=True`` (skipped only for the IMU OFF causal ablation)
      3. 3x3 spatial median filter + genuine 2D radial half-divergence
         ``0.5 * (dv_x/dx + dv_y/dy)`` (1/s)
      4. Gap-tolerant horizontal/vertical edge anisotropy cues for Stage 2 VFT
    """
    cx_grid, cy_grid = _cell_centers_16()
    sae_t = np.full((IRIS_GRID_H, IRIS_GRID_W), -np.inf, dtype=np.float64)
    t_sae_pos = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)
    t_sae_neg = np.full((IRIS_SENSOR_H, IRIS_SENSOR_W), -np.inf, dtype=np.float64)
    v_raw_x = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    v_raw_y = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float64)
    flow_init = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=bool)

    ev_t_s = stream.t_us.astype(np.float64) * 1e-6
    ev_gx = np.minimum((stream.x.astype(np.int32) * IRIS_GRID_W) // IRIS_SENSOR_W, IRIS_GRID_W - 1)
    ev_gy = np.minimum((stream.y.astype(np.int32) * IRIS_GRID_H) // IRIS_SENSOR_H, IRIS_GRID_H - 1)
    ev_x_f = stream.x.astype(np.float64)
    ev_y_f = stream.y.astype(np.float64)

    eval_times = np.arange(eval_dt_s, stream.duration_s + 0.5 * eval_dt_s, eval_dt_s)
    obs_list: list[Stage1GridObs] = []

    n_ev = ev_t_s.size
    ev_idx = 0
    flow_alpha = 0.45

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

        # 1. Estimate raw local optical flow v_raw strictly from SAE event trails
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
            if n_win > 1200:
                sel = np.linspace(t0, ev_idx - 1, 1200, dtype=np.int64)
                _estimate_local_flow_from_sae(
                    stream.x[sel],
                    stream.y[sel],
                    ev_t_s[sel],
                    stream.p[sel],
                    t_sae_pos,
                    t_sae_neg,
                    grid_vx_samples,
                    grid_vy_samples,
                    tau_sae_s,
                )
            else:
                _estimate_local_flow_from_sae(
                    stream.x[t0:ev_idx],
                    stream.y[t0:ev_idx],
                    ev_t_s[t0:ev_idx],
                    stream.p[t0:ev_idx],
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

        # 2. Pinhole IMU rotational-flow subtraction: v_comp = v_raw - v_rot
        if use_imu_comp:
            wx_i = float(np.interp(t_now, stream.imu_t_s, stream.wx))
            wy_i = float(np.interp(t_now, stream.imu_t_s, stream.wy))
            wz_i = float(np.interp(t_now, stream.imu_t_s, stream.wz))
            v_rot_x, v_rot_y = pinhole_rotational_flow(
                cx_grid, cy_grid, wx_i, wy_i, wz_i, f=FOCAL_LENGTH_PX
            )
            vx_comp = _median_grid_3x3(v_raw_x - v_rot_x, active_mask)
            vy_comp = _median_grid_3x3(v_raw_y - v_rot_y, active_mask)
        else:
            vx_comp = _median_grid_3x3(v_raw_x, active_mask)
            vy_comp = _median_grid_3x3(v_raw_y, active_mask)

        # 3. Genuine 2D radial half-divergence from compensated flow field
        div_inst = np.clip(_compute_radial_divergence(vx_comp, vy_comp, active_mask), 0.0, 5.0)

        # 4. Generalizable horizontal/vertical edge anisotropy cues (gap-tolerant)
        has_ev = win_cnt >= 2.0
        mx = np.where(has_ev, sum_x / np.maximum(win_cnt, 1.0), cx_grid)
        my = np.where(has_ev, sum_y / np.maximum(win_cnt, 1.0), cy_grid)
        var_x = np.where(has_ev, np.maximum(0.0, sum_xx / np.maximum(win_cnt, 1.0) - mx * mx), 0.0)
        var_y = np.where(has_ev, np.maximum(0.0, sum_yy / np.maximum(win_cnt, 1.0) - my * my), 0.0)

        h_cell = np.where((win_cnt >= 7.0) & (var_x > 1.8 * var_y) & (var_y <= 36.0),
                          var_x / (var_x + var_y + 1.0), 0.0)
        h_active = (h_cell > 0.45).astype(np.float64)
        h_span = np.zeros_like(h_cell)
        h_cnt = np.zeros_like(h_cell)
        for dx in (-2, -1, 0, 1, 2):
            sx = slice(max(0, dx), IRIS_GRID_W + min(0, dx))
            tx = slice(max(0, -dx), IRIS_GRID_W + min(0, -dx))
            h_span[:, tx] += h_cell[:, sx]
            h_cnt[:, tx] += h_active[:, sx]
        horiz_inst = np.where(h_cnt >= 3.0, np.clip(h_span / np.maximum(h_cnt, 1.0), 0.0, 1.0), 0.0)

        v_cell = np.where((win_cnt >= 3.0) & (var_y > 1.8 * var_x) & (var_x <= 36.0),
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

        # Temporal EMA smoothing (mirrors RTL macro-cell IIR accumulators)
        a_f = 0.45
        div_ema = (1.0 - a_f) * div_ema + a_f * div_inst
        vx_ema = (1.0 - a_f) * vx_ema + a_f * vx_comp
        vy_ema = (1.0 - a_f) * vy_ema + a_f * vy_comp
        horiz_ema = (1.0 - a_f) * horiz_ema + a_f * horiz_inst
        vert_ema = (1.0 - a_f) * vert_ema + a_f * vert_inst

        pos_div = div_ema[active_mask & (div_ema > 0.0)]
        if pos_div.size >= 4:
            k_top = min(6, pos_div.size)
            peak_div = float(np.mean(np.partition(pos_div, -k_top)[-k_top:]))
        else:
            peak_div = float(np.max(pos_div)) if pos_div.size > 0 else 0.0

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

    return obs_list


# ---------------------------------------------------------------------------
# Phase 1A-Temporal (Patch 5) — Identical-Tail Occlusion Persistence Task
# ---------------------------------------------------------------------------
TEMPORAL_SCENARIO_NAMES: tuple[str, ...] = (
    "LOOM_INTO_OCCLUSION_HAZARD",
    "CROSS_OR_RECEDE_INTO_OCCLUSION_SAFE",
)

TEMPORAL_TRAIN_SEEDS: tuple[int, ...] = tuple(range(700, 720))   # 40 clips (20 H / 20 B)
TEMPORAL_TEST_SPLITS: tuple[tuple[int, ...], ...] = (
    tuple(range(800, 812)),
    tuple(range(820, 832)),
    tuple(range(840, 852)),
    tuple(range(860, 872)),
    tuple(range(880, 892)),
)  # 5 disjoint unseen splits x 24 clips = 120 unseen identical-tail clips

IDENTICAL_TAIL_START_S = 0.45
IDENTICAL_TAIL_DURATION_S = 0.60


def generate_temporal_scenario(
    scenario: str,
    seed: int = 0,
    duration_s: float = IDENTICAL_TAIL_DURATION_S,
    event_drop_rate: float | None = None,
    clutter_rate: float | None = None,
    sim_dt_s: float = 0.002,
    t_occl_s: float = IDENTICAL_TAIL_START_S,
) -> RelationalStream:
    """Generate a randomized 320x320 identical-tail temporal occlusion clip.

    The final ``150 ms`` (``[0.45, 0.60] s``) is **mathematically identical in
    distribution** across both classes (same static horizontal guardrail +
    rotating background + salt-and-pepper clutter, ZERO object events):
      - ``LOOM_INTO_OCCLUSION_HAZARD`` (HAZARD): object looms in-lane during
        ``[0.00, 0.45] s``, then enters the ``150 ms`` occlusion tail.
      - ``CROSS_OR_RECEDE_INTO_OCCLUSION_SAFE`` (BENIGN): object crosses
        laterally (50%) or recedes (50%) during ``[0.00, 0.45] s``, then enters
        the exact same-distribution ``150 ms`` occlusion tail.
    """
    if scenario not in TEMPORAL_SCENARIO_NAMES:
        raise ValueError(f"Unknown temporal scenario {scenario!r}; expected {TEMPORAL_SCENARIO_NAMES}")

    sc_offset = 70000 + TEMPORAL_SCENARIO_NAMES.index(scenario) * 10007
    rng = np.random.default_rng(seed * 997 + sc_offset + 29)
    # Tail RNG drawn identically by distribution (independent of class/pre-tail)
    tail_rng = np.random.default_rng(seed * 1301 + sc_offset + 41)

    if event_drop_rate is None:
        event_drop_rate = float(tail_rng.uniform(0.20, 0.35))
    if clutter_rate is None:
        clutter_rate = float(tail_rng.uniform(0.02, 0.05))

    imu_t, wx, wy, wz, yaw_rate_mag = _make_head_rotation(duration_s, 0.001, tail_rng)
    is_hazard = scenario == "LOOM_INTO_OCCLUSION_HAZARD"
    benign_is_cross = (not is_hazard) and bool(rng.integers(0, 2) == 0)

    ttc_lo = float(rng.uniform(0.32, 0.46))
    ttc_hi = float(rng.uniform(0.68, 0.90))
    if is_hazard:
        gt_ttc = np.where(
            imu_t < t_occl_s,
            ttc_hi - (ttc_hi - ttc_lo) * (imu_t / max(t_occl_s, 1e-6)),
            np.inf,
        )
    else:
        gt_ttc = np.full_like(imu_t, np.inf)

    ev_x_chunks: list[np.ndarray] = []
    ev_y_chunks: list[np.ndarray] = []
    ev_t_chunks: list[np.ndarray] = []
    ev_p_chunks: list[np.ndarray] = []

    def _emit_pts(
        px: np.ndarray,
        py: np.ndarray,
        t0: float,
        pol: int | np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
    ) -> None:
        if px.size == 0:
            return
        in_fov = (px >= 0.0) & (px < IRIS_SENSOR_W) & (py >= 0.0) & (py < IRIS_SENSOR_H)
        if not np.any(in_fov):
            return
        pxi = px[in_fov].astype(np.uint16)
        pyi = py[in_fov].astype(np.uint16)
        vxm = vx[in_fov]
        vym = vy[in_fov]
        spd = np.hypot(vxm, vym)
        ox = px[in_fov] - vxm * sim_dt_s
        oy = py[in_fov] - vym * sim_dt_s
        dist = np.hypot(np.rint(px[in_fov]) - ox, np.rint(py[in_fov]) - oy)
        frac = np.clip(dist / np.maximum(spd * sim_dt_s, 1e-6), 0.0, 1.0)
        ts = np.clip(
            np.rint((t0 + frac * sim_dt_s) * 1e6).astype(np.int64),
            0,
            int(round(duration_s * 1e6)),
        )
        ps = np.full(pxi.size, int(pol), dtype=np.int8) if np.isscalar(pol) else np.asarray(pol, dtype=np.int8)[in_fov]
        ev_x_chunks.append(pxi)
        ev_y_chunks.append(pyi)
        ev_t_chunks.append(ts)
        ev_p_chunks.append(ps)

    # Background grid (drawn identically from tail_rng)
    n_bg_axis = int(tail_rng.integers(9, 12))
    xs_g = np.linspace(12.0, IRIS_SENSOR_W - 12.0, n_bg_axis)
    ys_g = np.linspace(12.0, IRIS_SENSOR_H - 12.0, n_bg_axis)
    gxx, gyy = np.meshgrid(xs_g, ys_g)
    bg_x = np.clip(gxx.ravel() + tail_rng.uniform(-5.0, 5.0, size=gxx.size), 2.0, IRIS_SENSOR_W - 2.0)
    bg_y = np.clip(gyy.ravel() + tail_rng.uniform(-5.0, 5.0, size=gyy.size), 2.0, IRIS_SENSOR_H - 2.0)
    bg_pol = tail_rng.choice(np.array([-1, 1], dtype=np.int8), size=bg_x.size)
    bg_last_px = np.rint(bg_x).astype(np.int32)
    bg_last_py = np.rint(bg_y).astype(np.int32)

    # Pre-tail looming / receding patch
    size_scale = float(rng.uniform(0.82, 1.18))
    hz_cx = PRINCIPAL_X + float(rng.uniform(-28.0, 28.0))
    hz_cy = PRINCIPAL_Y + float(rng.uniform(-28.0, 28.0))
    n_hz = int(rng.integers(92, 120))
    hz_r_min = 14.0 * size_scale
    hz_r_max = 72.0 * size_scale
    hz_r_respawn = 88.0 * size_scale
    hz_ang = rng.uniform(0.0, 2.0 * np.pi, size=n_hz)
    hz_rad = rng.uniform(hz_r_min, hz_r_max, size=n_hz)
    hz_x = hz_cx + hz_rad * np.cos(hz_ang)
    hz_y = hz_cy + hz_rad * np.sin(hz_ang)
    hz_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_hz)
    hz_last_px = np.rint(hz_x).astype(np.int32)
    hz_last_py = np.rint(hz_y).astype(np.int32)
    recede_div = -float(rng.uniform(0.65, 1.10))

    # Pre-tail lateral crossing object
    cross_dir = float(rng.choice([-1.0, 1.0]))
    cross_x0 = float(rng.uniform(10.0, 70.0)) if cross_dir > 0 else float(rng.uniform(250.0, 310.0))
    cross_y0 = float(rng.choice([rng.uniform(44.0, 96.0), rng.uniform(224.0, 276.0)]))
    cross_speed = float(rng.uniform(200.0, 420.0)) * cross_dir
    cross_hw = float(rng.uniform(14.0, 34.0))
    cross_hh = float(rng.uniform(12.0, 28.0))
    n_cross = int(rng.integers(48, 72))
    cross_px = cross_x0 + rng.uniform(-cross_hw, cross_hw, size=n_cross)
    cross_py = cross_y0 + rng.uniform(-cross_hh, cross_hh, size=n_cross)
    cross_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_cross)
    cr_last_px = np.rint(cross_px).astype(np.int32)
    cr_last_py = np.rint(cross_py).astype(np.int32)

    # Identical-distribution occlusion guardrail (active during [t_occl_s, duration_s])
    bar_y0 = 195.0 + float(tail_rng.uniform(-20.0, 20.0))
    bar_thick = float(tail_rng.uniform(6.0, 15.0))
    bar_x_lo = float(tail_rng.uniform(25.0, 52.0))
    bar_x_hi = float(tail_rng.uniform(268.0, 295.0))
    n_bar = int(tail_rng.integers(80, 100))
    bar_x_base = np.linspace(bar_x_lo, bar_x_hi, n_bar) + tail_rng.uniform(-1.5, 1.5, size=n_bar)
    keep_bar = np.ones(n_bar, dtype=bool)
    for _ in range(int(tail_rng.integers(1, 3))):
        g_center = float(tail_rng.uniform(bar_x_lo + 25.0, bar_x_hi - 25.0))
        keep_bar &= np.abs(bar_x_base - g_center) > float(tail_rng.uniform(5.0, 12.0))
    bar_x = bar_x_base[keep_bar]
    bar_y = bar_y0 + tail_rng.uniform(-0.5 * bar_thick, 0.5 * bar_thick, size=bar_x.size)
    bar_last_px = np.rint(bar_x).astype(np.int32)
    bar_last_py = np.rint(bar_y).astype(np.int32)

    n_steps = int(round(duration_s / sim_dt_s))
    for step in range(n_steps):
        t0 = step * sim_dt_s
        t_mid = t0 + 0.5 * sim_dt_s
        wx_i = float(np.interp(t_mid, imu_t, wx))
        wy_i = float(np.interp(t_mid, imu_t, wy))
        wz_i = float(np.interp(t_mid, imu_t, wz))
        in_tail = t_mid >= t_occl_s

        # Background rotational flow (identical distribution in tail)
        vx_b, vy_b = pinhole_rotational_flow(bg_x, bg_y, wx_i, wy_i, wz_i)
        bg_x += vx_b * sim_dt_s
        bg_y += vy_b * sim_dt_s
        oob_b = (bg_x < 0.0) | (bg_x >= IRIS_SENSOR_W) | (bg_y < 0.0) | (bg_y >= IRIS_SENSOR_H)
        if np.any(oob_b):
            bg_x[oob_b] = np.mod(bg_x[oob_b], float(IRIS_SENSOR_W))
            bg_y[oob_b] = np.mod(bg_y[oob_b], float(IRIS_SENSOR_H))
            bg_last_px[oob_b] = np.rint(bg_x[oob_b]).astype(np.int32)
            bg_last_py[oob_b] = np.rint(bg_y[oob_b]).astype(np.int32)
        px_b = np.clip(np.rint(bg_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
        py_b = np.clip(np.rint(bg_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
        moved_b = (px_b != bg_last_px) | (py_b != bg_last_py)
        if not in_tail and (is_hazard or not benign_is_cross):
            moved_b &= np.hypot(px_b - hz_cx, py_b - hz_cy) >= hz_r_respawn
        if np.any(moved_b):
            _emit_pts(bg_x[moved_b], bg_y[moved_b], t0, bg_pol[moved_b], vx_b[moved_b], vy_b[moved_b])
            bg_last_px[moved_b] = px_b[moved_b]
            bg_last_py[moved_b] = py_b[moved_b]

        if not in_tail:
            if is_hazard or (not benign_is_cross):
                vx_rh, vy_rh = pinhole_rotational_flow(hz_x, hz_y, wx_i, wy_i, wz_i)
                div_cur = (1.0 / max(float(np.interp(t_mid, imu_t, gt_ttc)), 0.25)) if is_hazard else recede_div
                vxh = vx_rh + (hz_x - hz_cx) * div_cur
                vyh = vy_rh + (hz_y - hz_cy) * div_cur
                hz_x += vxh * sim_dt_s
                hz_y += vyh * sim_dt_s
                in_fov = (hz_x >= 0.0) & (hz_x < IRIS_SENSOR_W) & (hz_y >= 0.0) & (hz_y < IRIS_SENSOR_H)
                px_h = np.clip(np.rint(hz_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
                py_h = np.clip(np.rint(hz_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
                moved_h = in_fov & ((px_h != hz_last_px) | (py_h != hz_last_py))
                if np.any(moved_h):
                    _emit_pts(hz_x[moved_h], hz_y[moved_h], t0, hz_pol[moved_h], vxh[moved_h], vyh[moved_h])
                    hz_last_px[moved_h] = px_h[moved_h]
                    hz_last_py[moved_h] = py_h[moved_h]
                rad = np.hypot(hz_x - hz_cx, hz_y - hz_cy)
                respawn = (~in_fov) | (rad > hz_r_respawn) | (rad < 8.0 * size_scale)
                if np.any(respawn):
                    a = rng.uniform(0.0, 2.0 * np.pi, size=int(np.sum(respawn)))
                    r = rng.uniform(hz_r_min, 0.65 * hz_r_max, size=a.size)
                    hz_x[respawn] = hz_cx + r * np.cos(a)
                    hz_y[respawn] = hz_cy + r * np.sin(a)
                    hz_last_px[respawn] = np.rint(hz_x[respawn]).astype(np.int32)
                    hz_last_py[respawn] = np.rint(hz_y[respawn]).astype(np.int32)
            else:
                vx_rc, vy_rc = pinhole_rotational_flow(cross_px, cross_py, wx_i, wy_i, wz_i)
                vxc = vx_rc + cross_speed
                cross_px += vxc * sim_dt_s
                cross_py += vy_rc * sim_dt_s
                oob_c = (cross_px < 0.0) | (cross_px >= IRIS_SENSOR_W)
                if np.any(oob_c):
                    cross_px[oob_c] = np.mod(cross_px[oob_c], float(IRIS_SENSOR_W))
                    cr_last_px[oob_c] = np.rint(cross_px[oob_c]).astype(np.int32)
                off_y = np.abs(cross_py - cross_y0) > max(20.0, 1.2 * cross_hh)
                if np.any(off_y):
                    cross_py[off_y] = cross_y0 + rng.uniform(-cross_hh, cross_hh, size=int(np.sum(off_y)))
                    cr_last_py[off_y] = np.rint(cross_py[off_y]).astype(np.int32)
                px_c = np.clip(np.rint(cross_px).astype(np.int32), 0, IRIS_SENSOR_W - 1)
                py_c = np.clip(np.rint(cross_py).astype(np.int32), 0, IRIS_SENSOR_H - 1)
                mv_c = (px_c != cr_last_px) | (py_c != cr_last_py)
                if np.any(mv_c):
                    _emit_pts(cross_px[mv_c], cross_py[mv_c], t0, cross_pol[mv_c], vxc[mv_c], vy_rc[mv_c])
                    cr_last_px[mv_c] = px_c[mv_c]
                    cr_last_py[mv_c] = py_c[mv_c]
        else:
            # Identical-distribution 150 ms static-barrier occlusion tail (ZERO object events)
            vx_rb, vy_rb = pinhole_rotational_flow(bar_x, bar_y, wx_i, wy_i, wz_i)
            bar_x = bar_x + vx_rb * sim_dt_s
            bar_y = bar_y + vy_rb * sim_dt_s
            oob_bar = ~((bar_x >= bar_x_lo) & (bar_x <= bar_x_hi) & (bar_y >= 0.0) & (bar_y < IRIS_SENSOR_H))
            if np.any(oob_bar):
                bar_x[oob_bar] = tail_rng.uniform(bar_x_lo, bar_x_hi, size=int(np.sum(oob_bar)))
                bar_y[oob_bar] = bar_y0 + tail_rng.uniform(-0.5 * bar_thick, 0.5 * bar_thick, size=int(np.sum(oob_bar)))
                bar_last_px[oob_bar] = np.rint(bar_x[oob_bar]).astype(np.int32)
                bar_last_py[oob_bar] = np.rint(bar_y[oob_bar]).astype(np.int32)
            far_y = np.abs(bar_y - bar_y0) > max(12.0, bar_thick)
            if np.any(far_y):
                bar_y[far_y] = bar_y0 + tail_rng.uniform(-0.5 * bar_thick, 0.5 * bar_thick, size=int(np.sum(far_y)))
                bar_last_py[far_y] = np.rint(bar_y[far_y]).astype(np.int32)
            px_br = np.clip(np.rint(bar_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_br = np.clip(np.rint(bar_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            moved_br = (px_br != bar_last_px) | (py_br != bar_last_py)
            if np.any(moved_br):
                _emit_pts(bar_x[moved_br], bar_y[moved_br], t0, -1, vx_rb[moved_br], vy_rb[moved_br])
                bar_last_px[moved_br] = px_br[moved_br]
                bar_last_py[moved_br] = py_br[moved_br]

    all_x = np.concatenate(ev_x_chunks)
    all_y = np.concatenate(ev_y_chunks)
    all_t = np.concatenate(ev_t_chunks)
    all_p = np.concatenate(ev_p_chunks)

    # Split [0, t_occl_s) and [t_occl_s, duration_s] so pre-tail event count and
    # RNG draws can NEVER leak into the identical 150 ms occlusion tail.
    t_occl_us = int(round(t_occl_s * 1e6))
    dur_us = int(round(duration_s * 1e6))
    pre_mask = all_t < t_occl_us
    tail_mask = ~pre_mask
    pre_x, pre_y, pre_t, pre_p = all_x[pre_mask], all_y[pre_mask], all_t[pre_mask], all_p[pre_mask]
    tl_x, tl_y, tl_t, tl_p = all_x[tail_mask], all_y[tail_mask], all_t[tail_mask], all_p[tail_mask]

    if event_drop_rate > 0.0:
        keep_pre = rng.random(pre_t.size) >= event_drop_rate
        pre_x, pre_y, pre_t, pre_p = pre_x[keep_pre], pre_y[keep_pre], pre_t[keep_pre], pre_p[keep_pre]
        keep_tl = tail_rng.random(tl_t.size) >= event_drop_rate
        tl_x, tl_y, tl_t, tl_p = tl_x[keep_tl], tl_y[keep_tl], tl_t[keep_tl], tl_p[keep_tl]

    if clutter_rate > 0.0:
        n_clut_pre = max(1, int(round(pre_t.size * clutter_rate)))
        pre_x = np.concatenate([pre_x, rng.integers(0, IRIS_SENSOR_W, size=n_clut_pre, dtype=np.uint16)])
        pre_y = np.concatenate([pre_y, rng.integers(0, IRIS_SENSOR_H, size=n_clut_pre, dtype=np.uint16)])
        pre_t = np.concatenate([pre_t, rng.integers(0, max(1, t_occl_us), size=n_clut_pre, dtype=np.int64)])
        pre_p = np.concatenate([pre_p, rng.choice(np.array([-1, 1], dtype=np.int8), size=n_clut_pre)])

        n_clut_tl = max(1, int(round(tl_t.size * clutter_rate)))
        tl_x = np.concatenate([tl_x, tail_rng.integers(0, IRIS_SENSOR_W, size=n_clut_tl, dtype=np.uint16)])
        tl_y = np.concatenate([tl_y, tail_rng.integers(0, IRIS_SENSOR_H, size=n_clut_tl, dtype=np.uint16)])
        tl_t = np.concatenate([tl_t, tail_rng.integers(t_occl_us, dur_us + 1, size=n_clut_tl, dtype=np.int64)])
        tl_p = np.concatenate([tl_p, tail_rng.choice(np.array([-1, 1], dtype=np.int8), size=n_clut_tl)])

    all_x = np.concatenate([pre_x, tl_x])
    all_y = np.concatenate([pre_y, tl_y])
    all_t = np.concatenate([pre_t, tl_t])
    all_p = np.concatenate([pre_p, tl_p])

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
