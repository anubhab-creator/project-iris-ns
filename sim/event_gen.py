"""Project IRIS-NS — Synthetic 320x320 Event Stream & 6-Axis IMU Generator.

Generates asynchronous event streams ``(x, y, t_us, p)`` synchronized with
6-axis IMU gyroscope samples ``(wx, wy, wz)`` (rad/s) for Phase 0 validation:

1. ``head_turn_only``:
   Textured background undergoing pure camera head rotation (100-200 deg/s
   yaw/pitch + walking bob) with NO looming hazard.
2. ``looming_with_rotation``:
   Radially expanding hazard (ground-truth TTC decreasing from 1.5 s to 0.25 s)
   superimposed on simultaneous head rotation (120 deg/s) plus 20% random
   event drop.

Camera model: pinhole sensor, 320x320 px, focal length f = 250 px,
principal point (cx, cy) = (160, 160).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.iris_types import IRIS_SENSOR_H, IRIS_SENSOR_W

FOCAL_LENGTH_PX = 250.0
PRINCIPAL_X = IRIS_SENSOR_W * 0.5
PRINCIPAL_Y = IRIS_SENSOR_H * 0.5


@dataclass
class EventStream:
    """Container for an asynchronous event stream and synchronized IMU gyro."""

    scenario: str
    duration_s: float
    focal_length_px: float
    # Events: 1-D arrays sorted by timestamp
    x: np.ndarray        # uint16 [N] pixel column in 0..319
    y: np.ndarray        # uint16 [N] pixel row in 0..319
    t_us: np.ndarray     # int64  [N] microsecond timestamp in 0..duration*1e6
    p: np.ndarray        # int8   [N] polarity in {-1, +1}
    # Synchronized IMU gyroscope (sampled at imu_dt_s, default 1 kHz)
    imu_t_s: np.ndarray  # float64 [M] timestamp in seconds
    wx: np.ndarray       # float64 [M] pitch rate (rad/s)
    wy: np.ndarray       # float64 [M] yaw rate (rad/s)
    wz: np.ndarray       # float64 [M] roll rate (rad/s)
    # Ground-truth TTC sampled on imu_t_s (np.inf when no hazard is present)
    gt_ttc_s: np.ndarray  # float64 [M]
    hazard_center: tuple[float, float] | None = None
    event_drop_rate: float = 0.0


def pinhole_rotational_flow(
    x: np.ndarray | float,
    y: np.ndarray | float,
    wx: np.ndarray | float,
    wy: np.ndarray | float,
    wz: np.ndarray | float,
    f: float = FOCAL_LENGTH_PX,
    cx: float = PRINCIPAL_X,
    cy: float = PRINCIPAL_Y,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute pinhole camera rotational optical flow (px/s).

    Using normalized image coordinates ``x_n = (x - cx) / f``, ``y_n = (y - cy) / f``:
        v_x = f * ( x_n * y_n * wx - (1 + x_n^2) * wy + y_n * wz )
        v_y = f * ( (1 + y_n^2) * wx - x_n * y_n * wy - x_n * wz )
    """
    xn = (np.asarray(x, dtype=np.float64) - cx) / f
    yn = (np.asarray(y, dtype=np.float64) - cy) / f
    vx = f * (xn * yn * wx - (1.0 + xn * xn) * wy + yn * wz)
    vy = f * ((1.0 + yn * yn) * wx - xn * yn * wy - xn * wz)
    return vx, vy


def _make_imu_profile(
    scenario: str,
    duration_s: float,
    imu_dt_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synchronized gyro (wx, wy, wz) and ground-truth TTC profiles."""
    t = np.arange(0.0, duration_s + 0.5 * imu_dt_s, imu_dt_s, dtype=np.float64)
    if scenario == "head_turn_only":
        # Pure camera head rotation: 100-200 deg/s yaw/pitch + walking bob
        yaw_deg_s = 150.0 + 45.0 * np.sin(2.0 * np.pi * 1.1 * t)
        pitch_deg_s = 35.0 * np.sin(2.0 * np.pi * 2.0 * t)  # walking bob (~2 Hz)
        roll_deg_s = 15.0 * np.cos(2.0 * np.pi * 1.0 * t)
        wx = np.deg2rad(pitch_deg_s)
        wy = np.deg2rad(yaw_deg_s)
        wz = np.deg2rad(roll_deg_s)
        gt_ttc_s = np.full_like(t, np.inf)
    elif scenario == "looming_with_rotation":
        # Simultaneous head rotation (~120 deg/s yaw) + looming hazard
        # Ground-truth TTC decreases monotonically from 1.5 s to 0.25 s.
        yaw_deg_s = 120.0 + 8.0 * np.sin(2.0 * np.pi * 0.7 * t)
        pitch_deg_s = 10.0 * np.sin(2.0 * np.pi * 2.0 * t)
        roll_deg_s = 4.0 * np.cos(2.0 * np.pi * 0.5 * t)
        wx = np.deg2rad(pitch_deg_s)
        wy = np.deg2rad(yaw_deg_s)
        wz = np.deg2rad(roll_deg_s)
        gt_ttc_s = 1.5 - (1.5 - 0.25) * (t / duration_s)
    else:
        raise ValueError(f"Unknown scenario: {scenario!r}")
    return t, wx, wy, wz, gt_ttc_s


def generate_scenario(
    scenario: str,
    duration_s: float = 1.0,
    seed: int = 42,
    imu_dt_s: float = 0.001,
    event_drop_rate: float | None = None,
    sim_dt_s: float = 0.001,
) -> EventStream:
    """Generate a synthetic asynchronous event stream with synchronized IMU.

    Every textured feature physically moves across the 320x320 focal plane
    according to the true optical flow field:
    - Background features move at ``v_rot(x, y)`` (pinhole rotation Jacobian).
    - Looming hazard features move at ``v_rot(x, y) + (r / TTC(t))``.

    Each feature emits events ``(x, y, t_us, p)`` along its real trajectory,
    enabling blind event-only optical flow estimation in Tier 1.
    """
    rng = np.random.default_rng(seed)
    if event_drop_rate is None:
        event_drop_rate = 0.20 if scenario == "looming_with_rotation" else 0.0

    imu_t, wx, wy, wz, gt_ttc = _make_imu_profile(scenario, duration_s, imu_dt_s)

    # Background textured feature grid (16x16 stratified across 320x320)
    n_bg_per_axis = 16
    xs_g = np.linspace(12.0, IRIS_SENSOR_W - 12.0, n_bg_per_axis)
    ys_g = np.linspace(12.0, IRIS_SENSOR_H - 12.0, n_bg_per_axis)
    gx, gy = np.meshgrid(xs_g, ys_g)
    bg_x = (gx.ravel() + rng.uniform(-5.0, 5.0, size=gx.size)).astype(np.float64)
    bg_y = (gy.ravel() + rng.uniform(-5.0, 5.0, size=gy.size)).astype(np.float64)
    bg_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=bg_x.size)

    # Optional looming hazard patch (centered near image center)
    hazard_center: tuple[float, float] | None = None
    hz_x = np.empty(0, dtype=np.float64)
    hz_y = np.empty(0, dtype=np.float64)
    hz_pol = np.empty(0, dtype=np.int8)
    if scenario == "looming_with_rotation":
        hazard_center = (160.0, 160.0)
        # Seed a dense grid of textured hazard features over a radius ~75 px
        # patch; in the sensor frame each feature physically moves at
        # v_rot(x, y) + v_loom(x, y) and respawns when exiting the patch window.
        n_rings = 6
        radii = np.linspace(18.0, 88.0, n_rings)
        hx_list, hy_list = [], []
        for r in radii:
            n_pts = max(12, int(round(2.0 * np.pi * r / 11.0)))
            ang = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
            ang += rng.uniform(-0.08, 0.08, size=n_pts)
            hx_list.append(hazard_center[0] + r * np.cos(ang))
            hy_list.append(hazard_center[1] + r * np.sin(ang))
        hz_x = np.concatenate(hx_list)
        hz_y = np.concatenate(hy_list)
        hz_pol = rng.choice(np.array([-1, 1], dtype=np.int8), size=hz_x.size)

    ev_x_chunks: list[np.ndarray] = []
    ev_y_chunks: list[np.ndarray] = []
    ev_t_chunks: list[np.ndarray] = []
    ev_p_chunks: list[np.ndarray] = []

    # Track last emitted integer pixel per feature to emit ~1 event per pixel crossing
    bg_last_px = np.rint(bg_x).astype(np.int32)
    bg_last_py = np.rint(bg_y).astype(np.int32)
    hz_last_px = np.rint(hz_x).astype(np.int32)
    hz_last_py = np.rint(hz_y).astype(np.int32)

    n_steps = int(round(duration_s / sim_dt_s))
    for step in range(n_steps):
        t_now = (step + 1) * sim_dt_s
        t_mid = t_now - 0.5 * sim_dt_s
        wx_i = float(np.interp(t_mid, imu_t, wx))
        wy_i = float(np.interp(t_mid, imu_t, wy))
        wz_i = float(np.interp(t_mid, imu_t, wz))
        ttc_i = float(np.interp(t_mid, imu_t, gt_ttc))

        # --- Background pure rotational flow ---
        vx_bg, vy_bg = pinhole_rotational_flow(bg_x, bg_y, wx_i, wy_i, wz_i)
        bg_x += vx_bg * sim_dt_s
        bg_y += vy_bg * sim_dt_s

        # Wrap features leaving the FOV smoothly
        oob_bg = (bg_x < 0.0) | (bg_x >= IRIS_SENSOR_W) | (bg_y < 0.0) | (bg_y >= IRIS_SENSOR_H)
        if np.any(oob_bg):
            bg_x[oob_bg] = np.mod(bg_x[oob_bg], float(IRIS_SENSOR_W))
            bg_y[oob_bg] = np.mod(bg_y[oob_bg], float(IRIS_SENSOR_H))
            bg_last_px[oob_bg] = np.rint(bg_x[oob_bg]).astype(np.int32)
            bg_last_py[oob_bg] = np.rint(bg_y[oob_bg]).astype(np.int32)

        px_bg = np.clip(np.rint(bg_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
        py_bg = np.clip(np.rint(bg_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
        moved_bg = (px_bg != bg_last_px) | (py_bg != bg_last_py)
        # An opaque looming hazard occludes background events behind it.
        if hazard_center is not None:
            occluded = np.hypot(px_bg - hazard_center[0], py_bg - hazard_center[1]) < 96.0
            moved_bg = moved_bg & (~occluded)
        if np.any(moved_bg):
            idx = np.nonzero(moved_bg)[0]
            # Exact linear interpolation of pixel-crossing time inside step
            speed_bg = np.hypot(vx_bg[idx], vy_bg[idx])
            frac_bg = np.clip(
                np.hypot(px_bg[idx] - (bg_x[idx] - vx_bg[idx] * sim_dt_s),
                         py_bg[idx] - (bg_y[idx] - vy_bg[idx] * sim_dt_s))
                / np.maximum(speed_bg * sim_dt_s, 1e-6),
                0.0,
                1.0,
            )
            ts_us = np.clip(
                np.rint(((t_now - sim_dt_s) + frac_bg * sim_dt_s) * 1e6).astype(np.int64),
                0,
                int(round(duration_s * 1e6)),
            )
            ev_x_chunks.append(px_bg[idx].astype(np.uint16))
            ev_y_chunks.append(py_bg[idx].astype(np.uint16))
            ev_t_chunks.append(ts_us)
            ev_p_chunks.append(bg_pol[idx])
            bg_last_px[idx] = px_bg[idx]
            bg_last_py[idx] = py_bg[idx]

        # --- Looming hazard: true pixel motion = v_rot + v_loom ---
        if hazard_center is not None and np.isfinite(ttc_i) and ttc_i > 0.0:
            vx_rot_h, vy_rot_h = pinhole_rotational_flow(hz_x, hz_y, wx_i, wy_i, wz_i)
            vx_loom = (hz_x - hazard_center[0]) / ttc_i
            vy_loom = (hz_y - hazard_center[1]) / ttc_i
            hz_x += (vx_rot_h + vx_loom) * sim_dt_s
            hz_y += (vy_rot_h + vy_loom) * sim_dt_s

            # Emit events for features that crossed a pixel boundary inside the FOV
            in_fov = (
                (hz_x >= 0.0)
                & (hz_x < IRIS_SENSOR_W)
                & (hz_y >= 0.0)
                & (hz_y < IRIS_SENSOR_H)
            )
            px_hz = np.clip(np.rint(hz_x).astype(np.int32), 0, IRIS_SENSOR_W - 1)
            py_hz = np.clip(np.rint(hz_y).astype(np.int32), 0, IRIS_SENSOR_H - 1)
            moved_hz = in_fov & ((px_hz != hz_last_px) | (py_hz != hz_last_py))
            if np.any(moved_hz):
                idx = np.nonzero(moved_hz)[0]
                vxh = vx_rot_h[idx] + vx_loom[idx]
                vyh = vy_rot_h[idx] + vy_loom[idx]
                speed_hz = np.hypot(vxh, vyh)
                frac_hz = np.clip(
                    np.hypot(px_hz[idx] - (hz_x[idx] - vxh * sim_dt_s),
                             py_hz[idx] - (hz_y[idx] - vyh * sim_dt_s))
                    / np.maximum(speed_hz * sim_dt_s, 1e-6),
                    0.0,
                    1.0,
                )
                ts_us = np.clip(
                    np.rint(((t_now - sim_dt_s) + frac_hz * sim_dt_s) * 1e6).astype(np.int64),
                    0,
                    int(round(duration_s * 1e6)),
                )
                ev_x_chunks.append(px_hz[idx].astype(np.uint16))
                ev_y_chunks.append(py_hz[idx].astype(np.uint16))
                ev_t_chunks.append(ts_us)
                ev_p_chunks.append(hz_pol[idx])
                hz_last_px[idx] = px_hz[idx]
                hz_last_py[idx] = py_hz[idx]

            # Periodically respawn features that drifted beyond the hazard patch
            # (keeps hazard textured across the full 1.0 s window while every
            # active track moves at exact v_rot + v_loom).
            rad_h = np.hypot(hz_x - hazard_center[0], hz_y - hazard_center[1])
            respawn = (~in_fov) | (rad_h > 105.0)
            if np.any(respawn):
                r_new = rng.uniform(16.0, 90.0, size=int(np.sum(respawn)))
                a_new = rng.uniform(0.0, 2.0 * np.pi, size=r_new.size)
                hz_x[respawn] = hazard_center[0] + r_new * np.cos(a_new)
                hz_y[respawn] = hazard_center[1] + r_new * np.sin(a_new)
                hz_last_px[respawn] = np.rint(hz_x[respawn]).astype(np.int32)
                hz_last_py[respawn] = np.rint(hz_y[respawn]).astype(np.int32)

    all_x = np.concatenate(ev_x_chunks)
    all_y = np.concatenate(ev_y_chunks)
    all_t = np.concatenate(ev_t_chunks)
    all_p = np.concatenate(ev_p_chunks)

    if event_drop_rate > 0.0:
        keep_mask = rng.random(all_t.size) >= event_drop_rate
        all_x = all_x[keep_mask]
        all_y = all_y[keep_mask]
        all_t = all_t[keep_mask]
        all_p = all_p[keep_mask]

    order = np.argsort(all_t, kind="mergesort")
    return EventStream(
        scenario=scenario,
        duration_s=duration_s,
        focal_length_px=FOCAL_LENGTH_PX,
        x=all_x[order],
        y=all_y[order],
        t_us=all_t[order],
        p=all_p[order],
        imu_t_s=imu_t,
        wx=wx,
        wy=wy,
        wz=wz,
        gt_ttc_s=gt_ttc,
        hazard_center=hazard_center,
        event_drop_rate=event_drop_rate,
    )
