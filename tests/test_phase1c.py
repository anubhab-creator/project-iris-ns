"""Automated pytest suite for Project IRIS-NS Phase 1C (DSEC-Detection)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sim.dsec_loader import (
    DSEC_VERT_PAD,
    TRACK_DTYPE,
    bin_dsec_coords,
    compute_bbox_scale_ttc,
    estimate_ego_gyro_ransac,
    load_dsec_sequence,
    normalize_polarity,
    write_synthetic_dsec_sequence,
)
from sim.event_gen import FOCAL_LENGTH_PX, pinhole_rotational_flow
from sim.run_phase1c_dsec import evaluate_dsec_sequence
from sim.tier1_divergence import estimate_bilateral_foe_bg


def test_dsec_640x480_to_320x320_binning_and_polarity() -> None:
    x_raw = np.array([0, 1, 200, 639], dtype=np.uint16)
    y_raw = np.array([0, 1, 240, 479], dtype=np.uint16)

    # Exact bit-shift binning without vertical pad
    xb0, yb0 = bin_dsec_coords(x_raw, y_raw, center_y=False)
    assert np.array_equal(xb0, np.array([0, 0, 100, 319], dtype=np.uint16))
    assert np.array_equal(yb0, np.array([0, 0, 120, 239], dtype=np.uint16))

    # Centered inside 320x320 with +40 px letterbox pad
    xb1, yb1 = bin_dsec_coords(x_raw, y_raw, center_y=True)
    assert np.array_equal(xb1, xb0)
    assert np.array_equal(yb1, yb0 + DSEC_VERT_PAD)
    assert int(yb1.max()) < 320

    # Polarity normalization {0, 1} -> {-1, +1}
    assert np.array_equal(
        normalize_polarity(np.array([0, 1, 0, -1, 1], dtype=np.int8)),
        np.array([-1, 1, -1, -1, 1], dtype=np.int8),
    )


def test_bbox_scale_rate_gt_ttc() -> None:
    # Linearly expanding bbox: s(t) = 20 + 20*t  => ds/dt = 20 => TTC(0.5s) = 30/20 = 1.5 s
    rows = []
    for t_s in np.linspace(0.0, 1.0, 21):
        s_raw = 2.0 * (20.0 + 20.0 * t_s)  # 640x480 raw size -> bins to 20 + 20*t
        rows.append((int(round(t_s * 1e6)), 200.0, 150.0, s_raw, s_raw, 2, 0.95, 7))
    tracks_raw = np.array(rows, dtype=TRACK_DTYPE)
    series = compute_bbox_scale_ttc(tracks_raw, t_offset_us=5000, t0_us=5000)
    assert 7 in series
    tr = series[7]
    # At t = 0.5 s (index 10): exact TTC_gt = 1.5 s
    assert abs(tr.ttc_gt_s[10] - 1.5) < 0.05


def test_ransac_ego_motion_fallback_without_imu() -> None:
    xs = (np.arange(16, dtype=np.float64) + 0.5) * 20.0
    ys = (np.arange(16, dtype=np.float64) + 0.5) * 20.0
    gx, gy = np.meshgrid(xs, ys)
    wx_true, wy_true, wz_true = 0.15, -0.42, 0.08
    vx, vy = pinhole_rotational_flow(gx, gy, wx_true, wy_true, wz_true, f=FOCAL_LENGTH_PX)
    # Corrupt 15% of cells with foreground hazard outliers
    rng = np.random.default_rng(9)
    outliers = rng.random(gx.shape) < 0.15
    vx = np.where(outliers, vx + 350.0, vx)
    vy = np.where(outliers, vy - 280.0, vy)
    valid = np.ones_like(gx, dtype=bool)

    wx_e, wy_e, wz_e = estimate_ego_gyro_ransac(gx, gy, vx, vy, valid, f=FOCAL_LENGTH_PX, seed=3)
    assert abs(wx_e - wx_true) < 0.03
    assert abs(wy_e - wy_true) < 0.03
    assert abs(wz_e - wz_true) < 0.03


def test_synthetic_dsec_roundtrip_and_end_to_end_pipeline(tmp_path: Path) -> None:
    seq_dir = write_synthetic_dsec_sequence(tmp_path / "dsec_street", duration_s=0.50, seed=42, force_npz=True)
    seq = load_dsec_sequence(seq_dir, max_duration_s=0.50)

    assert not seq.has_real_imu
    assert seq.raw_event_count > 10_000
    assert seq.hot_pixels_removed >= 4
    assert int(seq.x.max()) < 320 and int(seq.y.max()) < 320
    assert set(np.unique(seq.p)).issubset({-1, 1})
    assert {1, 2}.issubset(set(seq.tracks.keys()))

    res = evaluate_dsec_sequence(seq)
    assert res.used_ego_fallback is True
    assert res.wfst_stalls == 0
    assert res.t_s.size >= 40
    assert 0.0 <= res.wakeup_duty_cycle <= 1.0
    assert len(res.iris_pred_codes) == res.t_s.size


def test_bilateral_foe_background_subtraction() -> None:
    xs = (np.arange(16, dtype=np.float64) + 0.5) * 20.0
    ys = (np.arange(16, dtype=np.float64) + 0.5) * 20.0
    gx, gy = np.meshgrid(xs, ys)
    active = np.ones((16, 16), dtype=bool)

    # 1. Pure bilateral forward ego-translation radial outflow (div_half = 1.4 s^-1)
    div_true = 1.4
    vx_fwd = (gx - 160.0) * div_true
    div_fwd = np.full((16, 16), div_true, dtype=np.float64)
    foe_bg = estimate_bilateral_foe_bg(vx_fwd, div_fwd, active)
    assert foe_bg > 1.0
    div_excess = np.maximum(0.0, div_fwd - foe_bg)
    assert float(np.max(div_excess)) < 0.25

    # 2. Single-sided peripheral looming hazard (right side only) -> MUST NOT erase threat
    vx_one = np.zeros((16, 16), dtype=np.float64)
    div_one = np.zeros((16, 16), dtype=np.float64)
    vx_one[4:12, 11:16] = 85.0
    div_one[4:12, 11:16] = 2.0
    active_one = np.zeros((16, 16), dtype=bool)
    active_one[4:12, 11:16] = True
    assert estimate_bilateral_foe_bg(vx_one, div_one, active_one) == 0.0

    # 3. Pure camera yaw rotation (both borders move in same direction) -> div_foe_bg == 0.0
    vx_yaw = np.full((16, 16), 90.0, dtype=np.float64)
    div_yaw = np.full((16, 16), 1.0, dtype=np.float64)
    assert estimate_bilateral_foe_bg(vx_yaw, div_yaw, active) == 0.0
