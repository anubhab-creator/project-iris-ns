"""Automated pytest suite for Project IRIS-NS Phase 2A (EV-IMO2v2 Loader).

Uses a tiny synthetic EV-IMO2v2-schema fixture so CI runs fast with 0 skipped
tests and zero multi-GB dataset downloads.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sim.evimo2_loader import (
    DEFAULT_R_CAM_IMU,
    EVIMO2_CROP_X_OFF,
    EVIMO2_CROP_Y_OFF,
    EVIMO2_SCALE,
    GT_LOOMING_HAZARD,
    align_imu_to_camera,
    load_evimo2_sequence,
    project_events_center_crop,
    scale_intrinsics,
    sample_window_gt_labels,
    write_synthetic_evimo2_sequence,
)
from sim.run_phase2a_evimo2 import extract_evimo2_stage1_observations
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import WfstParser


def test_evimo2_intrinsic_ray_invariance() -> None:
    """Normalized pinhole rays must be identical before vs. after 640x480 -> 320x320 crop+scale."""
    K_raw = np.array(
        [[556.573975, 0.0, 321.846008], [0.0, 556.086975, 225.617996], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    intr = scale_intrinsics(K_raw)

    assert abs(intr.fx - K_raw[0, 0] * EVIMO2_SCALE) < 1e-12
    assert abs(intr.fy - K_raw[1, 1] * EVIMO2_SCALE) < 1e-12
    assert abs(intr.cx - (K_raw[0, 2] - EVIMO2_CROP_X_OFF) * EVIMO2_SCALE) < 1e-12
    assert abs(intr.cy - (K_raw[1, 2] - EVIMO2_CROP_Y_OFF) * EVIMO2_SCALE) < 1e-12

    rng = np.random.default_rng(12)
    xy_raw = np.stack(
        [rng.uniform(0.0, 640.0, size=500), rng.uniform(0.0, 480.0, size=500)],
        axis=1,
    )
    xp, yp, keep = project_events_center_crop(xy_raw, return_float=True)
    assert np.all(xy_raw[keep, 0] >= 80.0) and np.all(xy_raw[keep, 0] < 560.0)
    assert np.all(xp >= 0.0) and np.all(xp < 320.0)
    assert np.all(yp >= 0.0) and np.all(yp < 320.0)

    ray_x_raw = (xy_raw[keep, 0] - K_raw[0, 2]) / K_raw[0, 0]
    ray_y_raw = (xy_raw[keep, 1] - K_raw[1, 2]) / K_raw[1, 1]
    ray_x_new = (xp - intr.cx) / intr.fx
    ray_y_new = (yp - intr.cy) / intr.fy

    assert float(np.max(np.abs(ray_x_new - ray_x_raw))) < 1e-6
    assert float(np.max(np.abs(ray_y_new - ray_y_raw))) < 1e-6


def test_evimo2_imu_frame_alignment_and_roundtrip(tmp_path: Path) -> None:
    """Verify R_cam_imu = diag(-1, -1, +1) rotation and full synthetic EV-IMO2 load."""
    w_raw = np.array([[0.5, -0.8, 0.2], [0.0, 1.0, -0.3]], dtype=np.float64)
    ts = np.array([0.0, 0.001], dtype=np.float64)
    wx, wy, wz = align_imu_to_camera(ts, w_raw, R_cam_imu=DEFAULT_R_CAM_IMU)
    assert np.allclose(wx, -w_raw[:, 0])
    assert np.allclose(wy, -w_raw[:, 1])
    assert np.allclose(wz, w_raw[:, 2])

    seq_dir = write_synthetic_evimo2_sequence(tmp_path / "evimo2_fixture", duration_s=0.60, seed=7)
    seq = load_evimo2_sequence(seq_dir)

    assert seq.has_real_imu
    assert seq.dropped_out_of_crop > 0
    assert seq.hot_pixels_removed >= 2
    assert int(seq.x.max()) < 320 and int(seq.y.max()) < 320
    assert set(np.unique(seq.p)).issubset({-1, 1})
    assert np.all(np.diff(seq.t_us) >= 0)
    assert int(np.sum(seq.gt.has_gt_cover)) >= 20

    # Fixture object approaches linearly: Z(t) = 1.5 - 1.0*t => at t=0.30s, TTC_gt = 1.20 s
    win_t = np.array([0.30], dtype=np.float64)
    ttc_w, dz_w, labels, valid = sample_window_gt_labels(seq.gt, win_t)
    assert bool(valid[0])
    assert abs(dz_w[0] - (-1.0)) < 0.15
    assert abs(ttc_w[0] - 1.20) < 0.20
    assert labels[0] == GT_LOOMING_HAZARD


def test_evimo2_end_to_end_stage1_to_3_zero_stalls(tmp_path: Path) -> None:
    """Run blind Stage 1 -> 8 KB VFT -> 796 B WFST on EV-IMO2 fixture with 0 stalls."""
    seq_dir = write_synthetic_evimo2_sequence(tmp_path / "evimo2_e2e", duration_s=0.50, seed=11)
    seq = load_evimo2_sequence(seq_dir)
    obs_seq, div_peak, gyro_deg = extract_evimo2_stage1_observations(seq, use_imu_comp=True)

    assert len(obs_seq) >= 40
    assert div_peak.shape == (len(obs_seq),)
    assert gyro_deg.shape == (len(obs_seq),)
    assert float(np.max(gyro_deg)) > 30.0

    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    vft.reset()
    wfst.reset()
    for obs in obs_seq:
        vft.write_vft(obs)
        syms = vft.readout_symbols()
        wfst.step_frame(syms, timestamp_ms=int(round(obs.t_s * 1000.0)), ttc_est_ms=obs.ttc_est_ms)

    assert wfst.syntax_stalls == 0
