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
    compute_causal_adaptive_baf_dt,
    filter_baf,
    filter_baf_adaptive,
    filter_refractory,
    load_evimo2_sequence,
    project_events_center_crop,
    scale_intrinsics,
    sample_window_gt_labels,
    write_synthetic_evimo2_sequence,
)
from sim.run_phase2a_evimo2 import _estimate_full_sae_flow, extract_evimo2_stage1_observations
from sim.tier1_divergence import aggregate_divergence_peak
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


def test_baf_strips_isolated_hot_pixels_preserves_edges() -> None:
    """BAF must drop >= 90% of isolated noise/hot-pixel events and keep >= 80% of moving-edge events."""
    rng = np.random.default_rng(42)

    # Coherent moving vertical edge (x sweeps 100 -> 140 over 200 ms, y in [100, 140))
    edge_x, edge_y, edge_t = [], [], []
    for step in range(40):
        t_cur = step * 5000  # 5 ms per column -> adjacent pixel every 5 ms
        xs = np.full(40, 100 + step, dtype=np.uint16)
        ys = np.arange(100, 140, dtype=np.uint16)
        ts = np.full(40, t_cur, dtype=np.int64) + np.arange(40, dtype=np.int64) * 50
        edge_x.append(xs)
        edge_y.append(ys)
        edge_t.append(ts)
    ex = np.concatenate(edge_x)
    ey = np.concatenate(edge_y)
    et = np.concatenate(edge_t)
    ep = np.ones(et.size, dtype=np.int8)

    # Isolated hot pixels + sparse random salt-and-pepper noise (far away from moving edge)
    hp_x = np.array([20] * 100 + [280] * 100, dtype=np.uint16)
    hp_y = np.array([20] * 100 + [280] * 100, dtype=np.uint16)
    hp_t = np.concatenate([np.arange(100) * 2000, np.arange(100) * 2000]).astype(np.int64)
    rand_x = rng.integers(0, 320, size=200, dtype=np.uint16)
    rand_y = rng.integers(0, 320, size=200, dtype=np.uint16)
    # Place random spikes outside the moving edge bounding box [95..145, 95..145]
    in_box = (rand_x >= 95) & (rand_x <= 145) & (rand_y >= 95) & (rand_y <= 145)
    rand_x[in_box] = 250
    rand_t = rng.integers(0, 200_000, size=200, dtype=np.int64)

    nx = np.concatenate([hp_x, rand_x])
    ny = np.concatenate([hp_y, rand_y])
    nt = np.concatenate([hp_t, rand_t])
    np_ = np.full(nt.size, -1, dtype=np.int8)  # tag noise with polarity -1 for exact accounting

    all_x = np.concatenate([ex, nx])
    all_y = np.concatenate([ey, ny])
    all_t = np.concatenate([et, nt])
    all_p = np.concatenate([ep, np_])
    ord_i = np.argsort(all_t, kind="mergesort")
    all_x, all_y, all_t, all_p = all_x[ord_i], all_y[ord_i], all_t[ord_i], all_p[ord_i]

    _, _, _, p_kept, _ = filter_baf(all_x, all_y, all_t, all_p, dt_baf_us=6000)
    edge_kept_frac = float(np.sum(p_kept == 1)) / float(et.size)
    noise_drop_frac = 1.0 - float(np.sum(p_kept == -1)) / float(nt.size)

    assert edge_kept_frac >= 0.80, f"Expected >= 80% edge preservation, got {edge_kept_frac:.2%}"
    assert noise_drop_frac >= 0.90, f"Expected >= 90% noise rejection, got {noise_drop_frac:.2%}"


def test_quantile_divergence_reduces_outlier_bias() -> None:
    """Opt-in quantile/median pooling must resist single-cell outlier spikes vs. top-k mean."""
    base = np.full(40, 0.85, dtype=np.float64)
    outliers = np.array([4.8, 4.6, 4.5, 4.9], dtype=np.float64)
    vals = np.concatenate([base, outliers])

    topk = aggregate_divergence_peak(vals, mode="topk_mean", k_pool=6)
    med = aggregate_divergence_peak(vals, mode="median")
    q75 = aggregate_divergence_peak(vals, mode="quantile", quantile=0.75)
    trim = aggregate_divergence_peak(vals, mode="trimmed_mean")

    assert topk > 3.0  # severely inflated by the 4 outlier cells
    assert abs(med - 0.85) < 0.05
    assert abs(q75 - 0.85) < 0.05
    assert abs(trim - 0.85) < 0.05
    assert q75 < 0.35 * topk


def test_refractory_filter_preserves_leading_edges() -> None:
    """Per-pixel bursts within dt_ref_us are suppressed while leading-edge pixels are 100% kept."""
    # Leading edge: 50 distinct pixels firing once each at t = 1000..1049 us
    edge_x = np.arange(50, 100, dtype=np.uint16)
    edge_y = np.full(50, 160, dtype=np.uint16)
    edge_t = 1000 + np.arange(50, dtype=np.int64)
    edge_p = np.ones(50, dtype=np.int8)

    # Burst on one pixel (200, 100): fires at 0, 200, 400, 1600, 1900, 3200 us
    # With dt_ref_us = 1500: keep ONLY 0, 1600, 3200 (drop 200, 400, 1900)
    b_t = np.array([0, 200, 400, 1600, 1900, 3200], dtype=np.int64)
    b_x = np.full(b_t.size, 200, dtype=np.uint16)
    b_y = np.full(b_t.size, 100, dtype=np.uint16)
    b_p = np.full(b_t.size, -1, dtype=np.int8)

    all_x = np.concatenate([b_x, edge_x])
    all_y = np.concatenate([b_y, edge_y])
    all_t = np.concatenate([b_t, edge_t])
    all_p = np.concatenate([b_p, edge_p])
    ord_i = np.argsort(all_t, kind="mergesort")

    xk, yk, tk, pk, n_rem = filter_refractory(
        all_x[ord_i], all_y[ord_i], all_t[ord_i], all_p[ord_i], dt_ref_us=1500
    )
    assert n_rem == 3
    assert int(np.sum(pk == 1)) == 50  # 100% of leading-edge pixels preserved
    burst_kept_t = np.sort(tk[pk == -1])
    assert np.array_equal(burst_kept_t, np.array([0, 1600, 3200], dtype=np.int64))
    assert xk.size == 53 and yk.size == 53


def test_rate_adaptive_baf_scales_with_event_rate() -> None:
    """Causal dt_baf(t) must stay near dt_max_us in low-rate bins and tighten after high-rate bins."""
    # Bin 0 (0..10 ms): sparse 500 events (50 kev/s)
    # Bin 1 (10..20 ms): bright burst 25,000 events (2.5 Mev/s)
    # Bin 2 (20..30 ms): sparse 500 events (50 kev/s)
    t_b0 = np.linspace(0, 9999, 500, dtype=np.int64)
    t_b1 = np.linspace(10_000, 19_999, 25_000, dtype=np.int64)
    t_b2 = np.linspace(20_000, 29_999, 500, dtype=np.int64)
    t_all = np.concatenate([t_b0, t_b1, t_b2])

    _, dt_per_bin = compute_causal_adaptive_baf_dt(
        t_all, bin_us=10_000, dt_min_us=300, dt_max_us=5000, p_target=0.08
    )
    assert dt_per_bin.size == 3
    # Bin 0 has no past -> dt_max_us; Bin 1 sees ONLY sparse Bin 0 (NO future peek!) -> still 5000 us
    assert int(dt_per_bin[0]) == 5000
    assert int(dt_per_bin[1]) == 5000
    # Bin 2 sees bright 2.5 Mev/s Bin 1 -> must tighten sharply (< 600 us)
    assert 300 <= int(dt_per_bin[2]) <= 600

    # End-to-end adaptive BAF API smoke check (preserves coherent edge, returns bin schedule)
    rng = np.random.default_rng(5)
    ex = rng.integers(0, 320, size=t_all.size, dtype=np.uint16)
    ey = rng.integers(0, 320, size=t_all.size, dtype=np.uint16)
    ep = np.ones(t_all.size, dtype=np.int8)
    _, _, _, _, n_rem, dt_bins = filter_baf_adaptive(ex, ey, t_all, ep, bin_us=10_000, dt_min_us=300, dt_max_us=5000, p_target=0.08)
    assert dt_bins.size == 3 and n_rem > 0


def test_structure_tensor_rejects_1d_stripe_keeps_2d_corner() -> None:
    """2D structure tensor check must reject collinear 1D diagonal stripes and keep 2D corners."""
    # 1) Pure moving 1D diagonal stripe (all pixels satisfy y == x, moving over 6 ms)
    t_stripe = []
    x_stripe = []
    y_stripe = []
    for k in range(-4, 5):
        x_stripe.append(160 + k)
        y_stripe.append(160 + k)
        t_stripe.append(0.010 + (k + 4) * 0.0005)
    xs_s = np.array(x_stripe, dtype=np.uint16)
    ys_s = np.array(y_stripe, dtype=np.uint16)
    ts_s = np.array(t_stripe, dtype=np.float64)
    ps_s = np.ones(xs_s.size, dtype=np.int8)

    sae_p = np.full((320, 320), -np.inf, dtype=np.float64)
    sae_n = np.full((320, 320), -np.inf, dtype=np.float64)
    gvx = [[[] for _ in range(16)] for _ in range(16)]
    gvy = [[[] for _ in range(16)] for _ in range(16)]
    _estimate_full_sae_flow(xs_s, ys_s, ts_s, ps_s, sae_p, sae_n, gvx, gvy, tau_sae_s=0.010, eig_ratio_min=0.22)
    n_stripe_kept = sum(len(gvx[gy][gx]) for gy in range(16) for gx in range(16))
    assert n_stripe_kept == 0, f"Expected 1D diagonal stripe rejected, got {n_stripe_kept} vectors"

    # 2) Moving 2D L-junction / corner (both horizontal and vertical legs firing in r=4)
    xc, yc, tc = [], [], []
    for k in range(0, 5):
        xc.append(160 + k); yc.append(160); tc.append(0.010 + k * 0.0008)
    for k in range(1, 5):
        xc.append(160); yc.append(160 + k); tc.append(0.010 + k * 0.0008)
    xs_c = np.array(xc, dtype=np.uint16)
    ys_c = np.array(yc, dtype=np.uint16)
    ts_c = np.array(tc, dtype=np.float64)
    ps_c = np.ones(xs_c.size, dtype=np.int8)

    sae_p2 = np.full((320, 320), -np.inf, dtype=np.float64)
    sae_n2 = np.full((320, 320), -np.inf, dtype=np.float64)
    gvx2 = [[[] for _ in range(16)] for _ in range(16)]
    gvy2 = [[[] for _ in range(16)] for _ in range(16)]
    _estimate_full_sae_flow(xs_c, ys_c, ts_c, ps_c, sae_p2, sae_n2, gvx2, gvy2, tau_sae_s=0.010, eig_ratio_min=0.22)
    n_corner_kept = sum(len(gvx2[gy][gx]) for gy in range(16) for gx in range(16))
    assert n_corner_kept >= 1, "Expected 2D corner / L-junction to pass structure-tensor conditioning"

