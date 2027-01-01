"""Unit & causality tests for experimental Stage-1 Cluster-TTC (exp/stage1-cluster-ttc)."""

from __future__ import annotations

import numpy as np

from sim.iris_types import IRIS_TTC_NONE, PredicateId
from sim.stage1_cluster_ttc import (
    CausalClusterTtcTracker,
    ClusterTtcConfig,
    hardware_budget_report,
)
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import WfstParser


def _make_expanding_square_events(
    t_now_s: float,
    dt_s: float,
    r_half_px: float,
    cx: float = 160.0,
    cy: float = 160.0,
    n_pts_per_edge: int = 18,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Emit perimeter events of a centered square of half-size ``r_half_px``."""
    s = np.linspace(-r_half_px, r_half_px, n_pts_per_edge)
    xs = np.concatenate([cx + s, cx + s, np.full_like(s, cx - r_half_px), np.full_like(s, cx + r_half_px)])
    ys = np.concatenate([np.full_like(s, cy - r_half_px), np.full_like(s, cy + r_half_px), cy + s, cy + s])
    # Slightly thicker 2-px edge band so adjacent 32x32 cells form a connected blob
    xs = np.clip(np.round(xs), 0, 319).astype(np.uint16)
    ys = np.clip(np.round(ys), 0, 319).astype(np.uint16)
    ts = np.linspace(t_now_s - dt_s + 1e-4, t_now_s, xs.size, dtype=np.float64)
    return xs, ys, ts


def test_cluster_ttc_strictly_causal() -> None:
    """Perturbing future windows t > t_k must yield bit-identical output at t_k."""
    cfg = ClusterTtcConfig()
    tk = 5  # inspect frame index 5 (t = 0.06 s)

    def _run(perturb_future: bool) -> tuple[np.ndarray, int, float]:
        tr = CausalClusterTtcTracker(cfg)
        for i in range(10):
            t_now = (i + 1) * cfg.eval_dt_s
            if perturb_future and i > tk:
                rng = np.random.default_rng(999 + i)
                xs = rng.integers(0, 320, size=500, dtype=np.uint16)
                ys = rng.integers(0, 320, size=500, dtype=np.uint16)
                ts = np.linspace(t_now - cfg.eval_dt_s + 1e-4, t_now, 500)
            else:
                r_px = 26.0 / max(0.35, 1.0 - t_now)
                xs, ys, ts = _make_expanding_square_events(t_now, cfg.eval_dt_s, r_px)
            obs, pk_s, _ = tr.step_window(t_now, xs, ys, ts)
            if i == tk:
                return obs.div_map.copy(), int(obs.ttc_est_ms), float(pk_s)
        raise AssertionError("unreachable")

    d_a, ttc_a, pk_a = _run(False)
    d_b, ttc_b, pk_b = _run(True)
    assert np.array_equal(d_a, d_b)
    assert ttc_a == ttc_b
    assert pk_a == pk_b


def test_cluster_ttc_expanding_2d_blob() -> None:
    """Expanding 2D square yields <15% TTC MAE and triggers frozen VFT+WFST HAZARD (0 stalls)."""
    cfg = ClusterTtcConfig(tau_div=0.65, r_blob_min=0.20, min_track_age=3)
    tr = CausalClusterTtcTracker(cfg)
    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    vft.reset()
    wfst.reset()

    t_impact_s = 1.20
    errs: list[float] = []
    saw_hazard = False

    for i in range(60):  # 0.01 .. 0.60 s (TTC_gt = 1.19 .. 0.60 s)
        t_now = (i + 1) * cfg.eval_dt_s
        ttc_gt = t_impact_s - t_now
        r_px = 34.0 / ttc_gt
        n_edge = max(32, int(round(2.0 * r_px)))
        xs, ys, ts = _make_expanding_square_events(t_now, cfg.eval_dt_s, r_px, n_pts_per_edge=n_edge)
        obs, _pk_s, _ = tr.step_window(t_now, xs, ys, ts)

        vft.write_vft(obs)
        syms = vft.readout_symbols()
        toks = wfst.step_frame(syms, timestamp_ms=int(round(t_now * 1000.0)), ttc_est_ms=obs.ttc_est_ms)
        if any(tok.predicate_id == int(PredicateId.LOOMING_IN_LANE) for tok in toks):
            saw_hazard = True

        # Evaluate TTC MAE after EMA settles (t >= 0.20 s)
        if t_now >= 0.20 and obs.ttc_est_ms != IRIS_TTC_NONE:
            est_s = obs.ttc_est_ms / 1000.0
            errs.append(abs(est_s - ttc_gt) / ttc_gt * 100.0)

    assert len(errs) >= 20, f"Expected >=20 valid TTC estimates, got {len(errs)}"
    mae_pct = float(np.mean(errs))
    assert mae_pct < 15.0, f"Expected TTC MAE < 15%, got {mae_pct:.2f}%"
    assert saw_hazard, "Expected frozen VftEncoder + WfstParser to emit LOOMING_IN_LANE"
    assert wfst.syntax_stalls == 0


def test_cluster_ttc_rejects_1d_diagonal_stripe() -> None:
    """High-aspect-ratio moving 1D diagonal stripe must yield 0 hazard blobs and 0 false hazards."""
    cfg = ClusterTtcConfig(tau_div=0.65, r_blob_min=0.20, min_track_age=3)
    tr = CausalClusterTtcTracker(cfg)
    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    vft.reset()
    wfst.reset()

    n_valid_total = 0
    saw_hazard = False
    for i in range(40):
        t_now = (i + 1) * cfg.eval_dt_s
        # Thin 1D diagonal stripe sweeping across the frame (width ~1 px, length ~200 px)
        s = np.linspace(-100.0, 100.0, 220)
        shift = 30.0 * t_now
        xs = np.clip(np.round(160.0 + s + shift), 0, 319).astype(np.uint16)
        ys = np.clip(np.round(160.0 + s - shift), 0, 319).astype(np.uint16)
        ts = np.linspace(t_now - cfg.eval_dt_s + 1e-4, t_now, xs.size)

        obs, pk_s, n_blobs = tr.step_window(t_now, xs, ys, ts)
        n_valid_total += n_blobs
        assert pk_s == 0.0
        assert obs.ttc_est_ms == IRIS_TTC_NONE

        vft.write_vft(obs)
        syms = vft.readout_symbols()
        toks = wfst.step_frame(syms, timestamp_ms=int(round(t_now * 1000.0)), ttc_est_ms=obs.ttc_est_ms)
        if any(tok.predicate_id == int(PredicateId.LOOMING_IN_LANE) for tok in toks):
            saw_hazard = True

    assert n_valid_total == 0, f"Expected 0 accepted blobs for 1D stripe, got {n_valid_total}"
    assert not saw_hazard
    assert wfst.syntax_stalls == 0


def test_cluster_ttc_div_map_continuous_across_tau_div() -> None:
    """div_map must be continuous half-divergence s_k across tau_div (zero 2x jump)."""
    from sim.stage1_cluster_ttc import _extract_blobs_32, _TrackSlot

    cfg = ClusterTtcConfig(tau_div=0.65, min_track_age=3, s_alpha=0.0)
    tr = CausalClusterTtcTracker(cfg)
    xs, ys, ts = _make_expanding_square_events(0.10, 0.01, 30.0, n_pts_per_edge=36)
    det = _extract_blobs_32(xs.astype(np.float64), ys.astype(np.float64), cfg)[0]

    def _div_at(s_val: float) -> float:
        tr.reset()
        tr._slots = [
            _TrackSlot(
                track_id=1, cx=det.cx, cy=det.cy, radius=det.radius_rms, radius_prev=det.radius_rms,
                s_ema=s_val, age=5, missed=0, x0=det.x0, x1=det.x1, y0=det.y0, y1=det.y1,
                n_cells=det.n_cells, t_hist=[0.07, 0.08, 0.09], log_r_hist=[np.log(det.radius_rms)] * 3,
            )
        ]
        obs, _pk, _ = tr.step_window(0.10, xs, ys, ts)
        return float(np.max(obs.div_map))

    d_lo = _div_at(cfg.tau_div - 0.01)
    d_hi = _div_at(cfg.tau_div + 0.01)
    assert abs(d_lo - (cfg.tau_div - 0.01)) < 1e-4
    assert abs(d_hi - (cfg.tau_div + 0.01)) < 1e-4
    assert abs(d_hi - d_lo) < 0.025, f"Discontinuity across tau_div: lo={d_lo:.4f}, hi={d_hi:.4f}"


def test_cluster_ttc_merge_split_does_not_poison_history() -> None:
    """A >65% blob-area jump spike must cleanly re-seed radius & log_r_hist."""
    cfg = ClusterTtcConfig(max_cell_jump_frac=0.65, slope_window=4, min_track_age=2)
    tr = CausalClusterTtcTracker(cfg)

    # Establish stable square track (r = 25 px) for 4 frames
    for i in range(4):
        t_now = (i + 1) * cfg.eval_dt_s
        xs, ys, ts = _make_expanding_square_events(t_now, cfg.eval_dt_s, 25.0, n_pts_per_edge=36)
        tr.step_window(t_now, xs, ys, ts)

    assert len(tr._slots) == 1
    assert len(tr._slots[0].log_r_hist) == 4

    # Inject sudden merge/split spike (r jumps 25 -> 60 px, n_cells jumps >> 65%)
    t_spike = 0.05
    xs_sp, ys_sp, ts_sp = _make_expanding_square_events(t_spike, cfg.eval_dt_s, 60.0, n_pts_per_edge=80)
    tr.step_window(t_spike, xs_sp, ys_sp, ts_sp)
    sl = tr._slots[0]
    assert len(sl.log_r_hist) == 1, f"Expected re-seeded history len=1 after spike, got {len(sl.log_r_hist)}"
    assert sl.s_ema == 0.0, f"Expected reset s_ema=0.0 after spike, got {sl.s_ema}"

    # Next frame at new size stays stable -> slope must remain ~0, NOT poisoned by old r=25
    t_next = 0.06
    xs_n, ys_n, ts_n = _make_expanding_square_events(t_next, cfg.eval_dt_s, 60.0, n_pts_per_edge=80)
    obs_n, pk_n, _ = tr.step_window(t_next, xs_n, ys_n, ts_n)
    assert len(tr._slots[0].log_r_hist) == 2
    assert pk_n < 0.25, f"Expected near-zero expansion after clean re-seed, got {pk_n:.3f}"
    assert obs_n.ttc_est_ms == IRIS_TTC_NONE


def test_cluster_ttc_populates_flow_and_edge_channels() -> None:
    """vx_comp/vy_comp and horiz_edge/vert_edge must be populated on moving/edged inputs."""
    cfg = ClusterTtcConfig(min_track_age=2)
    tr = CausalClusterTtcTracker(cfg)

    # Laterally moving 2D square (dx = +100 px/s -> +1 px per 10 ms)
    last_obs = None
    for i in range(6):
        t_now = (i + 1) * cfg.eval_dt_s
        cx = 120.0 + 100.0 * t_now
        xs, ys, ts = _make_expanding_square_events(t_now, cfg.eval_dt_s, 28.0, cx=cx, cy=160.0, n_pts_per_edge=36)
        last_obs, _, _ = tr.step_window(t_now, xs, ys, ts)

    assert last_obs is not None
    assert float(np.max(last_obs.vx_comp)) > 20.0, f"Expected positive vx_comp, got max={np.max(last_obs.vx_comp)}"
    assert float(np.max(last_obs.horiz_edge)) > 0.35, "Expected horiz_edge on square top/bottom bars"
    assert float(np.max(last_obs.vert_edge)) > 0.35, "Expected vert_edge on square left/right edges"


def test_cluster_ttc_hardware_budget_report() -> None:
    """Verify honest streaming RAM bytes (>=16 KB) and MCU deployment note."""
    rep = hardware_budget_report(ClusterTtcConfig())
    print("\n[Stage-1 Cluster-TTC Hardware Budget]", rep)
    assert rep["moment_table_bytes"] == 32 * 32 * 24
    assert rep["total_state_bytes"] >= 16384
    assert rep["max_tracks"] == 8
    assert rep["est_ops_per_frame"] > 0
    assert "MCU" in str(rep["deployment_note"])
