"""Physics, causality, and UP5K budget tests for Ego-Corridor + Lateral Cut-In Gate."""

from __future__ import annotations

import numpy as np

from sim.ego_corridor import (
    EgoCorridorConfig,
    apply_ego_corridor,
    build_ego_corridor_lut_q8,
    ego_corridor_hardware_report,
)
from sim.iris_types import IRIS_GRID_H, IRIS_GRID_W, PredicateId
from sim.relational_scenarios import Stage1GridObs
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import WfstParser


def test_passing_peripheral_traffic_suppressed() -> None:
    """Outward-moving peripheral cars/trees must yield h_ego < 0.1 and Tier-1 SLEEP."""
    cfg = EgoCorridorConfig()
    div = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)
    vx = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)

    # Fast-expanding passing cars in far left (cols 0..1) and far right (cols 14..15) lanes moving outward
    div[4:10, 0:2] = 2.0
    vx[4:10, 0:2] = -240.0  # left lane moving further left (dx < 0, vx < 0 -> outward)
    div[4:10, 14:16] = 2.0
    vx[4:10, 14:16] = +240.0  # right lane moving further right (dx > 0, vx > 0 -> outward)

    # Global unweighted top-6 would WAKE (> 0.65 /s)
    unweighted_pk = float(np.mean(np.sort(div.ravel())[-6:]))
    assert unweighted_pk >= 0.65

    h_ego, c_in = apply_ego_corridor(div, vx, cfg)
    assert float(np.max(h_ego)) < 0.1, f"Expected peripheral outward traffic suppressed, got max={np.max(h_ego)}"
    assert float(np.max(c_in)) == 0.0
    # Tier-1 SLEEP (< 0.55 /s)
    assert float(np.mean(np.sort(h_ego.ravel())[-6:])) < 0.55


def test_oblique_cutin_triggers_wfst_hazard() -> None:
    """Oblique cut-in (dx<0, vx>0, mild div>0) wakes Tier-1 & triggers frozen WFST HAZARD."""
    cfg = EgoCorridorConfig(beta_cut=0.85, tau_app=0.08)
    div = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)
    vx = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)

    # Mildly approaching vehicle cutting in from left into central lane (cols 4..5 of 16x16 = cols 2 of 8x8,
    # spanning into col 3 so >=2 central 8x8 cells activate with h_ego >= 0.65 while pure div = 0.25 misses!)
    div[6:10, 2:6] = 0.25   # Below tau_div=0.55 and VftEncoder div_med=0.45!
    vx[6:10, 2:6] = +150.0  # Converging rightward toward cx_foe=160 (dx in [-110, -50], vx > 0)

    # Pure isotropic divergence misses it completely
    assert float(np.max(div)) < 0.45

    h_ego, c_in = apply_ego_corridor(div, vx, cfg)
    assert float(np.max(c_in)) > 0.8
    assert float(np.max(h_ego)) >= 0.55, f"Expected cut-in to wake Tier-1, got max={np.max(h_ego)}"

    # Feed through untouched frozen VftEncoder + WfstParser (6 frames so leaky LIF + 3-step WFST confirm)
    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    vft.reset()
    wfst.reset()

    saw_hazard_pure = False
    for i in range(6):
        obs_pure = Stage1GridObs(
            t_s=(i + 1) * 0.010, div_map=div, vx_comp=vx,
            vy_comp=np.zeros_like(vx), sae_act=np.full_like(div, 0.5),
            horiz_edge=np.zeros_like(div), vert_edge=np.zeros_like(div), ttc_est_ms=0xFFFF,
        )
        vft.write_vft(obs_pure)
        toks = wfst.step_frame(vft.readout_symbols(), int(round(obs_pure.t_s * 1000)), obs_pure.ttc_est_ms)
        if any(t.predicate_id == int(PredicateId.LOOMING_IN_LANE) for t in toks):
            saw_hazard_pure = True

    vft.reset()
    wfst.reset()
    saw_hazard_ego = False
    for i in range(6):
        pk = float(np.max(h_ego))
        ttc_ms = int(np.clip(round(1000.0 / max(pk, 1e-6)), 50, 5000))
        obs_ego = Stage1GridObs(
            t_s=(i + 1) * 0.010, div_map=h_ego, vx_comp=vx,
            vy_comp=np.zeros_like(vx), sae_act=np.full_like(h_ego, 0.5),
            horiz_edge=np.zeros_like(h_ego), vert_edge=np.zeros_like(h_ego), ttc_est_ms=ttc_ms,
        )
        vft.write_vft(obs_ego)
        toks = wfst.step_frame(vft.readout_symbols(), int(round(obs_ego.t_s * 1000)), obs_ego.ttc_est_ms)
        if any(t.predicate_id == int(PredicateId.LOOMING_IN_LANE) for t in toks):
            saw_hazard_ego = True

    assert not saw_hazard_pure, "Pure isotropic div=0.25 should miss the oblique cut-in"
    assert saw_hazard_ego, "Expected frozen VftEncoder+WfstParser to emit LOOMING_IN_LANE on cut-in"
    assert wfst.syntax_stalls == 0


def test_center_lane_head_on_loom_preserved() -> None:
    """Direct head-on looming inside W_ego core preserves half-divergence (<10% error)."""
    cfg = EgoCorridorConfig()
    div = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)
    vx = np.zeros((IRIS_GRID_H, IRIS_GRID_W), dtype=np.float32)
    div[6:10, 7:9] = 1.40

    h_ego, _ = apply_ego_corridor(div, vx, cfg)
    err_pct = float(np.max(np.abs(h_ego[6:10, 7:9] - div[6:10, 7:9]) / div[6:10, 7:9]) * 100.0)
    assert err_pct < 10.0, f"Expected <10% error in center corridor, got {err_pct:.2f}%"


def test_ego_corridor_causal_and_up5k_budget() -> None:
    """Verify exact 256 B ROM (<=512 B), 0 B extra RAM, and strict frame-wise determinism."""
    cfg = EgoCorridorConfig()
    rep = ego_corridor_hardware_report(cfg)
    assert rep["rom_bytes"] == 256
    assert rep["rom_bytes"] <= 512
    assert rep["extra_ram_bytes"] == 0

    lut = build_ego_corridor_lut_q8(cfg)
    assert lut.shape == (16, 16) and lut.dtype == np.uint8

    rng = np.random.default_rng(7)
    d = rng.uniform(0.0, 2.0, size=(16, 16)).astype(np.float32)
    v = rng.uniform(-200.0, 200.0, size=(16, 16)).astype(np.float32)
    h1, c1 = apply_ego_corridor(d, v, cfg, w_ego_lut_q8=lut)
    h2, c2 = apply_ego_corridor(d.copy(), v.copy(), cfg, w_ego_lut_q8=lut)
    assert np.array_equal(h1, h2) and np.array_equal(c1, c2)
