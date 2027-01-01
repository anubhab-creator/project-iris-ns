"""Zero-skip, pure-NumPy unit tests for IRIS-NS v2 Stage-1 Causal Event-SSM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sim.iris_types import SceneToken
from sim.stage1_event_ssm import (
    CausalEventSsmNumpy,
    DiagonalS5Step,
    EventSsmConfig,
    event_ssm_budget_report,
    init_random_weights_fp32,
    load_quantized_npz,
    save_quantized_npz,
    validate_evimo2_train_paths,
    zoh_discretize_diagonal,
)
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import WfstParser


def _synth_window(rng: np.random.Generator, t_now_s: float, dt_s: float = 0.010, n: int = 120):
    xs = rng.integers(80, 240, size=n, dtype=np.uint16)
    ys = rng.integers(80, 240, size=n, dtype=np.uint16)
    ts = np.linspace(t_now_s - dt_s + 1e-5, t_now_s, n, dtype=np.float64)
    ps = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
    return xs, ys, ts, ps


def test_event_ssm_strictly_causal() -> None:
    """Perturbing future windows t > t_k must change 0.0 bits of output at t_k."""
    cfg = EventSsmConfig()
    w = init_random_weights_fp32(cfg, seed=11)
    tk = 2

    def _run(perturb_future: bool) -> np.ndarray:
        m = CausalEventSsmNumpy(weights=w, cfg=cfg)
        for i in range(5):
            t_now = (i + 1) * 0.010
            seed = (999 + i) if (perturb_future and i > tk) else (10 + i)
            xs, ys, ts, ps = _synth_window(np.random.default_rng(seed), t_now)
            obs, _pk, _ = m.step_to_obs(t_now, 0.010, xs, ys, ts, ps, wx_rad_s=0.1, wy_rad_s=-0.2)
            if i == tk:
                return obs.div_map.copy()
        raise AssertionError("unreachable")

    a = _run(False)
    b = _run(True)
    assert np.array_equal(a, b)


def test_event_ssm_zoh_exact_step_invariance() -> None:
    """Two 5 ms ZOH steps on constant u must match one 10 ms step (<1e-5), BIBO-stable."""
    rng = np.random.default_rng(7)
    n_st, d_in = 32, 64
    log_neg_a = np.linspace(np.log(2.0), np.log(120.0), n_st, dtype=np.float64)
    B = rng.normal(0.0, 0.2, size=(n_st, d_in))
    C = rng.normal(0.0, 0.2, size=(d_in, n_st))
    D = np.ones(d_in)

    # BIBO stability for all dt in [1e-4, 0.1]
    for dt_s in (1e-4, 1e-3, 5e-3, 1e-2, 5e-2, 1e-1):
        a_bar, _ = zoh_discretize_diagonal(log_neg_a, B, dt_s)
        assert np.all(np.abs(a_bar) < 1.0) and np.all(a_bar > 0.0)

    ssm = DiagonalS5Step(log_neg_a, B, C, D)
    u = rng.normal(0.0, 1.0, size=(d_in,)).astype(np.float32)
    x0 = rng.normal(0.0, 0.5, size=(n_st,))

    _y10, x10 = ssm.step(u, x0, dt_s=0.010)
    _y5a, x5a = ssm.step(u, x0, dt_s=0.005)
    _y5b, x5b = ssm.step(u, x5a, dt_s=0.005)
    err = float(np.max(np.abs(x10 - x5b)))
    assert err < 1e-5, f"ZOH semigroup error {err:.3e} >= 1e-5"


def test_event_ssm_int8_quantization_and_budget(tmp_path: Path) -> None:
    """INT8 .npz round-trip produces finite outputs, 100K..300K params, <350 KB file."""
    cfg = EventSsmConfig()
    rep = event_ssm_budget_report(cfg)
    assert 100_000 <= int(rep["param_count"]) <= 300_000, f"Unexpected param count: {rep}"

    w_fp32 = init_random_weights_fp32(cfg, seed=21)
    ckpt = tmp_path / "event_ssm_v2_int8.npz"
    file_bytes = save_quantized_npz(w_fp32, ckpt)
    assert file_bytes < 350 * 1024, f"INT8 checkpoint too large: {file_bytes} B"

    w_q = load_quantized_npz(ckpt)
    m = CausalEventSsmNumpy(weights=w_q, cfg=cfg)
    vox = np.random.default_rng(5).normal(0.0, 0.4, size=(13, 128, 128)).astype(np.float32)
    preds = m.forward_voxel(vox, dt_s=0.010)
    for k in ("p_imo", "s_hat", "div_map", "vx_comp", "vy_comp", "horiz_edge", "vert_edge"):
        assert np.all(np.isfinite(preds[k])), f"Non-finite output in {k}"


def test_event_ssm_zero_eval_leak_guard() -> None:
    """Train/val split validator must reject any eval/ sequence path."""
    validate_evimo2_train_paths([
        Path("data/evimo2/left_camera/imo/train/scene13_dyn_train_00_000000"),
        Path("data/evimo2/left_camera/imo_ll/train/scene16_d_dyn_test_00_000000"),
    ])
    for bad in (
        Path("data/evimo2/left_camera/imo/eval/scene13_dyn_test_00_000000"),
        Path("data/evimo2/left_camera/imo_ll/eval/scene16_d_dyn_test_04_000000"),
        "C:\\data\\evimo2\\left_camera\\imo\\eval\\foo",
    ):
        with pytest.raises(ValueError):
            validate_evimo2_train_paths([bad])


def test_event_ssm_bridge_to_frozen_vft_wfst() -> None:
    """Run 15-frame synthetic sequence through Event-SSM -> frozen VFT/WFST (0 stalls)."""
    cfg = EventSsmConfig()
    m = CausalEventSsmNumpy(cfg=cfg)
    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    vft.reset()
    wfst.reset()

    rng = np.random.default_rng(77)
    all_tokens: list[SceneToken] = []
    for i in range(15):
        t_now = (i + 1) * 0.010
        xs, ys, ts, ps = _synth_window(rng, t_now, dt_s=0.010, n=180)
        obs, _pk, _ = m.step_to_obs(t_now, 0.010, xs, ys, ts, ps, wx_rad_s=0.2, wy_rad_s=-0.1)
        vft.write_vft(obs)
        syms = vft.readout_symbols()
        toks = wfst.step_frame(syms, timestamp_ms=int(round(t_now * 1000.0)), ttc_est_ms=obs.ttc_est_ms)
        all_tokens.extend(toks)

    assert wfst.syntax_stalls == 0
    for tok in all_tokens:
        raw = tok.pack()
        assert len(raw) == 8
        assert SceneToken.unpack(raw) == tok
