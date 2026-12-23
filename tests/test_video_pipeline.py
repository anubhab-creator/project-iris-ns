"""Automated pytest suite for Project IRIS-NS Video-to-DVS Pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sim.run_phase1c_dsec import evaluate_dsec_sequence
from sim.run_video_demo import generate_demo_street_mp4
from sim.video_to_events import events_to_dsec_sequence, frames_to_events, video_to_events


def test_frames_to_events_on_off_edges_and_monotonic_timestamps() -> None:
    # Moving bright vertical bar across dark background produces ON leading + OFF trailing edges
    n_frames, h, w = 8, 64, 64
    frames = np.full((n_frames, h, w), 0.1, dtype=np.float32)
    for k in range(n_frames):
        x0 = 10 + 4 * k
        frames[k, 16:48, x0 : x0 + 10] = 0.9

    ev = frames_to_events(frames, fps=30.0, c_th=0.25, eps=1e-3, refractory_us=1000)
    t_us = np.asarray(ev["t_us"], dtype=np.int64)
    p = np.asarray(ev["p"], dtype=np.int8)
    x = np.asarray(ev["x"], dtype=np.uint16)
    y = np.asarray(ev["y"], dtype=np.uint16)

    assert t_us.size > 100
    assert np.any(p == 1) and np.any(p == -1)
    assert int(x.max()) < w and int(y.max()) < h
    # Sub-frame timestamps must be strictly non-decreasing
    assert np.all(np.diff(t_us) >= 0)
    # Must contain genuine sub-frame interpolated timestamps (not only frame multiples)
    frame_step = 1_000_000.0 / 30.0
    rem = np.abs(t_us - np.round(t_us / frame_step) * frame_step)
    assert np.any(rem > 500.0)


def test_refractory_period_enforced() -> None:
    # Single pixel oscillating bright/dark every frame at high FPS (2000 FPS = 500 us/frame)
    frames = np.zeros((6, 8, 8), dtype=np.float32)
    frames[0::2, 4, 4] = 1.0
    ev = frames_to_events(frames, fps=2000.0, c_th=0.25, refractory_us=1000)
    t_us = np.asarray(ev["t_us"], dtype=np.int64)
    assert t_us.size >= 1
    if t_us.size >= 2:
        assert np.all(np.diff(t_us) >= 1000)


def test_end_to_end_mp4_video_to_stage1_3(tmp_path: Path) -> None:
    mp4_path = generate_demo_street_mp4(tmp_path / "mini_street.mp4", fps=30.0, duration_s=1.2, seed=5)
    ev = video_to_events(mp4_path, start_sec=0.0, duration_sec=1.2, c_th=0.25)

    assert ev["x"].size > 5_000
    assert set(np.unique(ev["p"])).issubset({-1, 1})
    assert np.all(np.diff(ev["t_us"]) >= 0)

    seq = events_to_dsec_sequence(ev, name="mini_street")
    res = evaluate_dsec_sequence(seq, record_debug_maps=True)

    assert res.wfst_stalls == 0
    assert res.t_s.size >= 100
    assert 0.0 <= res.wakeup_duty_cycle <= 1.0
    assert res.div_maps is not None and res.div_maps.shape[0] == res.t_s.size
