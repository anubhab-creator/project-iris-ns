"""Project IRIS-NS (Phase 1C) — Side-by-Side Annotated Video-to-DVS Demo Runner.

Two modes:
  1. ``--video <path.mp4>``:
     Converts any real dashcam, street, or phone-recorded walking clip into
     asynchronous ``(x, y, t_us, p)`` DVS events via ``video_to_events.py``, runs
     the exact blind ``Stage 1 -> Stage 2 (8 KB VFT) -> Stage 3 (12.25 KB WFST)``
     pipeline alongside the trained ``Pure SNN`` baseline, writes a 3-panel
     side-by-side annotated MP4 (``sim/video_demo_out.mp4``), and saves a
     static 3-panel summary figure (``sim/phase1c_video_demo.png``).
  2. ``--demo-clip`` (default):
     Generates a realistic textured 320x320 30 FPS multi-scene street MP4 at
     ``data/demo_street.mp4`` (camera pan + approaching car + guardrail-occluded
     car + bilateral doorway walk) and runs it through the exact same pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.iris_types import IRIS_SENSOR_H, IRIS_SENSOR_W, IRIS_TTC_NONE
from sim.run_phase1c_dsec import Phase1cResult, evaluate_dsec_sequence
from sim.video_to_events import events_to_dsec_sequence, video_to_events

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

PRED_LABELS = {
    0: ("IDLE", (148, 163, 184)),
    1: ("LOOMING_IN_LANE", (239, 68, 68)),
    2: ("BARRIER_SAFE", (56, 189, 248)),
    3: ("DOORWAY_BENIGN", (34, 197, 94)),
    4: ("CROSSING_FAST", (245, 158, 11)),
}


def _require_cv2():
    if cv2 is None:
        raise ImportError(
            "OpenCV is required for run_video_demo.py. "
            "Install it with: pip install -r requirements-video.txt"
        )
    return cv2


def generate_demo_street_mp4(
    out_path: Path,
    fps: float = 30.0,
    duration_s: float = 4.0,
    size: int = IRIS_SENSOR_W,
    seed: int = 7,
) -> Path:
    """Create a textured 320x320 30 FPS multi-scene street MP4 for offline demos.

    Scenes (1.0 s each):
      1. [0, 1) s: Pure camera yaw pan over textured facade + lane markings.
      2. [1, 2) s: Approaching braking car in lane (radial looming hazard).
      3. [2, 3) s: Approaching car occluded behind horizontal guardrail (FP trap).
      4. [3, 4) s: Forward walk through bilateral doorway pillars (FP trap).
    """
    cv = _require_cv2()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Wide textured city facade canvas for smooth panning
    canvas_w = size * 2
    bg = np.full((size, canvas_w, 3), (38, 44, 52), dtype=np.uint8)
    # Sky gradient
    for y in range(130):
        c = int(165 - 0.55 * y)
        bg[y, :] = (c + 15, c, c - 15)
    # Road asphalt
    bg[185:, :] = (56, 58, 62)
    # Textured buildings on horizon
    for bx in range(0, canvas_w, 48):
        bh = int(rng.integers(55, 125))
        tone = int(rng.integers(75, 130))
        cv.rectangle(bg, (bx + 2, 185 - bh), (bx + 44, 185), (tone, tone + 4, tone + 8), -1)
        for wy in range(185 - bh + 12, 175, 18):
            for wx in range(bx + 8, bx + 40, 12):
                cv.rectangle(bg, (wx, wy), (wx + 6, wy + 10), (195, 200, 180), -1)
    # Road center dashed lines + subtle curb/sidewalk edge
    cv.line(bg, (0, 290), (canvas_w, 290), (130, 132, 138), 2)
    for rx in range(0, canvas_w, 44):
        cv.rectangle(bg, (rx, 245), (rx + 22, 253), (220, 220, 210), -1)
    # Subtle structural grain (keeps asphalt from firing full-frame white noise)
    noise = rng.integers(-2, 3, size=bg.shape, dtype=np.int16)
    bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    writer = cv.VideoWriter(str(out_path), fourcc, float(fps), (size, size))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_path}")

    n_frames = int(round(fps * duration_s))
    try:
        for f_idx in range(n_frames):
            t_s = f_idx / float(fps)
            # Smooth horizontal pan during scene 1, slight drift otherwise
            if t_s < 1.0:
                pan_x = int(round(140.0 * t_s))
            else:
                pan_x = int(round(140.0 + 18.0 * np.sin(2.0 * np.pi * 0.4 * (t_s - 1.0))))
            pan_x = max(0, min(pan_x, canvas_w - size))
            frame = bg[:, pan_x : pan_x + size].copy()

            if 1.0 <= t_s < 2.0:
                # Scene 2: In-lane approaching car (strong radial expansion)
                u = t_s - 1.0
                scale = 0.45 + 1.35 * (u ** 1.25)
                w_c = int(round(62 * scale))
                h_c = int(round(46 * scale))
                cx, cy = size // 2, int(round(188 + 18 * u))
                x0, y0 = cx - w_c // 2, cy - h_c // 2
                cv.rectangle(frame, (x0, y0), (x0 + w_c, y0 + h_c), (45, 60, 210), -1)
                cv.rectangle(frame, (x0, y0), (x0 + w_c, y0 + h_c), (240, 240, 245), 2)
                # Windshield + headlights for strong internal expansion texture
                cv.rectangle(frame, (x0 + w_c // 6, y0 + h_c // 7),
                             (x0 + 5 * w_c // 6, y0 + h_c // 2), (180, 210, 235), -1)
                r_hl = max(3, w_c // 11)
                cv.circle(frame, (x0 + w_c // 5, y0 + int(0.72 * h_c)), r_hl, (245, 250, 190), -1)
                cv.circle(frame, (x0 + 4 * w_c // 5, y0 + int(0.72 * h_c)), r_hl, (245, 250, 190), -1)
                label = "SCENE 2: Approaching Car"
            elif 2.0 <= t_s < 3.0:
                # Scene 3: Car occluded behind static horizontal guardrail
                u = t_s - 2.0
                scale = 0.55 + 1.15 * (u ** 1.2)
                w_c = int(round(60 * scale))
                h_c = int(round(44 * scale))
                cx, cy = size // 2, 182
                x0, y0 = cx - w_c // 2, cy - h_c // 2
                cv.rectangle(frame, (x0, y0), (x0 + w_c, y0 + h_c), (200, 120, 40), -1)
                cv.rectangle(frame, (x0, y0), (x0 + w_c, y0 + h_c), (245, 245, 245), 2)
                # Static horizontal steel guardrail across lower bumper
                cv.rectangle(frame, (0, 178), (size, 206), (175, 180, 185), -1)
                cv.line(frame, (0, 178), (size, 178), (245, 245, 245), 2)
                cv.line(frame, (0, 192), (size, 192), (90, 95, 100), 2)
                cv.line(frame, (0, 206), (size, 206), (25, 25, 25), 2)
                label = "SCENE 3: Guardrail Occlusion"
            elif t_s >= 3.0:
                # Scene 4: Symmetric bilateral doorway vertical pillars expanding outward
                u = min(1.0, t_s - 3.0)
                half_gap = int(round(44 + 88 * u))
                pil_w = int(round(28 + 18 * u))
                for sx in (size // 2 - half_gap - pil_w, size // 2 + half_gap):
                    cv.rectangle(frame, (sx, 35), (sx + pil_w, 290), (205, 195, 175), -1)
                    cv.rectangle(frame, (sx, 35), (sx + pil_w, 290), (45, 45, 50), 2)
                label = "SCENE 4: Doorway Expansion"
            else:
                label = "SCENE 1: Pure Camera Pan"

            cv.putText(frame, label, (8, 22), cv.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv.LINE_AA)
            cv.putText(frame, label, (8, 22), cv.FONT_HERSHEY_SIMPLEX, 0.52, (20, 20, 20), 1, cv.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()

    return out_path


def _render_event_panel(x: np.ndarray, y: np.ndarray, p: np.ndarray, size: int = IRIS_SENSOR_W) -> np.ndarray:
    """Render red/blue ON/OFF DVS event frame (RGB uint8)."""
    img = np.full((size, size, 3), 12, dtype=np.uint8)
    if x.size == 0:
        return img
    on = p > 0
    off = ~on
    if np.any(off):
        img[y[off], x[off]] = (59, 130, 246)  # Blue OFF
    if np.any(on):
        img[y[on], x[on]] = (239, 68, 68)     # Red ON
    return img


def render_annotated_video(
    rgb_frames: np.ndarray,
    ev: dict[str, np.ndarray | float | int],
    res: Phase1cResult,
    out_mp4: Path,
) -> Path:
    """Write 3-panel side-by-side annotated MP4 (RGB HUD | DVS ON/OFF | Div Heatmap)."""
    cv = _require_cv2()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    fps = float(ev["fps"])
    n_frames = int(rgb_frames.shape[0])
    size = IRIS_SENSOR_W
    header_h = 44
    panel_w = size
    canvas_w = panel_w * 3
    canvas_h = size + header_h

    ev_x = np.asarray(ev["x"], dtype=np.int32)
    ev_y = np.asarray(ev["y"], dtype=np.int32)
    ev_t = np.asarray(ev["t_us"], dtype=np.int64)
    ev_p = np.asarray(ev["p"], dtype=np.int8)
    dt_us = 1_000_000.0 / max(fps, 1e-6)

    div_max = float(np.max(res.div_maps)) if res.div_maps is not None and res.div_maps.size else 2.0
    div_scale = max(div_max, 1.5)

    fourcc = cv.VideoWriter_fourcc(*"mp4v")
    writer = cv.VideoWriter(str(out_mp4), fourcc, fps, (canvas_w, canvas_h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter for {out_mp4}")

    i_lo = 0
    try:
        for f_idx in range(n_frames):
            t_s = f_idx / max(fps, 1e-6)
            t_end_us = int(round((f_idx + 1) * dt_us))
            i_hi = int(np.searchsorted(ev_t, t_end_us, side="right"))

            # Map frame time to nearest 10 ms Stage 1–3 evaluation step
            step_idx = int(np.clip(np.searchsorted(res.t_s, t_s, side="left"), 0, res.t_s.size - 1))
            pred_code = res.iris_pred_codes[step_idx]
            pred_name, pred_rgb = PRED_LABELS.get(pred_code, ("IDLE", (148, 163, 184)))
            ttc_val = int(res.ttc_est_ms[step_idx])
            ttc_str = f"{ttc_val} ms" if ttc_val != IRIS_TTC_NONE else "NONE"
            snn_on = bool(res.snn_alert_trace[step_idx])
            iris_on = pred_code == 1

            # Panel 1: RGB frame
            p_rgb = rgb_frames[f_idx].copy()
            # Panel 2: ON/OFF DVS event frame
            p_dvs = _render_event_panel(ev_x[i_lo:i_hi], ev_y[i_lo:i_hi], ev_p[i_lo:i_hi], size=size)
            i_lo = i_hi
            # Panel 3: 16x16 divergence heatmap
            if res.div_maps is not None:
                dm = np.clip(res.div_maps[step_idx] / div_scale, 0.0, 1.0)
                dm_u8 = (dm * 255.0).astype(np.uint8)
                dm_up = cv.resize(dm_u8, (size, size), interpolation=cv.INTER_NEAREST)
                p_div_bgr = cv.applyColorMap(dm_up, cv.COLORMAP_INFERNO)
                p_div = cv.cvtColor(p_div_bgr, cv.COLOR_BGR2RGB)
            else:
                p_div = np.zeros((size, size, 3), dtype=np.uint8)

            # Compose canvas with dark HUD bar
            canvas = np.full((canvas_h, canvas_w, 3), (15, 23, 42), dtype=np.uint8)
            canvas[header_h:, 0:panel_w] = p_rgb
            canvas[header_h:, panel_w : 2 * panel_w] = p_dvs
            canvas[header_h:, 2 * panel_w : 3 * panel_w] = p_div

            # Dividers
            canvas[:, panel_w - 1 : panel_w + 1] = (71, 85, 105)
            canvas[:, 2 * panel_w - 1 : 2 * panel_w + 1] = (71, 85, 105)

            # Header HUD text
            cv.putText(canvas, f"IRIS-NS: {pred_name}  |  TTC: {ttc_str}", (10, 18),
                       cv.FONT_HERSHEY_SIMPLEX, 0.48, pred_rgb, 1, cv.LINE_AA)
            snn_col = (239, 68, 68) if snn_on else (100, 116, 139)
            iris_col = (239, 68, 68) if iris_on else (34, 197, 94)
            cv.putText(canvas, f"SNN: {'ALERT' if snn_on else 'ok'}", (10, 36),
                       cv.FONT_HERSHEY_SIMPLEX, 0.44, snn_col, 1, cv.LINE_AA)
            cv.putText(canvas, f"IRIS: {'ALERT' if iris_on else 'safe'}", (125, 36),
                       cv.FONT_HERSHEY_SIMPLEX, 0.44, iris_col, 1, cv.LINE_AA)

            cv.putText(canvas, f"DVS Events (ON=Red, OFF=Blue)  t={t_s:.2f}s", (panel_w + 10, 27),
                       cv.FONT_HERSHEY_SIMPLEX, 0.46, (226, 232, 240), 1, cv.LINE_AA)

            b_state = int(res.beam_states[step_idx]) if res.beam_states is not None else 0
            b_cost = int(res.beam_costs[step_idx]) if res.beam_costs is not None else 0
            cv.putText(canvas, f"Div Map | WFST q={b_state} cost={b_cost} (Q0.8) | stalls={res.wfst_stalls}",
                       (2 * panel_w + 8, 27), cv.FONT_HERSHEY_SIMPLEX, 0.42, (226, 232, 240), 1, cv.LINE_AA)

            writer.write(cv.cvtColor(canvas, cv.COLOR_RGB2BGR))
    finally:
        writer.release()

    return out_mp4


def make_video_summary_plot(
    rgb_frames: np.ndarray,
    ev: dict[str, np.ndarray | float | int],
    res: Phase1cResult,
    out_path: Path,
) -> None:
    """Save static 3-panel summary figure matching the style of phase1c_dsec_demo.png."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=140)
    fig.suptitle(
        f"Project IRIS-NS — Phase 1C Video-to-DVS Pipeline ({res.seq_name}  |  [{res.start_sec:.2f}, {res.end_sec:.2f}] s  |  RANSAC Ego-Fallback)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )

    # Panel (a): Peak divergence frame RGB with ON/OFF DVS events overlaid
    pk_step = int(np.argmax(res.div_peak)) if res.div_peak.size else 0
    pk_t_s = float(res.t_s[pk_step]) if res.t_s.size else 0.0
    fps = float(ev["fps"])
    f_idx = int(np.clip(round(pk_t_s * fps), 0, rgb_frames.shape[0] - 1))
    overlay = rgb_frames[f_idx].copy()
    ev_x = np.asarray(ev["x"], dtype=np.int32)
    ev_y = np.asarray(ev["y"], dtype=np.int32)
    ev_t = np.asarray(ev["t_us"], dtype=np.int64)
    ev_p = np.asarray(ev["p"], dtype=np.int8)
    i0 = int(np.searchsorted(ev_t, int(round(max(0.0, pk_t_s - 0.030) * 1e6)), side="left"))
    i1 = int(np.searchsorted(ev_t, int(round((pk_t_s + 0.015) * 1e6)), side="right"))
    if i1 > i0:
        xw, yw, pw = ev_x[i0:i1], ev_y[i0:i1], ev_p[i0:i1]
        overlay[yw[pw < 0], xw[pw < 0]] = (59, 130, 246)
        overlay[yw[pw > 0], xw[pw > 0]] = (239, 68, 68)

    ax = axes[0]
    ax.imshow(overlay)
    ax.set_title(f"(a) Video + DVS Overlay (t = {pk_t_s:.2f} s)\nEvents: {res.raw_events:,} (ON=red, OFF=blue)")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")

    # Panel (b): Stage 1 divergence + wakeup + Pure SNN vs IRIS-NS alert timeline
    ax = axes[1]
    t_abs = res.t_s + res.start_sec
    ax.plot(t_abs, res.div_peak, color="#1f77b4", lw=1.8, label="Peak Half-Divergence (s⁻¹)")
    ax.axhline(0.55, color="#2ca02c", ls="--", lw=1.2, label="Tier 1 τ_div = 0.55 s⁻¹")
    ax.fill_between(t_abs, 0.0, res.div_peak, where=res.wakeup, color="#ff7f0e", alpha=0.22,
                    label=f"Wakeup ({res.wakeup_duty_cycle*100:.0f}% duty)")
    y_top = max(float(np.max(res.div_peak)) * 1.62, 1.0)
    iris_hz_mask = np.array([c == 1 for c in res.iris_pred_codes], dtype=bool)
    bar_mask = np.array([c == 2 for c in res.iris_pred_codes], dtype=bool)
    if np.any(res.snn_alert_trace):
        ax.scatter(t_abs[res.snn_alert_trace], np.full(int(np.sum(res.snn_alert_trace)), y_top * 0.75),
                   s=6, color="#d62728", marker="s", label=f"Pure SNN ({res.snn_hazard_frames}f)")
    if np.any(iris_hz_mask):
        ax.scatter(t_abs[iris_hz_mask], np.full(int(np.sum(iris_hz_mask)), y_top * 0.70),
                   s=6, color="#111827", marker="|", label=f"IRIS-NS Hazard ({res.iris_hazard_frames}f)")
    if np.any(bar_mask):
        ax.scatter(t_abs[bar_mask], np.full(int(np.sum(bar_mask)), y_top * 0.65),
                   s=6, color="#0284c7", marker="|", label=f"Barrier-Safe ({res.barrier_safe_frames}f)")
    ax.set_title(f"(b) Stage 1 Divergence & Alert Timeline\nWFST stalls: {res.wfst_stalls}")
    ax.set_xlabel("Video Time (s)")
    ax.set_ylabel("Half-Divergence (s⁻¹)")
    ax.set_ylim(0.0, y_top)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", fontsize=6.6, ncol=2, framealpha=0.92)

    # Panel (c): WFST token breakdown bar chart
    ax = axes[2]
    labels = ["Hazard\n(In-Lane)", "Barrier\nSafe", "Doorway\nBenign", "Crossing\nFast", "Idle"]
    idle_f = max(0, len(res.iris_pred_codes) - sum(c != 0 for c in res.iris_pred_codes))
    vals = [
        sum(c == 1 for c in res.iris_pred_codes),
        sum(c == 2 for c in res.iris_pred_codes),
        sum(c == 3 for c in res.iris_pred_codes),
        sum(c == 4 for c in res.iris_pred_codes),
        idle_f,
    ]
    bar_colors = ["#dc2626", "#0284c7", "#16a34a", "#f59e0b", "#94a3b8"]
    bars = ax.bar(labels, vals, color=bar_colors, edgecolor="#1e293b", lw=0.7)
    y_btop = max(max(vals) * 1.25, 10)
    ax.set_ylim(0, y_btop)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() * 0.5, v + y_btop * 0.02, str(v), ha="center", va="bottom", fontsize=8.5)
    valid_ttc = res.ttc_est_ms[res.ttc_est_ms != IRIS_TTC_NONE]
    ttc_note = f"Min TTC est.: {int(np.min(valid_ttc))} ms" if valid_ttc.size else "No looming TTC"
    ax.set_title(f"(c) WFST Token Breakdown ({len(res.iris_pred_codes)} steps)\n{ttc_note}")
    ax.set_ylabel("Step count (10 ms stride)")
    ax.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="IRIS-NS Phase 1C Video-to-DVS Annotated Demo")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--video", type=Path, help="Path to input .mp4 / .avi video")
    group.add_argument("--demo-clip", action="store_true",
                       help="Generate & run synthetic 320x320 multi-scene street MP4 (default)")
    parser.add_argument("--start-sec", type=float, default=0.0, help="Start timestamp in seconds")
    parser.add_argument("--duration-sec", type=float, default=None, help="Duration to process in seconds")
    parser.add_argument("--c-th", type=float, default=0.25, help="Log-intensity contrast threshold")
    parser.add_argument("--out-video", type=Path, default=REPO_ROOT / "sim" / "video_demo_out.mp4")
    parser.add_argument("--out-plot", type=Path, default=REPO_ROOT / "sim" / "phase1c_video_demo.png")
    args = parser.parse_args()

    if args.video is not None:
        in_video = args.video
        seq_name = args.video.stem
    else:
        in_video = generate_demo_street_mp4(REPO_ROOT / "data" / "demo_street.mp4")
        seq_name = "demo_street"

    ev = video_to_events(
        in_video,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        c_th=args.c_th,
        return_rgb_frames=True,
    )
    rgb_frames = np.asarray(ev.pop("rgb_frames"), dtype=np.uint8)
    seq = events_to_dsec_sequence(ev, name=seq_name)
    res = evaluate_dsec_sequence(seq, record_debug_maps=True)

    render_annotated_video(rgb_frames, ev, res, args.out_video)
    make_video_summary_plot(rgb_frames, ev, res, args.out_plot)

    print("=== Project IRIS-NS (Charter v2.2) — Phase 1C Video-to-DVS Demo ===")
    print(f"Input video          : {in_video} ({rgb_frames.shape[0]} frames @ {float(ev['fps']):.1f} FPS)")
    print(f"Events emitted       : {res.raw_events:,} (C_th={args.c_th})")
    print(f"Tier 1 wakeup duty   : {res.wakeup_duty_cycle * 100:.1f}% (FOE bg active: {res.foe_active_duty * 100:.1f}%)")
    print(f"WFST syntax stalls   : {res.wfst_stalls}")
    print(f"Pure SNN hazard frm  : {res.snn_hazard_frames} / {res.t_s.size}")
    print(f"IRIS-NS hazard frm   : {res.iris_hazard_frames} / {res.t_s.size}")
    print(f"IRIS-NS barrier-safe : {res.barrier_safe_frames} / {res.t_s.size}")
    print(f"IRIS-NS doorway/cross: {res.doorway_frames} / {res.crossing_frames}")
    print(f"Saved annotated MP4  : {args.out_video}")
    print(f"Saved summary plot   : {args.out_plot}")
    return 0 if res.wfst_stalls == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
