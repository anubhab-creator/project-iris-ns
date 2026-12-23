"""Project IRIS-NS (Phase 1C) — Vectorized Video-to-DVS Event Stream Emulator.

Converts any standard frame-based video (``.mp4`` / ``.avi``) into an
asynchronous microsecond-timestamped DVS event stream ``(x, y, t_us, p)`` using
a physically faithful log-intensity contrast-change model:
  1. Resize frames to ``320x320`` float32 grayscale normalized to ``[0, 1]``.
  2. Log-intensity ``L = log(I + eps)`` (``eps = 1e-3``).
  3. Per-pixel reference ``L_ref`` emits ON (``+1``) / OFF (``-1``) events when
     ``|L - L_ref| >= C_th`` (default ``C_th = 0.25``).
  4. Linear sub-frame timestamp interpolation across multiple contrast crossings
     between consecutive frames, with a per-pixel ``1 ms`` refractory period.

Outputs the exact ``(x, y, t_us, p)`` dictionary contract compatible with
``sim/dsec_loader.py`` and ``sim/run_phase1c_dsec.py``.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from sim.dsec_loader import DsecSequence
from sim.iris_types import IRIS_SENSOR_H, IRIS_SENSOR_W

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]


def frames_to_events(
    frames_gray: np.ndarray,
    fps: float,
    c_th: float = 0.25,
    eps: float = 1e-3,
    refractory_us: int = 1000,
    max_crossings: int = 6,
) -> dict[str, np.ndarray | float | int]:
    """Convert a stack of grayscale float32 frames ``[T, H, W]`` in ``[0, 1]`` into DVS events."""
    if frames_gray.ndim != 3 or frames_gray.shape[0] == 0:
        raise ValueError("frames_gray must have shape [T, H, W] with T >= 1")
    if fps <= 0.0:
        raise ValueError("fps must be positive")
    if c_th <= 0.0:
        raise ValueError("c_th must be positive")

    n_frames, h, w = frames_gray.shape
    dt_us = 1_000_000.0 / float(fps)

    # Log-intensity reference initialized from frame 0
    l_ref = np.log(np.clip(frames_gray[0], 0.0, 1.0).astype(np.float32) + np.float32(eps))
    last_t_us = np.full((h, w), -int(refractory_us) - 1, dtype=np.int64)

    xs_out: list[np.ndarray] = []
    ys_out: list[np.ndarray] = []
    ts_out: list[np.ndarray] = []
    ps_out: list[np.ndarray] = []

    inv_c = np.float32(1.0 / c_th)

    for k in range(1, n_frames):
        t0_us = (k - 1) * dt_us
        t1_us = k * dt_us
        l_curr = np.log(np.clip(frames_gray[k], 0.0, 1.0).astype(np.float32) + np.float32(eps))
        delta = l_curr - l_ref
        abs_d = np.abs(delta)
        n_cross = np.minimum(np.floor(abs_d * inv_c).astype(np.int32), int(max_crossings))
        if not np.any(n_cross > 0):
            continue

        pol_grid = np.where(delta >= 0.0, np.int8(1), np.int8(-1))
        max_k_frame = int(n_cross.max())

        # Interpolate sub-frame crossing times m = 1..max_k_frame (vectorized per crossing rank)
        for m in range(1, max_k_frame + 1):
            ys, xs = np.nonzero(n_cross >= m)
            if ys.size == 0:
                continue
            frac = np.clip((m * c_th) / np.maximum(abs_d[ys, xs], 1e-6), 0.0, 1.0)
            t_ev = np.round(t0_us + (t1_us - t0_us) * frac).astype(np.int64)

            # Enforce per-pixel refractory period
            can_fire = (t_ev - last_t_us[ys, xs]) >= int(refractory_us)
            if not np.any(can_fire):
                continue

            yf = ys[can_fire]
            xf = xs[can_fire]
            tf = t_ev[can_fire]
            pf = pol_grid[yf, xf]

            last_t_us[yf, xf] = tf
            l_ref[yf, xf] = l_ref[yf, xf] + pf.astype(np.float32) * np.float32(c_th)

            xs_out.append(xf.astype(np.uint16))
            ys_out.append(yf.astype(np.uint16))
            ts_out.append(tf)
            ps_out.append(pf)

        # Prevent permanent latch if a pixel jumped > max_crossings * c_th in one frame
        sat = np.abs(l_curr - l_ref) > (max_crossings * c_th)
        if np.any(sat):
            l_ref[sat] = l_curr[sat]

    if xs_out:
        all_x = np.concatenate(xs_out)
        all_y = np.concatenate(ys_out)
        all_t = np.concatenate(ts_out)
        all_p = np.concatenate(ps_out)
        order = np.argsort(all_t, kind="mergesort")
        all_x, all_y, all_t, all_p = all_x[order], all_y[order], all_t[order], all_p[order]
    else:
        all_x = np.empty(0, dtype=np.uint16)
        all_y = np.empty(0, dtype=np.uint16)
        all_t = np.empty(0, dtype=np.int64)
        all_p = np.empty(0, dtype=np.int8)

    duration_s = (n_frames - 1) / float(fps) if n_frames > 1 else 0.0
    return {
        "x": all_x,
        "y": all_y,
        "t_us": all_t,
        "p": all_p,
        "fps": float(fps),
        "duration_s": float(duration_s),
        "frame_count": int(n_frames),
        "width": int(w),
        "height": int(h),
    }


def _upsample_frames_optical_flow(gray_stack: np.ndarray, subframes: int) -> np.ndarray:
    """Temporally upsample grayscale frames via Farneback optical-flow warping (v2e-style).

    Eliminates 40–80 ms frame-jump artifacts so DVS contrast edges sweep smoothly
    across pixels and produce physically faithful ON/OFF event trails.
    """
    if subframes <= 1 or gray_stack.shape[0] < 2:
        return gray_stack
    n_f, h, w = gray_stack.shape
    out = np.empty(((n_f - 1) * subframes + 1, h, w), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    pos = 0
    for k in range(n_f - 1):
        f0 = gray_stack[k]
        f1 = gray_stack[k + 1]
        u0 = (np.clip(f0, 0.0, 1.0) * 255.0).astype(np.uint8)
        u1 = (np.clip(f1, 0.0, 1.0) * 255.0).astype(np.uint8)
        # Compute flow at half-res (160x160) for speed, then scale vectors back
        s0 = cv2.resize(u0, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        s1 = cv2.resize(u1, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        fl_s = cv2.calcOpticalFlowFarneback(s0, s1, None, 0.5, 2, 13, 2, 5, 1.1, 0)
        flow = cv2.resize(fl_s, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
        out[pos] = f0
        pos += 1
        for s in range(1, subframes):
            alpha = float(s) / float(subframes)
            # Bidirectional warp blend prevents disocclusion tearing
            w0 = cv2.remap(f0, xx - alpha * flow[:, :, 0], yy - alpha * flow[:, :, 1],
                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            w1 = cv2.remap(f1, xx + (1.0 - alpha) * flow[:, :, 0], yy + (1.0 - alpha) * flow[:, :, 1],
                           interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            out[pos] = (1.0 - alpha) * w0 + alpha * w1
            pos += 1
    out[pos] = gray_stack[-1]
    return out


def video_to_events(
    video_path: str | Path,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    c_th: float = 0.25,
    eps: float = 1e-3,
    refractory_us: int = 1000,
    size: int = IRIS_SENSOR_W,
    max_crossings: int = 6,
    return_rgb_frames: bool = False,
    flow_interp_subframes: int = 4,
) -> dict[str, np.ndarray | float | int]:
    """Read an ``.mp4`` / ``.avi`` video and emulate a ``320x320`` asynchronous DVS stream."""
    if cv2 is None:
        raise ImportError(
            "OpenCV is required for video_to_events(). "
            "Install it with: pip install -r requirements-video.txt"
        )

    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        start_frame = max(0, int(round(max(0.0, start_sec) * fps)))
        max_frames = None if duration_sec is None else max(2, int(round(duration_sec * fps)) + 1)
        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))

        gray_list: list[np.ndarray] = []
        rgb_list: list[np.ndarray] = []
        while max_frames is None or len(gray_list) < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            bgr_rs = cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(bgr_rs, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
            gray_list.append(gray)
            if return_rgb_frames:
                rgb_list.append(cv2.cvtColor(bgr_rs, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if len(gray_list) < 2:
        raise RuntimeError(f"Video slice yielded fewer than 2 frames: {path}")

    gray_stack = np.stack(gray_list, axis=0)
    eff_fps = fps
    if flow_interp_subframes > 1:
        gray_stack = _upsample_frames_optical_flow(gray_stack, flow_interp_subframes)
        eff_fps = fps * float(flow_interp_subframes)

    out = frames_to_events(
        gray_stack,
        fps=eff_fps,
        c_th=c_th,
        eps=eps,
        refractory_us=refractory_us,
        max_crossings=max_crossings,
    )
    # Report original video FPS for downstream annotated MP4 frame matching
    out["fps"] = float(fps)
    out["frame_count"] = int(len(gray_list))
    out["start_sec"] = float(start_sec)
    if return_rgb_frames:
        out["rgb_frames"] = np.stack(rgb_list, axis=0)
    return out


def events_to_dsec_sequence(
    ev: dict[str, np.ndarray | float | int],
    name: str = "video_stream",
) -> DsecSequence:
    """Wrap an emulated DVS event dictionary into a ``DsecSequence`` for blind Stage 1–3."""
    dur = float(ev["duration_s"])
    t_empty = np.arange(0.0, max(dur, 0.01) + 0.005, 0.010, dtype=np.float64)
    z = np.zeros_like(t_empty)
    t_us = np.asarray(ev["t_us"], dtype=np.int64)
    start_sec = float(ev.get("start_sec", 0.0))
    return DsecSequence(
        name=name,
        duration_s=dur,
        x=np.asarray(ev["x"], dtype=np.uint16),
        y=np.asarray(ev["y"], dtype=np.uint16),
        t_us=t_us,
        p=np.asarray(ev["p"], dtype=np.int8),
        has_real_imu=False,
        imu_t_s=t_empty,
        wx=z,
        wy=z,
        wz=z,
        tracks={},
        hot_pixels_removed=0,
        raw_event_count=int(t_us.size),
        start_sec=start_sec,
        end_sec=start_sec + dur,
        t_offset_us=0,
        used_ms_to_idx=False,
        tracks_are_absolute=False,
    )
