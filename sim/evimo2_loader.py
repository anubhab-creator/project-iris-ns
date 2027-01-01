"""Project IRIS-NS (Phase 2A) — Real EV-IMO2v2 Event Stream Loader.

Supports the official EV-IMO2v2 ``.npz``/``.npy`` directory layout
(https://better-flow.github.io/evimo/download_evimo_2.html, CC BY-SA 4.0):
  <seq_dir>/
    dataset_events_t.npy     # float64/float32 [N, 1] or [N] timestamps (seconds)
    dataset_events_xy.npy    # uint16 [N, 2] pixel coordinates in 640x480
    dataset_events_p.npy     # uint8/int8 [N, 1] or [N] polarity {0, 1}
    dataset_info.npz         # K (3x3), D, meta (imu, frames, camera intrinsics)
    dataset_depth.npz        # depth_<id:010d> uint16 (480, 640) in mm
    dataset_mask.npz         # mask_<id:010d>  uint16 (480, 640), obj_id * 1000

Key geometric & physical contracts:
  1. Aspect-preserving ``640x480 -> 320x320`` projection:
     Center-crop ``x in [80, 560)``, ``y in [0, 480)`` (``480x480``), then scale
     by ``s = 320 / 480 = 2/3``. Camera intrinsics are transformed identically:
         fx' = fx * s, fy' = fy * s, cx' = (cx - 80) * s, cy' = cy * s
     so normalized pinhole rays ``(x - cx)/fx`` and ``(y - cy)/fy`` are
     mathematically invariant before vs. after downsampling.
  2. Synchronized ``1 kHz`` IMU gyro alignment:
     Reads ``meta['imu']['/prophesee/left/imu']`` and transforms angular rate
     into the camera frame via ``w_cam = R_cam_imu @ w_imu``. Empirically
     verified against Vicon camera body angular velocity across all 5
     ``left_camera/imo_ll`` sequences: ``R_cam_imu = diag(-1, -1, +1)``
     reduces Vicon-vs-IMU RMS residual from >15 deg/s to 1.4-1.8 deg/s.
  3. ``60 Hz`` Vicon ground-truth depth, masks, and TTC:
     Applies the exact same center-crop + nearest-neighbor ``320x320`` resize.
     Computes median valid depth ``Z(t)`` over foreground mask ``mask > 0`` in
     the central lane, finite-difference ``dZ/dt``, and
     ``TTC_GT(t) = -Z(t) / (dZ/dt)`` when approaching (``dZ/dt < 0``).
     Zero ground-truth leakage into inference: GT fields are stored solely for
     post-hoc evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from sim.dsec_loader import filter_hot_pixels, normalize_polarity
from sim.iris_types import IRIS_SENSOR_H, IRIS_SENSOR_W

EVIMO2_RAW_W = 640
EVIMO2_RAW_H = 480
EVIMO2_CROP_X_OFF = (EVIMO2_RAW_W - EVIMO2_RAW_H) // 2  # 80 px
EVIMO2_CROP_Y_OFF = 0
EVIMO2_CROP_SIZE = EVIMO2_RAW_H  # 480 px
EVIMO2_SCALE = IRIS_SENSOR_W / EVIMO2_CROP_SIZE  # 320 / 480 = 2/3

# Verified empirically against Vicon camera body angular velocity on all 5
# EV-IMO2v2 left_camera/imo_ll sequences (corr(cam, imu) ~= diag(-1, -1, +1)).
DEFAULT_R_CAM_IMU = np.diag([-1.0, -1.0, 1.0]).astype(np.float64)

# Default central-lane ROI in 320x320 projected coordinates (matches Stage 1/2
# central hazard lane: cols [80, 240), rows [80, 240)).
DEFAULT_LANE_ROI = (80, 240, 80, 240)  # (x0, x1, y0, y1)

# Ground-truth looming hazard criteria (evaluation ONLY)
GT_HAZARD_TTC_MAX_S = 1.50
GT_HAZARD_MIN_CLOSING_MPS = 0.12

# Binary label strings
GT_LOOMING_HAZARD = "GT_LOOMING_HAZARD"
GT_SAFE = "GT_SAFE"


@dataclass(frozen=True)
class ScaledIntrinsics:
    """Pinhole camera intrinsics transformed identically with crop + scale."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int = IRIS_SENSOR_W
    height: int = IRIS_SENSOR_H

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass
class Evimo2GroundTruth:
    """60 Hz Vicon ground-truth series aligned to relative event time ``t_s``."""

    frame_t_s: np.ndarray        # float64 [F] relative timestamps (s)
    frame_ids: np.ndarray        # int64   [F]
    z_med_m: np.ndarray          # float64 [F] median valid lane depth (m), nan if invalid
    dz_dt_mps: np.ndarray        # float64 [F] smoothed closing rate dZ/dt (m/s), <0 = approaching
    ttc_gt_s: np.ndarray         # float64 [F] -Z / (dZ/dt) when approaching, np.inf otherwise
    fg_pixels: np.ndarray        # int32   [F] valid foreground pixels inside central lane ROI
    has_gt_cover: np.ndarray     # bool    [F] True where valid central-lane foreground depth exists
    # Optional sample frames (320x320) saved for diagnostic visualization
    sample_depths_m: list[np.ndarray] | None = None
    sample_masks: list[np.ndarray] | None = None
    sample_t_s: list[float] | None = None


@dataclass
class Evimo2Sequence:
    """Loaded EV-IMO2v2 sequence projected cleanly onto the 320x320 IRIS grid."""

    name: str
    split: str
    duration_s: float
    t0_abs_s: float
    raw_event_count: int
    dropped_out_of_crop: int
    hot_pixels_removed: int
    # Projected 320x320 asynchronous events
    x: np.ndarray                # uint16 [N] in 0..319
    y: np.ndarray                # uint16 [N] in 0..319
    t_us: np.ndarray             # int64  [N] relative microsecond timestamps from 0
    p: np.ndarray                # int8   [N] normalized polarity in {-1, +1}
    # Camera intrinsics in 320x320 space
    K_raw: np.ndarray            # float64 [3, 3]
    intrinsics: ScaledIntrinsics
    # Synchronized 1 kHz IMU gyro in camera frame
    has_real_imu: bool
    R_cam_imu: np.ndarray        # float64 [3, 3]
    imu_t_s: np.ndarray          # float64 [M] relative time (s)
    wx: np.ndarray               # float64 [M] camera-frame pitch rate (rad/s)
    wy: np.ndarray               # float64 [M] camera-frame yaw rate (rad/s)
    wz: np.ndarray               # float64 [M] camera-frame roll rate (rad/s)
    # 60 Hz Vicon GT (evaluation ONLY)
    gt: Evimo2GroundTruth
    gt_valid_t_min_s: float
    gt_valid_t_max_s: float
    unique_mask_ids: tuple[int, ...] = ()
    imo_mask_ids: tuple[int, ...] = ()
    baf_events_removed: int = 0
    refractory_events_removed: int = 0


def scale_intrinsics(
    K_raw: np.ndarray,
    x_off: int = EVIMO2_CROP_X_OFF,
    y_off: int = EVIMO2_CROP_Y_OFF,
    scale: float = EVIMO2_SCALE,
) -> ScaledIntrinsics:
    """Transform ``640x480`` pinhole intrinsics identically with center-crop + scale.

    Guarantees exact pinhole ray invariance:
        ``(x' - cx') / fx' == (x - cx) / fx``
        ``(y' - cy') / fy' == (y - cy) / fy``
    where ``x' = (x - x_off) * scale``, ``y' = (y - y_off) * scale``.
    """
    K = np.asarray(K_raw, dtype=np.float64)
    fx = float(K[0, 0]) * scale
    fy = float(K[1, 1]) * scale
    cx = (float(K[0, 2]) - float(x_off)) * scale
    cy = (float(K[1, 2]) - float(y_off)) * scale
    return ScaledIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy)


def project_events_center_crop(
    xy_raw: np.ndarray,
    x_off: int = EVIMO2_CROP_X_OFF,
    y_off: int = EVIMO2_CROP_Y_OFF,
    crop_size: int = EVIMO2_CROP_SIZE,
    out_size: int = IRIS_SENSOR_W,
    return_float: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center-crop ``640x480 -> 480x480`` and scale to ``320x320``.

    Returns ``(x_proj, y_proj, keep_mask)`` where ``keep_mask`` marks events
    falling strictly inside the ``480x480`` crop.
    """
    xy = np.asarray(xy_raw)
    xr = xy[:, 0].astype(np.float64)
    yr = xy[:, 1].astype(np.float64)
    keep = (
        (xr >= float(x_off))
        & (xr < float(x_off + crop_size))
        & (yr >= float(y_off))
        & (yr < float(y_off + crop_size))
    )
    scale = float(out_size) / float(crop_size)
    xf = (xr[keep] - float(x_off)) * scale
    yf = (yr[keep] - float(y_off)) * scale
    if return_float:
        return xf, yf, keep
    x_i = np.clip(np.floor(xf).astype(np.int32), 0, out_size - 1).astype(np.uint16)
    y_i = np.clip(np.floor(yf).astype(np.int32), 0, out_size - 1).astype(np.uint16)
    return x_i, y_i, keep


def resize_frame_crop_nearest(
    frame: np.ndarray,
    x_off: int = EVIMO2_CROP_X_OFF,
    y_off: int = EVIMO2_CROP_Y_OFF,
    crop_size: int = EVIMO2_CROP_SIZE,
    out_size: int = IRIS_SENSOR_W,
) -> np.ndarray:
    """Apply exact center-crop + nearest-neighbor resize to a 2-D depth/mask frame."""
    crop = frame[y_off : y_off + crop_size, x_off : x_off + crop_size]
    idx = np.clip(
        np.floor((np.arange(out_size, dtype=np.float64) + 0.5) * (crop_size / out_size)).astype(np.int32),
        0,
        crop_size - 1,
    )
    return crop[np.ix_(idx, idx)]


def align_imu_to_camera(
    imu_t_s: np.ndarray,
    w_imu_xyz: np.ndarray,
    R_cam_imu: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate raw IMU gyroscope rates ``[M, 3]`` into the camera frame."""
    R = DEFAULT_R_CAM_IMU if R_cam_imu is None else np.asarray(R_cam_imu, dtype=np.float64)
    w = np.asarray(w_imu_xyz, dtype=np.float64)
    if w.size == 0:
        z = np.zeros(0, dtype=np.float64)
        return z, z, z
    w_cam = (R @ w.T).T
    order = np.argsort(imu_t_s, kind="mergesort")
    w_cam = w_cam[order]
    return w_cam[:, 0], w_cam[:, 1], w_cam[:, 2]


def interpolate_gyro_to_windows(
    window_t_s: np.ndarray,
    imu_t_s: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    wz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly interpolate camera-frame ``(wx, wy, wz)`` onto window timestamps."""
    if imu_t_s.size == 0:
        z = np.zeros_like(window_t_s, dtype=np.float64)
        return z, z, z
    return (
        np.interp(window_t_s, imu_t_s, wx),
        np.interp(window_t_s, imu_t_s, wy),
        np.interp(window_t_s, imu_t_s, wz),
    )


def _quat_to_R(q: dict[str, float]) -> np.ndarray:
    w, x, y, z = float(q["w"]), float(q["x"]), float(q["y"]), float(q["z"])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _detect_imo_mask_ids(frames: list[dict], rel_motion_thresh_m: float = 0.08) -> tuple[int, ...]:
    """Identify independently moving objects (relative to largest static prop)."""
    obj_ids = sorted({k for f in frames for k in f if k.isdigit()}, key=int)
    if not obj_ids:
        return ()
    # Pick reference prop with smallest world span present in the most frames
    ref_oid = "22" if any("22" in f for f in frames) else obj_ids[0]
    imo_ids: list[int] = []
    for oid in obj_ids:
        if oid == ref_oid:
            continue
        dists = []
        for f in frames:
            if oid in f and ref_oid in f:
                po = f[oid]["pos"]["t"]
                pr = f[ref_oid]["pos"]["t"]
                dists.append(
                    float(
                        np.linalg.norm(
                            [po["x"] - pr["x"], po["y"] - pr["y"], po["z"] - pr["z"]]
                        )
                    )
                )
        if len(dists) >= 5 and (max(dists) - min(dists)) > rel_motion_thresh_m:
            imo_ids.append(int(oid) * 1000)
    return tuple(imo_ids)


def extract_imo_foreground_mask(
    mask_frame: np.ndarray,
    imo_mask_ids: tuple[int, ...],
    x_off: int = EVIMO2_CROP_X_OFF,
    y_off: int = EVIMO2_CROP_Y_OFF,
    crop_size: int = EVIMO2_CROP_SIZE,
) -> np.ndarray:
    """Return boolean IMO foreground mask after EV-IMO2v2 center-crop.

    In EV-IMO2v2 ``dataset_mask.npz``, ``0`` is unmapped/invalid and static
    room background/props carry non-zero IDs (e.g., ``9000``, ``22000``,
    ``24000``). Only IDs returned by ``_detect_imo_mask_ids``
    (``seq.imo_mask_ids``) are true independently moving objects. When
    ``imo_mask_ids`` is empty, returns all-``False`` so static scenes are
    never mislabeled as foreground.
    """
    crop = mask_frame[y_off : y_off + crop_size, x_off : x_off + crop_size]
    if not imo_mask_ids:
        return np.zeros(crop.shape, dtype=bool)
    return np.isin(crop, tuple(int(i) for i in imo_mask_ids))


def compute_vicon_gt_ttc(
    frame_t_s: np.ndarray,
    frame_ids: np.ndarray,
    depth_npz: np.lib.npyio.NpzFile | dict[str, np.ndarray],
    mask_npz: np.lib.npyio.NpzFile | dict[str, np.ndarray],
    lane_roi: tuple[int, int, int, int] = DEFAULT_LANE_ROI,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    min_fg_pixels: int = 50,
    exclude_mask_ids: tuple[int, ...] = (),
    include_mask_ids: tuple[int, ...] | None = None,
    smooth_win: int = 5,
    keep_samples: int = 0,
) -> Evimo2GroundTruth:
    """Compute central-lane foreground median depth ``Z(t)``, ``dZ/dt``, and ``TTC_GT``."""
    x0, x1, y0, y1 = lane_roi
    n = frame_t_s.size
    z_med = np.full(n, np.nan, dtype=np.float64)
    fg_pix = np.zeros(n, dtype=np.int32)
    has_cover = np.zeros(n, dtype=bool)

    sample_indices: set[int] = set()
    if keep_samples > 0 and n > 0:
        sample_indices = set(np.linspace(0, n - 1, min(keep_samples, n), dtype=int).tolist())
    sample_depths: list[np.ndarray] = []
    sample_masks: list[np.ndarray] = []
    sample_ts: list[float] = []

    for i in range(n):
        fid = int(frame_ids[i])
        dk = f"depth_{fid:010d}"
        mk = f"mask_{fid:010d}"
        if dk not in depth_npz or mk not in mask_npz:
            continue
        d_raw = depth_npz[dk]
        m_raw = mask_npz[mk]
        d_320 = resize_frame_crop_nearest(d_raw).astype(np.float64) * 1e-3  # mm -> m
        m_320 = resize_frame_crop_nearest(m_raw)

        if i in sample_indices:
            sample_depths.append(d_320.astype(np.float32))
            sample_masks.append(m_320.astype(np.uint16))
            sample_ts.append(float(frame_t_s[i]))

        d_roi = d_320[y0:y1, x0:x1]
        m_roi = m_320[y0:y1, x0:x1]

        if include_mask_ids is not None:
            fg = np.isin(m_roi, include_mask_ids)
        else:
            fg = m_roi > 0
            if exclude_mask_ids:
                fg = fg & (~np.isin(m_roi, exclude_mask_ids))
        valid = fg & (d_roi >= min_depth_m) & (d_roi <= max_depth_m)
        cnt = int(np.sum(valid))
        fg_pix[i] = cnt
        if cnt >= min_fg_pixels:
            z_med[i] = float(np.median(d_roi[valid]))
            has_cover[i] = True

    # Smooth Z(t) along contiguous valid segments before finite-differencing
    dz_dt = np.full(n, np.nan, dtype=np.float64)
    ttc_gt = np.full(n, np.inf, dtype=np.float64)
    valid_idx = np.flatnonzero(np.isfinite(z_med))
    if valid_idx.size >= 3:
        z_interp = np.interp(frame_t_s, frame_t_s[valid_idx], z_med[valid_idx])
        if smooth_win >= 3 and z_interp.size >= smooth_win:
            k = np.ones(smooth_win, dtype=np.float64) / float(smooth_win)
            pad_n = smooth_win // 2
            z_pad = np.pad(z_interp, pad_n, mode="edge")
            z_s = np.convolve(z_pad, k, mode="valid")[: z_interp.size]
        else:
            z_s = z_interp
        # Respect gaps > 0.10 s so we never differentiate across Vicon dropouts
        dt = np.diff(frame_t_s)
        grad = np.gradient(z_s, frame_t_s)
        for i in range(n):
            if not has_cover[i]:
                continue
            near_gap = (i > 0 and dt[i - 1] > 0.10) or (i < n - 1 and dt[i] > 0.10)
            if near_gap:
                continue
            dz_dt[i] = float(grad[i])
            if grad[i] < -1e-3 and z_s[i] > 0.0:
                ttc_gt[i] = float(z_s[i] / (-grad[i]))

    return Evimo2GroundTruth(
        frame_t_s=frame_t_s,
        frame_ids=frame_ids,
        z_med_m=z_med,
        dz_dt_mps=dz_dt,
        ttc_gt_s=ttc_gt,
        fg_pixels=fg_pix,
        has_gt_cover=has_cover,
        sample_depths_m=sample_depths if keep_samples > 0 else None,
        sample_masks=sample_masks if keep_samples > 0 else None,
        sample_t_s=sample_ts if keep_samples > 0 else None,
    )


def sample_window_gt_labels(
    gt: Evimo2GroundTruth,
    window_t_s: np.ndarray,
    ttc_hazard_max_s: float = GT_HAZARD_TTC_MAX_S,
    min_closing_mps: float = GT_HAZARD_MIN_CLOSING_MPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate Vicon GT onto ``10 ms`` Stage 1 windows.

    Returns ``(ttc_gt_s, dz_dt_mps, gt_labels, valid_mask)`` where ``gt_labels``
    contains ``GT_LOOMING_HAZARD`` or ``GT_SAFE`` strings and ``valid_mask``
    marks windows covered by valid Vicon foreground depth frames.
    """
    m = window_t_s.size
    ttc_w = np.full(m, np.inf, dtype=np.float64)
    dz_w = np.zeros(m, dtype=np.float64)
    valid_w = np.zeros(m, dtype=bool)
    labels = np.full(m, GT_SAFE, dtype="<U20")

    if gt.frame_t_s.size == 0:
        return ttc_w, dz_w, labels, valid_w

    t_min, t_max = float(gt.frame_t_s[0]), float(gt.frame_t_s[-1])
    for i, t in enumerate(window_t_s):
        if t < t_min or t > t_max:
            continue
        j = int(np.searchsorted(gt.frame_t_s, t))
        if j >= gt.frame_t_s.size:
            j = gt.frame_t_s.size - 1
        elif j > 0 and abs(gt.frame_t_s[j - 1] - t) < abs(gt.frame_t_s[j] - t):
            j -= 1
        if abs(gt.frame_t_s[j] - t) <= 0.035 and gt.has_gt_cover[j] and np.isfinite(gt.dz_dt_mps[j]):
            valid_w[i] = True
            dz_w[i] = float(gt.dz_dt_mps[j])
            ttc_w[i] = float(gt.ttc_gt_s[j])
            if dz_w[i] <= -min_closing_mps and ttc_w[i] <= ttc_hazard_max_s:
                labels[i] = GT_LOOMING_HAZARD
    return ttc_w, dz_w, labels, valid_w


def filter_baf(
    x: np.ndarray,
    y: np.ndarray,
    t_us: np.ndarray,
    p: np.ndarray,
    dt_baf_us: int = 5000,
    sensor_w: int = IRIS_SENSOR_W,
    sensor_h: int = IRIS_SENSOR_H,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Causal vectorized DVS Background Activity Filter (3x3 spatial-temporal correlation).

    Matches Prophesee GenX320 on-chip BAF/STC semantics: keeps an incoming event
    ``(x, y, t_us, p)`` ONLY if at least one *different* neighbor pixel inside
    its ``3x3`` neighborhood fired within ``[t_us - dt_baf_us, t_us]``.
    Self-events (``dx = dy = 0``) are excluded so isolated repeating hot pixels
    are rejected automatically.

    Uses exact ``int64`` packed ``(pixel_id << 36) | t_us`` binary search across
    the 8 neighbor offsets — microsecond-exact and fully vectorized in NumPy.
    Returns ``(x_kept, y_kept, t_kept, p_kept, n_removed)``.
    """
    n = int(t_us.size)
    if n == 0 or dt_baf_us <= 0:
        return x, y, t_us, p, 0

    t_shift = 36
    t_mask = (1 << t_shift) - 1
    xi = x.astype(np.int64)
    yi = y.astype(np.int64)
    ti = np.asarray(t_us, dtype=np.int64)
    t_base = int(ti.min())
    t_rel = ti - t_base
    if int(t_rel.max()) > t_mask:
        raise ValueError("Timestamp span exceeds 36-bit BAF packing limit")

    pix = yi * sensor_w + xi
    keys = (pix << t_shift) | t_rel
    sorted_keys = np.sort(keys)

    keep = np.zeros(n, dtype=bool)
    for dy in (-1, 0, 1):
        ny = yi + dy
        valid_y = (ny >= 0) & (ny < sensor_h)
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            rem = ~keep
            if not np.any(rem):
                break
            nx = xi[rem] + dx
            ok_b = valid_y[rem] & (nx >= 0) & (nx < sensor_w)
            if not np.any(ok_b):
                continue
            rem_idx = np.flatnonzero(rem)[ok_b]
            nb_pix = ny[rem_idx] * sensor_w + nx[ok_b]
            t_cur = t_rel[rem_idx]
            q = (nb_pix << t_shift) | t_cur
            pos = np.searchsorted(sorted_keys, q, side="right") - 1
            valid_p = pos >= 0
            if not np.any(valid_p):
                continue
            pos_v = pos[valid_p]
            idx_v = rem_idx[valid_p]
            k_found = sorted_keys[pos_v]
            same_pix = (k_found >> t_shift) == nb_pix[valid_p]
            dt_ok = (t_cur[valid_p] - (k_found & t_mask)) <= dt_baf_us
            hit = same_pix & dt_ok
            if np.any(hit):
                keep[idx_v[hit]] = True

    n_removed = n - int(np.sum(keep))
    return x[keep], y[keep], t_us[keep], p[keep], n_removed


def filter_refractory(
    x: np.ndarray,
    y: np.ndarray,
    t_us: np.ndarray,
    p: np.ndarray,
    dt_ref_us: int = 1500,
    sensor_w: int = IRIS_SENSOR_W,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Strictly causal per-pixel refractory filter (matches GenX320 ERC/refractory).

    Drops any event at ``(x, y)`` occurring within ``dt_ref_us`` microseconds of
    the previous **kept** event at that exact pixel. Eliminates high-rate
    microsecond bursts on bright textured edges while preserving 100% of crisp
    leading-edge timestamps.

    Runs in O(N log N) C sort + Python walk ONLY over contiguous burst runs.
    Returns ``(x_kept, y_kept, t_kept, p_kept, n_removed)``.
    """
    n = int(t_us.size)
    if n <= 1 or dt_ref_us <= 0:
        return x, y, t_us, p, 0

    t_shift = 36
    t_mask = (1 << t_shift) - 1
    ti = np.asarray(t_us, dtype=np.int64)
    t_base = int(ti.min())
    t_rel = ti - t_base
    if int(t_rel.max()) > t_mask:
        raise ValueError("Timestamp span exceeds 36-bit refractory packing limit")

    pix = y.astype(np.int64) * sensor_w + x.astype(np.int64)
    keys = (pix << t_shift) | t_rel
    order = np.argsort(keys, kind="mergesort")
    pix_s = pix[order]
    t_s = t_rel[order]

    # Identify pairs belonging to the same pixel firing faster than dt_ref_us
    burst = (pix_s[1:] == pix_s[:-1]) & ((t_s[1:] - t_s[:-1]) < dt_ref_us)
    keep_s = np.ones(n, dtype=bool)
    if np.any(burst):
        b_idx = np.flatnonzero(burst)
        # Walk only contiguous burst runs (single-event intervals already kept)
        i = 0
        m = int(b_idx.size)
        dt_r = int(dt_ref_us)
        while i < m:
            start = int(b_idx[i])
            end = start + 1
            while i + 1 < m and int(b_idx[i + 1]) == end:
                i += 1
                end += 1
            # Greedily enforce causal dt >= dt_ref_us from t_s[start]
            last_t = int(t_s[start])
            for j in range(start + 1, end + 1):
                tj = int(t_s[j])
                if tj - last_t < dt_r:
                    keep_s[j] = False
                else:
                    last_t = tj
            i += 1

    keep = np.zeros(n, dtype=bool)
    keep[order] = keep_s
    n_removed = n - int(np.sum(keep))
    return x[keep], y[keep], t_us[keep], p[keep], n_removed


def compute_causal_adaptive_baf_dt(
    t_us: np.ndarray,
    bin_us: int = 10_000,
    dt_min_us: int = 300,
    dt_max_us: int = 5000,
    p_target: float = 0.08,
    sensor_w: int = IRIS_SENSOR_W,
    sensor_h: int = IRIS_SENSOR_H,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal per-event ``dt_baf(t)`` from Poisson rate scaling.

    For each ``bin_us`` window (default ``10 ms``), uses ONLY the **previous**
    window's event rate ``R_past`` (events/s; zero future peeking). From the
    3x3 neighborhood (8 neighbor pixels out of ``W * H``) Poisson collision
    probability ``p = 1 - exp(-8 * (R_past / (W*H)) * dt)``:
        ``dt_baf = clip(-ln(1 - p_target) * (W*H) / (8 * R_past), dt_min, dt_max)``
    Returns ``(dt_per_event_us [N], dt_per_bin_us [B])``.
    """
    n = int(t_us.size)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    ti = np.asarray(t_us, dtype=np.int64)
    t_base = int(ti.min())
    t_rel = ti - t_base
    bin_id = t_rel // int(bin_us)
    n_bins = int(bin_id.max()) + 1
    counts = np.bincount(bin_id, minlength=n_bins).astype(np.float64)

    # Strictly causal: bin b sees only bin (b - 1)'s rate; bin 0 uses dt_max_us.
    n_pix = float(sensor_w * sensor_h)
    c_num = -np.log(max(1e-6, 1.0 - float(p_target))) * n_pix / 8.0
    bin_s = float(bin_us) * 1e-6
    dt_per_bin = np.full(n_bins, int(dt_max_us), dtype=np.int64)
    if n_bins > 1:
        r_past = np.maximum(counts[:-1] / bin_s, 1.0)
        dt_raw = c_num / r_past * 1e6  # seconds -> microseconds
        dt_per_bin[1:] = np.clip(np.round(dt_raw), dt_min_us, dt_max_us).astype(np.int64)
    return dt_per_bin[bin_id], dt_per_bin


def filter_baf_adaptive(
    x: np.ndarray,
    y: np.ndarray,
    t_us: np.ndarray,
    p: np.ndarray,
    bin_us: int = 10_000,
    dt_min_us: int = 300,
    dt_max_us: int = 5000,
    p_target: float = 0.08,
    sensor_w: int = IRIS_SENSOR_W,
    sensor_h: int = IRIS_SENSOR_H,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """Strictly causal rate-adaptive 3x3 DVS BAF (Poisson neighborhood scaling).

    Tightens ``dt_baf(t)`` automatically under bright high-rate scenes (e.g.
    ``~0.4-0.7 ms`` at ``1.5-2.5 Mev/s``) while staying near ``dt_max_us``
    (``5.0 ms``) in sparse low-light scenes (``~0.15-0.25 Mev/s``).
    Uses ONLY past rolling event rates — zero future peeking.
    Returns ``(x_kept, y_kept, t_kept, p_kept, n_removed, dt_per_bin_us)``.
    """
    n = int(t_us.size)
    if n == 0:
        return x, y, t_us, p, 0, np.zeros(0, dtype=np.int64)

    dt_ev_us, dt_per_bin = compute_causal_adaptive_baf_dt(
        t_us,
        bin_us=bin_us,
        dt_min_us=dt_min_us,
        dt_max_us=dt_max_us,
        p_target=p_target,
        sensor_w=sensor_w,
        sensor_h=sensor_h,
    )

    t_shift = 36
    t_mask = (1 << t_shift) - 1
    xi = x.astype(np.int64)
    yi = y.astype(np.int64)
    ti = np.asarray(t_us, dtype=np.int64)
    t_base = int(ti.min())
    t_rel = ti - t_base
    if int(t_rel.max()) > t_mask:
        raise ValueError("Timestamp span exceeds 36-bit BAF packing limit")

    pix = yi * sensor_w + xi
    keys = (pix << t_shift) | t_rel
    sorted_keys = np.sort(keys)

    keep = np.zeros(n, dtype=bool)
    for dy in (-1, 0, 1):
        ny = yi + dy
        valid_y = (ny >= 0) & (ny < sensor_h)
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            rem = ~keep
            if not np.any(rem):
                break
            nx = xi[rem] + dx
            ok_b = valid_y[rem] & (nx >= 0) & (nx < sensor_w)
            if not np.any(ok_b):
                continue
            rem_idx = np.flatnonzero(rem)[ok_b]
            nb_pix = ny[rem_idx] * sensor_w + nx[ok_b]
            t_cur = t_rel[rem_idx]
            q = (nb_pix << t_shift) | t_cur
            pos = np.searchsorted(sorted_keys, q, side="right") - 1
            valid_p = pos >= 0
            if not np.any(valid_p):
                continue
            pos_v = pos[valid_p]
            idx_v = rem_idx[valid_p]
            k_found = sorted_keys[pos_v]
            same_pix = (k_found >> t_shift) == nb_pix[valid_p]
            dt_ok = (t_cur[valid_p] - (k_found & t_mask)) <= dt_ev_us[idx_v]
            hit = same_pix & dt_ok
            if np.any(hit):
                keep[idx_v[hit]] = True

    n_removed = n - int(np.sum(keep))
    return x[keep], y[keep], t_us[keep], p[keep], n_removed, dt_per_bin


def load_evimo2_sequence(
    seq_dir: str | Path,
    R_cam_imu: np.ndarray | None = None,
    lane_roi: tuple[int, int, int, int] = DEFAULT_LANE_ROI,
    exclude_mask_ids: tuple[int, ...] = (),
    include_mask_ids: tuple[int, ...] | None = None,
    hot_pixel_rate_hz: float = 250.0,
    max_duration_s: float | None = None,
    keep_gt_samples: int = 0,
    apply_baf: bool = False,
    dt_baf_us: int = 5000,
    apply_refractory: bool = False,
    dt_ref_us: int = 1500,
    apply_adaptive_baf: bool = False,
    baf_p_target: float = 0.08,
) -> Evimo2Sequence:
    """Load and project one real (or schema-matching synthetic) EV-IMO2v2 sequence."""
    sdir = Path(seq_dir)
    if not (sdir / "dataset_info.npz").exists():
        raise FileNotFoundError(f"Missing dataset_info.npz in {sdir}")

    info = np.load(sdir / "dataset_info.npz", allow_pickle=True)
    K_raw = np.asarray(info["K"], dtype=np.float64)
    meta = info["meta"].item()
    intr = scale_intrinsics(K_raw)

    # Load events via mmap to stay memory-light
    ev_t_raw = np.load(sdir / "dataset_events_t.npy", mmap_mode="r").reshape(-1)
    ev_xy_raw = np.load(sdir / "dataset_events_xy.npy", mmap_mode="r")
    ev_p_raw = np.load(sdir / "dataset_events_p.npy", mmap_mode="r").reshape(-1)

    t0_abs = float(ev_t_raw[0]) if ev_t_raw.size > 0 else 0.0
    if max_duration_s is not None and ev_t_raw.size > 0:
        i_end = int(np.searchsorted(ev_t_raw, t0_abs + max_duration_s, side="right"))
        ev_t_raw = ev_t_raw[:i_end]
        ev_xy_raw = ev_xy_raw[:i_end]
        ev_p_raw = ev_p_raw[:i_end]

    raw_n = int(ev_t_raw.shape[0])
    duration_s = float(ev_t_raw[-1] - t0_abs) if raw_n > 1 else 0.0

    # Center-crop 640x480 -> 480x480 & scale to 320x320
    xp, yp, keep = project_events_center_crop(ev_xy_raw)
    dropped_crop = raw_n - int(xp.size)
    tp_us = np.round((np.asarray(ev_t_raw[keep], dtype=np.float64) - t0_abs) * 1e6).astype(np.int64)
    pp = normalize_polarity(np.asarray(ev_p_raw[keep], dtype=np.int8))

    # Ensure strictly monotonic sort order
    if tp_us.size > 1 and np.any(tp_us[1:] < tp_us[:-1]):
        order = np.argsort(tp_us, kind="mergesort")
        xp, yp, tp_us, pp = xp[order], yp[order], tp_us[order], pp[order]

    # Hot-pixel suppression
    xp, yp, tp_us, pp, n_hot = filter_hot_pixels(
        xp, yp, tp_us, pp, duration_s=max(duration_s, 1e-3), max_rate_hz=hot_pixel_rate_hz
    )

    # Optional causal per-pixel refractory filter (opt-in; GenX320 hardware style)
    n_ref_removed = 0
    if apply_refractory:
        xp, yp, tp_us, pp, n_ref_removed = filter_refractory(
            xp, yp, tp_us, pp, dt_ref_us=dt_ref_us
        )

    # Optional causal DVS Background Activity Filter (opt-in; default False preserves Step 1)
    n_baf_removed = 0
    if apply_adaptive_baf:
        xp, yp, tp_us, pp, n_baf_removed, _ = filter_baf_adaptive(
            xp, yp, tp_us, pp, dt_max_us=dt_baf_us, p_target=baf_p_target
        )
    elif apply_baf:
        xp, yp, tp_us, pp, n_baf_removed = filter_baf(
            xp, yp, tp_us, pp, dt_baf_us=dt_baf_us
        )

    # Synchronized 1 kHz IMU gyro -> camera frame
    R_use = DEFAULT_R_CAM_IMU if R_cam_imu is None else np.asarray(R_cam_imu, dtype=np.float64)
    imu_dict = meta.get("imu", {})
    imu_msgs = imu_dict.get("/prophesee/left/imu", [])
    if not imu_msgs and imu_dict:
        # Fallback if a fixture uses the first IMU topic key
        imu_msgs = next(iter(imu_dict.values()))
    if imu_msgs:
        imu_t_abs = np.array([float(m["ts"]) for m in imu_msgs], dtype=np.float64)
        w_imu = np.array(
            [
                [
                    float(m["angular_velocity"]["x"]),
                    float(m["angular_velocity"]["y"]),
                    float(m["angular_velocity"]["z"]),
                ]
                for m in imu_msgs
            ],
            dtype=np.float64,
        )
        order_i = np.argsort(imu_t_abs, kind="mergesort")
        imu_t_s = imu_t_abs[order_i] - t0_abs
        wx, wy, wz = align_imu_to_camera(imu_t_s, w_imu[order_i], R_cam_imu=R_use)
        has_imu = True
    else:
        imu_t_s = np.zeros(0, dtype=np.float64)
        wx = wy = wz = np.zeros(0, dtype=np.float64)
        has_imu = False

    # 60 Hz Vicon GT depth & masks
    frames = meta.get("frames", [])
    depth_path = sdir / "dataset_depth.npz"
    mask_path = sdir / "dataset_mask.npz"
    if frames and depth_path.exists() and mask_path.exists():
        f_ts = np.array([float(f["ts"]) - t0_abs for f in frames], dtype=np.float64)
        f_ids = np.array([int(f["id"]) for f in frames], dtype=np.int64)
        ord_f = np.argsort(f_ts, kind="mergesort")
        f_ts = f_ts[ord_f]
        f_ids = f_ids[ord_f]
        if max_duration_s is not None:
            in_r = (f_ts >= -0.05) & (f_ts <= max_duration_s + 0.05)
            f_ts = f_ts[in_r]
            f_ids = f_ids[in_r]
        with np.load(depth_path) as d_npz, np.load(mask_path) as m_npz:
            unique_ids = sorted(
                {
                    int(u)
                    for mk in sorted(m_npz.keys())[:: max(1, len(m_npz.keys()) // 10)]
                    for u in np.unique(m_npz[mk])
                    if int(u) > 0
                }
            )
            gt = compute_vicon_gt_ttc(
                f_ts,
                f_ids,
                d_npz,
                m_npz,
                lane_roi=lane_roi,
                exclude_mask_ids=exclude_mask_ids,
                include_mask_ids=include_mask_ids,
                keep_samples=keep_gt_samples,
            )
        imo_ids = _detect_imo_mask_ids(frames)
    else:
        gt = Evimo2GroundTruth(
            frame_t_s=np.zeros(0, dtype=np.float64),
            frame_ids=np.zeros(0, dtype=np.int64),
            z_med_m=np.zeros(0, dtype=np.float64),
            dz_dt_mps=np.zeros(0, dtype=np.float64),
            ttc_gt_s=np.zeros(0, dtype=np.float64),
            fg_pixels=np.zeros(0, dtype=np.int32),
            has_gt_cover=np.zeros(0, dtype=bool),
        )
        unique_ids = []
        imo_ids = ()

    valid_t = gt.frame_t_s[gt.has_gt_cover]
    gt_min = float(valid_t[0]) if valid_t.size > 0 else float("nan")
    gt_max = float(valid_t[-1]) if valid_t.size > 0 else float("nan")

    split = sdir.parent.name if sdir.parent.name in ("train", "eval") else "custom"
    return Evimo2Sequence(
        name=sdir.name,
        split=split,
        duration_s=duration_s,
        t0_abs_s=t0_abs,
        raw_event_count=raw_n,
        dropped_out_of_crop=dropped_crop,
        hot_pixels_removed=n_hot,
        x=xp,
        y=yp,
        t_us=tp_us,
        p=pp,
        K_raw=K_raw,
        intrinsics=intr,
        has_real_imu=has_imu,
        R_cam_imu=R_use,
        imu_t_s=imu_t_s,
        wx=wx,
        wy=wy,
        wz=wz,
        gt=gt,
        gt_valid_t_min_s=gt_min,
        gt_valid_t_max_s=gt_max,
        unique_mask_ids=tuple(unique_ids),
        imo_mask_ids=imo_ids,
        baf_events_removed=n_baf_removed,
        refractory_events_removed=n_ref_removed,
    )


def write_synthetic_evimo2_sequence(
    out_dir: str | Path,
    duration_s: float = 0.60,
    seed: int = 7,
) -> Path:
    """Write a tiny schema-exact EV-IMO2v2 sequence fixture for offline CI tests.

    Simulates a ``640x480`` camera with mild yaw rotation (``35 deg/s``) and an
    approaching textured foreground object (``Z(t)`` decreasing from ``1.5 m``
    to ``0.9 m`` -> closing speed ``1.0 m/s``) plus 2 hot pixels.
    """
    rng = np.random.default_rng(seed)
    odir = Path(out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    K = np.array(
        [[556.5, 0.0, 321.8], [0.0, 556.1, 225.6], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    t_offset = 1.0  # arbitrary nonzero absolute timestamp offset

    # 1 kHz IMU in raw IMU frame (before R_cam_imu = diag(-1, -1, +1))
    imu_t = np.arange(0.0, duration_s + 0.001, 0.001, dtype=np.float64)
    w_cam_true = np.stack(
        [
            np.deg2rad(8.0 * np.sin(2.0 * np.pi * 1.5 * imu_t)),
            np.deg2rad(np.full_like(imu_t, 35.0)),
            np.zeros_like(imu_t),
        ],
        axis=1,
    )
    # Raw IMU = R_cam_imu^T @ w_cam_true
    w_imu = (DEFAULT_R_CAM_IMU.T @ w_cam_true.T).T
    imu_msgs = [
        {
            "ts": float(t_offset + imu_t[i]),
            "angular_velocity": {"x": float(w_imu[i, 0]), "y": float(w_imu[i, 1]), "z": float(w_imu[i, 2])},
            "linear_acceleration": {"x": 0.0, "y": 0.0, "z": 9.81},
        }
        for i in range(imu_t.size)
    ]

    # 60 Hz depth/mask frames with an approaching central square object (mask_id=6000)
    f_ts = np.arange(0.0, duration_s + 1e-6, 1.0 / 60.0, dtype=np.float64)
    depth_dict: dict[str, np.ndarray] = {}
    mask_dict: dict[str, np.ndarray] = {}
    frames_meta: list[dict] = []
    for fid, ts in enumerate(f_ts):
        z_m = 1.50 - 1.00 * ts  # linear approach: dZ/dt = -1.0 m/s
        half_px = int(round(80.0 * (1.0 / max(z_m, 0.2))))
        x_lo, x_hi = max(80, 320 - half_px), min(560, 320 + half_px)
        y_lo, y_hi = max(0, 240 - half_px), min(480, 240 + half_px)
        depth = np.full((EVIMO2_RAW_H, EVIMO2_RAW_W), 3000, dtype=np.uint16)
        mask = np.zeros((EVIMO2_RAW_H, EVIMO2_RAW_W), dtype=np.uint16)
        depth[y_lo:y_hi, x_lo:x_hi] = np.uint16(round(z_m * 1000.0))
        mask[y_lo:y_hi, x_lo:x_hi] = np.uint16(6000)
        depth_dict[f"depth_{fid:010d}"] = depth
        mask_dict[f"mask_{fid:010d}"] = mask
        frames_meta.append({"id": fid, "ts": float(t_offset + ts)})

    # Generate moving events on the approaching object + rotating background + 2 hot pixels
    ev_x_l, ev_y_l, ev_t_l, ev_p_l = [], [], [], []
    n_bg = 120
    bg_x = rng.uniform(0.0, EVIMO2_RAW_W - 1.0, n_bg)
    bg_y = rng.uniform(0.0, EVIMO2_RAW_H - 1.0, n_bg)
    n_obj = 160
    ang = rng.uniform(0.0, 2.0 * np.pi, n_obj)
    rad0 = rng.uniform(0.15, 1.0, n_obj)
    dt = 0.002
    for t in np.arange(0.0, duration_s, dt):
        z_m = 1.50 - 1.00 * t
        s_px = 80.0 / max(z_m, 0.2)
        wx = float(np.interp(t, imu_t, w_cam_true[:, 0]))
        wy = float(np.interp(t, imu_t, w_cam_true[:, 1]))
        # Background rotation step
        xn = (bg_x - K[0, 2]) / K[0, 0]
        yn = (bg_y - K[1, 2]) / K[1, 1]
        bg_x = np.mod(bg_x + K[0, 0] * (xn * yn * wx - (1.0 + xn * xn) * wy) * dt, EVIMO2_RAW_W)
        bg_y = np.mod(bg_y + K[1, 1] * ((1.0 + yn * yn) * wx - xn * yn * wy) * dt, EVIMO2_RAW_H)
        ev_x_l.append(bg_x.astype(np.uint16))
        ev_y_l.append(bg_y.astype(np.uint16))
        ev_t_l.append(np.full(n_bg, t_offset + t, dtype=np.float64))
        ev_p_l.append(rng.integers(0, 2, size=n_bg, dtype=np.uint8))

        # Object radial expansion + rotation
        ox = 320.0 + s_px * rad0 * np.cos(ang)
        oy = 240.0 + s_px * rad0 * np.sin(ang)
        ok = (ox >= 0) & (ox < EVIMO2_RAW_W) & (oy >= 0) & (oy < EVIMO2_RAW_H)
        ev_x_l.append(ox[ok].astype(np.uint16))
        ev_y_l.append(oy[ok].astype(np.uint16))
        ev_t_l.append(np.full(int(np.sum(ok)), t_offset + t, dtype=np.float64))
        ev_p_l.append(rng.integers(0, 2, size=int(np.sum(ok)), dtype=np.uint8))

    # Add 2 persistent hot pixels inside the center crop (rate ~400 Hz > 250 Hz)
    n_hp = int(duration_s * 400)
    hp_t = np.linspace(t_offset, t_offset + duration_s, n_hp)
    for hx, hy in ((200, 180), (420, 300)):
        ev_x_l.append(np.full(n_hp, hx, dtype=np.uint16))
        ev_y_l.append(np.full(n_hp, hy, dtype=np.uint16))
        ev_t_l.append(hp_t)
        ev_p_l.append(np.ones(n_hp, dtype=np.uint8))

    ev_t = np.concatenate(ev_t_l)
    ev_xy = np.stack([np.concatenate(ev_x_l), np.concatenate(ev_y_l)], axis=1)
    ev_p = np.concatenate(ev_p_l)
    ord_e = np.argsort(ev_t, kind="mergesort")

    np.save(odir / "dataset_events_t.npy", ev_t[ord_e].reshape(-1, 1))
    np.save(odir / "dataset_events_xy.npy", ev_xy[ord_e])
    np.save(odir / "dataset_events_p.npy", ev_p[ord_e].reshape(-1, 1))
    np.savez(odir / "dataset_depth.npz", **depth_dict)
    np.savez(odir / "dataset_mask.npz", **mask_dict)
    meta = {"imu": {"/prophesee/left/imu": imu_msgs}, "frames": frames_meta, "meta": {"res_x": 640, "res_y": 480}}
    np.savez(odir / "dataset_info.npz", K=K, D=np.zeros(5), meta=np.array(meta, dtype=object))
    return odir


def summarize_evimo2_sequences(root_dir: str | Path) -> list[dict]:
    """Quick JSON-serializable summary of all EV-IMO2 sequences under ``root_dir``."""
    root = Path(root_dir)
    out = []
    for sdir in sorted(p for p in root.rglob("*") if p.is_dir() and (p / "dataset_info.npz").exists()):
        seq = load_evimo2_sequence(sdir)
        valid = seq.gt.has_gt_cover
        out.append(
            {
                "name": seq.name,
                "split": seq.split,
                "duration_s": round(seq.duration_s, 3),
                "raw_events": seq.raw_event_count,
                "kept_events": int(seq.x.size),
                "hot_pixels_removed": seq.hot_pixels_removed,
                "peak_gyro_deg_s": round(float(np.rad2deg(np.max(np.sqrt(seq.wx**2 + seq.wy**2 + seq.wz**2)))), 1)
                if seq.wx.size
                else 0.0,
                "gt_frames": int(seq.gt.frame_t_s.size),
                "gt_valid_frames": int(np.sum(valid)),
                "imo_mask_ids": list(seq.imo_mask_ids),
            }
        )
    return out


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/evimo2/left_camera/imo_ll")
    print(json.dumps(summarize_evimo2_sequences(target), indent=2))
