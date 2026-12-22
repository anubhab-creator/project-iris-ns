"""Project IRIS-NS (Phase 1C) — Real DSEC-Detection Event Stream Loader.

Supports the official DSEC-Detection directory layout:
  <seq_dir>/
    events/left/events.h5              # HDF5 groups: events/{x,y,t,p}, t_offset
    object_detections/left/tracks.npy  # optional Prophesee/DSEC bbox tracks
    imu.npz / imu.csv                  # optional (t, wx, wy, wz) gyro

Key features:
  - Graceful optional imports for ``h5py`` and ``hdf5plugin`` (listed in
    ``requirements-dsec.txt`` so base CI stays lean). Also supports an
    identical-schema ``events.npz`` fallback for offline / CI verification.
  - Exact ``640x480 -> 320x320`` spatial binning (``x >> 1``, ``y >> 1``;
    optional vertical centering pad to keep aspect ratio inside 320x320).
  - Polarity normalization (``{0, 1} -> {-1, +1}``) and microsecond timestamp
    alignment using ``t_offset``.
  - Bounding-box scale-rate ground-truth TTC from ``tracks.npy``:
    ``s = sqrt(w * h)``, ``TTC_gt = s / (ds/dt)``.
  - Blind RANSAC / median global background-flow ego-motion fallback when real
    IMU gyro is absent, estimating ``(wx, wy, wz)`` via the pinhole camera
    rotation Jacobian (zero ground-truth leakage).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np

from sim.event_gen import FOCAL_LENGTH_PX, PRINCIPAL_X, PRINCIPAL_Y
from sim.iris_types import IRIS_GRID_H, IRIS_GRID_W, IRIS_SENSOR_H, IRIS_SENSOR_W

# Optional HDF5 dependencies (never hard-required by base CI)
try:
    import hdf5plugin  # noqa: F401
except ImportError:
    hdf5plugin = None  # type: ignore[assignment]

try:
    import h5py
except ImportError:
    h5py = None  # type: ignore[assignment]

DSEC_RAW_W = 640
DSEC_RAW_H = 480
DSEC_BIN_W = DSEC_RAW_W >> 1  # 320
DSEC_BIN_H = DSEC_RAW_H >> 1  # 240
DSEC_VERT_PAD = (IRIS_SENSOR_H - DSEC_BIN_H) >> 1  # 40 px centering pad into 320x320

TRACK_DTYPE = np.dtype(
    [
        ("t", np.uint64),
        ("x", np.float32),
        ("y", np.float32),
        ("w", np.float32),
        ("h", np.float32),
        ("class_id", np.uint8),
        ("class_confidence", np.float32),
        ("track_id", np.uint32),
    ]
)


@dataclass
class TrackTtcSeries:
    """Ground-truth bounding-box scale-rate TTC series for one tracked object."""

    track_id: int
    class_id: int
    t_s: np.ndarray        # float64 [K]
    scale_px: np.ndarray   # float64 [K] sqrt(w*h) in 320x320 binned coordinates
    ttc_gt_s: np.ndarray   # float64 [K] s / (ds/dt) (np.inf when receding/static)
    cx: np.ndarray         # float64 [K] bbox center x in binned coordinates
    cy: np.ndarray         # float64 [K] bbox center y in binned coordinates
    w: np.ndarray          # float64 [K] bbox width in binned coordinates
    h: np.ndarray          # float64 [K] bbox height in binned coordinates


@dataclass
class DsecSequence:
    """Loaded and binned (320x320) DSEC-Detection sequence."""

    name: str
    duration_s: float
    # Binned 320x320 asynchronous events
    x: np.ndarray          # uint16 [N] in 0..319
    y: np.ndarray          # uint16 [N] in 0..319
    t_us: np.ndarray       # int64  [N] relative microsecond timestamps from 0
    p: np.ndarray          # int8   [N] normalized polarity in {-1, +1}
    # Synchronized IMU gyro (None/empty flags trigger blind ego-motion fallback)
    has_real_imu: bool
    imu_t_s: np.ndarray    # float64 [M]
    wx: np.ndarray         # float64 [M] rad/s
    wy: np.ndarray         # float64 [M] rad/s
    wz: np.ndarray         # float64 [M] rad/s
    # Optional ground-truth track TTC series (evaluation ONLY)
    tracks: dict[int, TrackTtcSeries]
    hot_pixels_removed: int = 0
    raw_event_count: int = 0


def has_h5py_support() -> bool:
    """Return True if ``h5py`` is installed in the current environment."""
    return h5py is not None


def bin_dsec_coords(
    x_raw: np.ndarray,
    y_raw: np.ndarray,
    center_y: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin 640x480 DSEC coordinates to 320x320 via exact bit-shift (``x >> 1``, ``y >> 1``).

    When ``center_y=True``, adds the symmetric 40 px vertical letterbox offset
    so the 320x240 binned FOV sits centered inside the 320x320 sensor frame
    without distorting aspect ratio.
    """
    xb = np.clip((np.asarray(x_raw, dtype=np.int32) >> 1), 0, IRIS_SENSOR_W - 1).astype(np.uint16)
    yb = np.asarray(y_raw, dtype=np.int32) >> 1
    if center_y:
        yb = yb + DSEC_VERT_PAD
    yb = np.clip(yb, 0, IRIS_SENSOR_H - 1).astype(np.uint16)
    return xb, yb


def normalize_polarity(p_raw: np.ndarray) -> np.ndarray:
    """Normalize event polarity to ``{-1, +1}`` int8."""
    p = np.asarray(p_raw, dtype=np.int8)
    # Official DSEC stores polarity in {0, 1}; convert 0 -> -1 while keeping -1 as -1
    return np.where(p > 0, np.int8(1), np.int8(-1))


def filter_hot_pixels(
    x: np.ndarray,
    y: np.ndarray,
    t_us: np.ndarray,
    p: np.ndarray,
    duration_s: float,
    max_rate_hz: float = 250.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Suppress persistent hot-pixel defects firing above ``max_rate_hz``."""
    if t_us.size == 0 or duration_s <= 0.0:
        return x, y, t_us, p, 0
    pix_id = x.astype(np.int32) + y.astype(np.int32) * IRIS_SENSOR_W
    counts = np.bincount(pix_id, minlength=IRIS_SENSOR_W * IRIS_SENSOR_H)
    hot_thresh = max(12.0, max_rate_hz * duration_s)
    hot_mask_pix = counts > hot_thresh
    n_hot = int(np.sum(hot_mask_pix))
    if n_hot == 0:
        return x, y, t_us, p, 0
    keep = ~hot_mask_pix[pix_id]
    return x[keep], y[keep], t_us[keep], p[keep], n_hot


def compute_bbox_scale_ttc(
    tracks_raw: np.ndarray,
    t_offset_us: int,
    t0_us: int,
    center_y: bool = True,
    min_ttc_s: float = 0.05,
    max_ttc_s: float = 10.0,
) -> dict[int, TrackTtcSeries]:
    """Compute ground-truth ``TTC_gt = s / (ds/dt)`` (``s = sqrt(w*h)``) per track."""
    out: dict[int, TrackTtcSeries] = {}
    if tracks_raw is None or tracks_raw.size == 0:
        return out

    track_ids = np.unique(tracks_raw["track_id"])
    y_pad = float(DSEC_VERT_PAD) if center_y else 0.0

    for tid_raw in track_ids:
        tid = int(tid_raw)
        rows = tracks_raw[tracks_raw["track_id"] == tid_raw]
        order = np.argsort(rows["t"], kind="mergesort")
        rows = rows[order]

        t_us = rows["t"].astype(np.int64) + int(t_offset_us) - int(t0_us)
        t_s = t_us.astype(np.float64) * 1e-6
        w = np.maximum(rows["w"].astype(np.float64) * 0.5, 1.0)
        h = np.maximum(rows["h"].astype(np.float64) * 0.5, 1.0)
        cx = rows["x"].astype(np.float64) * 0.5 + 0.5 * w
        cy = rows["y"].astype(np.float64) * 0.5 + 0.5 * h + y_pad
        scale = np.sqrt(w * h)
        cls_id = int(rows["class_id"][0])

        ttc = np.full(t_s.size, np.inf, dtype=np.float64)
        if t_s.size >= 2:
            ds_dt = np.gradient(scale, t_s)
            expanding = ds_dt > 1e-3
            ttc_vals = np.where(expanding, scale / np.maximum(ds_dt, 1e-6), np.inf)
            ttc = np.where(
                expanding,
                np.clip(ttc_vals, min_ttc_s, max_ttc_s),
                np.inf,
            )

        out[tid] = TrackTtcSeries(
            track_id=tid,
            class_id=cls_id,
            t_s=t_s,
            scale_px=scale,
            ttc_gt_s=ttc,
            cx=cx,
            cy=cy,
            w=w,
            h=h,
        )
    return out


def estimate_ego_gyro_ransac(
    gx_centers: np.ndarray,
    gy_centers: np.ndarray,
    vx_raw: np.ndarray,
    vy_raw: np.ndarray,
    valid_mask: np.ndarray,
    f: float = FOCAL_LENGTH_PX,
    cx: float = PRINCIPAL_X,
    cy: float = PRINCIPAL_Y,
    iters: int = 24,
    inlier_thresh_px_s: float = 45.0,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Blind RANSAC/median global background-flow ego-motion fallback.

    Estimates camera angular velocity ``(wx, wy, wz)`` (rad/s) strictly from
    the observed 16x16 raw optical flow field by solving the linear pinhole
    camera rotation Jacobian:
      ``vx = f * ( xn*yn*wx - (1+xn^2)*wy + yn*wz )``
      ``vy = f * ( (1+yn^2)*wx - xn*yn*wy - xn*wz )``

    Returns ``(0.0, 0.0, 0.0)`` when fewer than 6 valid flow cells exist.
    """
    idx = np.nonzero(valid_mask.ravel())[0]
    if idx.size < 6:
        return (0.0, 0.0, 0.0)

    xn = (gx_centers.ravel()[idx] - cx) / f
    yn = (gy_centers.ravel()[idx] - cy) / f
    vx = vx_raw.ravel()[idx]
    vy = vy_raw.ravel()[idx]

    # Build linear design matrix A (2M x 3) and target b (2M,)
    m = idx.size
    A = np.empty((2 * m, 3), dtype=np.float64)
    b = np.empty(2 * m, dtype=np.float64)
    A[:m, 0] = f * xn * yn
    A[:m, 1] = -f * (1.0 + xn * xn)
    A[:m, 2] = f * yn
    A[m:, 0] = f * (1.0 + yn * yn)
    A[m:, 1] = -f * xn * yn
    A[m:, 2] = -f * xn
    b[:m] = vx
    b[m:] = vy

    rng = np.random.default_rng(seed)
    best_inliers = None
    best_score = np.inf
    best_w = np.zeros(3, dtype=np.float64)

    for _ in range(iters):
        sample = rng.choice(m, size=min(4, m), replace=False)
        rows = np.concatenate([sample, sample + m])
        w_cand, _, _, _ = np.linalg.lstsq(A[rows], b[rows], rcond=None)
        if not np.all(np.isfinite(w_cand)):
            continue
        res = A @ w_cand - b
        err = np.hypot(res[:m], res[m:])
        inliers = err < inlier_thresh_px_s
        # Robust median error tie-break favors largest consistent background set
        n_in = int(np.sum(inliers))
        med_err = float(np.median(err))
        score = med_err - 2.0 * n_in
        if score < best_score:
            best_score = score
            best_inliers = inliers
            best_w = w_cand

    # Refit least squares on the consensus background inlier set
    if best_inliers is not None and int(np.sum(best_inliers)) >= 4:
        in_idx = np.nonzero(best_inliers)[0]
        rows = np.concatenate([in_idx, in_idx + m])
        w_refit, _, _, _ = np.linalg.lstsq(A[rows], b[rows], rcond=None)
        if np.all(np.isfinite(w_refit)):
            best_w = w_refit

    # Clamp to physically plausible street vehicle/head gyro rates (+/- 5 rad/s)
    best_w = np.clip(best_w, -5.0, 5.0)
    return (float(best_w[0]), float(best_w[1]), float(best_w[2]))


def _load_events_file(ev_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Load official DSEC ``events.h5`` (if present & h5py installed) or ``events.npz``."""
    h5_path = ev_dir / "events.h5"
    npz_path = ev_dir / "events.npz"

    if h5_path.exists():
        if h5py is None:
            raise ImportError(
                f"Found {h5_path}, but 'h5py' is not installed. "
                "Install optional DSEC deps: pip install -r requirements-dsec.txt"
            )
        with h5py.File(h5_path, "r") as fh:
            grp = fh["events"]
            x = np.asarray(grp["x"][:])
            y = np.asarray(grp["y"][:])
            t = np.asarray(grp["t"][:], dtype=np.int64)
            p = np.asarray(grp["p"][:])
            t_offset = int(fh["t_offset"][()]) if "t_offset" in fh else 0
        return x, y, t, p, t_offset

    if npz_path.exists():
        with np.load(npz_path) as data:
            x = np.asarray(data["x"])
            y = np.asarray(data["y"])
            t = np.asarray(data["t"], dtype=np.int64)
            p = np.asarray(data["p"])
            t_offset = int(data["t_offset"]) if "t_offset" in data else 0
        return x, y, t, p, t_offset

    raise FileNotFoundError(
        f"No DSEC event file found in {ev_dir} (expected events.h5 or events.npz)."
    )


def _load_optional_imu(seq_dir: Path, duration_s: float) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load optional IMU gyro (t, wx, wy, wz) if present in ``seq_dir``."""
    imu_npz = seq_dir / "imu.npz"
    if imu_npz.exists():
        with np.load(imu_npz) as d:
            t_s = np.asarray(d["t_s"], dtype=np.float64)
            wx = np.asarray(d["wx"], dtype=np.float64)
            wy = np.asarray(d["wy"], dtype=np.float64)
            wz = np.asarray(d["wz"], dtype=np.float64)
        return True, t_s, wx, wy, wz

    imu_csv = seq_dir / "imu.csv"
    if imu_csv.exists():
        arr = np.loadtxt(imu_csv, delimiter=",", skiprows=1)
        if arr.ndim == 2 and arr.shape[1] >= 4:
            return True, arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    # No real IMU available — caller runs blind RANSAC/median ego-motion fallback
    t_empty = np.arange(0.0, max(duration_s, 0.01) + 0.005, 0.010, dtype=np.float64)
    z = np.zeros_like(t_empty)
    return False, t_empty, z, z, z


def load_dsec_sequence(
    seq_dir: str | Path,
    max_duration_s: float | None = 1.0,
    center_y: bool = True,
    remove_hot_pixels: bool = True,
) -> DsecSequence:
    """Load, bin (640x480 -> 320x320), normalize, and align a DSEC-Detection sequence."""
    seq_path = Path(seq_dir)
    ev_dir = seq_path / "events" / "left"
    x_raw, y_raw, t_raw, p_raw, t_offset = _load_events_file(ev_dir)
    raw_count = int(t_raw.size)

    # Align microsecond timestamps using t_offset
    t_abs = t_raw.astype(np.int64) + int(t_offset)
    t0_us = int(t_abs[0]) if t_abs.size > 0 else 0
    t_us = t_abs - t0_us

    if max_duration_s is not None and t_us.size > 0:
        cutoff = int(round(max_duration_s * 1e6))
        keep = t_us <= cutoff
        x_raw = x_raw[keep]
        y_raw = y_raw[keep]
        t_us = t_us[keep]
        p_raw = p_raw[keep]

    duration_s = float(t_us[-1]) * 1e-6 if t_us.size > 0 else 0.0
    x, y = bin_dsec_coords(x_raw, y_raw, center_y=center_y)
    p = normalize_polarity(p_raw)

    hot_removed = 0
    if remove_hot_pixels and t_us.size > 0:
        x, y, t_us, p, hot_removed = filter_hot_pixels(x, y, t_us, p, duration_s)

    order = np.argsort(t_us, kind="mergesort")
    x, y, t_us, p = x[order], y[order], t_us[order], p[order]

    has_imu, imu_t, wx, wy, wz = _load_optional_imu(seq_path, duration_s)

    tracks_path = seq_path / "object_detections" / "left" / "tracks.npy"
    tracks: dict[int, TrackTtcSeries] = {}
    if tracks_path.exists():
        tracks_raw = np.load(tracks_path)
        tracks = compute_bbox_scale_ttc(tracks_raw, t_offset_us=t_offset, t0_us=t0_us, center_y=center_y)

    return DsecSequence(
        name=seq_path.name,
        duration_s=duration_s,
        x=x,
        y=y,
        t_us=t_us,
        p=p,
        has_real_imu=has_imu,
        imu_t_s=imu_t,
        wx=wx,
        wy=wy,
        wz=wz,
        tracks=tracks,
        hot_pixels_removed=hot_removed,
        raw_event_count=raw_count,
    )


def write_synthetic_dsec_sequence(
    out_dir: str | Path,
    duration_s: float = 0.80,
    seed: int = 123,
    force_npz: bool = False,
) -> Path:
    """Generate a realistic 640x480 DSEC-Detection format multi-vehicle street clip.

    Includes:
      - Vehicle ego-pitch / yaw motion (NO imu file written, forcing blind
        RANSAC/median ego-motion fallback during loading/inference)
      - Refractory jitter on event timestamps
      - Hot pixels (persistent high-rate sensor defects)
      - ``track_id = 1``: in-lane braking car (looming hazard, TTC ~1.3 -> 0.4 s)
      - ``track_id = 2``: guardrail-occluded oncoming car (benign FP trap)

    Writes official ``events/left/events.h5`` when ``h5py`` is installed (unless
    ``force_npz=True``), otherwise writes an identical-schema ``events.npz``.
    """
    from sim.event_gen import pinhole_rotational_flow

    rng = np.random.default_rng(seed)
    out_path = Path(out_dir)
    ev_dir = out_path / "events" / "left"
    trk_dir = out_path / "object_detections" / "left"
    ev_dir.mkdir(parents=True, exist_ok=True)
    trk_dir.mkdir(parents=True, exist_ok=True)

    t_offset_us = 1_700_000_000_000
    f_raw = 500.0  # 2x focal length for 640x480 sensor (bins to f = 250 px at 320x320)
    cx_raw, cy_raw = DSEC_RAW_W * 0.5, DSEC_RAW_H * 0.5
    dt = 0.004

    ev_x_c, ev_y_c, ev_t_c, ev_p_c = [], [], [], []
    track_rows: list[tuple] = []

    # Textured street background undergoing ego yaw/pitch
    bg_x = rng.uniform(10.0, DSEC_RAW_W - 10.0, size=240)
    bg_y = rng.uniform(10.0, DSEC_RAW_H - 10.0, size=240)
    bg_p = rng.choice(np.array([0, 1], dtype=np.uint8), size=bg_x.size)

    # Track 1: In-lane braking car (looming hazard, TTC decreases 1.3 -> 0.42 s)
    car1_cx, car1_cy = 310.0, 235.0
    car1_w, car1_h = 84.0, 62.0
    car1_ang = rng.uniform(0.0, 2.0 * np.pi, size=110)
    car1_rad = rng.uniform(0.25, 0.95, size=110)
    car1_p = rng.choice(np.array([0, 1], dtype=np.uint8), size=110)

    # Track 2: Guardrail-occluded oncoming car (left lane behind static guardrail)
    car2_cx, car2_cy = 155.0, 250.0
    car2_w, car2_h = 74.0, 56.0
    car2_ang = rng.uniform(0.0, 2.0 * np.pi, size=90)
    car2_rad = rng.uniform(0.25, 0.95, size=90)
    car2_p = rng.choice(np.array([0, 1], dtype=np.uint8), size=90)

    # Static horizontal guardrail occluding lower bumper of Track 2
    guard_x = np.linspace(20.0, 290.0, 96) + rng.uniform(-1.5, 1.5, size=96)
    guard_y = np.full_like(guard_x, 268.0) + rng.uniform(-5.0, 5.0, size=96)

    n_steps = int(round(duration_s / dt))
    for step in range(n_steps):
        t_s = step * dt
        t_us_local = int(round(t_s * 1e6))
        # Vehicle ego pitch/yaw motion (rad/s)
        wy = np.deg2rad(18.0 * np.sin(2.0 * np.pi * 0.6 * t_s))
        wx = np.deg2rad(6.0 * np.sin(2.0 * np.pi * 1.5 * t_s))
        wz = np.deg2rad(2.0 * np.cos(2.0 * np.pi * 0.5 * t_s))

        # Background rotational flow
        vxb, vyb = pinhole_rotational_flow(bg_x, bg_y, wx, wy, wz, f=f_raw, cx=cx_raw, cy=cy_raw)
        bg_x = np.mod(bg_x + vxb * dt, float(DSEC_RAW_W))
        bg_y = np.mod(bg_y + vyb * dt, float(DSEC_RAW_H))
        ev_x_c.append(bg_x.astype(np.uint16))
        ev_y_c.append(bg_y.astype(np.uint16))
        # Refractory jitter (0..dt)
        ev_t_c.append((t_us_local + rng.integers(0, int(dt * 1e6), size=bg_x.size)).astype(np.int64))
        ev_p_c.append(bg_p)

        # Track 1: In-lane braking car expands radially
        ttc1 = 1.30 - (1.30 - 0.42) * (t_s / max(duration_s, 1e-6))
        scale_mul1 = 1.0 + dt / ttc1
        car1_w *= scale_mul1
        car1_h *= scale_mul1
        c1x = car1_cx + 0.5 * car1_w * car1_rad * np.cos(car1_ang)
        c1y = car1_cy + 0.5 * car1_h * car1_rad * np.sin(car1_ang)
        in1 = (c1x >= 0) & (c1x < DSEC_RAW_W) & (c1y >= 0) & (c1y < DSEC_RAW_H)
        ev_x_c.append(c1x[in1].astype(np.uint16))
        ev_y_c.append(c1y[in1].astype(np.uint16))
        ev_t_c.append((t_us_local + rng.integers(0, int(dt * 1e6), size=int(np.sum(in1)))).astype(np.int64))
        ev_p_c.append(car1_p[in1])

        # Track 2: Occluded oncoming car (lower half occluded by guardrail)
        ttc2 = 1.15 - (1.15 - 0.48) * (t_s / max(duration_s, 1e-6))
        scale_mul2 = 1.0 + dt / ttc2
        car2_w *= scale_mul2
        car2_h *= scale_mul2
        c2x = car2_cx + 0.5 * car2_w * car2_rad * np.cos(car2_ang)
        c2y = car2_cy + 0.5 * car2_h * car2_rad * np.sin(car2_ang)
        in2 = (c2x >= 0) & (c2x < DSEC_RAW_W) & (c2y >= 0) & (c2y < 262.0)
        ev_x_c.append(c2x[in2].astype(np.uint16))
        ev_y_c.append(c2y[in2].astype(np.uint16))
        ev_t_c.append((t_us_local + rng.integers(0, int(dt * 1e6), size=int(np.sum(in2)))).astype(np.int64))
        ev_p_c.append(car2_p[in2])

        # Guardrail horizontal edge band
        gx_j = np.clip(guard_x + rng.uniform(-1.0, 1.0, size=guard_x.size), 0, DSEC_RAW_W - 1)
        gy_j = np.clip(guard_y + rng.uniform(-1.0, 1.0, size=guard_y.size), 0, DSEC_RAW_H - 1)
        ev_x_c.append(gx_j.astype(np.uint16))
        ev_y_c.append(gy_j.astype(np.uint16))
        ev_t_c.append((t_us_local + rng.integers(0, int(dt * 1e6), size=gx_j.size)).astype(np.int64))
        ev_p_c.append(np.zeros(gx_j.size, dtype=np.uint8))

        # Record tracks.npy annotations every 5 steps (20 ms / 50 Hz)
        if step % 5 == 0:
            track_rows.append((t_us_local, car1_cx - 0.5 * car1_w, car1_cy - 0.5 * car1_h, car1_w, car1_h, 2, 0.96, 1))
            track_rows.append((t_us_local, car2_cx - 0.5 * car2_w, car2_cy - 0.5 * car2_h, car2_w, car2_h, 2, 0.92, 2))

    # Inject 4 persistent hot pixels firing rapidly across the entire sequence
    hot_coords = [(42, 77), (512, 120), (301, 410), (19, 390)]
    for hx, hy in hot_coords:
        n_hp = int(round(duration_s * 600.0))
        ev_x_c.append(np.full(n_hp, hx, dtype=np.uint16))
        ev_y_c.append(np.full(n_hp, hy, dtype=np.uint16))
        ev_t_c.append(rng.integers(0, int(round(duration_s * 1e6)), size=n_hp, dtype=np.int64))
        ev_p_c.append(np.ones(n_hp, dtype=np.uint8))

    all_x = np.concatenate(ev_x_c)
    all_y = np.concatenate(ev_y_c)
    all_t = np.concatenate(ev_t_c)
    all_p = np.concatenate(ev_p_c)
    order = np.argsort(all_t, kind="mergesort")
    all_x, all_y, all_t, all_p = all_x[order], all_y[order], all_t[order], all_p[order]

    if (h5py is not None) and (not force_npz):
        with h5py.File(ev_dir / "events.h5", "w") as fh:
            grp = fh.create_group("events")
            grp.create_dataset("x", data=all_x, compression="gzip")
            grp.create_dataset("y", data=all_y, compression="gzip")
            grp.create_dataset("t", data=all_t, compression="gzip")
            grp.create_dataset("p", data=all_p, compression="gzip")
            fh.create_dataset("t_offset", data=np.int64(t_offset_us))
    else:
        np.savez_compressed(
            ev_dir / "events.npz",
            x=all_x,
            y=all_y,
            t=all_t,
            p=all_p,
            t_offset=np.int64(t_offset_us),
        )

    tracks_arr = np.array(track_rows, dtype=TRACK_DTYPE)
    np.save(trk_dir / "tracks.npy", tracks_arr)
    return out_path
