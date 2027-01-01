"""Project IRIS-NS (exp/ego-corridor-gate) — Ego-Centric Corridor + Lateral Cut-In Gate.

Zero-extra-RAM, UP5K-compatible Stage-1 spatial gate fitting in **256 B ROM**
(one fixed ``16x16`` ``uint8`` Q0.8 lookup table, ``0 B`` extra streaming RAM).

Two physical goals:
  1. Suppress peripheral passing-lane / roadside clutter moving outward from the
     Focus of Expansion (``dx * vx_comp > 0`` -> ``c_in = 0``, ``W_ego ~ 0``).
  2. Detect oblique lateral cut-ins converging INTO the ego-corridor
     (``dx * vx_comp < 0``) via inward Time-to-Corridor rate:
         c_in = max(0.0, (-dx * vx_comp) / (dx^2 + eps))    [units: s^-1]
     combined with the perspective trapezoidal/super-Gaussian corridor mask:
         h_ego = W_ego * div_excess
               + beta_cut * (1 - W_ego) * c_in * (div_excess > tau_app)
     clipped to ``[0.0, 5.0]``.

Strictly causal (reads only the current ``16x16`` frame; zero future lookahead).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.iris_types import IRIS_GRID_H, IRIS_GRID_W, IRIS_SENSOR_H, IRIS_SENSOR_W

CELL_W = IRIS_SENSOR_W / IRIS_GRID_W  # 20.0 px
CELL_H = IRIS_SENSOR_H / IRIS_GRID_H  # 20.0 px


@dataclass(frozen=True)
class EgoCorridorConfig:
    """Geometry and lateral-convergence parameters (256 B Q0.8 LUT)."""

    cx_foe: float = 160.0       # Default FOE X (image center when unanchored)
    cy_foe: float = 160.0       # Default FOE Y
    hw_top_px: float = 34.0     # Corridor half-width at y = 0 (narrow horizon)
    hw_bot_px: float = 90.0     # Corridor half-width at y = 320 (wider foreground)
    core_frac: float = 0.65     # Flat-top core where W_ego == 1.0 (head-on preserved)
    sigma_edge: float = 0.25    # Smooth Gaussian rolloff outside core
    beta_cut: float = 0.85      # Weight on inward Time-to-Corridor cut-in term
    tau_app: float = 0.08       # Mild approaching-divergence gate for cut-ins (1/s)
    eps_dx2: float = 100.0      # Denominator stabilizer (px^2)
    gate_outward: bool = True   # Zero peripheral cells explicitly moving outward
    outward_w_th: float = 0.50  # Apply outward veto only where W_ego < outward_w_th
    max_hazard: float = 5.0     # Clip upper bound (matches Stage 1 div_map)


def _cell_centers_16() -> tuple[np.ndarray, np.ndarray]:
    xs = (np.arange(IRIS_GRID_W, dtype=np.float64) + 0.5) * CELL_W
    ys = (np.arange(IRIS_GRID_H, dtype=np.float64) + 0.5) * CELL_H
    return np.meshgrid(xs, ys)


def build_ego_corridor_lut_q8(cfg: EgoCorridorConfig | None = None) -> np.ndarray:
    """Build exact 256-byte ``16x16`` ``uint8`` Q0.8 corridor mask ``W_ego``."""
    c = cfg or EgoCorridorConfig()
    xs, ys = _cell_centers_16()
    y_norm = np.clip(ys / float(IRIS_SENSOR_H), 0.0, 1.0)
    hw = np.maximum(c.hw_top_px + (c.hw_bot_px - c.hw_top_px) * y_norm, 1.0)
    u = np.abs(xs - c.cx_foe) / hw
    excess = np.maximum(0.0, u - c.core_frac)
    w_f = np.exp(-0.5 * (excess / max(c.sigma_edge, 1e-6)) ** 2)
    return np.clip(np.round(w_f * 255.0), 0, 255).astype(np.uint8)


def build_ego_corridor_mask(cfg: EgoCorridorConfig | None = None) -> np.ndarray:
    """Return float32 ``16x16`` mask quantized identically to the 256 B hardware LUT."""
    return build_ego_corridor_lut_q8(cfg).astype(np.float32) * np.float32(1.0 / 255.0)


def compute_inward_ttc_rate(
    vx_comp: np.ndarray,
    cfg: EgoCorridorConfig | None = None,
) -> np.ndarray:
    """Per-cell inward Time-to-Corridor rate ``c_in`` (s^-1; 0 when moving outward)."""
    c = cfg or EgoCorridorConfig()
    xs, _ys = _cell_centers_16()
    dx = xs - c.cx_foe
    num = -dx * np.asarray(vx_comp, dtype=np.float64)
    c_in = np.maximum(0.0, num / (dx * dx + c.eps_dx2))
    return c_in.astype(np.float32)


def apply_ego_corridor(
    div_excess: np.ndarray,
    vx_comp: np.ndarray,
    cfg: EgoCorridorConfig | None = None,
    w_ego_lut_q8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the 256 B ego-corridor + lateral cut-in gate to a single ``16x16`` frame.

    Returns ``(h_ego, c_in)`` both ``float32 [16, 16]``. Strictly causal.
    """
    c = cfg or EgoCorridorConfig()
    div_f = np.asarray(div_excess, dtype=np.float32)
    vx_f = np.asarray(vx_comp, dtype=np.float32)

    if w_ego_lut_q8 is None:
        w_ego = build_ego_corridor_mask(c)
    else:
        w_ego = w_ego_lut_q8.astype(np.float32) * np.float32(1.0 / 255.0)

    xs, _ys = _cell_centers_16()
    dx = (xs - c.cx_foe).astype(np.float32)
    c_in = np.maximum(np.float32(0.0), (-dx * vx_f) / (dx * dx + np.float32(c.eps_dx2)))

    app_mask = (div_f > np.float32(c.tau_app)).astype(np.float32)
    h_ego = w_ego * div_f + np.float32(c.beta_cut) * (np.float32(1.0) - w_ego) * c_in * app_mask

    if c.gate_outward:
        outward_periph = (dx * vx_f > 0.0) & (w_ego < np.float32(c.outward_w_th))
        h_ego = np.where(outward_periph, np.float32(0.0), h_ego)

    return np.clip(h_ego, np.float32(0.0), np.float32(c.max_hazard)), c_in


def ego_corridor_hardware_report(cfg: EgoCorridorConfig | None = None) -> dict[str, int | str]:
    """Report exact hardware ROM/RAM footprint (UP5K-compatible, 0 B extra RAM)."""
    lut = build_ego_corridor_lut_q8(cfg)
    rom_bytes = int(lut.nbytes)
    return {
        "lut_shape": f"{lut.shape[0]}x{lut.shape[1]}",
        "lut_dtype": str(lut.dtype),
        "rom_bytes": rom_bytes,
        "extra_ram_bytes": 0,
        "up5k_compatible": "YES (1 EBR slice or distributed LUT ROM, 0 B extra RAM)",
    }
