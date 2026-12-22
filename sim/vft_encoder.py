"""Project IRIS-NS (Phase 1A) — Stage 2 Ternary LIF SNN & 8 KB Spatially Indexed VFT.

Enforces the exact Charter v2.2 8 KB Vector-Feature Tensor (VFT) memory budget:
- ``8x8`` spatial grid (64 macro-cells)
- ``512-bit`` (``64 B`` packed ``uint8``) binary/bipolar hypervector per cell
- Active buffer : ``64 * 64 B = 4,096 B``
- Shadow buffer : ``64 * 64 B = 4,096 B`` (previous-step temporal binding)
- Total VFT RAM : ``4,096 + 4,096 = 8,192 B`` (exact 8 KB)

Uses generalizable, non-hardcoded spatial-relational cues (no single-row pixel
coordinates or brittle exact column counts):
- Peak horizontal row-continuity score over the lower half of the grid
  (detects static horizontal barriers even under +-25 px shift and partial gaps)
- Bilateral left/right vertical edge symmetry ``min(left_vert, right_vert)``
  (detects expanding doorframes even under +-30% width and +-15% asymmetry)
- Peripheral-vs-central activity ratio + divergence energy (separates fast
  peripheral lateral crossings from central in-lane looming)

Zero ground-truth leakage: inference reads ONLY ``Stage1GridObs``.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.iris_types import (
    IRIS_TTC_NONE,
    SigmaSymbol,
    pack_sym,
)
from sim.relational_scenarios import Stage1GridObs

# Exact v2.2 VFT memory budget constants
VFT_GRID_W = 8
VFT_GRID_H = 8
VFT_CELLS = VFT_GRID_W * VFT_GRID_H  # 64
VFT_HV_BITS = 512
VFT_HV_BYTES = VFT_HV_BITS // 8      # 64 B per cell
VFT_ACTIVE_BYTES = VFT_CELLS * VFT_HV_BYTES  # 4,096 B
VFT_SHADOW_BYTES = VFT_CELLS * VFT_HV_BYTES  # 4,096 B
VFT_BYTES = VFT_ACTIVE_BYTES + VFT_SHADOW_BYTES  # EXACT 8,192 B

assert VFT_BYTES == 8192, f"VFT must be exactly 8192 B, got {VFT_BYTES}"


@dataclass
class VftConfig:
    """Thresholds for the ternary LIF SNN and 8 KB VFT encoder (tuned on TRAIN_SEEDS)."""

    div_low_th: float = 0.30
    div_med_th: float = 0.45
    div_high_th: float = 0.65
    div_crit_th: float = 1.25
    # Generalizable relational cue thresholds (calibrated on TRAIN_SEEDS only)
    barrier_row_score_th: float = 3.25   # max row sum of horiz_edge in lower half (16-col grid)
    doorway_sym_th: int = 3              # min(left_vert_cells, right_vert_cells) on 8x8 grid
    crossing_div_sum_th: float = 36.0    # total divergence energy separating crossing vs central
    crossing_peri_ratio_th: float = 0.72 # peripheral/central SAE activity ratio
    vert_edge_th: float = 0.35
    horiz_edge_th: float = 0.35
    lat_flow_th: float = 110.0
    lif_leak_shift: int = 2
    lif_v_th: int = 3
    seed: int = 2026


class TernaryLifBank:
    """Integer/shift-only ternary LIF SNN (W in {-1, 0, +1})."""

    def __init__(self, leak_shift: int = 2, v_th: int = 3) -> None:
        self.leak_shift = leak_shift
        self.v_th = v_th
        self.weights = np.array(
            [
                [+1, +1,  0,  0,  0,  0],  # ch 0: looming excitation
                [ 0,  0, +1, -1,  0, +1],  # ch 1: lower horizontal barrier
                [ 0,  0, -1, +1,  0,  0],  # ch 2: vertical boundary edge
                [-1,  0,  0,  0, +1,  0],  # ch 3: lateral crossing flow
            ],
            dtype=np.int8,
        )
        assert np.all(np.isin(self.weights, [-1, 0, 1]))
        self.v_mem = np.zeros((VFT_CELLS, 4), dtype=np.int16)

    def reset(self) -> None:
        self.v_mem.fill(0)

    def step(self, x_int: np.ndarray) -> np.ndarray:
        i_syn = x_int.astype(np.int16) @ self.weights.T.astype(np.int16)
        leak = self.v_mem >> self.leak_shift
        self.v_mem = np.maximum(np.int16(0), self.v_mem - leak + i_syn)
        spikes = self.v_mem >= self.v_th
        self.v_mem[spikes] = 0
        return spikes


class VftEncoder:
    """Stage 2 Ternary LIF SNN + exact 8,192 B Spatially Indexed VFT."""

    def __init__(self, cfg: VftConfig | None = None) -> None:
        self.cfg = cfg or VftConfig()
        self.lif = TernaryLifBank(
            leak_shift=self.cfg.lif_leak_shift,
            v_th=self.cfg.lif_v_th,
        )
        self.active_buf = np.zeros((VFT_GRID_H, VFT_GRID_W, VFT_HV_BYTES), dtype=np.uint8)
        self.shadow_buf = np.zeros((VFT_GRID_H, VFT_GRID_W, VFT_HV_BYTES), dtype=np.uint8)
        assert self.total_bytes == VFT_BYTES

        rng = np.random.default_rng(self.cfg.seed)
        self._role_hvs = rng.integers(0, 256, size=(8, VFT_HV_BYTES), dtype=np.uint8)
        self._cell_hvs = rng.integers(0, 256, size=(VFT_CELLS, VFT_HV_BYTES), dtype=np.uint8)

    @property
    def total_bytes(self) -> int:
        return int(self.active_buf.nbytes + self.shadow_buf.nbytes)

    def reset(self) -> None:
        self.lif.reset()
        self.active_buf.fill(0)
        self.shadow_buf.fill(0)

    def _pool_16_to_8(self, arr16: np.ndarray, mode: str = "mean") -> np.ndarray:
        reshaped = arr16.reshape(VFT_GRID_H, 2, VFT_GRID_W, 2)
        return reshaped.max(axis=(1, 3)) if mode == "max" else reshaped.mean(axis=(1, 3))

    def encode_frame(self, obs: Stage1GridObs) -> list[int]:
        """Encode one Stage 1 frame into 8 KB VFT HVs and emit 1-byte Sigma symbols."""
        np.copyto(self.shadow_buf, self.active_buf)

        div8 = self._pool_16_to_8(obs.div_map, mode="max")
        act8 = self._pool_16_to_8(obs.sae_act, mode="mean")
        hor8 = self._pool_16_to_8(obs.horiz_edge, mode="max")
        ver8 = self._pool_16_to_8(obs.vert_edge, mode="max")
        speed8 = np.hypot(
            self._pool_16_to_8(np.abs(obs.vx_comp), mode="mean"),
            self._pool_16_to_8(np.abs(obs.vy_comp), mode="mean"),
        )

        div_q = (
            (div8 >= self.cfg.div_low_th).astype(np.int8)
            + (div8 >= self.cfg.div_med_th).astype(np.int8)
            + (div8 >= self.cfg.div_high_th).astype(np.int8)
        )
        act_q = (act8 >= 0.08).astype(np.int8)
        hor_q = (hor8 >= self.cfg.horiz_edge_th).astype(np.int8) * 2
        ver_q = (ver8 >= self.cfg.vert_edge_th).astype(np.int8) * 2
        lat_q = (speed8 >= self.cfg.lat_flow_th).astype(np.int8) * 3
        lower_mask = np.zeros((VFT_GRID_H, VFT_GRID_W), dtype=np.int8)
        lower_mask[VFT_GRID_H // 2 :, :] = 1

        x_int = np.stack(
            [
                div_q.ravel(),
                act_q.ravel(),
                hor_q.ravel(),
                ver_q.ravel(),
                lat_q.ravel(),
                lower_mask.ravel(),
            ],
            axis=1,
        )
        spikes = self.lif.step(x_int).reshape(VFT_GRID_H, VFT_GRID_W, 4)

        # Update 512-bit packed binary HVs in active_buf with temporal shadow XOR binding
        for gy in range(VFT_GRID_H):
            for gx in range(VFT_GRID_W):
                c_idx = gy * VFT_GRID_W + gx
                hv = self._cell_hvs[c_idx].copy()
                for ch in range(4):
                    if spikes[gy, gx, ch]:
                        hv ^= self._role_hvs[ch]
                hv ^= self.shadow_buf[gy, gx]
                self.active_buf[gy, gx] = hv

        # --- Generalizable spatial-relational cues (no hardcoded single pixel row) ---
        peak_div = float(np.max(div8))
        center_div = float(np.max(div8[1:7, 1:7]))
        div_sum = float(np.sum(obs.div_map))

        # 1. Lower-half horizontal continuity score (tolerates +-25 px shift & partial gaps)
        # Sums horizontal edge score along each row across the entire lower half and takes max.
        lower_row_score = float(np.max(np.sum(obs.horiz_edge[7:15, :], axis=1)))
        barrier_present = lower_row_score >= self.cfg.barrier_row_score_th

        # 2. Bilateral vertical boundary symmetry (tolerates +-30% width & +-15% asymmetry)
        left_vert = int(np.sum(ver8[:, :3] >= self.cfg.vert_edge_th))
        right_vert = int(np.sum(ver8[:, 5:] >= self.cfg.vert_edge_th))
        bilateral_doorway = min(left_vert, right_vert) >= self.cfg.doorway_sym_th

        # 3. Peripheral vs. central activity ratio & divergence energy (crossing detector)
        peri_act = float(np.mean(obs.sae_act[[0, 1, 2, 3, 12, 13, 14, 15], :]))
        ctr_act = float(np.mean(obs.sae_act[4:12, 3:13]))
        peri_ratio = peri_act / max(ctr_act, 1e-4)
        lateral_crossing = (
            (not bilateral_doorway)
            and (div_sum < self.cfg.crossing_div_sum_th)
            and (peri_ratio >= self.cfg.crossing_peri_ratio_th)
        )

        syms: list[int] = []

        if not lateral_crossing:
            if peak_div >= self.cfg.div_crit_th:
                syms.append(pack_sym(int(SigmaSymbol.DIV_CRITICAL), 3))
            elif peak_div >= self.cfg.div_high_th:
                syms.append(pack_sym(int(SigmaSymbol.DIV_HIGH), 3))
            elif peak_div >= self.cfg.div_med_th:
                syms.append(pack_sym(int(SigmaSymbol.DIV_MED), 2))
            elif peak_div >= self.cfg.div_low_th:
                syms.append(pack_sym(int(SigmaSymbol.DIV_LOW), 1))

            if center_div >= self.cfg.div_med_th:
                syms.append(pack_sym(int(SigmaSymbol.SECTOR_CENTER), 3))

        if barrier_present:
            syms.append(pack_sym(int(SigmaSymbol.BARRIER_STATIC), 3))
            syms.append(pack_sym(int(SigmaSymbol.OCCLUSION_HOLD), 2))

        if bilateral_doorway:
            syms.append(pack_sym(int(SigmaSymbol.LANE_BOUNDARY_L), 3))
            syms.append(pack_sym(int(SigmaSymbol.LANE_BOUNDARY_R), 3))

        if lateral_crossing:
            syms.append(pack_sym(int(SigmaSymbol.TRANS_FLOW_LAT), 3))

        if obs.ttc_est_ms != IRIS_TTC_NONE and not lateral_crossing:
            if obs.ttc_est_ms < 250:
                syms.append(pack_sym(int(SigmaSymbol.TTC_LT_250), 3))
            elif obs.ttc_est_ms < 500:
                syms.append(pack_sym(int(SigmaSymbol.TTC_250_500), 3))
            elif obs.ttc_est_ms < 1000:
                syms.append(pack_sym(int(SigmaSymbol.TTC_500_1000), 2))
            elif obs.ttc_est_ms <= 2000:
                syms.append(pack_sym(int(SigmaSymbol.TTC_1000_2000), 1))

        if not syms:
            syms.append(pack_sym(int(SigmaSymbol.STATIC_BG), 1))

        return syms
