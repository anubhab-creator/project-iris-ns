"""Project IRIS-NS (Phase 1A — Patch 2) — Causally Real Stage 2 SNN & 8 KB VFT.

Enforces the exact Charter v2.2 8 KB Vector-Feature Tensor (VFT) memory budget:
  - ``8x8`` spatial grid (64 macro-cells)
  - ``512-bit`` (``64 B`` packed ``uint8``) binary hypervector per cell
  - Active buffer : ``64 * 64 B = 4,096 B``
  - Shadow buffer : ``64 * 64 B = 4,096 B`` (previous-step temporal binding)
  - Total VFT RAM : ``4,096 + 4,096 = 8,192 B`` (exact 8 KB)

Strict causal data flow (zero raw-feature bypass):
  1. ``write_vft(obs)``:
     - Runs the integer/shift ternary LIF SNN bank (``W in {-1, 0, +1}``) over
       the pooled ``8x8`` Stage 1 grid observations.
     - Maps fired SNN spike channels (and TTC bin) to fixed 512-bit bipolar
       role hypervectors (constant ROM prototypes, orthogonal in expectation).
     - Bundles active role hypervectors with the 1-bit cyclically permuted
       previous-step shadow vector ``rho(shadow_buf[gy, gx])`` via integer
       majority voting and packs the resulting 512-bit vector into
       ``active_buf[gy, gx]`` (4,096 B).
  2. ``readout_symbols()`` (takes NO ``obs`` argument — zero bypass possible!):
     - Queries **only** ``self.active_buf`` via integer bitwise XNOR-popcount
       similarity ``sim(h, r) = 512 - popcount(h ^ r)`` against the fixed role
       prototypes.
     - Emits packed 1-byte ``Sigma`` terminal symbols strictly from the spatial
       cells whose VFT hypervector similarity exceeds ``popcount_th``.

Zeroing, inverting, or randomizing the 8 KB VFT buffer before
``readout_symbols()`` destroys the associative similarity scores and collapses
downstream Stage 3 WFST classification.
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

# Fixed 512-bit binary role prototypes (12 roles stored in constant ROM)
ROLE_DIV_LOW = 0
ROLE_DIV_MED = 1
ROLE_DIV_HIGH = 2
ROLE_DIV_CRIT = 3
ROLE_HORIZ_BARRIER = 4
ROLE_VERT_EDGE = 5
ROLE_LAT_CROSS = 6
ROLE_TTC_LT_250 = 7
ROLE_TTC_250_500 = 8
ROLE_TTC_500_1000 = 9
ROLE_TTC_1000_2000 = 10
ROLE_ACTIVE_CELL = 11
NUM_ROLES = 12

# Precomputed 8-bit popcount LUT (pure integer hardware-friendly popcount)
_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.int32)


def _permute_1bit_packed(buf: np.ndarray) -> np.ndarray:
    """Cyclic 1-bit right permutation ``rho(H)`` over packed ``[..., 64]`` uint8 HVs."""
    return (buf >> 1) | ((np.roll(buf, 1, axis=-1) & 1) << 7)


@dataclass
class VftConfig:
    """Thresholds for the ternary LIF SNN and causal 8 KB VFT encoder."""

    div_low_th: float = 0.30
    div_med_th: float = 0.45
    div_high_th: float = 0.75
    div_crit_th: float = 1.25
    horiz_edge_th: float = 0.35
    vert_edge_th: float = 0.35
    lat_flow_th: float = 120.0
    # XNOR-popcount associative readout thresholds (out of 512 bits; noise ~256 +- 11)
    role_match_th: int = 304      # >= 304/512 (> +4.2 sigma above random 256)
    barrier_cells_th: int = 3     # min lower-half cells in one 8-col row matching ROLE_HORIZ_BARRIER
    doorway_sym_th: int = 3       # min(left_vert, right_vert) matching ROLE_VERT_EDGE
    cross_cells_th: int = 2       # min localized lateral crossing cells
    cross_cells_max: int = 24     # upper bound separates localized crossing from global head-turn flood
    lif_leak_shift: int = 2
    lif_v_th: int = 2
    seed: int = 2026


class TernaryLifBank:
    """Integer/shift-only ternary LIF SNN (W in {-1, 0, +1}) driving VFT writes.

    Input vector per ``8x8`` cell (6 integer channels):
      ``[div_q, act_q, hor_q, ver_q, lat_q, lower_half]``
    Output spike channels per cell (4 binary spike outputs):
      - ch 0: looming excitation (fires on sustained positive divergence + activity)
      - ch 1: lower horizontal barrier edge
      - ch 2: vertical boundary edge
      - ch 3: fast lateral crossing flow (suppressed by strong divergence)
    """

    def __init__(self, leak_shift: int = 2, v_th: int = 2) -> None:
        self.leak_shift = leak_shift
        self.v_th = v_th
        self.weights = np.array(
            [
                [+1,  0,  0,  0,  0,  0],  # ch 0: looming excitation (div-driven, no idle firing)
                [ 0,  0, +1, -1,  0,  0],  # ch 1: horizontal barrier edge (gy>=3 gated on write)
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
    """Stage 2 Ternary LIF SNN + causally coupled exact 8,192 B VFT.

    There is strictly one data path from Stage 1 to Stage 3:
      ``Stage1GridObs -> write_vft() [SNN -> 8 KB active/shadow HVs] -> readout_symbols() [XNOR-popcount] -> Sigma``
    """

    def __init__(self, cfg: VftConfig | None = None) -> None:
        self.cfg = cfg or VftConfig()
        self.lif = TernaryLifBank(
            leak_shift=self.cfg.lif_leak_shift,
            v_th=self.cfg.lif_v_th,
        )
        # Exact 8,192 B runtime VFT state (4,096 B active + 4,096 B shadow)
        self.active_buf = np.zeros((VFT_GRID_H, VFT_GRID_W, VFT_HV_BYTES), dtype=np.uint8)
        self.shadow_buf = np.zeros((VFT_GRID_H, VFT_GRID_W, VFT_HV_BYTES), dtype=np.uint8)
        assert self.total_bytes == VFT_BYTES

        # Constant balanced 512-bit role prototypes (ROM — identical bit patterns on HW)
        rng = np.random.default_rng(self.cfg.seed)
        roles_bits = np.zeros((NUM_ROLES, VFT_HV_BITS), dtype=np.uint8)
        for r in range(NUM_ROLES):
            bits = np.zeros(VFT_HV_BITS, dtype=np.uint8)
            bits[: VFT_HV_BITS // 2] = 1
            rng.shuffle(bits)
            roles_bits[r] = bits
        self._role_bits = roles_bits                         # [12, 512] uint8 {0,1}
        self._role_bipolar = (2 * roles_bits.astype(np.int16) - 1)  # [12, 512] int16 {-1,+1}
        self._role_hvs = np.packbits(roles_bits, axis=1)     # [12, 64] packed uint8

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

    def _bundle_cell_hv(self, role_ids: list[int], shadow_packed: np.ndarray) -> np.ndarray:
        """Integer majority-vote bundle of active role HVs + permuted shadow HV."""
        if not role_ids:
            return np.zeros(VFT_HV_BYTES, dtype=np.uint8)

        # Current-frame role votes carry weight +2 each so bundled features stay
        # cleanly readable above the random 256-bit orthogonal floor; permuted
        # shadow HV adds weight +1 for temporal continuity across spike drops.
        acc = np.zeros(VFT_HV_BITS, dtype=np.int16)
        for rid in role_ids:
            acc += np.int16(2) * self._role_bipolar[rid]

        if np.any(shadow_packed):
            sh_rot = _permute_1bit_packed(shadow_packed)
            sh_bits = np.unpackbits(sh_rot).astype(np.int16)
            acc += (np.int16(2) * sh_bits - np.int16(1))

        # Deterministic tie-break toward 0 (balanced floor)
        out_bits = (acc > 0).astype(np.uint8)
        return np.packbits(out_bits)

    def write_vft(self, obs: Stage1GridObs) -> None:
        """Encode Stage 1 observations via ternary LIF SNN into the 8 KB VFT buffers."""
        np.copyto(self.shadow_buf, self.active_buf)

        div8 = self._pool_16_to_8(obs.div_map, mode="mean")
        act8 = self._pool_16_to_8(obs.sae_act, mode="mean")
        hor8 = self._pool_16_to_8(obs.horiz_edge, mode="max")
        ver8 = self._pool_16_to_8(obs.vert_edge, mode="max")
        speed8 = np.hypot(
            self._pool_16_to_8(np.abs(obs.vx_comp), mode="mean"),
            self._pool_16_to_8(np.abs(obs.vy_comp), mode="mean"),
        )

        # Quantize Stage 1 macro-cells to integer drives for ternary LIF bank
        div_q = (
            (div8 >= self.cfg.div_low_th).astype(np.int8)
            + (div8 >= self.cfg.div_med_th).astype(np.int8)
            + (div8 >= self.cfg.div_high_th).astype(np.int8)
        )
        act_q = (act8 >= 0.08).astype(np.int8)
        hor_q = (hor8 >= self.cfg.horiz_edge_th).astype(np.int8) * 2
        ver_q = (ver8 >= self.cfg.vert_edge_th).astype(np.int8) * 2
        lat_q = (speed8 >= self.cfg.lat_flow_th).astype(np.int8) * 2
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

        # Determine TTC role ID (written ONLY into cells firing looming spikes)
        ttc_role: int | None = None
        if obs.ttc_est_ms != IRIS_TTC_NONE:
            if obs.ttc_est_ms < 250:
                ttc_role = ROLE_TTC_LT_250
            elif obs.ttc_est_ms < 500:
                ttc_role = ROLE_TTC_250_500
            elif obs.ttc_est_ms < 1000:
                ttc_role = ROLE_TTC_500_1000
            elif obs.ttc_est_ms <= 2000:
                ttc_role = ROLE_TTC_1000_2000

        # Bundle fired role HVs + permuted shadow HV into active_buf (4,096 B)
        for gy in range(VFT_GRID_H):
            for gx in range(VFT_GRID_W):
                roles: list[int] = []
                d_val = float(div8[gy, gx])
                spk_loom = bool(spikes[gy, gx, 0])
                spk_hor = bool(spikes[gy, gx, 1])
                spk_ver = bool(spikes[gy, gx, 2])
                spk_lat = bool(spikes[gy, gx, 3])

                if spk_loom:
                    roles.append(ROLE_ACTIVE_CELL)
                    if d_val >= self.cfg.div_crit_th:
                        roles.append(ROLE_DIV_CRIT)
                    elif d_val >= self.cfg.div_high_th:
                        roles.append(ROLE_DIV_HIGH)
                    elif d_val >= self.cfg.div_med_th:
                        roles.append(ROLE_DIV_MED)
                    elif d_val >= self.cfg.div_low_th:
                        roles.append(ROLE_DIV_LOW)
                    if ttc_role is not None and d_val >= self.cfg.div_med_th:
                        roles.append(ttc_role)

                if spk_hor and gy >= 3:
                    roles.append(ROLE_HORIZ_BARRIER)

                if spk_ver:
                    roles.append(ROLE_VERT_EDGE)

                if spk_lat and not (d_val >= self.cfg.div_med_th):
                    roles.append(ROLE_LAT_CROSS)

                self.active_buf[gy, gx] = self._bundle_cell_hv(roles, self.shadow_buf[gy, gx])

    def _query_vft_similarity(self) -> np.ndarray:
        """Compute integer XNOR-popcount similarity [8, 8, NUM_ROLES] from active_buf."""
        # Pure integer bitwise XOR + 8-bit popcount LUT (zero floating point)
        # active_buf: [8, 8, 64] -> [8, 8, 1, 64]; _role_hvs: [1, 1, 12, 64]
        xored = self.active_buf[:, :, None, :] ^ self._role_hvs[None, None, :, :]
        hamming = _POPCOUNT_LUT[xored].sum(axis=-1)  # [8, 8, 12] in 0..512
        return (VFT_HV_BITS - hamming).astype(np.int32)

    def readout_symbols(self) -> list[int]:
        """Decode discrete Sigma symbols STRICTLY by querying the 8 KB VFT buffer.

        Takes NO ``obs`` argument — structurally impossible to bypass the VFT.
        """
        sim = self._query_vft_similarity()  # [8, 8, 12]
        th = self.cfg.role_match_th
        hit = sim >= th

        # Divergence & central-sector detections strictly from VFT role matches
        # Require >= 2 coherent macro-cells in active_buf to reject 1-cell border spikes.
        crit_hit = hit[:, :, ROLE_DIV_CRIT]
        high_hit = hit[:, :, ROLE_DIV_HIGH]
        med_hit = hit[:, :, ROLE_DIV_MED]
        low_hit = hit[:, :, ROLE_DIV_LOW]

        has_center = int(np.sum((crit_hit | high_hit | med_hit)[2:6, 2:6])) >= 2
        has_crit = int(np.sum(crit_hit[2:6, 2:6])) >= 2
        has_high = int(np.sum((crit_hit | high_hit)[2:6, 2:6])) >= 2
        has_med = has_center
        has_low = int(np.sum(crit_hit | high_hit | med_hit | low_hit)) >= 2

        # Spatial-relational cues strictly from VFT active_buf matches
        lower_bar_row_max = int(np.max(np.sum(hit[3:8, :, ROLE_HORIZ_BARRIER], axis=1)))
        barrier_present = lower_bar_row_max >= self.cfg.barrier_cells_th

        left_vert = int(np.sum(hit[:, :3, ROLE_VERT_EDGE]))
        right_vert = int(np.sum(hit[:, 5:, ROLE_VERT_EDGE]))
        bilateral_doorway = min(left_vert, right_vert) >= self.cfg.doorway_sym_th

        cross_count = int(np.sum(hit[:, :, ROLE_LAT_CROSS]))
        # Localized lateral crossing fires strictly from VFT active_buf matches;
        # global ego-rotation (> cross_cells_max cells) is NOT a crossing object.
        lateral_crossing = (
            (not bilateral_doorway)
            and (not has_center)
            and (self.cfg.cross_cells_th <= cross_count <= self.cfg.cross_cells_max)
        )

        # TTC bin decoded strictly from VFT active_buf matches
        ttc_lt250 = bool(np.any(hit[:, :, ROLE_TTC_LT_250]))
        ttc_250 = bool(np.any(hit[:, :, ROLE_TTC_250_500]))
        ttc_500 = bool(np.any(hit[:, :, ROLE_TTC_500_1000]))
        ttc_1000 = bool(np.any(hit[:, :, ROLE_TTC_1000_2000]))

        def _conf(role_id: int) -> int:
            margin = int(np.max(sim[:, :, role_id])) - th
            return int(min(3, max(1, 1 + margin // 40)))

        syms: list[int] = []
        if not lateral_crossing:
            if has_crit:
                syms.append(pack_sym(int(SigmaSymbol.DIV_CRITICAL), _conf(ROLE_DIV_CRIT)))
            elif has_high:
                syms.append(pack_sym(int(SigmaSymbol.DIV_HIGH), _conf(ROLE_DIV_HIGH)))
            elif has_med:
                syms.append(pack_sym(int(SigmaSymbol.DIV_MED), _conf(ROLE_DIV_MED)))
            elif has_low:
                syms.append(pack_sym(int(SigmaSymbol.DIV_LOW), _conf(ROLE_DIV_LOW)))

            if has_center:
                best_r = (
                    ROLE_DIV_CRIT if has_crit
                    else (ROLE_DIV_HIGH if has_high else ROLE_DIV_MED)
                )
                syms.append(pack_sym(int(SigmaSymbol.SECTOR_CENTER), _conf(best_r)))

        if barrier_present:
            syms.append(pack_sym(int(SigmaSymbol.BARRIER_STATIC), _conf(ROLE_HORIZ_BARRIER)))
            syms.append(pack_sym(int(SigmaSymbol.OCCLUSION_HOLD), 2))

        if bilateral_doorway:
            syms.append(pack_sym(int(SigmaSymbol.LANE_BOUNDARY_L), _conf(ROLE_VERT_EDGE)))
            syms.append(pack_sym(int(SigmaSymbol.LANE_BOUNDARY_R), _conf(ROLE_VERT_EDGE)))

        if lateral_crossing:
            syms.append(pack_sym(int(SigmaSymbol.TRANS_FLOW_LAT), _conf(ROLE_LAT_CROSS)))

        if not lateral_crossing:
            if ttc_lt250:
                syms.append(pack_sym(int(SigmaSymbol.TTC_LT_250), _conf(ROLE_TTC_LT_250)))
            elif ttc_250:
                syms.append(pack_sym(int(SigmaSymbol.TTC_250_500), _conf(ROLE_TTC_250_500)))
            elif ttc_500:
                syms.append(pack_sym(int(SigmaSymbol.TTC_500_1000), _conf(ROLE_TTC_500_1000)))
            elif ttc_1000:
                syms.append(pack_sym(int(SigmaSymbol.TTC_1000_2000), _conf(ROLE_TTC_1000_2000)))

        if not syms:
            syms.append(pack_sym(int(SigmaSymbol.STATIC_BG), 1))

        return syms

    def encode_frame(self, obs: Stage1GridObs) -> list[int]:
        """Single causal pipeline: ``Stage 1 -> write_vft -> readout_symbols``."""
        self.write_vft(obs)
        return self.readout_symbols()
