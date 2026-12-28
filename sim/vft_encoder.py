"""Project IRIS-NS (Phase 1A — Patch 4) — Real Leaky LIF & Temporal 8 KB VFT.

Enforces the exact Charter v2.2 8 KB Vector-Feature Tensor (VFT) memory budget:
  - ``8x8`` spatial grid (64 macro-cells)
  - ``512-bit`` (``64 B`` packed ``uint8``) binary hypervector per cell
  - Active buffer : ``64 * 64 B = 4,096 B`` (current-step ``rho^0`` role bundle)
  - Shadow buffer : ``64 * 64 B = 4,096 B`` (multi-step ``rho^1 / rho^2 / rho^3``
                    cyclic-permutation temporal trace updated every frame)
  - Total VFT RAM : ``4,096 + 4,096 = 8,192 B`` (exact 8 KB)

Strict causal data flow (zero raw-feature bypass):
  1. ``write_vft(obs)``:
     - Runs the genuinely leaky integer/shift ternary LIF SNN bank
       (``W in {-1, 0, +1}``, ``v_next = max(0, (v >> 1) + (i_syn << 1))``,
       ``v_th = 3``) with **no** ``*2`` instant-fire shortcut on channels 1-3:
       a single noisy glitch frame decays back to zero in 2 frames without
       firing; sustained 2-frame evidence fires cleanly.
     - Updates ``shadow_buf`` by bundling ``rho^1(prev_active)`` with
       ``rho^1(prev_shadow)`` using a balanced ROM parity tie-break mask so
       multi-step history (lags ``t-1``, ``t-2``, ``t-3``) coexists in the
       exact 4,096 B shadow buffer via near-orthogonal cyclic shifts.
     - Bundles current-step fired role HVs into ``active_buf`` (4,096 B).
  2. ``readout_symbols()`` (takes NO ``obs`` argument — zero bypass possible!):
     - Queries ``active_buf`` at ``rho^0(ROLE)`` (frame ``t``) AND unbinds
       ``shadow_buf`` at ``rho^1(ROLE)``, ``rho^2(ROLE)``, and ``rho^3(ROLE)``
       (frames ``t-1``, ``t-2``, ``t-3``) strictly via integer XNOR-popcount.
     - Bridges the leaky LIF refractory reset cycle naturally via ``rho^1``
       and decodes genuine multi-step temporal transitions straight from the
       8 KB VFT memory:
         * ``OCCLUSION_RELEASE``: barrier held at ``t-2/t-3`` then absent for
           >= 2 frames (``t`` and ``t-1``) while looming persists now.
         * ``CONV_RECEDING``: central looming active at ``t-2/t-3`` then absent
           for >= 2 frames (``t`` and ``t-1``).

Zeroing, inverting, or permuting the 8 KB VFT buffer before ``readout_symbols()``
destroys the associative similarity scores and collapses downstream Stage 3
WFST classification.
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


def _permute_kbit_packed(buf: np.ndarray, k: int) -> np.ndarray:
    """Cyclic ``k``-bit right permutation ``rho^k(H)`` over packed ``[..., 64]`` uint8 HVs."""
    k = k % VFT_HV_BITS
    if k == 0:
        return buf
    out = buf
    for _ in range(k):
        out = (out >> 1) | ((np.roll(out, 1, axis=-1) & 1) << 7)
    return out


def _permute_1bit_packed(buf: np.ndarray) -> np.ndarray:
    """Cyclic 1-bit right permutation ``rho^1(H)`` over packed ``[..., 64]`` uint8 HVs."""
    return (buf >> 1) | ((np.roll(buf, 1, axis=-1) & 1) << 7)


@dataclass
class VftConfig:
    """Thresholds for the leaky ternary LIF SNN and temporal 8 KB VFT encoder."""

    div_low_th: float = 0.30
    div_med_th: float = 0.45
    div_high_th: float = 0.75
    div_crit_th: float = 1.25
    horiz_edge_th: float = 0.35
    vert_edge_th: float = 0.35
    lat_flow_th: float = 120.0
    # XNOR-popcount associative readout thresholds (out of 512 bits; noise ~256 +- 11)
    role_match_th: int = 304      # active_buf rho^0 (> +4.2 sigma above random 256)
    shadow_match_th: int = 288    # shadow_buf rho^1..3 (> +2.8 sigma/cell; >=3-cell row P_fa < 2e-7)
    barrier_cells_th: int = 3     # min lower-half cells in one 8-col row matching ROLE_HORIZ_BARRIER
    doorway_sym_th: int = 3       # min(left_vert, right_vert) matching ROLE_VERT_EDGE
    cross_cells_th: int = 2       # min localized lateral crossing cells
    cross_cells_max: int = 24     # upper bound separates localized crossing from global head-turn flood
    lif_leak_shift: int = 1       # hardware 1-bit shift decay: v_next = max(0, (v >> 1) + (i_syn << 1))
    lif_v_th: int = 3             # requires 2 sustained frames on binary inputs (ch 1-3) — rejects 1-frame glitches
    seed: int = 2026


class TernaryLifBank:
    """Genuinely leaky integer/shift-only ternary LIF SNN (W in {-1, 0, +1}).

    Input vector per ``8x8`` cell (6 integer channels — NO ``*2`` instant-fire hack):
      ``[div_q, act_q, hor_q, ver_q, lat_q, lower_half]``
      where ``hor_q, ver_q, lat_q in {0, 1}``.
    Dynamics:
      ``i_syn = (x_int @ W^T) << 1``
      ``v_mem = max(0, (v_mem >> leak_shift) + i_syn)``
      ``spike = (v_mem >= v_th)`` (reset to 0 on spike).

    On binary inputs ``{0, 1}`` (channels 1-3):
      - Single glitch frame ``(1, 0, 0, 0)`` -> ``v = (2, 1, 0, 0)`` -> 0 spikes.
      - Alternating noise ``(1, 0, 1, 0)``  -> ``v = (2, 1, 2, 1)`` -> 0 spikes.
      - Sustained 2 frames ``(1, 1)``        -> ``v = (2, 3)``       -> fires frame 2.
    """

    def __init__(self, leak_shift: int = 1, v_th: int = 3) -> None:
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
        i_syn = (x_int.astype(np.int16) @ self.weights.T.astype(np.int16)) << 1
        self.v_mem = np.maximum(np.int16(0), (self.v_mem >> self.leak_shift) + i_syn)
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
        self._role_hvs = np.packbits(roles_bits, axis=1)     # [12, 64] packed uint8 (rho^0)
        # Precomputed cyclic-permuted ROM prototypes for multi-step shadow unbinding
        self._role_hvs_rho1 = _permute_kbit_packed(self._role_hvs, 1)
        self._role_hvs_rho2 = _permute_kbit_packed(self._role_hvs, 2)
        self._role_hvs_rho3 = _permute_kbit_packed(self._role_hvs, 3)

        # Fixed balanced 512-bit parity tie-break ROM vector for shadow bundling
        tie_bits = np.zeros(VFT_HV_BITS, dtype=np.uint8)
        tie_bits[: VFT_HV_BITS // 2] = 1
        rng.shuffle(tie_bits)
        self._tie_bipolar = (2 * tie_bits.astype(np.int16) - 1)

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

    def _bundle_cell_hv(self, role_ids: list[int]) -> np.ndarray:
        """Integer majority-vote bundle of current-step role HVs into active_buf."""
        if not role_ids:
            return np.zeros(VFT_HV_BYTES, dtype=np.uint8)
        acc = np.zeros(VFT_HV_BITS, dtype=np.int16)
        for rid in role_ids:
            acc += self._role_bipolar[rid]
        out_bits = np.where(acc > 0, 1, np.where(acc < 0, 0, (self._tie_bipolar > 0).astype(np.int16))).astype(np.uint8)
        return np.packbits(out_bits)

    def _update_shadow_buf(self, prev_active: np.ndarray) -> None:
        """Update 4,096 B temporal shadow buffer via cyclic shift ``rho^1`` bundling.

        Recurrence per cell:
          ``shadow[t] = bundle(rho^1(active[t-1]), rho^1(shadow[t-1]))``
        using the fixed balanced parity tie-break mask so lags ``t-1``, ``t-2``,
        and ``t-3`` coexist cleanly above noise inside the exact 4,096 B buffer.
        """
        act_rot = _permute_1bit_packed(prev_active)
        sh_rot = _permute_1bit_packed(self.shadow_buf)

        act_nz = np.any(act_rot, axis=-1)  # [8, 8]
        sh_nz = np.any(sh_rot, axis=-1)    # [8, 8]

        new_sh = np.zeros_like(self.shadow_buf)
        # Only prev_active nonzero: exact shift rho^1(prev_active)
        only_a = act_nz & ~sh_nz
        if np.any(only_a):
            new_sh[only_a] = act_rot[only_a]
        # Only prev_shadow nonzero: exact shift rho^1(prev_shadow) (preserves history across gaps)
        only_s = ~act_nz & sh_nz
        if np.any(only_s):
            new_sh[only_s] = sh_rot[only_s]
        # Both nonzero: equal-weight integer superposition with balanced tie-break
        both = act_nz & sh_nz
        if np.any(both):
            a_bits = np.unpackbits(act_rot[both], axis=-1).astype(np.int16) * 2 - 1
            s_bits = np.unpackbits(sh_rot[both], axis=-1).astype(np.int16) * 2 - 1
            acc = a_bits + s_bits
            tie_bit = (self._tie_bipolar > 0).astype(np.uint8)[None, :]
            out_bits = np.where(acc > 0, 1, np.where(acc < 0, 0, tie_bit)).astype(np.uint8)
            new_sh[both] = np.packbits(out_bits, axis=-1)

        np.copyto(self.shadow_buf, new_sh)

    def write_vft(self, obs: Stage1GridObs) -> None:
        """Encode Stage 1 observations via leaky ternary LIF SNN into the 8 KB VFT."""
        # Shift previous active_buf + previous shadow_buf into 4,096 B temporal shadow
        self._update_shadow_buf(self.active_buf)

        div8 = self._pool_16_to_8(obs.div_map, mode="mean")
        act8 = self._pool_16_to_8(obs.sae_act, mode="mean")
        hor8 = self._pool_16_to_8(obs.horiz_edge, mode="max")
        ver8 = self._pool_16_to_8(obs.vert_edge, mode="max")
        speed8 = np.hypot(
            self._pool_16_to_8(np.abs(obs.vx_comp), mode="mean"),
            self._pool_16_to_8(np.abs(obs.vy_comp), mode="mean"),
        )

        # Quantize Stage 1 macro-cells to integer drives (NO *2 instant-fire shortcut!)
        div_q = (
            (div8 >= self.cfg.div_low_th).astype(np.int8)
            + (div8 >= self.cfg.div_med_th).astype(np.int8)
            + (div8 >= self.cfg.div_high_th).astype(np.int8)
        )
        act_q = (act8 >= 0.08).astype(np.int8)
        hor_q = (hor8 >= self.cfg.horiz_edge_th).astype(np.int8)
        ver_q = (ver8 >= self.cfg.vert_edge_th).astype(np.int8)
        lat_q = (speed8 >= self.cfg.lat_flow_th).astype(np.int8)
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

        # Bundle current-step fired role HVs into active_buf (4,096 B)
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

                self.active_buf[gy, gx] = self._bundle_cell_hv(roles)

    def _query_similarity(self, buf: np.ndarray, role_hvs: np.ndarray) -> np.ndarray:
        """Pure integer bitwise XNOR-popcount similarity [8, 8, R]."""
        xored = buf[:, :, None, :] ^ role_hvs[None, None, :, :]
        hamming = _POPCOUNT_LUT[xored].sum(axis=-1)  # [8, 8, R] in 0..512
        return (VFT_HV_BITS - hamming).astype(np.int32)

    def _query_vft_similarity(self) -> np.ndarray:
        """Backward-compatible query of current-step active_buf at rho^0."""
        return self._query_similarity(self.active_buf, self._role_hvs)

    def readout_symbols(self) -> list[int]:
        """Decode discrete Sigma symbols STRICTLY by querying the 8 KB VFT buffer.

        Unbinds BOTH ``active_buf`` (``rho^0``, step ``t``) AND ``shadow_buf``
        (``rho^1``, ``rho^2``, ``rho^3``, steps ``t-1..t-3``). Takes NO ``obs``
        argument — structurally impossible to bypass the VFT.
        """
        sim0 = self._query_similarity(self.active_buf, self._role_hvs)
        # Query only the 6 roles needed for multi-step temporal shadow unbinding
        sh_roles = (ROLE_DIV_MED, ROLE_DIV_HIGH, ROLE_DIV_CRIT, ROLE_HORIZ_BARRIER, ROLE_VERT_EDGE, ROLE_LAT_CROSS)
        sim1 = self._query_similarity(self.shadow_buf, self._role_hvs_rho1[list(sh_roles)])
        sim2 = self._query_similarity(self.shadow_buf, self._role_hvs_rho2[[ROLE_DIV_MED, ROLE_DIV_HIGH, ROLE_DIV_CRIT, ROLE_HORIZ_BARRIER]])
        sim3 = self._query_similarity(self.shadow_buf, self._role_hvs_rho3[[ROLE_HORIZ_BARRIER]])

        th = self.cfg.role_match_th
        sh_th = self.cfg.shadow_match_th
        hit0 = sim0 >= th
        hit1 = sim1 >= sh_th
        hit2 = sim2 >= sh_th
        hit3 = sim3 >= sh_th

        # Divergence & central-sector detections strictly from VFT active_buf matches
        crit_hit = hit0[:, :, ROLE_DIV_CRIT]
        high_hit = hit0[:, :, ROLE_DIV_HIGH]
        med_hit = hit0[:, :, ROLE_DIV_MED]
        low_hit = hit0[:, :, ROLE_DIV_LOW]

        has_center = int(np.sum((crit_hit | high_hit | med_hit)[2:6, 2:6])) >= 2
        has_crit = int(np.sum(crit_hit[2:6, 2:6])) >= 2
        has_high = int(np.sum((crit_hit | high_hit)[2:6, 2:6])) >= 2
        has_low = int(np.sum(crit_hit | high_hit | med_hit | low_hit)) >= 2

        # Prior-step central looming unbound from shadow_buf via rho^1 / rho^2
        # Indices in sim1/sim2: 0=DIV_MED, 1=DIV_HIGH, 2=DIV_CRIT, 3=HORIZ_BARRIER
        loom_mask_1 = (hit1[:, :, 0] | hit1[:, :, 1] | hit1[:, :, 2])[2:6, 2:6]
        loom_mask_2 = (hit2[:, :, 0] | hit2[:, :, 1] | hit2[:, :, 2])[2:6, 2:6]
        loom_t1 = int(np.sum(loom_mask_1)) >= 2
        loom_t2 = int(np.sum(loom_mask_2)) >= 2

        # Multi-step barrier persistence & release unbound via rho^0 / rho^1 / rho^2 / rho^3
        # Bridges the genuine 1-frame leaky LIF refractory reset naturally!
        bar0_row_max = int(np.max(np.sum(hit0[3:8, :, ROLE_HORIZ_BARRIER], axis=1)))
        bar1_row_max = int(np.max(np.sum(hit1[3:8, :, 3], axis=1)))
        bar2_row_max = int(np.max(np.sum(hit2[3:8, :, 3], axis=1)))
        bar3_row_max = int(np.max(np.sum(hit3[3:8, :, 0], axis=1)))
        bar_now = bar0_row_max >= self.cfg.barrier_cells_th
        bar_t1 = bar1_row_max >= self.cfg.barrier_cells_th
        bar_t2 = bar2_row_max >= self.cfg.barrier_cells_th
        bar_t3 = bar3_row_max >= self.cfg.barrier_cells_th
        # 2-frame shadow hold bridges genuine leaky LIF refractory reset + 1 dropped frame
        barrier_present = bar_now or bar_t1 or bar_t2
        # Barrier held 3 frames ago, now genuinely cleared for >= 3 consecutive frames while looming persists
        occlusion_release = (not bar_now) and (not bar_t1) and (not bar_t2) and bar_t3 and (has_center or has_low)

        # Sustained central looming that stopped/retreated for >= 2 consecutive frames
        conv_receding = (not has_center) and (not loom_t1) and loom_t2 and (not barrier_present)

        # Bilateral doorway & crossing cues bridge leaky LIF refractory reset via rho^1
        vert_any = hit0[:, :, ROLE_VERT_EDGE] | hit1[:, :, 4]
        left_vert = int(np.sum(vert_any[:, :3]))
        right_vert = int(np.sum(vert_any[:, 5:]))
        bilateral_doorway = min(left_vert, right_vert) >= self.cfg.doorway_sym_th

        cross_any = hit0[:, :, ROLE_LAT_CROSS] | hit1[:, :, 5]
        cross_count = int(np.sum(cross_any))
        lateral_crossing = (
            (not bilateral_doorway)
            and (not has_center)
            and (not barrier_present)
            and (not conv_receding)
            and (self.cfg.cross_cells_th <= cross_count <= self.cfg.cross_cells_max)
        )

        # TTC bin decoded strictly from VFT active_buf matches
        ttc_lt250 = bool(np.any(hit0[:, :, ROLE_TTC_LT_250]))
        ttc_250 = bool(np.any(hit0[:, :, ROLE_TTC_250_500]))
        ttc_500 = bool(np.any(hit0[:, :, ROLE_TTC_500_1000]))
        ttc_1000 = bool(np.any(hit0[:, :, ROLE_TTC_1000_2000]))

        def _conf(role_id: int, sim_arr: np.ndarray = sim0, base_th: int = th) -> int:
            margin = int(np.max(sim_arr[:, :, role_id])) - base_th
            return int(min(3, max(1, 1 + margin // 40)))

        syms: list[int] = []
        if not lateral_crossing:
            if has_crit:
                syms.append(pack_sym(int(SigmaSymbol.DIV_CRITICAL), _conf(ROLE_DIV_CRIT)))
            elif has_high:
                syms.append(pack_sym(int(SigmaSymbol.DIV_HIGH), _conf(ROLE_DIV_HIGH)))
            elif has_center:
                syms.append(pack_sym(int(SigmaSymbol.DIV_MED), _conf(ROLE_DIV_MED)))
            elif has_low:
                syms.append(pack_sym(int(SigmaSymbol.DIV_LOW), _conf(ROLE_DIV_LOW)))

            if has_center:
                best_r = (
                    ROLE_DIV_CRIT if has_crit
                    else (ROLE_DIV_HIGH if has_high else ROLE_DIV_MED)
                )
                syms.append(pack_sym(int(SigmaSymbol.SECTOR_CENTER), _conf(best_r)))

        if occlusion_release:
            ref_sim, ref_idx = (sim2, 3) if bar_t2 else (sim3, 0)
            syms.append(pack_sym(int(SigmaSymbol.OCCLUSION_RELEASE), _conf(ref_idx, ref_sim, sh_th)))

        if conv_receding:
            syms.append(pack_sym(int(SigmaSymbol.CONV_RECEDING), _conf(0, sim2, sh_th)))

        if barrier_present:
            if bar_now:
                syms.append(pack_sym(int(SigmaSymbol.BARRIER_STATIC), _conf(ROLE_HORIZ_BARRIER, sim0, th)))
            elif bar_t1:
                syms.append(pack_sym(int(SigmaSymbol.BARRIER_STATIC), _conf(3, sim1, sh_th)))
            else:
                syms.append(pack_sym(int(SigmaSymbol.BARRIER_STATIC), _conf(3, sim2, sh_th)))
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
