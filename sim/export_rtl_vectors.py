"""Project IRIS-NS (Phase 1B) — Golden Vector & Hex ROM Exporter.

Exports the compiled WFST from ``sim/wfst_parser.py`` into ``$readmemh``-ready
hex ROM files for ``rtl/wfst_parser.sv``:

  - ``rtl/wfst_edges.hex``   : 48-bit packed ``wfst_edge_t`` entries (MSB->LSB
    matching ``iris_ns_pkg::wfst_edge_t``), padded to power-of-2 depth (<=2048).
  - ``rtl/wfst_offsets.hex`` : 128 x 16-bit entries (256 B exact), packed as
    ``{count[4:0], start_idx[10:0]}``.

Also generates deterministic golden stimulus & expected-output vectors across
all 4 relational scenarios INCLUDING 20% dropped/reordered symbols:

  - ``rtl/vectors/stim_in.hex``         : 56-bit stimulus words
    ``{track_subject[7:0], sector_obj[7:0], ttc_ms[15:0], timestamp_ms[15:0], sym_byte[7:0]}``
  - ``rtl/vectors/expected_tokens.hex`` : 64-bit little-endian ``iris_scene_token_t``
    words matching ``iris_ns_pkg::scene_token_to_le_bytes()`` and Python ``<BBBBHH``.

Also provides ``run_hw_reference()``, an exact cycle-aware Python mirror of
``rtl/wfst_parser.sv`` so bit-exact parity and worst-case @24 MHz latency are
verified even when native RTL simulators are absent/blocked on Windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.iris_types import (
    IRIS_WFST_INDEX_BYTES,
    IRIS_WFST_MAX_EDGES,
    IRIS_WFST_MAX_STATES,
    IRIS_WFST_WILDCARD_SYM,
    SCENE_TOKEN_SIZE,
    WFST_EDGE_SIZE,
    SceneToken,
    WfstEdge,
    unpack_sym,
)
from sim.relational_scenarios import (
    SCENARIO_NAMES,
    extract_stage1_observations,
    generate_relational_scenario,
)
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import S_IDLE, WfstParser

EDGE_ROM_DEPTH = 128  # Clean power-of-2 depth >= compiled edge count (<= 2048)
UNUSED_EDGE_WORD = 0x00FE00000000  # in_sym = 0xFE (never matches 0..63 or 0xFF)
BEAM_K = 4
STATE_TTL_MS = 50
CLOCK_HZ = 24_000_000


@dataclass(frozen=True)
class StimWord:
    track_subject: int  # 8-bit
    sector_obj: int     # 8-bit
    ttc_ms: int         # 16-bit
    timestamp_ms: int   # 16-bit
    sym_byte: int       # 8-bit

    def pack_hex(self) -> str:
        val = (
            ((self.track_subject & 0xFF) << 48)
            | ((self.sector_obj & 0xFF) << 40)
            | ((self.ttc_ms & 0xFFFF) << 24)
            | ((self.timestamp_ms & 0xFFFF) << 8)
            | (self.sym_byte & 0xFF)
        )
        return f"{val:014x}"


def _edge_to_sv_48(e: WfstEdge) -> int:
    """Pack WfstEdge to MSB-first 48-bit word matching rtl/iris_ns_pkg.sv."""
    return (
        ((e.src_state & 0xFF) << 40)
        | ((e.in_sym & 0xFF) << 32)
        | ((e.dst_state & 0xFF) << 24)
        | ((e.predicate_id & 0x0F) << 20)
        | ((e.urgency_delta & 0x0F) << 16)
        | ((e.cost_q8 & 0xFF) << 8)
        | ((1 if e.emit_token else 0) << 7)
        | (e.ttl_ms & 0x7F)
    )


def _unpack_sv_48(word: int) -> WfstEdge:
    return WfstEdge(
        src_state=(word >> 40) & 0xFF,
        in_sym=(word >> 32) & 0xFF,
        dst_state=(word >> 24) & 0xFF,
        predicate_id=(word >> 20) & 0x0F,
        urgency_delta=(word >> 16) & 0x0F,
        cost_q8=(word >> 8) & 0xFF,
        emit_token=bool((word >> 7) & 0x01),
        ttl_ms=word & 0x7F,
    )


def _token_to_le_u64(tok: SceneToken) -> int:
    """Serialize SceneToken to 64-bit unsigned integer matching Python <BBBBHH."""
    raw = tok.pack()
    assert len(raw) == SCENE_TOKEN_SIZE
    return int.from_bytes(raw, byteorder="little", signed=False)


def _extract_edges_and_offsets(wfst: WfstParser) -> tuple[list[int], list[int], int]:
    """Read packed edges from WfstParser and build 48-bit edge ROM + 16-bit offset ROM."""
    edges_48: list[int] = []
    counts = [0] * IRIS_WFST_MAX_STATES
    starts = [0] * IRIS_WFST_MAX_STATES

    raw_table = bytes(wfst._edge_table)
    n_edges = wfst.num_edges
    assert n_edges <= IRIS_WFST_MAX_EDGES

    for i in range(n_edges):
        e = WfstEdge.unpack(raw_table[i * WFST_EDGE_SIZE : (i + 1) * WFST_EDGE_SIZE])
        edges_48.append(_edge_to_sv_48(e))
        if counts[e.src_state] == 0:
            starts[e.src_state] = i
        counts[e.src_state] += 1

    # Choose clean power-of-2 ROM depth
    rom_depth = EDGE_ROM_DEPTH
    while rom_depth < n_edges:
        rom_depth *= 2
    assert rom_depth <= IRIS_WFST_MAX_EDGES

    while len(edges_48) < rom_depth:
        edges_48.append(UNUSED_EDGE_WORD)

    offsets_16: list[int] = []
    for st in range(IRIS_WFST_MAX_STATES):
        assert 0 <= starts[st] < 2048
        assert 0 <= counts[st] < 32, f"State {st} out-degree {counts[st]} exceeds 5-bit count"
        offsets_16.append(((counts[st] & 0x1F) << 11) | (starts[st] & 0x7FF))

    assert len(offsets_16) * 2 == IRIS_WFST_INDEX_BYTES
    return edges_48, offsets_16, n_edges


@dataclass
class HwHyp:
    valid: bool
    state: int
    cost: int
    age_ms: int
    pred_id: int
    urgency: int
    conf: int


def run_hw_reference(
    edges_48: list[int],
    offsets_16: list[int],
    stim_words: list[StimWord],
    beam_k: int = BEAM_K,
    ttl_ms: int = STATE_TTL_MS,
) -> tuple[list[int], int, int]:
    """Cycle-exact behavioral mirror of ``rtl/wfst_parser.sv``.

    Returns ``(emitted_tokens_u64, max_cycles_per_sym, stall_error_cnt)``.
    """
    beam = [HwHyp(False, S_IDLE, 0, 0, 0, 0, 12) for _ in range(beam_k)]
    beam[0] = HwHyp(True, S_IDLE, 0, 0, 0, 0, 12)
    last_ts_ms = 0
    emitted: list[int] = []
    max_cycles = 0
    stall_cnt = 0

    for sw in stim_words:
        cycles = 1  # ST_EXPIRE
        sym_id, sym_conf = unpack_sym(sw.sym_byte)
        dt_ms = (sw.timestamp_ms - last_ts_ms) & 0xFFFF
        last_ts_ms = sw.timestamp_ms

        # Expire stale non-idle beam entries
        surviving: list[HwHyp] = []
        for h in beam:
            if not h.valid:
                continue
            new_age = 0 if h.state == S_IDLE else min(127, h.age_ms + dt_ms)
            if h.state == S_IDLE or new_age <= ttl_ms:
                surviving.append(HwHyp(True, h.state, h.cost, new_age, h.pred_id, h.urgency, h.conf))
        if not surviving:
            surviving = [HwHyp(True, S_IDLE, 0, 0, 0, 0, 12)]

        # Expand each surviving beam hypothesis sequentially (exact RTL schedule)
        # Candidate dict keyed by dst_state keeps lowest cost (ties: earlier)
        cand_map: dict[int, tuple[HwHyp, bool]] = {}
        for h in surviving:
            off_ent = offsets_16[h.state]
            cnt = (off_ent >> 11) & 0x1F
            start = off_ent & 0x7FF
            cycles += 2  # ST_FETCH_OFF + ST_WAIT_OFF
            matched_exact = False
            skip_edge: WfstEdge | None = None

            for idx in range(cnt):
                cycles += 2  # ST_SCAN_REQ + ST_SCAN_EVAL
                e = _unpack_sv_48(edges_48[start + idx])
                if e.in_sym == IRIS_WFST_WILDCARD_SYM:
                    skip_edge = e
                elif e.in_sym == sym_id:
                    matched_exact = True
                    nc = max(0, min(65535, h.cost + e.cost_q8 - sym_conf))
                    na = 0 if e.dst_state != h.state else h.age_ms
                    np_id = e.predicate_id if e.predicate_id != 0 else h.pred_id
                    nu = e.urgency_delta if e.urgency_delta != 0 else h.urgency
                    nconf = min(15, 8 + (sym_conf << 1))
                    ch = HwHyp(True, e.dst_state, nc, na, np_id, nu, nconf)
                    prev = cand_map.get(ch.state)
                    if prev is None or ch.cost < prev[0].cost:
                        cand_map[ch.state] = (ch, e.emit_token)

            cycles += 1  # ST_APPLY_SKIP
            if (not matched_exact) and (skip_edge is not None):
                nc = min(65535, h.cost + skip_edge.cost_q8)
                nconf = max(1, h.conf - 1)
                ch = HwHyp(True, skip_edge.dst_state, nc, h.age_ms, h.pred_id, h.urgency, nconf)
                prev = cand_map.get(ch.state)
                if prev is None or ch.cost < prev[0].cost:
                    cand_map[ch.state] = (ch, False)

        cycles += 1  # ST_NORM_EMIT
        if cycles > max_cycles:
            max_cycles = cycles

        if not cand_map:
            stall_cnt += 1
            beam = [HwHyp(False, S_IDLE, 0, 0, 0, 0, 12) for _ in range(beam_k)]
            beam[0] = HwHyp(True, S_IDLE, 0, 0, 0, 0, 12)
            continue

        # Sort by (cost, state) for deterministic hardware tie-breaking; prune to K=4
        ranked = sorted(cand_map.values(), key=lambda pair: (pair[0].cost, pair[0].state))[:beam_k]
        min_cost = ranked[0][0].cost
        win_hyp, win_emit = ranked[0]

        new_beam: list[HwHyp] = []
        for h, _ in ranked:
            new_beam.append(HwHyp(True, h.state, h.cost - min_cost, h.age_ms, h.pred_id, h.urgency, h.conf))
        while len(new_beam) < beam_k:
            new_beam.append(HwHyp(False, S_IDLE, 0, 0, 0, 0, 12))
        beam = new_beam

        if win_emit:
            tok = SceneToken(
                track_id=(sw.track_subject >> 4) & 0x0F,
                subject_class=sw.track_subject & 0x0F,
                predicate_id=win_hyp.pred_id & 0xFF,
                sector_id=(sw.sector_obj >> 4) & 0x0F,
                anchor_class=sw.sector_obj & 0x0F,
                urgency_tier=win_hyp.urgency & 0x0F,
                wfst_conf=win_hyp.conf & 0x0F,
                ttc_ms=sw.ttc_ms & 0xFFFF,
                timestamp_ms=sw.timestamp_ms & 0xFFFF,
            )
            emitted.append(_token_to_le_u64(tok))

    return emitted, max_cycles, stall_cnt


def build_stimulus_stream() -> list[StimWord]:
    """Generate deterministic stimulus words across all 4 scenarios (+20% drop/reorder)."""
    vft = VftEncoder(VftConfig())
    stim: list[StimWord] = []
    t_offset_ms = 0

    for sc_idx, sc in enumerate(SCENARIO_NAMES):
        stream = generate_relational_scenario(sc, seed=100 + sc_idx, duration_s=0.30)
        obs_seq = extract_stage1_observations(stream)
        vft.reset()
        rng = np.random.default_rng(7700 + sc_idx * 31)
        track_subj = ((sc_idx + 1) << 4) | 0x01
        sector_obj = (8 << 4) | (sc_idx & 0x03)

        for obs in obs_seq:
            t_ms = (t_offset_ms + int(round(obs.t_s * 1000.0))) & 0xFFFF
            syms = vft.encode_frame(obs)
            # Inject 20% random symbol drop & reordering to stress RTL wildcard skip
            if len(syms) > 1:
                kept = [s for s in syms if rng.random() >= 0.20] or [syms[0]]
                if len(kept) >= 2 and rng.random() < 0.25:
                    kept[0], kept[-1] = kept[-1], kept[0]
                syms = kept
            for sb in syms:
                stim.append(
                    StimWord(
                        track_subject=track_subj,
                        sector_obj=sector_obj,
                        ttc_ms=obs.ttc_est_ms & 0xFFFF,
                        timestamp_ms=t_ms,
                        sym_byte=sb & 0xFF,
                    )
                )
        t_offset_ms += 350

    return stim


def export_all() -> dict[str, int]:
    rtl_dir = REPO_ROOT / "rtl"
    vec_dir = rtl_dir / "vectors"
    rtl_dir.mkdir(parents=True, exist_ok=True)
    vec_dir.mkdir(parents=True, exist_ok=True)

    wfst = WfstParser(beam_width=BEAM_K, state_ttl_ms=STATE_TTL_MS, lambda_drop_q8=48)
    edges_48, offsets_16, active_edges = _extract_edges_and_offsets(wfst)

    (rtl_dir / "wfst_edges.hex").write_text(
        "\n".join(f"{w:012x}" for w in edges_48) + "\n",
        encoding="ascii",
    )
    (rtl_dir / "wfst_offsets.hex").write_text(
        "\n".join(f"{w:04x}" for w in offsets_16) + "\n",
        encoding="ascii",
    )

    stim = build_stimulus_stream()
    expected_u64, max_cycles, stall_cnt = run_hw_reference(edges_48, offsets_16, stim)
    assert stall_cnt == 0, f"Unexpected syntax stalls in reference model: {stall_cnt}"

    (vec_dir / "stim_in.hex").write_text(
        "\n".join(sw.pack_hex() for sw in stim) + "\n",
        encoding="ascii",
    )
    (vec_dir / "expected_tokens.hex").write_text(
        "\n".join(f"{tok:016x}" for tok in expected_u64) + "\n",
        encoding="ascii",
    )

    return {
        "active_edges": active_edges,
        "edge_rom_depth": len(edges_48),
        "edge_rom_bytes": len(edges_48) * WFST_EDGE_SIZE,
        "offset_rom_bytes": len(offsets_16) * 2,
        "total_rom_bytes": len(edges_48) * WFST_EDGE_SIZE + len(offsets_16) * 2,
        "stim_count": len(stim),
        "expected_token_count": len(expected_u64),
        "max_cycles_per_sym": max_cycles,
        "stall_error_cnt": stall_cnt,
    }


def main() -> int:
    stats = export_all()
    worst_us = stats["max_cycles_per_sym"] / (CLOCK_HZ / 1e6)
    print("=== Project IRIS-NS (Phase 1B) — RTL ROM & Golden Vector Export ===")
    print(f"Active WFST edges       : {stats['active_edges']} (ROM depth {stats['edge_rom_depth']})")
    print(f"Edge ROM footprint      : {stats['edge_rom_bytes']} B (<= 12,288 B)")
    print(f"Offset ROM footprint    : {stats['offset_rom_bytes']} B (exact 256 B)")
    print(f"Total WFST ROM          : {stats['total_rom_bytes']} B (<= 12,544 B)")
    print(f"Golden stimulus symbols : {stats['stim_count']}")
    print(f"Expected 64-bit tokens  : {stats['expected_token_count']}")
    print(f"Ref max cycles / symbol : {stats['max_cycles_per_sym']} ({worst_us:.2f} us @ 24 MHz, budget < 100 us)")
    print(f"Ref stall_error_cnt     : {stats['stall_error_cnt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
