"""Project IRIS-NS (Phase 1A) — Stage 3 Deterministic <=12.25 KB Hardware WFST.

Compiles relational scene-graph grammar rules directly into the exact Charter
v2.2 packed byte layout:
- Edge table : ``E <= 2,048`` packed 6-byte ``wfst_edge_t`` entries (``<= 12,288 B``)
- State index: ``128`` little-endian ``uint16`` offsets (``256 B``)
- Total WFST : ``<= 12,544 B`` (``12.25 KB``)
- Ring buffer: ``128`` packed 8-byte ``iris_scene_token_t`` entries (``1,024 B``)

Inference engine:
- Fixed Viterbi beam width ``K = 4``
- Per-state TTL = ``50 ms``
- Explicit wildcard skip transitions (``in_sym == 0xFF``, penalty ``lambda_drop``)
  so 20% dropped or reordered symbols never stall parsing.

Strict zero-leakage contract: reads ONLY 1-byte packed ``Sigma`` symbols,
timestamp (ms), and Stage 1 ``ttc_est_ms``.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct

from sim.iris_types import (
    IRIS_TOKEN_RING_ENTRIES,
    IRIS_TTC_NONE,
    IRIS_WFST_INDEX_BYTES,
    IRIS_WFST_MAX_EDGES,
    IRIS_WFST_MAX_STATES,
    IRIS_WFST_WILDCARD_SYM,
    SCENE_TOKEN_SIZE,
    WFST_EDGE_SIZE,
    PredicateId,
    SceneToken,
    SigmaSymbol,
    WfstEdge,
    unpack_sym,
)

WFST_TOTAL_BUDGET_BYTES = IRIS_WFST_MAX_EDGES * WFST_EDGE_SIZE + IRIS_WFST_INDEX_BYTES  # 12,544 B
RING_BUFFER_BYTES = IRIS_TOKEN_RING_ENTRIES * SCENE_TOKEN_SIZE  # 1,024 B
assert WFST_TOTAL_BUDGET_BYTES == 12544
assert RING_BUFFER_BYTES == 1024

# Grammar states (Q <= 128)
S_IDLE = 0
S_LOOM_SEEN = 1
S_LOOM_CENTER = 2
S_BARRIER_SEEN = 3
S_BARRIER_SAFE = 4
S_DOORWAY_L = 5
S_DOORWAY_R = 6
S_DOORWAY_SAFE = 7
S_CROSSING = 8
S_LOOM_CONFIRM = 9
S_OCCL_HAZARD = 10
S_OCCL_HOLD = 11
NUM_STATES = 12


@dataclass(frozen=True)
class BeamHyp:
    """Single Viterbi beam hypothesis."""

    state: int
    cost: int          # Accumulated Q0.8 cost (lower is better)
    age_ms: int        # Elapsed ms since state entry (expires at TTL=50 ms)
    pred_id: int       # Pending predicate ID
    urgency: int       # Pending urgency tier (0..15)
    conf: int          # Confidence (0..15)


class TokenRingBuffer:
    """Exact 128-entry (1,024 B) packed byte ring buffer for scene tokens."""

    def __init__(self, capacity: int = IRIS_TOKEN_RING_ENTRIES) -> None:
        self.capacity = capacity
        self._buf = bytearray(capacity * SCENE_TOKEN_SIZE)
        self._head = 0
        self._count = 0

    @property
    def total_bytes(self) -> int:
        return len(self._buf)

    @property
    def count(self) -> int:
        return self._count

    def reset(self) -> None:
        self._buf[:] = b"\x00" * len(self._buf)
        self._head = 0
        self._count = 0

    def push(self, token: SceneToken) -> None:
        raw = token.pack()
        assert len(raw) == SCENE_TOKEN_SIZE
        off = self._head * SCENE_TOKEN_SIZE
        self._buf[off : off + SCENE_TOKEN_SIZE] = raw
        self._head = (self._head + 1) % self.capacity
        self._count = min(self.capacity, self._count + 1)

    def read_all(self) -> list[SceneToken]:
        out: list[SceneToken] = []
        start = (self._head - self._count) % self.capacity
        for i in range(self._count):
            idx = (start + i) % self.capacity
            off = idx * SCENE_TOKEN_SIZE
            out.append(SceneToken.unpack(bytes(self._buf[off : off + SCENE_TOKEN_SIZE])))
        return out


class WfstParser:
    """Deterministic hardware-emulated WFST parser with Viterbi beam K=4."""

    def __init__(
        self,
        beam_width: int = 4,
        state_ttl_ms: int = 50,
        lambda_drop_q8: int = 48,
    ) -> None:
        self.beam_width = beam_width
        self.state_ttl_ms = state_ttl_ms
        self.lambda_drop_q8 = lambda_drop_q8

        # Compile relational grammar into exact packed bytes
        edges = self._compile_relational_rules()
        edges.sort(key=lambda e: (e.src_state, e.in_sym))

        self.num_states = NUM_STATES
        self.num_edges = len(edges)
        if self.num_states > IRIS_WFST_MAX_STATES:
            raise ValueError(f"Too many WFST states: {self.num_states} > {IRIS_WFST_MAX_STATES}")
        if self.num_edges > IRIS_WFST_MAX_EDGES:
            raise ValueError(f"Too many WFST edges: {self.num_edges} > {IRIS_WFST_MAX_EDGES}")

        # Pack 6-byte wfst_edge_t table
        self._edge_table = bytearray()
        for e in edges:
            self._edge_table.extend(e.pack())

        # Pack 256-byte state-offset index (128 * uint16 LE)
        # Entry s gives the starting edge index for src_state == s.
        offsets = [self.num_edges] * IRIS_WFST_MAX_STATES
        for idx, e in enumerate(edges):
            if offsets[e.src_state] == self.num_edges:
                offsets[e.src_state] = idx
        self._state_index = bytearray(struct.pack("<" + "H" * IRIS_WFST_MAX_STATES, *offsets))
        self._offsets = offsets

        assert len(self._edge_table) == self.num_edges * WFST_EDGE_SIZE
        assert len(self._state_index) == IRIS_WFST_INDEX_BYTES
        assert self.total_bytes <= WFST_TOTAL_BUDGET_BYTES

        self.ring = TokenRingBuffer(IRIS_TOKEN_RING_ENTRIES)
        self._beam: list[BeamHyp] = []
        self._last_t_ms: int = 0
        self._track_id: int = 1
        self._syntax_stalls: int = 0
        self._beam_cost_history: list[int] = []
        self.reset()

    @property
    def total_bytes(self) -> int:
        return len(self._edge_table) + len(self._state_index)

    @property
    def ring_buffer_bytes(self) -> int:
        return self.ring.total_bytes

    @property
    def syntax_stalls(self) -> int:
        return self._syntax_stalls

    @property
    def beam_cost_history(self) -> list[int]:
        return self._beam_cost_history

    def reset(self) -> None:
        self.ring.reset()
        self._beam = [BeamHyp(S_IDLE, cost=0, age_ms=0, pred_id=0, urgency=0, conf=12)]
        self._last_t_ms = 0
        self._syntax_stalls = 0
        self._beam_cost_history = []

    def _compile_relational_rules(self) -> list[WfstEdge]:
        """Compile Phase 1A relational rules into packed 6-byte wfst_edge_t rules."""
        edges: list[WfstEdge] = []
        ttl = self.state_ttl_ms
        drop = self.lambda_drop_q8

        def add(
            src: int,
            sym: int,
            dst: int,
            pred: int = int(PredicateId.NONE),
            urg: int = 0,
            cost: int = 8,
            emit: bool = False,
        ) -> None:
            edges.append(
                WfstEdge(
                    src_state=src,
                    in_sym=sym,
                    dst_state=dst,
                    predicate_id=pred,
                    urgency_delta=urg,
                    cost_q8=cost,
                    emit_token=emit,
                    ttl_ms=ttl,
                )
            )

        loom_syms = (
            int(SigmaSymbol.DIV_MED),
            int(SigmaSymbol.DIV_HIGH),
            int(SigmaSymbol.DIV_CRITICAL),
        )
        ttc_syms = (
            int(SigmaSymbol.TTC_LT_250),
            int(SigmaSymbol.TTC_250_500),
            int(SigmaSymbol.TTC_500_1000),
            int(SigmaSymbol.TTC_1000_2000),
        )

        # --- From S_IDLE ---
        for s in loom_syms:
            add(S_IDLE, s, S_LOOM_SEEN, cost=6)
        add(S_IDLE, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SEEN, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=4)
        add(S_IDLE, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SEEN, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=5)
        add(S_IDLE, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_L, cost=4)
        add(S_IDLE, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_R, cost=4)
        add(S_IDLE, int(SigmaSymbol.TRANS_FLOW_LAT), S_CROSSING, pred=int(PredicateId.CROSSING_FAST), urg=2, cost=5, emit=True)
        add(S_IDLE, int(SigmaSymbol.STATIC_BG), S_IDLE, cost=1)

        # --- From S_LOOM_SEEN ---
        add(S_LOOM_SEEN, int(SigmaSymbol.SECTOR_CENTER), S_LOOM_CENTER, pred=int(PredicateId.LOOMING_IN_LANE), urg=10, cost=5)
        for s in loom_syms:
            add(S_LOOM_SEEN, s, S_LOOM_SEEN, cost=4)
        # Veto cues (order-invariant: barrier, bilateral doorway, or retreating divergence)
        add(S_LOOM_SEEN, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_SEEN, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_SEEN, int(SigmaSymbol.CONV_RECEDING), S_IDLE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_LOOM_SEEN, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_L, cost=3)
        add(S_LOOM_SEEN, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_R, cost=3)
        for ts in ttc_syms:
            add(S_LOOM_SEEN, ts, S_LOOM_CENTER, pred=int(PredicateId.LOOMING_IN_LANE), urg=11, cost=6)

        # --- From S_LOOM_CENTER ---
        add(S_LOOM_CENTER, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_CENTER, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_CENTER, int(SigmaSymbol.CONV_RECEDING), S_IDLE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_LOOM_CENTER, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_L, cost=2)
        add(S_LOOM_CENTER, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_R, cost=2)
        for ts in ttc_syms:
            add(S_LOOM_CENTER, ts, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=13, cost=4, emit=True)
        for s in loom_syms:
            add(S_LOOM_CENTER, s, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=12, cost=5, emit=True)

        # --- Barrier-occluded safe state (suppresses looming until TTL expires) ---
        add(S_BARRIER_SEEN, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_BARRIER_SEEN, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        for s in loom_syms:
            add(S_BARRIER_SEEN, s, S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=3, emit=True)
        add(S_BARRIER_SAFE, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_BARRIER_SAFE, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_BARRIER_SAFE, int(SigmaSymbol.SECTOR_CENTER), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=3, emit=True)
        for s in loom_syms:
            add(S_BARRIER_SAFE, s, S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=3, emit=True)

        # --- Bilateral doorway safe state (suppresses looming) ---
        add(S_DOORWAY_L, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_DOORWAY_R, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_DOORWAY_SAFE, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_DOORWAY_SAFE, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)

        # --- From S_LOOM_CONFIRM (confirmed unoccluded hazard persists across occlusion!) ---
        # Transition into S_OCCL_HAZARD (10) <-> S_OCCL_HOLD (11) ping-pong so TTL=50 ms
        # refreshes across 150 ms+ occlusion windows emitting OCCLUDED_HAZARD_RISK
        # (without bouncing back into LOOMING_IN_LANE during occluded frames).
        add(S_LOOM_CONFIRM, int(SigmaSymbol.BARRIER_STATIC), S_OCCL_HAZARD, pred=int(PredicateId.OCCLUDED_HAZARD_RISK), urg=11, cost=2, emit=True)
        add(S_LOOM_CONFIRM, int(SigmaSymbol.OCCLUSION_HOLD), S_OCCL_HAZARD, pred=int(PredicateId.OCCLUDED_HAZARD_RISK), urg=11, cost=2, emit=True)
        add(S_LOOM_CONFIRM, int(SigmaSymbol.CONV_RECEDING), S_OCCL_HAZARD, pred=int(PredicateId.OCCLUDED_HAZARD_RISK), urg=10, cost=3, emit=False)
        add(S_LOOM_CONFIRM, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_L, cost=3)
        add(S_LOOM_CONFIRM, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_R, cost=3)
        for s in loom_syms:
            add(S_LOOM_CONFIRM, s, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=13, cost=3, emit=True)
        for ts in ttc_syms:
            add(S_LOOM_CONFIRM, ts, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=14, cost=3, emit=True)

        # --- S_OCCL_HAZARD (10) <-> S_OCCL_HOLD (11): hazard hidden behind occluder ---
        for st_cur, st_alt in ((S_OCCL_HAZARD, S_OCCL_HOLD), (S_OCCL_HOLD, S_OCCL_HAZARD)):
            add(st_cur, int(SigmaSymbol.BARRIER_STATIC), st_alt, pred=int(PredicateId.OCCLUDED_HAZARD_RISK), urg=11, cost=2, emit=True)
            add(st_cur, int(SigmaSymbol.OCCLUSION_HOLD), st_alt, pred=int(PredicateId.OCCLUDED_HAZARD_RISK), urg=11, cost=2, emit=True)
            add(st_cur, int(SigmaSymbol.STATIC_BG), S_IDLE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
            add(st_cur, int(SigmaSymbol.CONV_RECEDING), S_IDLE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
            for s in loom_syms:
                add(st_cur, s, st_cur, pred=int(PredicateId.OCCLUDED_HAZARD_RISK), urg=11, cost=3, emit=True)

        # --- From S_CROSSING (benign crossing entering occlusion becomes BARRIER_SAFE) ---
        add(S_CROSSING, int(SigmaSymbol.TRANS_FLOW_LAT), S_CROSSING, pred=int(PredicateId.CROSSING_FAST), urg=2, cost=3, emit=True)
        add(S_CROSSING, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_CROSSING, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)

        # --- Explicit wildcard skip transitions (in_sym == 0xFF) on every state ---
        # Guarantees zero syntax stalls under 20% dropped or reordered symbols.
        for st in range(NUM_STATES):
            add(st, IRIS_WFST_WILDCARD_SYM, st, cost=drop, emit=False)

        return edges

    def _edges_for_state(self, state: int) -> list[WfstEdge]:
        start = self._offsets[state]
        out: list[WfstEdge] = []
        idx = start
        while idx < self.num_edges:
            off = idx * WFST_EDGE_SIZE
            edge = WfstEdge.unpack(bytes(self._edge_table[off : off + WFST_EDGE_SIZE]))
            if edge.src_state != state:
                break
            out.append(edge)
            idx += 1
        return out

    def step_frame(
        self,
        sym_bytes: list[int],
        timestamp_ms: int,
        ttc_est_ms: int = IRIS_TTC_NONE,
        track_subject: int | None = None,
        sector_obj: int = (8 << 4) | 0x00,
    ) -> list[SceneToken]:
        """Parse one window's packed 1-byte ``Sigma`` symbol burst.

        Executes the exact per-symbol hardware semantics of ``rtl/wfst_parser.sv``:
        - Advances TTL age and expires non-idle hypotheses with ``age > state_ttl_ms``
        - Expands each surviving beam hypothesis through the packed 6-byte
          ``wfst_edge_t`` table (with wildcard skip ``in_sym == 0xFF`` fallback)
        - Deduplicates by ``dst_state`` keeping lowest cost; prunes to top ``K = 4``
          sorted deterministically by ``(cost, state)``
        - Re-normalizes beam costs after EVERY symbol
        - Emits a packed 8-byte ``iris_scene_token_t`` into the 1 KB ring buffer
          strictly when the winning candidate ``beam[0]`` traversed an edge with
          ``emit_token == True`` (zero Python-only rules or overrides).
        """
        if track_subject is None:
            track_subject = ((self._track_id & 0x0F) << 4) | 0x01

        emitted: list[SceneToken] = []
        ts_u16 = timestamp_ms & 0xFFFF
        ttc_u16 = ttc_est_ms & 0xFFFF
        tr_id = (track_subject >> 4) & 0x0F
        subj_cls = track_subject & 0x0F
        sec_id = (sector_obj >> 4) & 0x0F
        anc_cls = sector_obj & 0x0F

        for sb in sym_bytes:
            sym_id, sym_conf = unpack_sym(sb & 0xFF)
            dt_ms = (ts_u16 - self._last_t_ms) & 0xFFFF
            self._last_t_ms = ts_u16

            # ST_EXPIRE: advance TTL age and expire stale non-idle hypotheses
            surviving: list[BeamHyp] = []
            for h in self._beam:
                new_age = 0 if h.state == S_IDLE else min(127, h.age_ms + dt_ms)
                if h.state == S_IDLE or new_age <= self.state_ttl_ms:
                    surviving.append(
                        BeamHyp(h.state, h.cost, new_age, h.pred_id, h.urgency, h.conf)
                    )
            if not surviving:
                surviving = [BeamHyp(S_IDLE, cost=0, age_ms=0, pred_id=0, urgency=0, conf=12)]

            # Expand each surviving beam hypothesis through packed wfst_edge_t table
            cand_map: dict[int, tuple[BeamHyp, bool]] = {}
            for hyp in surviving:
                edges = self._edges_for_state(hyp.state)
                matched_exact = False
                skip_edge: WfstEdge | None = None

                for edge in edges:
                    if edge.in_sym == IRIS_WFST_WILDCARD_SYM:
                        skip_edge = edge
                    elif edge.in_sym == sym_id:
                        matched_exact = True
                        nc = max(0, min(65535, hyp.cost + edge.cost_q8 - sym_conf))
                        na = 0 if edge.dst_state != hyp.state else hyp.age_ms
                        np_id = edge.predicate_id if edge.predicate_id != 0 else hyp.pred_id
                        nu = edge.urgency_delta if edge.urgency_delta != 0 else hyp.urgency
                        nconf = min(15, 8 + (sym_conf << 1))
                        cand = BeamHyp(
                            state=edge.dst_state,
                            cost=nc,
                            age_ms=na,
                            pred_id=np_id,
                            urgency=nu,
                            conf=nconf,
                        )
                        prev = cand_map.get(cand.state)
                        if prev is None or cand.cost < prev[0].cost:
                            cand_map[cand.state] = (cand, bool(edge.emit_token))

                # ST_APPLY_SKIP: wildcard skip transition (in_sym == 0xFF) iff no exact match
                if (not matched_exact) and (skip_edge is not None):
                    nc = min(65535, hyp.cost + skip_edge.cost_q8)
                    nconf = max(1, hyp.conf - 1)
                    cand = BeamHyp(
                        state=skip_edge.dst_state,
                        cost=nc,
                        age_ms=hyp.age_ms,
                        pred_id=hyp.pred_id,
                        urgency=hyp.urgency,
                        conf=nconf,
                    )
                    prev = cand_map.get(cand.state)
                    if prev is None or cand.cost < prev[0].cost:
                        cand_map[cand.state] = (cand, False)

            if not cand_map:
                # Should never happen thanks to wildcard skip transitions
                self._syntax_stalls += 1
                self._beam = [BeamHyp(S_IDLE, cost=0, age_ms=0, pred_id=0, urgency=0, conf=12)]
                self._beam_cost_history.append(0)
                continue

            # Deterministic hardware tie-break by (cost, state); prune to top K
            ranked = sorted(cand_map.values(), key=lambda pair: (pair[0].cost, pair[0].state))[: self.beam_width]
            min_cost = ranked[0][0].cost
            win_hyp, win_emit = ranked[0]

            # ST_NORM_EMIT: re-normalize beam costs and emit iff cand_emit[0] == 1
            self._beam_cost_history.append(int(min_cost))
            self._beam = [
                BeamHyp(
                    h.state,
                    h.cost - min_cost,
                    h.age_ms,
                    h.pred_id,
                    h.urgency,
                    h.conf,
                )
                for h, _ in ranked
            ]

            if win_emit:
                tok = SceneToken(
                    track_id=tr_id,
                    subject_class=subj_cls,
                    predicate_id=win_hyp.pred_id & 0xFF,
                    sector_id=sec_id,
                    anchor_class=anc_cls,
                    urgency_tier=win_hyp.urgency & 0x0F,
                    wfst_conf=win_hyp.conf & 0x0F,
                    ttc_ms=ttc_u16,
                    timestamp_ms=ts_u16,
                )
                self.ring.push(tok)
                emitted.append(tok)

        return emitted
