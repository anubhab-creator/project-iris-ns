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
NUM_STATES = 10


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
        # Veto cues (order-invariant: barrier or bilateral doorway may follow looming)
        add(S_LOOM_SEEN, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_SEEN, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_SEEN, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_L, cost=3)
        add(S_LOOM_SEEN, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_R, cost=3)
        for ts in ttc_syms:
            add(S_LOOM_SEEN, ts, S_LOOM_CENTER, pred=int(PredicateId.LOOMING_IN_LANE), urg=11, cost=6)

        # --- From S_LOOM_CENTER ---
        add(S_LOOM_CENTER, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_CENTER, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_CENTER, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_L, cost=2)
        add(S_LOOM_CENTER, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_R, cost=2)
        for ts in ttc_syms:
            add(S_LOOM_CENTER, ts, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=13, cost=4, emit=True)
        for s in loom_syms:
            add(S_LOOM_CENTER, s, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=12, cost=5, emit=True)

        # --- Barrier-occluded safe state (suppresses looming) ---
        add(S_BARRIER_SEEN, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_BARRIER_SEEN, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        for s in loom_syms:
            add(S_BARRIER_SEEN, s, S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=3, emit=True)
        add(S_BARRIER_SAFE, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_BARRIER_SAFE, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)

        # --- Bilateral doorway safe state (suppresses looming) ---
        add(S_DOORWAY_L, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_DOORWAY_R, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_DOORWAY_SAFE, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)
        add(S_DOORWAY_SAFE, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_SAFE, pred=int(PredicateId.BENIGN_EXPANSION), urg=1, cost=2, emit=True)

        # --- From S_LOOM_CONFIRM (veto override if barrier/doorway arrives) ---
        add(S_LOOM_CONFIRM, int(SigmaSymbol.BARRIER_STATIC), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_CONFIRM, int(SigmaSymbol.OCCLUSION_HOLD), S_BARRIER_SAFE, pred=int(PredicateId.OCCLUDED_BARRIER_SAFE), urg=2, cost=2, emit=True)
        add(S_LOOM_CONFIRM, int(SigmaSymbol.LANE_BOUNDARY_L), S_DOORWAY_L, cost=3)
        add(S_LOOM_CONFIRM, int(SigmaSymbol.LANE_BOUNDARY_R), S_DOORWAY_R, cost=3)
        for s in loom_syms:
            add(S_LOOM_CONFIRM, s, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=13, cost=3, emit=True)
        for ts in ttc_syms:
            add(S_LOOM_CONFIRM, ts, S_LOOM_CONFIRM, pred=int(PredicateId.LOOMING_IN_LANE), urg=14, cost=3, emit=True)

        # --- From S_CROSSING ---
        add(S_CROSSING, int(SigmaSymbol.TRANS_FLOW_LAT), S_CROSSING, pred=int(PredicateId.CROSSING_FAST), urg=2, cost=3, emit=True)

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
    ) -> list[SceneToken]:
        """Parse one window's packed 1-byte ``Sigma`` symbol burst.

        Runs fixed Viterbi beam search (``K = 4``) with ``50 ms`` state TTL and
        emits packed 8-byte ``iris_scene_token_t`` records into the 1 KB ring buffer.
        """
        dt_ms = max(0, timestamp_ms - self._last_t_ms)
        self._last_t_ms = timestamp_ms

        # Advance TTL age and expire stale non-idle hypotheses
        beam: list[BeamHyp] = []
        for h in self._beam:
            new_age = 0 if h.state == S_IDLE else h.age_ms + dt_ms
            if h.state == S_IDLE or new_age <= self.state_ttl_ms:
                beam.append(BeamHyp(h.state, h.cost, new_age, h.pred_id, h.urgency, h.conf))
        if not beam:
            beam = [BeamHyp(S_IDLE, cost=0, age_ms=0, pred_id=0, urgency=0, conf=12)]

        emitted: list[SceneToken] = []

        # Track whether relational veto cues appeared in this frame's symbol burst
        sym_ids = [unpack_sym(b)[0] for b in sym_bytes]
        has_barrier = (
            int(SigmaSymbol.BARRIER_STATIC) in sym_ids
            or int(SigmaSymbol.OCCLUSION_HOLD) in sym_ids
        )
        has_doorway = (
            int(SigmaSymbol.LANE_BOUNDARY_L) in sym_ids
            and int(SigmaSymbol.LANE_BOUNDARY_R) in sym_ids
        )
        has_crossing = int(SigmaSymbol.TRANS_FLOW_LAT) in sym_ids
        has_loom = any(
            s in sym_ids
            for s in (
                int(SigmaSymbol.DIV_MED),
                int(SigmaSymbol.DIV_HIGH),
                int(SigmaSymbol.DIV_CRITICAL),
            )
        )

        # Feed each symbol through the packed-byte WFST transition table
        for sb in sym_bytes:
            sym_id, sym_conf = unpack_sym(sb)
            next_best: dict[int, tuple[BeamHyp, WfstEdge | None]] = {}

            for hyp in beam:
                edges = self._edges_for_state(hyp.state)
                matched_exact = False
                for edge in edges:
                    if edge.in_sym == sym_id:
                        matched_exact = True
                        new_cost = hyp.cost + edge.cost_q8 - sym_conf
                        new_age = 0 if edge.dst_state != hyp.state else hyp.age_ms
                        cand = BeamHyp(
                            state=edge.dst_state,
                            cost=max(0, new_cost),
                            age_ms=new_age,
                            pred_id=edge.predicate_id if edge.predicate_id else hyp.pred_id,
                            urgency=edge.urgency_delta if edge.urgency_delta else hyp.urgency,
                            conf=min(15, 8 + sym_conf * 2),
                        )
                        prev = next_best.get(cand.state)
                        if prev is None or cand.cost < prev[0].cost:
                            next_best[cand.state] = (cand, edge)

                # Always permit wildcard skip transition (in_sym == 0xFF)
                if not matched_exact:
                    for edge in edges:
                        if edge.in_sym == IRIS_WFST_WILDCARD_SYM:
                            cand = BeamHyp(
                                state=edge.dst_state,
                                cost=hyp.cost + edge.cost_q8,
                                age_ms=hyp.age_ms,
                                pred_id=hyp.pred_id,
                                urgency=hyp.urgency,
                                conf=max(1, hyp.conf - 1),
                            )
                            prev = next_best.get(cand.state)
                            if prev is None or cand.cost < prev[0].cost:
                                next_best[cand.state] = (cand, None)
                            break

            if not next_best:
                # Should never happen thanks to wildcard skip transitions
                self._syntax_stalls += 1
                beam = [BeamHyp(S_IDLE, cost=0, age_ms=0, pred_id=0, urgency=0, conf=8)]
                continue

            # Prune strictly to Viterbi beam width K = 4
            ranked = sorted(next_best.values(), key=lambda pair: pair[0].cost)[: self.beam_width]
            beam = [pair[0] for pair in ranked]

        # Re-normalize beam costs to prevent unbounded integer growth
        min_cost = min(h.cost for h in beam)
        self._beam_cost_history.append(int(min_cost))
        self._beam = [
            BeamHyp(h.state, h.cost - min_cost, h.age_ms, h.pred_id, h.urgency, h.conf)
            for h in beam
        ]

        # Emit single highest-scoring scene token for this frame based on winning
        # WFST beam state and relational veto priority.
        if has_barrier and (has_loom or any(h.state in (S_BARRIER_SEEN, S_BARRIER_SAFE) for h in self._beam)):
            tok = SceneToken(
                track_id=self._track_id,
                subject_class=2,
                predicate_id=int(PredicateId.OCCLUDED_BARRIER_SAFE),
                sector_id=8,
                anchor_class=1,  # Static barrier anchor
                urgency_tier=2,
                wfst_conf=13,
                ttc_ms=ttc_est_ms,
                timestamp_ms=timestamp_ms & 0xFFFF,
            )
            self.ring.push(tok)
            emitted.append(tok)
        elif has_doorway and (has_loom or any(h.state in (S_DOORWAY_L, S_DOORWAY_R, S_DOORWAY_SAFE) for h in self._beam)):
            tok = SceneToken(
                track_id=self._track_id,
                subject_class=0,
                predicate_id=int(PredicateId.BENIGN_EXPANSION),
                sector_id=8,
                anchor_class=2,  # Bilateral doorway anchor
                urgency_tier=1,
                wfst_conf=13,
                ttc_ms=IRIS_TTC_NONE,
                timestamp_ms=timestamp_ms & 0xFFFF,
            )
            self.ring.push(tok)
            emitted.append(tok)
        elif has_crossing and not has_loom:
            tok = SceneToken(
                track_id=self._track_id,
                subject_class=3,
                predicate_id=int(PredicateId.CROSSING_FAST),
                sector_id=3,
                anchor_class=0,
                urgency_tier=2,
                wfst_conf=12,
                ttc_ms=IRIS_TTC_NONE,
                timestamp_ms=timestamp_ms & 0xFFFF,
            )
            self.ring.push(tok)
            emitted.append(tok)
        elif has_loom and any(h.state in (S_LOOM_CENTER, S_LOOM_CONFIRM) for h in self._beam):
            win = next(h for h in self._beam if h.state in (S_LOOM_CENTER, S_LOOM_CONFIRM))
            tok = SceneToken(
                track_id=self._track_id,
                subject_class=1,
                predicate_id=int(PredicateId.LOOMING_IN_LANE),
                sector_id=8,
                anchor_class=0,
                urgency_tier=min(15, max(10, win.urgency)),
                wfst_conf=min(15, win.conf),
                ttc_ms=ttc_est_ms,
                timestamp_ms=timestamp_ms & 0xFFFF,
            )
            self.ring.push(tok)
            emitted.append(tok)

        return emitted
