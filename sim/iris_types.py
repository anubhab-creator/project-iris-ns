"""Project IRIS-NS (Charter v2.2) — Bit-exact Python shared data contracts.

Matches ``include/iris_ns_types.h`` and ``rtl/iris_ns_pkg.sv`` byte-for-byte
using little-endian ``struct`` pack/unpack definitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import struct

# ---------------------------------------------------------------------------
# Architectural Parameters & Memory Budgets (Charter v2.2)
# ---------------------------------------------------------------------------
IRIS_SENSOR_W = 320
IRIS_SENSOR_H = 320
IRIS_GRID_W = 16
IRIS_GRID_H = 16

IRIS_SIGMA_SIZE = 64
IRIS_WFST_MAX_STATES = 128
IRIS_WFST_MAX_EDGES = 2048      # 2048 * 6 B = 12,288 B (12 KB)
IRIS_WFST_INDEX_BYTES = 256     # 128 states * 2 B offset index
IRIS_WFST_WILDCARD_SYM = 0xFF

IRIS_TOKEN_RING_ENTRIES = 128   # 128 * 8 B = 1,024 B (1 KB)
IRIS_TTC_NONE = 0xFFFF
IRIS_TTC_MIN_MS = 50
IRIS_TTC_MAX_MS = 5000

WFST_EDGE_STRUCT = struct.Struct("<BBBBBB")     # Exact 6 bytes packed
SCENE_TOKEN_STRUCT = struct.Struct("<BBBBHH")   # Exact 8 bytes packed (LE)

WFST_EDGE_SIZE = WFST_EDGE_STRUCT.size
SCENE_TOKEN_SIZE = SCENE_TOKEN_STRUCT.size

assert WFST_EDGE_SIZE == 6, f"Expected wfst_edge_t size 6, got {WFST_EDGE_SIZE}"
assert SCENE_TOKEN_SIZE == 8, f"Expected iris_scene_token_t size 8, got {SCENE_TOKEN_SIZE}"


# ---------------------------------------------------------------------------
# Terminal Alphabet (Sigma): 64 discrete symbols (6-bit ID + 2-bit conf)
# ---------------------------------------------------------------------------
class SigmaSymbol(IntEnum):
    EPSILON = 0
    STATIC_BG = 1
    ROT_FLOW_COMP = 2
    TRANS_FLOW_LAT = 3
    DIV_LOW = 4
    DIV_MED = 5
    DIV_HIGH = 6
    DIV_CRITICAL = 7
    CONV_RECEDING = 8
    EDGE_VERT_LEFT = 9
    EDGE_VERT_RIGHT = 10
    EDGE_HORIZ_TOP = 11
    EDGE_HORIZ_BOT = 12
    CORNER_CLUSTER = 13
    BLOB_SMALL = 14
    BLOB_MED = 15
    BLOB_LARGE = 16
    OCCLUSION_ONSET = 17
    OCCLUSION_HOLD = 18
    OCCLUSION_RELEASE = 19
    GROUND_PLANE = 20
    OVERHEAD_STRUCT = 21
    LANE_BOUNDARY_L = 22
    LANE_BOUNDARY_R = 23
    BARRIER_STATIC = 24
    BARRIER_DYNAMIC = 25
    IMU_TURN_LEFT = 26
    IMU_TURN_RIGHT = 27
    IMU_PITCH_UP = 28
    IMU_PITCH_DOWN = 29
    IMU_BOB_STEP = 30
    IMU_HIGH_RATE = 31
    TTC_GT_2000 = 32
    TTC_1000_2000 = 33
    TTC_500_1000 = 34
    TTC_250_500 = 35
    TTC_LT_250 = 36
    SECTOR_CENTER = 37
    SECTOR_NEAR_L = 38
    SECTOR_NEAR_R = 39
    SECTOR_FAR_L = 40
    SECTOR_FAR_R = 41
    SPIKE_BURST = 42
    SPIKE_DROPOUT = 43
    CLUTTER_TEXTURE = 44
    PERIODIC_FLICKER = 45
    TRACK_BIRTH = 46
    TRACK_PERSIST = 47
    TRACK_LOST = 48
    RSVD_49 = 49
    RSVD_50 = 50
    RSVD_51 = 51
    RSVD_52 = 52
    RSVD_53 = 53
    RSVD_54 = 54
    RSVD_55 = 55
    RSVD_56 = 56
    RSVD_57 = 57
    RSVD_58 = 58
    RSVD_59 = 59
    RSVD_60 = 60
    RSVD_61 = 61
    RSVD_62 = 62
    RSVD_63 = 63


class PredicateId(IntEnum):
    NONE = 0
    BENIGN_EXPANSION = 1
    LOOMING_IN_LANE = 2
    LOOMING_LATERAL = 3
    OCCLUDED_BARRIER_SAFE = 4
    OCCLUDED_HAZARD_RISK = 5
    EGO_TURN_CLUTTER = 6
    CROSSING_FAST = 7
    STATIC_OBSTACLE = 8
    TRACK_DROPPED = 9


def pack_sym(symbol_id: int, conf: int) -> int:
    """Pack a 6-bit symbol ID and 2-bit confidence into 1 byte."""
    if not (0 <= symbol_id < IRIS_SIGMA_SIZE):
        raise ValueError(f"symbol_id must be in 0..63, got {symbol_id}")
    if not (0 <= conf <= 3):
        raise ValueError(f"conf must be in 0..3, got {conf}")
    return ((symbol_id & 0x3F) << 2) | (conf & 0x03)


def unpack_sym(sym_byte: int) -> tuple[int, int]:
    """Unpack a 1-byte terminal symbol into (symbol_id, conf)."""
    if not (0 <= sym_byte <= 0xFF):
        raise ValueError(f"sym_byte must be in 0..255, got {sym_byte}")
    return ((sym_byte >> 2) & 0x3F, sym_byte & 0x03)


# ---------------------------------------------------------------------------
# wfst_edge_t (exact 6 bytes packed)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WfstEdge:
    src_state: int      # 0..127
    in_sym: int         # 0..63; 0xFF = wildcard skip transition
    dst_state: int      # 0..127
    predicate_id: int   # 0..15 (upper nibble of out_pred_urg)
    urgency_delta: int  # 0..15 (lower nibble of out_pred_urg)
    cost_q8: int        # 0..255 (Q0.8 transition / drop penalty)
    emit_token: bool    # bit 7 of flags_ttl
    ttl_ms: int         # 0..127 (bits 6..0 of flags_ttl)

    def __post_init__(self) -> None:
        if not (0 <= self.src_state < IRIS_WFST_MAX_STATES):
            raise ValueError(f"src_state out of range 0..127: {self.src_state}")
        if not (0 <= self.in_sym < IRIS_SIGMA_SIZE or self.in_sym == IRIS_WFST_WILDCARD_SYM):
            raise ValueError(f"in_sym must be 0..63 or 0xFF: {self.in_sym}")
        if not (0 <= self.dst_state < IRIS_WFST_MAX_STATES):
            raise ValueError(f"dst_state out of range 0..127: {self.dst_state}")
        if not (0 <= self.predicate_id <= 0x0F):
            raise ValueError(f"predicate_id out of range 0..15: {self.predicate_id}")
        if not (0 <= self.urgency_delta <= 0x0F):
            raise ValueError(f"urgency_delta out of range 0..15: {self.urgency_delta}")
        if not (0 <= self.cost_q8 <= 0xFF):
            raise ValueError(f"cost_q8 out of range 0..255: {self.cost_q8}")
        if not (0 <= self.ttl_ms <= 0x7F):
            raise ValueError(f"ttl_ms out of range 0..127: {self.ttl_ms}")

    @property
    def out_pred_urg(self) -> int:
        return ((self.predicate_id & 0x0F) << 4) | (self.urgency_delta & 0x0F)

    @property
    def flags_ttl(self) -> int:
        return ((1 if self.emit_token else 0) << 7) | (self.ttl_ms & 0x7F)

    def pack(self) -> bytes:
        return WFST_EDGE_STRUCT.pack(
            self.src_state,
            self.in_sym,
            self.dst_state,
            self.out_pred_urg,
            self.cost_q8,
            self.flags_ttl,
        )

    @classmethod
    def unpack(cls, data: bytes) -> WfstEdge:
        if len(data) != WFST_EDGE_SIZE:
            raise ValueError(f"Expected {WFST_EDGE_SIZE} bytes, got {len(data)}")
        src_state, in_sym, dst_state, out_pred_urg, cost_q8, flags_ttl = (
            WFST_EDGE_STRUCT.unpack(data)
        )
        return cls(
            src_state=src_state,
            in_sym=in_sym,
            dst_state=dst_state,
            predicate_id=(out_pred_urg >> 4) & 0x0F,
            urgency_delta=out_pred_urg & 0x0F,
            cost_q8=cost_q8,
            emit_token=bool((flags_ttl >> 7) & 0x01),
            ttl_ms=flags_ttl & 0x7F,
        )


# ---------------------------------------------------------------------------
# iris_scene_token_t (exact 8 bytes packed, 64-bit aligned)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SceneToken:
    track_id: int       # 0..15 (upper nibble of track_subject)
    subject_class: int  # 0..15 (lower nibble of track_subject)
    predicate_id: int   # 0..255 (PredicateId)
    sector_id: int      # 0..15 (upper nibble of sector_obj)
    anchor_class: int   # 0..15 (lower nibble of sector_obj)
    urgency_tier: int   # 0..15 (upper nibble of urgency_conf)
    wfst_conf: int      # 0..15 (lower nibble of urgency_conf)
    ttc_ms: int         # 0..65535 (0xFFFF = non-colliding)
    timestamp_ms: int   # 0..65535 (rolling 16-bit local ms)

    def __post_init__(self) -> None:
        for name, val in (
            ("track_id", self.track_id),
            ("subject_class", self.subject_class),
            ("sector_id", self.sector_id),
            ("anchor_class", self.anchor_class),
            ("urgency_tier", self.urgency_tier),
            ("wfst_conf", self.wfst_conf),
        ):
            if not (0 <= val <= 0x0F):
                raise ValueError(f"{name} out of range 0..15: {val}")
        if not (0 <= self.predicate_id <= 0xFF):
            raise ValueError(f"predicate_id out of range 0..255: {self.predicate_id}")
        if not (0 <= self.ttc_ms <= 0xFFFF):
            raise ValueError(f"ttc_ms out of range 0..65535: {self.ttc_ms}")
        if not (0 <= self.timestamp_ms <= 0xFFFF):
            raise ValueError(f"timestamp_ms out of range 0..65535: {self.timestamp_ms}")

    @property
    def track_subject(self) -> int:
        return ((self.track_id & 0x0F) << 4) | (self.subject_class & 0x0F)

    @property
    def sector_obj(self) -> int:
        return ((self.sector_id & 0x0F) << 4) | (self.anchor_class & 0x0F)

    @property
    def urgency_conf(self) -> int:
        return ((self.urgency_tier & 0x0F) << 4) | (self.wfst_conf & 0x0F)

    def pack(self) -> bytes:
        return SCENE_TOKEN_STRUCT.pack(
            self.track_subject,
            self.predicate_id,
            self.sector_obj,
            self.urgency_conf,
            self.ttc_ms,
            self.timestamp_ms,
        )

    @classmethod
    def unpack(cls, data: bytes) -> SceneToken:
        if len(data) != SCENE_TOKEN_SIZE:
            raise ValueError(f"Expected {SCENE_TOKEN_SIZE} bytes, got {len(data)}")
        track_subject, predicate_id, sector_obj, urgency_conf, ttc_ms, timestamp_ms = (
            SCENE_TOKEN_STRUCT.unpack(data)
        )
        return cls(
            track_id=(track_subject >> 4) & 0x0F,
            subject_class=track_subject & 0x0F,
            predicate_id=predicate_id,
            sector_id=(sector_obj >> 4) & 0x0F,
            anchor_class=sector_obj & 0x0F,
            urgency_tier=(urgency_conf >> 4) & 0x0F,
            wfst_conf=urgency_conf & 0x0F,
            ttc_ms=ttc_ms,
            timestamp_ms=timestamp_ms,
        )
