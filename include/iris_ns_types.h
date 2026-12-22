/**
 * @file iris_ns_types.h
 * @brief Project IRIS-NS (Charter v2.2) — Bit-exact shared C99 data contracts.
 *
 * Byte-order convention: Little-endian for multi-byte integers (ttc_ms,
 * timestamp_ms) to match Python struct format "<BBBBHH" and standard RTL
 * host interfaces (RISC-V / ARM / x86).
 */

#ifndef IRIS_NS_TYPES_H
#define IRIS_NS_TYPES_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------- */
/* Architectural Parameters & Memory Budgets (Charter v2.2)                   */
/* -------------------------------------------------------------------------- */
#define IRIS_SENSOR_W            320U
#define IRIS_SENSOR_H            320U
#define IRIS_GRID_W              16U
#define IRIS_GRID_H              16U

#define IRIS_SIGMA_SIZE          64U     /* 6-bit terminal symbol alphabet   */
#define IRIS_WFST_MAX_STATES     128U    /* src_state / dst_state in 0..127  */
#define IRIS_WFST_MAX_EDGES      2048U   /* 2048 * 6 B = 12,288 B (12 KB)    */
#define IRIS_WFST_INDEX_BYTES    256U    /* 128 states * 2 B offset index    */
#define IRIS_WFST_WILDCARD_SYM   0xFFU   /* Wildcard skip transition         */

#define IRIS_TOKEN_RING_ENTRIES  128U    /* 128 * 8 B = 1,024 B (1 KB)       */
#define IRIS_TTC_NONE            0xFFFFU /* Non-colliding / invalid TTC      */
#define IRIS_TTC_MIN_MS          50U
#define IRIS_TTC_MAX_MS          5000U

/* -------------------------------------------------------------------------- */
/* Terminal Alphabet (Sigma): 6-bit symbol_id + 2-bit confidence in 1 byte    */
/*   sym_byte = (symbol_id << 2) | (conf & 0x03)                              */
/* -------------------------------------------------------------------------- */
typedef enum {
    IRIS_SYM_EPSILON              = 0,
    IRIS_SYM_STATIC_BG            = 1,
    IRIS_SYM_ROT_FLOW_COMP        = 2,
    IRIS_SYM_TRANS_FLOW_LAT       = 3,
    IRIS_SYM_DIV_LOW              = 4,
    IRIS_SYM_DIV_MED              = 5,
    IRIS_SYM_DIV_HIGH             = 6,
    IRIS_SYM_DIV_CRITICAL         = 7,
    IRIS_SYM_CONV_RECEDING        = 8,
    IRIS_SYM_EDGE_VERT_LEFT       = 9,
    IRIS_SYM_EDGE_VERT_RIGHT      = 10,
    IRIS_SYM_EDGE_HORIZ_TOP       = 11,
    IRIS_SYM_EDGE_HORIZ_BOT       = 12,
    IRIS_SYM_CORNER_CLUSTER       = 13,
    IRIS_SYM_BLOB_SMALL           = 14,
    IRIS_SYM_BLOB_MED             = 15,
    IRIS_SYM_BLOB_LARGE           = 16,
    IRIS_SYM_OCCLUSION_ONSET      = 17,
    IRIS_SYM_OCCLUSION_HOLD       = 18,
    IRIS_SYM_OCCLUSION_RELEASE    = 19,
    IRIS_SYM_GROUND_PLANE         = 20,
    IRIS_SYM_OVERHEAD_STRUCT      = 21,
    IRIS_SYM_LANE_BOUNDARY_L      = 22,
    IRIS_SYM_LANE_BOUNDARY_R      = 23,
    IRIS_SYM_BARRIER_STATIC       = 24,
    IRIS_SYM_BARRIER_DYNAMIC      = 25,
    IRIS_SYM_IMU_TURN_LEFT        = 26,
    IRIS_SYM_IMU_TURN_RIGHT       = 27,
    IRIS_SYM_IMU_PITCH_UP         = 28,
    IRIS_SYM_IMU_PITCH_DOWN       = 29,
    IRIS_SYM_IMU_BOB_STEP         = 30,
    IRIS_SYM_IMU_HIGH_RATE        = 31,
    IRIS_SYM_TTC_GT_2000          = 32,
    IRIS_SYM_TTC_1000_2000        = 33,
    IRIS_SYM_TTC_500_1000         = 34,
    IRIS_SYM_TTC_250_500          = 35,
    IRIS_SYM_TTC_LT_250           = 36,
    IRIS_SYM_SECTOR_CENTER        = 37,
    IRIS_SYM_SECTOR_NEAR_L        = 38,
    IRIS_SYM_SECTOR_NEAR_R        = 39,
    IRIS_SYM_SECTOR_FAR_L         = 40,
    IRIS_SYM_SECTOR_FAR_R         = 41,
    IRIS_SYM_SPIKE_BURST          = 42,
    IRIS_SYM_SPIKE_DROPOUT        = 43,
    IRIS_SYM_CLUTTER_TEXTURE      = 44,
    IRIS_SYM_PERIODIC_FLICKER     = 45,
    IRIS_SYM_TRACK_BIRTH          = 46,
    IRIS_SYM_TRACK_PERSIST        = 47,
    IRIS_SYM_TRACK_LOST           = 48,
    IRIS_SYM_RSVD_49              = 49,
    IRIS_SYM_RSVD_50              = 50,
    IRIS_SYM_RSVD_51              = 51,
    IRIS_SYM_RSVD_52              = 52,
    IRIS_SYM_RSVD_53              = 53,
    IRIS_SYM_RSVD_54              = 54,
    IRIS_SYM_RSVD_55              = 55,
    IRIS_SYM_RSVD_56              = 56,
    IRIS_SYM_RSVD_57              = 57,
    IRIS_SYM_RSVD_58              = 58,
    IRIS_SYM_RSVD_59              = 59,
    IRIS_SYM_RSVD_60              = 60,
    IRIS_SYM_RSVD_61              = 61,
    IRIS_SYM_RSVD_62              = 62,
    IRIS_SYM_RSVD_63              = 63
} iris_sigma_sym_t;

static inline uint8_t iris_pack_sym(uint8_t symbol_id, uint8_t conf) {
    return (uint8_t)(((symbol_id & 0x3FU) << 2) | (conf & 0x03U));
}

static inline uint8_t iris_sym_id(uint8_t sym_byte) {
    return (uint8_t)((sym_byte >> 2) & 0x3FU);
}

static inline uint8_t iris_sym_conf(uint8_t sym_byte) {
    return (uint8_t)(sym_byte & 0x03U);
}

/* -------------------------------------------------------------------------- */
/* Scene Predicate IDs (shared by wfst_edge_t out_pred_urg & scene tokens)    */
/* -------------------------------------------------------------------------- */
typedef enum {
    IRIS_PRED_NONE                  = 0,
    IRIS_PRED_BENIGN_EXPANSION      = 1,
    IRIS_PRED_LOOMING_IN_LANE       = 2,
    IRIS_PRED_LOOMING_LATERAL       = 3,
    IRIS_PRED_OCCLUDED_BARRIER_SAFE = 4,
    IRIS_PRED_OCCLUDED_HAZARD_RISK  = 5,
    IRIS_PRED_EGO_TURN_CLUTTER      = 6,
    IRIS_PRED_CROSSING_FAST         = 7,
    IRIS_PRED_STATIC_OBSTACLE       = 8,
    IRIS_PRED_TRACK_DROPPED         = 9
} iris_predicate_id_t;

/* -------------------------------------------------------------------------- */
/* Packed Structs (Charter v2.2)                                              */
/* -------------------------------------------------------------------------- */
#if defined(_MSC_VER)
#pragma pack(push, 1)
#define IRIS_PACKED
#else
#define IRIS_PACKED __attribute__((packed))
#endif

/**
 * @brief WFST transition edge (exact 6 bytes packed).
 *
 * Total transition table budget: 2,048 edges * 6 B = 12 KB
 * Plus 128-state 16-bit offset index = 256 B => 12.25 KB total.
 */
typedef struct IRIS_PACKED {
    uint8_t src_state;     /* 0..127                                        */
    uint8_t in_sym;        /* 0..63; 0xFF = wildcard skip transition        */
    uint8_t dst_state;     /* 0..127                                        */
    uint8_t out_pred_urg;  /* [7:4] predicate_id, [3:0] urgency delta       */
    uint8_t cost_q8;       /* Q0.8 transition / drop penalty (lambda_drop)  */
    uint8_t flags_ttl;     /* [7] emit_token, [6:0] state TTL in ms         */
} wfst_edge_t;

/**
 * @brief Emitted scene-graph token (exact 8 bytes, 64-bit aligned).
 *
 * Ring buffer budget: 128 entries * 8 B = 1 KB.
 */
typedef struct IRIS_PACKED {
    uint8_t  track_subject; /* [7:4] track_id 0..15, [3:0] subject_class    */
    uint8_t  predicate_id;  /* e.g. IRIS_PRED_LOOMING_IN_LANE               */
    uint8_t  sector_obj;    /* [7:4] azimuth sector 0..15, [3:0] anchor cls */
    uint8_t  urgency_conf;  /* [7:4] urgency tier 0..15, [3:0] WFST conf    */
    uint16_t ttc_ms;        /* Quantized TTC in ms; 0xFFFF = non-colliding  */
    uint16_t timestamp_ms;  /* Rolling 16-bit local timestamp in ms         */
} iris_scene_token_t;

#if defined(_MSC_VER)
#pragma pack(pop)
#endif

/* -------------------------------------------------------------------------- */
/* Compile-Time Bit-Exact Size & Offset Assertions                            */
/* -------------------------------------------------------------------------- */
#if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
_Static_assert(sizeof(wfst_edge_t) == 6,
               "wfst_edge_t must be exactly 6 bytes packed");
_Static_assert(offsetof(wfst_edge_t, src_state) == 0, "src_state offset");
_Static_assert(offsetof(wfst_edge_t, in_sym) == 1, "in_sym offset");
_Static_assert(offsetof(wfst_edge_t, dst_state) == 2, "dst_state offset");
_Static_assert(offsetof(wfst_edge_t, out_pred_urg) == 3, "out_pred_urg offset");
_Static_assert(offsetof(wfst_edge_t, cost_q8) == 4, "cost_q8 offset");
_Static_assert(offsetof(wfst_edge_t, flags_ttl) == 5, "flags_ttl offset");

_Static_assert(sizeof(iris_scene_token_t) == 8,
               "iris_scene_token_t must be exactly 8 bytes packed");
_Static_assert(offsetof(iris_scene_token_t, track_subject) == 0, "track_subject offset");
_Static_assert(offsetof(iris_scene_token_t, predicate_id) == 1, "predicate_id offset");
_Static_assert(offsetof(iris_scene_token_t, sector_obj) == 2, "sector_obj offset");
_Static_assert(offsetof(iris_scene_token_t, urgency_conf) == 3, "urgency_conf offset");
_Static_assert(offsetof(iris_scene_token_t, ttc_ms) == 4, "ttc_ms offset");
_Static_assert(offsetof(iris_scene_token_t, timestamp_ms) == 6, "timestamp_ms offset");

_Static_assert(IRIS_WFST_MAX_EDGES * sizeof(wfst_edge_t) == 12288,
               "WFST edge table budget must be 12 KB");
_Static_assert(IRIS_TOKEN_RING_ENTRIES * sizeof(iris_scene_token_t) == 1024,
               "Scene token ring buffer budget must be 1 KB");
#endif

/* Bit-field pack/unpack helpers */
static inline uint8_t iris_pack_nibble(uint8_t hi, uint8_t lo) {
    return (uint8_t)(((hi & 0x0FU) << 4) | (lo & 0x0FU));
}

static inline uint8_t iris_nibble_hi(uint8_t b) { return (uint8_t)((b >> 4) & 0x0FU); }
static inline uint8_t iris_nibble_lo(uint8_t b) { return (uint8_t)(b & 0x0FU); }

static inline uint8_t iris_pack_flags_ttl(uint8_t emit_token, uint8_t ttl_ms) {
    return (uint8_t)(((emit_token & 0x01U) << 7) | (ttl_ms & 0x7FU));
}

static inline uint8_t iris_edge_emit_token(uint8_t flags_ttl) {
    return (uint8_t)((flags_ttl >> 7) & 0x01U);
}

static inline uint8_t iris_edge_ttl_ms(uint8_t flags_ttl) {
    return (uint8_t)(flags_ttl & 0x7FU);
}

#ifdef __cplusplus
}
#endif

#endif /* IRIS_NS_TYPES_H */
