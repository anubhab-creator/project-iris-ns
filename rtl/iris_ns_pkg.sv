// Project IRIS-NS (Charter v2.2)
// Bit-exact SystemVerilog package matching include/iris_ns_types.h and sim/iris_types.py.
//
// Byte-order convention:
//   Multi-byte fields in packed structs follow little-endian byte mapping when
//   serialized to byte streams (ttc_ms occupies bytes [4..5], timestamp_ms
//   occupies bytes [6..7]).

`ifndef IRIS_NS_PKG_SV
`define IRIS_NS_PKG_SV

package iris_ns_pkg;

    // -------------------------------------------------------------------------
    // Architectural Parameters & Memory Budgets (Charter v2.2)
    // -------------------------------------------------------------------------
    localparam int unsigned IRIS_SENSOR_W           = 320;
    localparam int unsigned IRIS_SENSOR_H           = 320;
    localparam int unsigned IRIS_GRID_W             = 16;
    localparam int unsigned IRIS_GRID_H             = 16;

    localparam int unsigned IRIS_SIGMA_SIZE         = 64;
    localparam int unsigned IRIS_WFST_MAX_STATES    = 128;
    localparam int unsigned IRIS_WFST_MAX_EDGES     = 2048;   // 12 KB
    localparam int unsigned IRIS_WFST_INDEX_BYTES   = 256;    // 128 * 2 B
    localparam logic [7:0]  IRIS_WFST_WILDCARD_SYM  = 8'hFF;

    localparam int unsigned IRIS_TOKEN_RING_ENTRIES = 128;    // 1 KB
    localparam logic [15:0] IRIS_TTC_NONE           = 16'hFFFF;
    localparam int unsigned IRIS_TTC_MIN_MS         = 50;
    localparam int unsigned IRIS_TTC_MAX_MS         = 5000;

    // -------------------------------------------------------------------------
    // Terminal Alphabet (Sigma): 64 discrete 6-bit symbols
    // Serialized byte: sym_byte = {symbol_id[5:0], conf[1:0]}
    // -------------------------------------------------------------------------
    typedef enum logic [5:0] {
        IRIS_SYM_EPSILON           = 6'd0,
        IRIS_SYM_STATIC_BG         = 6'd1,
        IRIS_SYM_ROT_FLOW_COMP     = 6'd2,
        IRIS_SYM_TRANS_FLOW_LAT    = 6'd3,
        IRIS_SYM_DIV_LOW           = 6'd4,
        IRIS_SYM_DIV_MED           = 6'd5,
        IRIS_SYM_DIV_HIGH          = 6'd6,
        IRIS_SYM_DIV_CRITICAL      = 6'd7,
        IRIS_SYM_CONV_RECEDING     = 6'd8,
        IRIS_SYM_EDGE_VERT_LEFT    = 6'd9,
        IRIS_SYM_EDGE_VERT_RIGHT   = 6'd10,
        IRIS_SYM_EDGE_HORIZ_TOP    = 6'd11,
        IRIS_SYM_EDGE_HORIZ_BOT    = 6'd12,
        IRIS_SYM_CORNER_CLUSTER    = 6'd13,
        IRIS_SYM_BLOB_SMALL        = 6'd14,
        IRIS_SYM_BLOB_MED          = 6'd15,
        IRIS_SYM_BLOB_LARGE        = 6'd16,
        IRIS_SYM_OCCLUSION_ONSET   = 6'd17,
        IRIS_SYM_OCCLUSION_HOLD    = 6'd18,
        IRIS_SYM_OCCLUSION_RELEASE = 6'd19,
        IRIS_SYM_GROUND_PLANE      = 6'd20,
        IRIS_SYM_OVERHEAD_STRUCT   = 6'd21,
        IRIS_SYM_LANE_BOUNDARY_L   = 6'd22,
        IRIS_SYM_LANE_BOUNDARY_R   = 6'd23,
        IRIS_SYM_BARRIER_STATIC    = 6'd24,
        IRIS_SYM_BARRIER_DYNAMIC   = 6'd25,
        IRIS_SYM_IMU_TURN_LEFT     = 6'd26,
        IRIS_SYM_IMU_TURN_RIGHT    = 6'd27,
        IRIS_SYM_IMU_PITCH_UP      = 6'd28,
        IRIS_SYM_IMU_PITCH_DOWN    = 6'd29,
        IRIS_SYM_IMU_BOB_STEP      = 6'd30,
        IRIS_SYM_IMU_HIGH_RATE     = 6'd31,
        IRIS_SYM_TTC_GT_2000       = 6'd32,
        IRIS_SYM_TTC_1000_2000     = 6'd33,
        IRIS_SYM_TTC_500_1000      = 6'd34,
        IRIS_SYM_TTC_250_500       = 6'd35,
        IRIS_SYM_TTC_LT_250        = 6'd36,
        IRIS_SYM_SECTOR_CENTER     = 6'd37,
        IRIS_SYM_SECTOR_NEAR_L     = 6'd38,
        IRIS_SYM_SECTOR_NEAR_R     = 6'd39,
        IRIS_SYM_SECTOR_FAR_L      = 6'd40,
        IRIS_SYM_SECTOR_FAR_R      = 6'd41,
        IRIS_SYM_SPIKE_BURST       = 6'd42,
        IRIS_SYM_SPIKE_DROPOUT     = 6'd43,
        IRIS_SYM_CLUTTER_TEXTURE   = 6'd44,
        IRIS_SYM_PERIODIC_FLICKER  = 6'd45,
        IRIS_SYM_TRACK_BIRTH       = 6'd46,
        IRIS_SYM_TRACK_PERSIST     = 6'd47,
        IRIS_SYM_TRACK_LOST        = 6'd48,
        IRIS_SYM_RSVD_49           = 6'd49,
        IRIS_SYM_RSVD_50           = 6'd50,
        IRIS_SYM_RSVD_51           = 6'd51,
        IRIS_SYM_RSVD_52           = 6'd52,
        IRIS_SYM_RSVD_53           = 6'd53,
        IRIS_SYM_RSVD_54           = 6'd54,
        IRIS_SYM_RSVD_55           = 6'd55,
        IRIS_SYM_RSVD_56           = 6'd56,
        IRIS_SYM_RSVD_57           = 6'd57,
        IRIS_SYM_RSVD_58           = 6'd58,
        IRIS_SYM_RSVD_59           = 6'd59,
        IRIS_SYM_RSVD_60           = 6'd60,
        IRIS_SYM_RSVD_61           = 6'd61,
        IRIS_SYM_RSVD_62           = 6'd62,
        IRIS_SYM_RSVD_63           = 6'd63
    } iris_sigma_sym_e;

    // -------------------------------------------------------------------------
    // Scene Predicate IDs
    // -------------------------------------------------------------------------
    typedef enum logic [7:0] {
        IRIS_PRED_NONE                  = 8'd0,
        IRIS_PRED_BENIGN_EXPANSION      = 8'd1,
        IRIS_PRED_LOOMING_IN_LANE       = 8'd2,
        IRIS_PRED_LOOMING_LATERAL       = 8'd3,
        IRIS_PRED_OCCLUDED_BARRIER_SAFE = 8'd4,
        IRIS_PRED_OCCLUDED_HAZARD_RISK  = 8'd5,
        IRIS_PRED_EGO_TURN_CLUTTER      = 8'd6,
        IRIS_PRED_CROSSING_FAST         = 8'd7,
        IRIS_PRED_STATIC_OBSTACLE       = 8'd8,
        IRIS_PRED_TRACK_DROPPED         = 8'd9
    } iris_predicate_id_e;

    // -------------------------------------------------------------------------
    // Packed Terminal Symbol (1 byte = 8 bits)
    // -------------------------------------------------------------------------
    typedef struct packed {
        iris_sigma_sym_e symbol_id;  // [7:2] 6-bit symbol ID (0..63)
        logic [1:0]      conf;       // [1:0] 2-bit confidence (0..3)
    } iris_sym_t;

    // -------------------------------------------------------------------------
    // WFST Transition Edge (exact 6 bytes = 48 bits packed)
    // C byte layout: [0]=src_state, [1]=in_sym, [2]=dst_state,
    //                [3]=out_pred_urg, [4]=cost_q8, [5]=flags_ttl
    // -------------------------------------------------------------------------
    typedef struct packed {
        logic [7:0] src_state;     // byte 0: 0..127
        logic [7:0] in_sym;        // byte 1: 0..63; 8'hFF = wildcard skip
        logic [7:0] dst_state;     // byte 2: 0..127
        logic [3:0] predicate_id;  // byte 3 [7:4]
        logic [3:0] urgency_delta; // byte 3 [3:0]
        logic [7:0] cost_q8;       // byte 4: Q0.8 transition/drop penalty
        logic       emit_token;    // byte 5 [7]
        logic [6:0] ttl_ms;        // byte 5 [6:0]: state TTL in ms
    } wfst_edge_t;

    // -------------------------------------------------------------------------
    // Emitted Scene-Graph Token (exact 8 bytes = 64 bits packed)
    // C byte layout: [0]=track_subject, [1]=predicate_id, [2]=sector_obj,
    //                [3]=urgency_conf, [4..5]=ttc_ms (LE), [6..7]=timestamp_ms (LE)
    // -------------------------------------------------------------------------
    typedef struct packed {
        logic [3:0]  track_id;      // byte 0 [7:4]: 0..15
        logic [3:0]  subject_class; // byte 0 [3:0]: 0..15
        logic [7:0]  predicate_id;  // byte 1: iris_predicate_id_e
        logic [3:0]  sector_id;     // byte 2 [7:4]: azimuth sector 0..15
        logic [3:0]  anchor_class;  // byte 2 [3:0]: anchor/barrier class 0..15
        logic [3:0]  urgency_tier;  // byte 3 [7:4]: 0..15
        logic [3:0]  wfst_conf;     // byte 3 [3:0]: 0..15
        logic [15:0] ttc_ms;        // bytes 4..5 (LE): quantized TTC; 0xFFFF=none
        logic [15:0] timestamp_ms;  // bytes 6..7 (LE): rolling 16-bit local ms
    } iris_scene_token_t;

    // -------------------------------------------------------------------------
    // Elaboration-time width checks (verified by simulators/linters)
    // -------------------------------------------------------------------------
`ifdef YOSYS
    localparam int unsigned IRIS_SYM_BITS         = 8;
    localparam int unsigned WFST_EDGE_BITS        = 48;
    localparam int unsigned IRIS_SCENE_TOKEN_BITS = 64;
`else
    localparam int unsigned IRIS_SYM_BITS         = $bits(iris_sym_t);
    localparam int unsigned WFST_EDGE_BITS        = $bits(wfst_edge_t);
    localparam int unsigned IRIS_SCENE_TOKEN_BITS = $bits(iris_scene_token_t);
`endif

`ifndef YOSYS
    // Helper functions for byte-exact little-endian stream conversion
    function automatic logic [47:0] wfst_edge_to_le_bytes(input wfst_edge_t e);
        wfst_edge_to_le_bytes = {e.emit_token, e.ttl_ms,
                                 e.cost_q8,
                                 e.predicate_id, e.urgency_delta,
                                 e.dst_state,
                                 e.in_sym,
                                 e.src_state};
    endfunction

    function automatic logic [63:0] scene_token_to_le_bytes(input iris_scene_token_t t);
        scene_token_to_le_bytes = {t.timestamp_ms,
                                   t.ttc_ms,
                                   t.urgency_tier, t.wfst_conf,
                                   t.sector_id, t.anchor_class,
                                   t.predicate_id,
                                   t.track_id, t.subject_class};
    endfunction
`endif

endpackage : iris_ns_pkg

`endif // IRIS_NS_PKG_SV
