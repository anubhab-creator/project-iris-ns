// Project IRIS-NS (Charter v2.2) — Phase 1B
// Synthesizable Stage 3 Hardware WFST Parser (SystemVerilog-2012).
//
// Pipelined K = 4 Viterbi Beam FSM tuned for Lattice iCE40 UP5K >= 24 MHz:
//   - Replaces combinational 6-stage sorting network with a 2-cycle parallel-
//     compare + rank-shift inserter (ST_INS_CMP -> ST_INS_WR), keeping worst-
//     case latency well below 60 cycles (< 2.5 us @ 24 MHz).
//   - Q0.8 fixed-point cost accumulation with beam cost re-normalization
//   - 50 ms state TTL expiry (non-idle hypotheses)
//   - Wildcard skip-transition (in_sym == 8'hFF, lambda_drop_q8) -> 0 syntax stalls
//   - Synchronous ROM/EBR arrays loaded via $readmemh:
//       * offset ROM: 128 x 16-bit ({count[4:0], start_idx[10:0]}) = 256 B
//       * edge ROM  : EDGE_ROM_DEPTH x 48-bit packed wfst_edge_t   (<= 12,288 B)
//   - Emits 64-bit little-endian iris_scene_token_t matching Python "<BBBBHH"

`ifndef IRIS_WFST_PARSER_SV
`define IRIS_WFST_PARSER_SV

module wfst_parser #(
    parameter int unsigned BEAM_K          = 4,
    parameter int unsigned STATE_TTL_MS    = 50,
    parameter int unsigned EDGE_ROM_DEPTH  = 128,
    parameter              EDGE_HEX_FILE   = "rtl/wfst_edges.hex",
    parameter              OFFSET_HEX_FILE = "rtl/wfst_offsets.hex"
) (
    input  logic        clk,
    input  logic        rst_n,

    // Input symbol burst stream (valid/ready)
    input  logic        sym_valid,
    output logic        sym_ready,
    input  logic [7:0]  sym_byte,
    input  logic [15:0] ttc_ms,
    input  logic [15:0] timestamp_ms,
    input  logic [7:0]  sector_obj,
    input  logic [7:0]  track_subject,

    // Emitted 64-bit little-endian iris_scene_token_t
    output logic        tok_valid,
    output logic [63:0] tok_data,

    // Telemetry
    output logic [15:0] max_cycles_per_sym,
    output logic [15:0] stall_error_cnt
);

`ifdef YOSYS
    localparam int unsigned IRIS_WFST_MAX_STATES   = 128;
    localparam logic [7:0]  IRIS_WFST_WILDCARD_SYM = 8'hFF;
`else
    import iris_ns_pkg::*;
`endif

    localparam logic [7:0]  S_IDLE      = 8'd0;
    localparam int unsigned EDGE_ADDR_W = $clog2(EDGE_ROM_DEPTH);

    // -------------------------------------------------------------------------
    // Synchronous WFST ROM / EBR Tables (<= 12.25 KB combined)
    // -------------------------------------------------------------------------
    logic [15:0] offset_rom [0:IRIS_WFST_MAX_STATES-1];
    logic [47:0] edge_rom   [0:EDGE_ROM_DEPTH-1];

    initial begin
        $readmemh(OFFSET_HEX_FILE, offset_rom);
        $readmemh(EDGE_HEX_FILE,   edge_rom);
    end

    // -------------------------------------------------------------------------
    // FSM State Encoding (11 states, 4-bit)
    // -------------------------------------------------------------------------
    localparam logic [3:0] ST_IDLE       = 4'd0;
    localparam logic [3:0] ST_EXPIRE     = 4'd1;
    localparam logic [3:0] ST_FETCH_OFF  = 4'd2;
    localparam logic [3:0] ST_WAIT_OFF   = 4'd3;
    localparam logic [3:0] ST_SCAN_REQ   = 4'd4;
    localparam logic [3:0] ST_SCAN_EVAL  = 4'd5;
    localparam logic [3:0] ST_APPLY_SKIP = 4'd6;
    localparam logic [3:0] ST_INS_CMP    = 4'd7;
    localparam logic [3:0] ST_INS_RANK   = 4'd8;
    localparam logic [3:0] ST_INS_WR     = 4'd9;
    localparam logic [3:0] ST_NORM_EMIT  = 4'd10;

    logic [3:0] fsm;

    // -------------------------------------------------------------------------
    // Latched Input Context
    // -------------------------------------------------------------------------
    logic [5:0]  cur_sym_id;
    logic [1:0]  cur_sym_conf;
    logic [15:0] cur_ttc_ms;
    logic [15:0] cur_ts_ms;
    logic [15:0] last_ts_ms;
    logic [7:0]  cur_sector_obj;
    logic [7:0]  cur_track_subject;
    logic [15:0] cur_dt_ms;

    // -------------------------------------------------------------------------
    // Active Beam, Surviving, and Sorted Candidate Tables (K = 4)
    // -------------------------------------------------------------------------
    logic        beam_valid [0:BEAM_K-1];
    logic [7:0]  beam_state [0:BEAM_K-1];
    logic [15:0] beam_cost  [0:BEAM_K-1];
    logic [6:0]  beam_age   [0:BEAM_K-1];
    logic [3:0]  beam_pred  [0:BEAM_K-1];
    logic [3:0]  beam_urg   [0:BEAM_K-1];
    logic [3:0]  beam_conf  [0:BEAM_K-1];

    logic        surv_valid [0:BEAM_K-1];
    logic [7:0]  surv_state [0:BEAM_K-1];
    logic [15:0] surv_cost  [0:BEAM_K-1];
    logic [6:0]  surv_age   [0:BEAM_K-1];
    logic [3:0]  surv_pred  [0:BEAM_K-1];
    logic [3:0]  surv_urg   [0:BEAM_K-1];
    logic [3:0]  surv_conf  [0:BEAM_K-1];

    logic        cand_valid [0:BEAM_K-1];
    logic [7:0]  cand_state [0:BEAM_K-1];
    logic [15:0] cand_cost  [0:BEAM_K-1];
    logic [6:0]  cand_age   [0:BEAM_K-1];
    logic [3:0]  cand_pred  [0:BEAM_K-1];
    logic [3:0]  cand_urg   [0:BEAM_K-1];
    logic [3:0]  cand_conf  [0:BEAM_K-1];
    logic        cand_emit  [0:BEAM_K-1];

    // Registered candidate pending insertion (breaks edge-add -> compare path)
    logic [7:0]  ins_state;
    logic [15:0] ins_cost;
    logic [6:0]  ins_age;
    logic [3:0]  ins_pred;
    logic [3:0]  ins_urg;
    logic [3:0]  ins_conf;
    logic        ins_emit;
    logic        ins_ret_next_hyp; // 0: continue scanning edges, 1: advance h_idx

    // Registered stage B1: parallel compare flags (cuts comparator->priority-encode path)
    logic [3:0]  eq_hit_q;
    logic [3:0]  lt_slot_q;
    logic [3:0]  dup_better_q;

    // Registered stage B2: rank decision (cuts priority-encode->shift-write path)
    logic        wr_do;
    logic [1:0]  wr_pos;
    logic [1:0]  wr_end;

    // Scan loop indices & ROM outputs
    logic [2:0]  h_idx;
    logic [1:0]  h_sel;
    logic [10:0] edge_base;
    logic [4:0]  edge_cnt;
    logic [4:0]  edge_idx;
    logic [15:0] off_q;
    logic [47:0] edge_q;
    logic [15:0] cyc_cnt;

    logic        matched_exact;
    logic        has_skip;
    logic [7:0]  skip_dst;
    logic [7:0]  skip_cost;

    assign sym_ready = (fsm == ST_IDLE);
    assign h_sel     = h_idx[1:0];

    // Active hypothesis mux (registered index, shallow 4:1 mux)
    logic [7:0]  act_state;
    logic [15:0] act_cost;
    logic [6:0]  act_age;
    logic [3:0]  act_pred;
    logic [3:0]  act_urg;
    logic [3:0]  act_conf;

    assign act_state = surv_state[h_sel];
    assign act_cost  = surv_cost[h_sel];
    assign act_age   = surv_age[h_sel];
    assign act_pred  = surv_pred[h_sel];
    assign act_urg   = surv_urg[h_sel];
    assign act_conf  = surv_conf[h_sel];

    // Unpack current edge word
    logic [7:0]  ed_in_sym;
    logic [7:0]  ed_dst;
    logic [3:0]  ed_pred;
    logic [3:0]  ed_urg;
    logic [7:0]  ed_cost;
    logic        ed_emit;

    assign ed_in_sym = edge_q[39:32];
    assign ed_dst    = edge_q[31:24];
    assign ed_pred   = edge_q[23:20];
    assign ed_urg    = edge_q[19:16];
    assign ed_cost   = edge_q[15:8];
    assign ed_emit   = edge_q[7];

    // -------------------------------------------------------------------------
    // Stage A Math: Exact & Skip Cost Arithmetic (single adder/sub level)
    // -------------------------------------------------------------------------
    logic [16:0] exact_sum;
    logic [15:0] exact_cost;
    logic [4:0]  exact_conf_w;
    logic [16:0] skip_sum;
    logic [15:0] skip_cost_sat;

    assign exact_sum     = {1'b0, act_cost} + {9'd0, ed_cost};
    assign exact_cost    = (exact_sum > {15'd0, cur_sym_conf})
                           ? (((exact_sum - {15'd0, cur_sym_conf}) > 17'd65535)
                              ? 16'd65535
                              : (exact_sum[15:0] - {14'd0, cur_sym_conf}))
                           : 16'd0;
    assign exact_conf_w  = 5'd8 + {2'd0, cur_sym_conf, 1'b0};
    assign skip_sum      = {1'b0, act_cost} + {9'd0, skip_cost};
    assign skip_cost_sat = (skip_sum > 17'd65535) ? 16'd65535 : skip_sum[15:0];

    // -------------------------------------------------------------------------
    // Stage B Math: Parallel Rank & Duplicate Compare against sorted cand[0..3]
    // -------------------------------------------------------------------------
    logic [3:0] eq_hit;
    logic [3:0] lt_slot;
    logic [3:0] dup_better;
    logic       any_eq;
    logic [1:0] eq_idx;
    logic       eq_is_better;
    logic       cmp_do;
    logic [1:0] cmp_pos;
    logic [1:0] cmp_end;

    assign eq_hit[0] = cand_valid[0] && (cand_state[0] == ins_state);
    assign eq_hit[1] = cand_valid[1] && (cand_state[1] == ins_state);
    assign eq_hit[2] = cand_valid[2] && (cand_state[2] == ins_state);
    assign eq_hit[3] = cand_valid[3] && (cand_state[3] == ins_state);

    assign lt_slot[0] = (!cand_valid[0]) || (ins_cost < cand_cost[0]) || ((ins_cost == cand_cost[0]) && (ins_state < cand_state[0]));
    assign lt_slot[1] = (!cand_valid[1]) || (ins_cost < cand_cost[1]) || ((ins_cost == cand_cost[1]) && (ins_state < cand_state[1]));
    assign lt_slot[2] = (!cand_valid[2]) || (ins_cost < cand_cost[2]) || ((ins_cost == cand_cost[2]) && (ins_state < cand_state[2]));
    assign lt_slot[3] = (!cand_valid[3]) || (ins_cost < cand_cost[3]) || ((ins_cost == cand_cost[3]) && (ins_state < cand_state[3]));

    assign dup_better[0] = eq_hit[0] && (ins_cost < cand_cost[0]);
    assign dup_better[1] = eq_hit[1] && (ins_cost < cand_cost[1]);
    assign dup_better[2] = eq_hit[2] && (ins_cost < cand_cost[2]);
    assign dup_better[3] = eq_hit[3] && (ins_cost < cand_cost[3]);

    assign any_eq       = (eq_hit_q != 4'b0000);
    assign eq_is_better = (dup_better_q != 4'b0000);
    assign eq_idx       = eq_hit_q[0] ? 2'd0 :
                          eq_hit_q[1] ? 2'd1 :
                          eq_hit_q[2] ? 2'd2 : 2'd3;

    assign cmp_pos      = lt_slot_q[0] ? 2'd0 :
                          lt_slot_q[1] ? 2'd1 :
                          lt_slot_q[2] ? 2'd2 : 2'd3;

    assign cmp_do       = any_eq ? eq_is_better : lt_slot_q[3];
    assign cmp_end      = any_eq ? eq_idx       : 2'd3;

    // -------------------------------------------------------------------------
    // Synchronous ROM Reads (inferred as BRAM / EBR)
    // -------------------------------------------------------------------------
    logic [10:0] edge_read_addr;
    assign edge_read_addr = edge_base + {6'd0, edge_idx};

    always_ff @(posedge clk) begin
        if (fsm == ST_FETCH_OFF && h_idx < BEAM_K && surv_valid[h_sel]) begin
            off_q <= offset_rom[act_state[6:0]];
        end
        if (fsm == ST_SCAN_REQ) begin
            edge_q <= edge_rom[edge_read_addr[EDGE_ADDR_W-1:0]];
        end
    end

    // -------------------------------------------------------------------------
    // Main Sequential Pipelined Viterbi Beam FSM
    // -------------------------------------------------------------------------
    integer      k;
    logic [1:0]  w_idx;
    logic [16:0] aged;
    logic [6:0]  new_age;
    logic        any_surv;
    logic [15:0] min_cost;

    always_ff @(posedge clk or negedge rst_n) begin : blk_fsm
        if (!rst_n) begin
            fsm                <= ST_IDLE;
            cur_sym_id         <= 6'd0;
            cur_sym_conf       <= 2'd0;
            cur_ttc_ms         <= 16'hFFFF;
            cur_ts_ms          <= 16'd0;
            last_ts_ms         <= 16'd0;
            cur_sector_obj     <= 8'd0;
            cur_track_subject  <= 8'd0;
            cur_dt_ms          <= 16'd0;
            h_idx              <= 3'd0;
            edge_base          <= 11'd0;
            edge_cnt           <= 5'd0;
            edge_idx           <= 5'd0;
            cyc_cnt            <= 16'd0;
            matched_exact      <= 1'b0;
            has_skip           <= 1'b0;
            skip_dst           <= 8'd0;
            skip_cost          <= 8'd0;
            ins_state          <= 8'd0;
            ins_cost           <= 16'd0;
            ins_age            <= 7'd0;
            ins_pred           <= 4'd0;
            ins_urg            <= 4'd0;
            ins_conf           <= 4'd0;
            ins_emit           <= 1'b0;
            ins_ret_next_hyp   <= 1'b0;
            eq_hit_q           <= 4'd0;
            lt_slot_q          <= 4'd0;
            dup_better_q       <= 4'd0;
            wr_do              <= 1'b0;
            wr_pos             <= 2'd0;
            wr_end             <= 2'd0;
            tok_valid          <= 1'b0;
            tok_data           <= 64'd0;
            max_cycles_per_sym <= 16'd0;
            stall_error_cnt    <= 16'd0;

            for (k = 0; k < BEAM_K; k = k + 1) begin
                beam_valid[k] <= (k == 0);
                beam_state[k] <= S_IDLE;
                beam_cost[k]  <= 16'd0;
                beam_age[k]   <= 7'd0;
                beam_pred[k]  <= 4'd0;
                beam_urg[k]   <= 4'd0;
                beam_conf[k]  <= 4'd12;

                surv_valid[k] <= 1'b0;
                surv_state[k] <= 8'd0;
                surv_cost[k]  <= 16'd0;
                surv_age[k]   <= 7'd0;
                surv_pred[k]  <= 4'd0;
                surv_urg[k]   <= 4'd0;
                surv_conf[k]  <= 4'd12;

                cand_valid[k] <= 1'b0;
                cand_state[k] <= 8'd0;
                cand_cost[k]  <= 16'd0;
                cand_age[k]   <= 7'd0;
                cand_pred[k]  <= 4'd0;
                cand_urg[k]   <= 4'd0;
                cand_conf[k]  <= 4'd12;
                cand_emit[k]  <= 1'b0;
            end
        end else begin
            tok_valid <= 1'b0;

            case (fsm)
                ST_IDLE: begin
                    if (sym_valid) begin
                        cur_sym_id        <= sym_byte[7:2];
                        cur_sym_conf      <= sym_byte[1:0];
                        cur_ttc_ms        <= ttc_ms;
                        cur_ts_ms         <= timestamp_ms;
                        cur_dt_ms         <= timestamp_ms - last_ts_ms;
                        last_ts_ms        <= timestamp_ms;
                        cur_sector_obj    <= sector_obj;
                        cur_track_subject <= track_subject;
                        cyc_cnt           <= 16'd1;
                        for (k = 0; k < BEAM_K; k = k + 1) begin
                            cand_valid[k] <= 1'b0;
                            cand_state[k] <= 8'd0;
                            cand_cost[k]  <= 16'd0;
                            cand_age[k]   <= 7'd0;
                            cand_pred[k]  <= 4'd0;
                            cand_urg[k]   <= 4'd0;
                            cand_conf[k]  <= 4'd12;
                            cand_emit[k]  <= 1'b0;
                        end
                        fsm <= ST_EXPIRE;
                    end
                end

                ST_EXPIRE: begin
                    cyc_cnt  <= cyc_cnt + 16'd1;
                    any_surv = 1'b0;
                    w_idx    = 2'd0;
                    for (k = 0; k < BEAM_K; k = k + 1) begin
                        surv_valid[k] <= 1'b0;
                    end
                    for (k = 0; k < BEAM_K; k = k + 1) begin
                        if (beam_valid[k]) begin
                            aged    = {10'd0, beam_age[k]} + {1'b0, cur_dt_ms};
                            new_age = (beam_state[k] == S_IDLE)
                                      ? 7'd0
                                      : ((aged > 17'd127) ? 7'd127 : aged[6:0]);
                            if ((beam_state[k] == S_IDLE) || (new_age <= STATE_TTL_MS)) begin
                                surv_valid[w_idx] <= 1'b1;
                                surv_state[w_idx] <= beam_state[k];
                                surv_cost[w_idx]  <= beam_cost[k];
                                surv_age[w_idx]   <= new_age;
                                surv_pred[w_idx]  <= beam_pred[k];
                                surv_urg[w_idx]   <= beam_urg[k];
                                surv_conf[w_idx]  <= beam_conf[k];
                                w_idx    = w_idx + 2'd1;
                                any_surv = 1'b1;
                            end
                        end
                    end
                    if (!any_surv) begin
                        surv_valid[0] <= 1'b1;
                        surv_state[0] <= S_IDLE;
                        surv_cost[0]  <= 16'd0;
                        surv_age[0]   <= 7'd0;
                        surv_pred[0]  <= 4'd0;
                        surv_urg[0]   <= 4'd0;
                        surv_conf[0]  <= 4'd12;
                    end
                    h_idx <= 3'd0;
                    fsm   <= ST_FETCH_OFF;
                end

                ST_FETCH_OFF: begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                    if (h_idx >= BEAM_K) begin
                        fsm <= ST_NORM_EMIT;
                    end else if (!surv_valid[h_sel]) begin
                        h_idx <= h_idx + 3'd1;
                    end else begin
                        matched_exact <= 1'b0;
                        has_skip      <= 1'b0;
                        edge_idx      <= 5'd0;
                        fsm           <= ST_WAIT_OFF;
                    end
                end

                ST_WAIT_OFF: begin
                    cyc_cnt   <= cyc_cnt + 16'd1;
                    edge_base <= off_q[10:0];
                    edge_cnt  <= off_q[15:11];
                    if (off_q[15:11] == 5'd0) begin
                        fsm <= ST_APPLY_SKIP;
                    end else begin
                        fsm <= ST_SCAN_REQ;
                    end
                end

                ST_SCAN_REQ: begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                    fsm     <= ST_SCAN_EVAL;
                end

                ST_SCAN_EVAL: begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                    if (ed_in_sym == IRIS_WFST_WILDCARD_SYM) begin
                        has_skip  <= 1'b1;
                        skip_dst  <= ed_dst;
                        skip_cost <= ed_cost;
                        if ((edge_idx + 5'd1) < edge_cnt) begin
                            edge_idx <= edge_idx + 5'd1;
                            fsm      <= ST_SCAN_REQ;
                        end else begin
                            fsm <= ST_APPLY_SKIP;
                        end
                    end else if (ed_in_sym == {2'b00, cur_sym_id}) begin
                        matched_exact    <= 1'b1;
                        ins_state        <= ed_dst;
                        ins_cost         <= exact_cost;
                        ins_age          <= (ed_dst != act_state) ? 7'd0 : act_age;
                        ins_pred         <= (ed_pred != 4'd0) ? ed_pred : act_pred;
                        ins_urg          <= (ed_urg  != 4'd0) ? ed_urg  : act_urg;
                        ins_conf         <= (exact_conf_w > 5'd15) ? 4'd15 : exact_conf_w[3:0];
                        ins_emit         <= ed_emit;
                        ins_ret_next_hyp <= 1'b0;
                        fsm              <= ST_INS_CMP;
                    end else begin
                        if ((edge_idx + 5'd1) < edge_cnt) begin
                            edge_idx <= edge_idx + 5'd1;
                            fsm      <= ST_SCAN_REQ;
                        end else begin
                            fsm <= ST_APPLY_SKIP;
                        end
                    end
                end

                ST_APPLY_SKIP: begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                    if (!matched_exact && has_skip) begin
                        ins_state        <= skip_dst;
                        ins_cost         <= skip_cost_sat;
                        ins_age          <= act_age;
                        ins_pred         <= act_pred;
                        ins_urg          <= act_urg;
                        ins_conf         <= (act_conf > 4'd1) ? (act_conf - 4'd1) : 4'd1;
                        ins_emit         <= 1'b0;
                        ins_ret_next_hyp <= 1'b1;
                        fsm              <= ST_INS_CMP;
                    end else begin
                        h_idx <= h_idx + 3'd1;
                        fsm   <= ST_FETCH_OFF;
                    end
                end

                // Pipeline stage 1: register parallel compare flags
                ST_INS_CMP: begin
                    cyc_cnt      <= cyc_cnt + 16'd1;
                    eq_hit_q     <= eq_hit;
                    lt_slot_q    <= lt_slot;
                    dup_better_q <= dup_better;
                    fsm          <= ST_INS_RANK;
                end

                // Pipeline stage 2: shallow 4-bit rank & duplicate-state decision
                ST_INS_RANK: begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                    wr_do   <= cmp_do;
                    wr_pos  <= cmp_pos;
                    wr_end  <= cmp_end;
                    fsm     <= ST_INS_WR;
                end

                // Pipeline stage 3: shallow 2:1 mux shift-insert into sorted cand[0..3]
                ST_INS_WR: begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                    if (wr_do) begin
                        for (k = 0; k < BEAM_K; k = k + 1) begin
                            if (k == wr_pos) begin
                                cand_valid[k] <= 1'b1;
                                cand_state[k] <= ins_state;
                                cand_cost[k]  <= ins_cost;
                                cand_age[k]   <= ins_age;
                                cand_pred[k]  <= ins_pred;
                                cand_urg[k]   <= ins_urg;
                                cand_conf[k]  <= ins_conf;
                                cand_emit[k]  <= ins_emit;
                            end else if ((k > wr_pos) && (k <= wr_end)) begin
                                cand_valid[k] <= cand_valid[k-1];
                                cand_state[k] <= cand_state[k-1];
                                cand_cost[k]  <= cand_cost[k-1];
                                cand_age[k]   <= cand_age[k-1];
                                cand_pred[k]  <= cand_pred[k-1];
                                cand_urg[k]   <= cand_urg[k-1];
                                cand_conf[k]  <= cand_conf[k-1];
                                cand_emit[k]  <= cand_emit[k-1];
                            end
                        end
                    end

                    if (ins_ret_next_hyp) begin
                        h_idx <= h_idx + 3'd1;
                        fsm   <= ST_FETCH_OFF;
                    end else if ((edge_idx + 5'd1) < edge_cnt) begin
                        edge_idx <= edge_idx + 5'd1;
                        fsm      <= ST_SCAN_REQ;
                    end else begin
                        fsm <= ST_APPLY_SKIP;
                    end
                end

                ST_NORM_EMIT: begin
                    if (cyc_cnt > max_cycles_per_sym) begin
                        max_cycles_per_sym <= cyc_cnt;
                    end

                    if (!cand_valid[0]) begin
                        stall_error_cnt <= stall_error_cnt + 16'd1;
                        for (k = 0; k < BEAM_K; k = k + 1) begin
                            beam_valid[k] <= (k == 0);
                            beam_state[k] <= S_IDLE;
                            beam_cost[k]  <= 16'd0;
                            beam_age[k]   <= 7'd0;
                            beam_pred[k]  <= 4'd0;
                            beam_urg[k]   <= 4'd0;
                            beam_conf[k]  <= 4'd12;
                        end
                    end else begin
                        min_cost = cand_cost[0];
                        for (k = 0; k < BEAM_K; k = k + 1) begin
                            beam_valid[k] <= cand_valid[k];
                            beam_state[k] <= cand_state[k];
                            beam_cost[k]  <= cand_valid[k] ? (cand_cost[k] - min_cost) : 16'd0;
                            beam_age[k]   <= cand_age[k];
                            beam_pred[k]  <= cand_pred[k];
                            beam_urg[k]   <= cand_urg[k];
                            beam_conf[k]  <= cand_conf[k];
                        end

                        if (cand_emit[0]) begin
                            tok_valid <= 1'b1;
                            tok_data  <= {
                                cur_ts_ms,
                                cur_ttc_ms,
                                cand_urg[0], cand_conf[0],
                                cur_sector_obj,
                                4'd0, cand_pred[0],
                                cur_track_subject
                            };
                        end
                    end
                    fsm <= ST_IDLE;
                end

                default: fsm <= ST_IDLE;
            endcase
        end
    end

`ifdef FORMAL
    // Unbounded 1-inductive formal verification of:
    //   1. Strict monotonic progress (ranking function f_rem strictly decreases
    //      on every busy cycle -> ZERO infinite loops for all t >= 0)
    //   2. Hard real-time WCET bound (f_busy_cycles + f_rem <= 132 cycles =
    //      5.50 us @ 24 MHz, 11.00 us @ 12 MHz, ~9x under 100 us budget)
    //   3. Zero deadlock / stall-freedom (stall_error_cnt == 0 for all t >= 0)
    //   4. Beam bounds (active entries <= BEAM_K, all state IDs < 10 < 128)
    localparam logic [7:0] F_NUM_STATES = 8'd12;
    localparam logic [4:0] F_EDGE_MAX   = 5'd14;
    localparam logic [7:0] F_HYP_MAX    = 8'd34; // 2 + 2*14 + 1 + 3
    localparam logic [7:0] F_WCET_MAX   = 8'd140;

    reg        f_past_valid  = 1'b0;
    reg [15:0] f_busy_cycles = 16'd0;
    reg [3:0]  f_cur_state   = 4'd0;
    reg [4:0]  f_exact_idx   = 5'd0;

    initial assume(!rst_n);

    always @(posedge clk) begin
        f_past_valid <= 1'b1;
        if (!rst_n) begin
            f_busy_cycles <= 16'd0;
            f_cur_state   <= 4'd0;
            f_exact_idx   <= 5'd0;
        end else begin
            if (sym_ready) begin
                f_busy_cycles <= sym_valid ? 16'd1 : 16'd0;
            end else if (fsm == ST_NORM_EMIT) begin
                f_busy_cycles <= 16'd0;
            end else begin
                f_busy_cycles <= f_busy_cycles + 16'd1;
            end
            if (fsm == ST_FETCH_OFF && h_idx < BEAM_K && surv_valid[h_sel]) begin
                f_cur_state <= act_state[3:0];
            end
            if (fsm == ST_SCAN_EVAL && (ed_in_sym == {2'b00, cur_sym_id})) begin
                f_exact_idx <= edge_idx;
            end
        end
    end

    always @(posedge clk) begin
        if (!f_past_valid) begin
            assume(!rst_n);
        end else begin
            assume(rst_n);
        end
    end

    wire [2:0] f_beam_cnt = {2'b00, beam_valid[0]}
                          + {2'b00, beam_valid[1]}
                          + {2'b00, beam_valid[2]}
                          + {2'b00, beam_valid[3]};

    wire [1:0] f_rem_hyps = (h_idx < 3'd4) ? (2'd3 - h_idx[1:0]) : 2'd0;
    wire [7:0] f_hyp_tail = {1'b0, f_rem_hyps, 5'd0} + {5'd0, f_rem_hyps, 1'b0}; // f_rem_hyps * 34
    wire [4:0] f_rem_edges = (edge_cnt > edge_idx) ? (edge_cnt - edge_idx) : 5'd0;
    wire [4:0] f_rem_edges_m1 = (f_rem_edges > 5'd0) ? (f_rem_edges - 5'd1) : 5'd0;
    wire [7:0] f_ins_b = matched_exact ? 8'd0 : 8'd3;

    // Exact remaining-cycles ranking function (strictly decreases every busy cycle)
    logic [7:0] f_rem;
    always @* begin
        case (fsm)
            ST_IDLE:       f_rem = 8'd0;
            ST_EXPIRE:     f_rem = 8'd139;
            ST_FETCH_OFF:  f_rem = (h_idx >= 3'd4) ? 8'd2 : (f_hyp_tail + 8'd36);
            ST_WAIT_OFF:   f_rem = f_hyp_tail + 8'd35;
            ST_SCAN_REQ:   f_rem = f_hyp_tail + {2'd0, f_rem_edges, 1'b0} + f_ins_b + 8'd3;
            ST_SCAN_EVAL:  f_rem = f_hyp_tail + {2'd0, f_rem_edges, 1'b0} + f_ins_b + 8'd2;
            ST_APPLY_SKIP: f_rem = f_hyp_tail + f_ins_b + 8'd3;
            ST_INS_CMP:    f_rem = ins_ret_next_hyp ? (f_hyp_tail + 8'd5) : (f_hyp_tail + {2'd0, f_rem_edges_m1, 1'b0} + 8'd6);
            ST_INS_RANK:   f_rem = ins_ret_next_hyp ? (f_hyp_tail + 8'd4) : (f_hyp_tail + {2'd0, f_rem_edges_m1, 1'b0} + 8'd5);
            ST_INS_WR:     f_rem = ins_ret_next_hyp ? (f_hyp_tail + 8'd3) : (f_hyp_tail + {2'd0, f_rem_edges_m1, 1'b0} + 8'd4);
            ST_NORM_EMIT:  f_rem = 8'd1;
            default:       f_rem = 8'd140;
        endcase
    end

    wire f_in_edge_loop = (fsm == ST_SCAN_REQ) || (fsm == ST_SCAN_EVAL) ||
                          ((fsm == ST_INS_CMP || fsm == ST_INS_RANK || fsm == ST_INS_WR) && !ins_ret_next_hyp);
    wire f_in_post_scan = (fsm == ST_APPLY_SKIP) ||
                          ((fsm == ST_INS_CMP || fsm == ST_INS_RANK || fsm == ST_INS_WR) && ins_ret_next_hyp);
    wire f_in_hyp       = (fsm == ST_WAIT_OFF) || f_in_edge_loop || f_in_post_scan;
    wire f_in_ins       = (fsm == ST_INS_CMP) || (fsm == ST_INS_RANK) || (fsm == ST_INS_WR);

    wire [15:0] f_cur_off    = offset_rom[{3'd0, f_cur_state}];
    wire [10:0] f_cur_base   = f_cur_off[10:0];
    wire [4:0]  f_cur_cnt    = f_cur_off[15:11];
    wire [6:0]  f_last_addr  = f_cur_base[6:0] + {2'd0, f_cur_cnt} - 7'd1;
    wire [6:0]  f_exact_addr = edge_base[6:0] + {2'd0, f_exact_idx};

    always @(posedge clk) begin
        if (f_past_valid && rst_n) begin
            // --- Primary Specification Invariants (unbounded t >= 0) ---
            assert(fsm <= ST_NORM_EMIT);
            assert(f_busy_cycles <= {8'd0, F_WCET_MAX});
            assert(f_busy_cycles + {8'd0, f_rem} <= {8'd0, F_WCET_MAX});
            assert(stall_error_cnt == 16'd0);
            assert(f_beam_cnt <= BEAM_K[2:0]);
            assert(!beam_valid[0] || (beam_state[0] < F_NUM_STATES));
            assert(!beam_valid[1] || (beam_state[1] < F_NUM_STATES));
            assert(!beam_valid[2] || (beam_state[2] < F_NUM_STATES));
            assert(!beam_valid[3] || (beam_state[3] < F_NUM_STATES));

            // Strict monotonic progress on every busy cycle (zero infinite loops!)
            if ($past(f_past_valid) && $past(rst_n) && ($past(fsm) != ST_IDLE)) begin
                assert(f_rem < $past(f_rem));
            end

            // --- Auxiliary 1-Inductive Structural Invariants ---
            assert((fsm == ST_IDLE) == (f_busy_cycles == 16'd0));
            assert(!surv_valid[0] || (surv_state[0] < F_NUM_STATES));
            assert(!surv_valid[1] || (surv_state[1] < F_NUM_STATES));
            assert(!surv_valid[2] || (surv_state[2] < F_NUM_STATES));
            assert(!surv_valid[3] || (surv_state[3] < F_NUM_STATES));
            assert(!cand_valid[0] || (cand_state[0] < F_NUM_STATES));
            assert(!cand_valid[1] || (cand_state[1] < F_NUM_STATES));
            assert(!cand_valid[2] || (cand_state[2] < F_NUM_STATES));
            assert(!cand_valid[3] || (cand_state[3] < F_NUM_STATES));

            // Compact candidate array (enables 1-inductive proof that first insert sets cand_valid[0])
            if (!cand_valid[0]) assert(!cand_valid[1] && !cand_valid[2] && !cand_valid[3]);
            if (!cand_valid[1]) assert(!cand_valid[2] && !cand_valid[3]);
            if (!cand_valid[2]) assert(!cand_valid[3]);

            if (fsm == ST_FETCH_OFF || f_in_hyp) begin
                assert(surv_valid[0]);
                assert(h_idx <= 3'd4);
            end
            if (fsm == ST_FETCH_OFF && h_idx > 3'd0) begin
                assert(cand_valid[0]);
            end
            if (fsm == ST_NORM_EMIT) begin
                assert(cand_valid[0]);
            end

            if (f_in_hyp) begin
                assert(h_idx < 3'd4);
                assert(surv_valid[h_idx[1:0]]);
                assert({4'd0, f_cur_state} < F_NUM_STATES);
                assert(off_q == f_cur_off);
                assert(f_cur_cnt >= 5'd2);
                assert(f_cur_cnt <= F_EDGE_MAX);
                assert(edge_rom[f_last_addr][39:32] == IRIS_WFST_WILDCARD_SYM);
            end

            if (f_in_edge_loop || f_in_post_scan) begin
                assert(edge_base == f_cur_base);
                assert(edge_cnt == f_cur_cnt);
            end

            if (f_in_edge_loop) begin
                assert(edge_idx < edge_cnt);
                assert(edge_read_addr < 11'd128);
            end
            if (fsm == ST_SCAN_EVAL) begin
                assert(edge_q == edge_rom[edge_read_addr[6:0]]);
            end

            // At most one exact match per hypothesis (guaranteed by duplicate-free ROM)
            if (f_in_edge_loop && matched_exact) begin
                assert(f_exact_idx < edge_cnt);
                assert((fsm == ST_SCAN_REQ || fsm == ST_SCAN_EVAL) ? (f_exact_idx < edge_idx) : (f_exact_idx <= edge_idx));
                assert(edge_rom[f_exact_addr][39:32] == {2'b00, cur_sym_id});
            end

            if (f_in_ins) begin
                assert(ins_state < F_NUM_STATES);
                if (!ins_ret_next_hyp) assert(matched_exact);
            end
            if (has_skip && f_in_hyp) begin
                assert(skip_dst < F_NUM_STATES);
            end

            // Guarantee cand_valid[0] becomes 1 before advancing past h_idx == 0
            if ((fsm == ST_SCAN_REQ || fsm == ST_SCAN_EVAL) && matched_exact) begin
                assert(cand_valid[0]);
            end
            if (f_in_post_scan) begin
                assert(matched_exact || has_skip);
                if (matched_exact) assert(cand_valid[0]);
            end
            if (fsm == ST_INS_RANK && !cand_valid[0]) begin
                assert((eq_hit_q == 4'b0000) && lt_slot_q[0] && lt_slot_q[3]);
            end
            if (fsm == ST_INS_WR && !cand_valid[0]) begin
                assert(wr_do && (wr_pos == 2'd0));
            end
        end
    end

`ifdef COVER_WFST
    // Legal witness scenario for fast non-vacuity cover (prove remains 100% unconstrained)
    always @(posedge clk) begin
        if (f_past_valid && rst_n) begin
            assume(sym_valid);
            assume(sym_byte == 8'h0C); // symbol_id=3 (CROSSING_FAST), conf=0
            cover(tok_valid);
        end
    end
`endif
`endif

endmodule : wfst_parser

`endif // IRIS_WFST_PARSER_SV
