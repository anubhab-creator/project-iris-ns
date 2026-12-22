// Project IRIS-NS (Charter v2.2) — Phase 1B
// Synthesizable Stage 3 Hardware WFST Parser (SystemVerilog-2012).
//
// Features:
//   - Fixed Viterbi beam width K = 4
//   - Q0.8 fixed-point cost accumulation with beam cost re-normalization
//   - 50 ms state TTL expiry (non-idle hypotheses)
//   - Wildcard skip-transition (in_sym == 8'hFF, lambda_drop_q8) -> 0 syntax stalls
//   - Synchronous ROM/EBR arrays loaded via $readmemh:
//       * offset ROM: 128 x 16-bit ({count[4:0], start_idx[10:0]}) = 256 B
//       * edge ROM  : EDGE_ROM_DEPTH x 48-bit packed wfst_edge_t   (<= 12,288 B)
//   - Emits 64-bit little-endian iris_scene_token_t matching Python "<BBBBHH"
//   - Telemetry: max_cycles_per_sym[15:0] and stall_error_cnt[15:0]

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

    localparam logic [7:0] S_IDLE = 8'd0;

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
    // FSM State Encoding
    // -------------------------------------------------------------------------
    typedef enum logic [2:0] {
        ST_IDLE       = 3'd0,
        ST_EXPIRE     = 3'd1,
        ST_FETCH_OFF  = 3'd2,
        ST_WAIT_OFF   = 3'd3,
        ST_SCAN_REQ   = 3'd4,
        ST_SCAN_EVAL  = 3'd5,
        ST_APPLY_SKIP = 3'd6,
        ST_NORM_EMIT  = 3'd7
    } fsm_state_e;

    fsm_state_e fsm;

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
    // Active Beam Registers (K = 4) & Surviving / Candidate Tables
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

    // Scan loop indices & ROM outputs
    logic [2:0]  h_idx;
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

    // -------------------------------------------------------------------------
    // Combinational Helpers: Unpack Current Edge & Insert Candidate (top K=4)
    // -------------------------------------------------------------------------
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

    // Candidate insertion control (evaluated during ST_SCAN_EVAL / ST_APPLY_SKIP)
    logic        ins_en;
    logic [7:0]  ins_state;
    logic [15:0] ins_cost;
    logic [6:0]  ins_age;
    logic [3:0]  ins_pred;
    logic [3:0]  ins_urg;
    logic [3:0]  ins_conf;
    logic        ins_emit;

    logic [16:0] tmp_sum;
    logic [15:0] exact_cost;
    logic [6:0]  exact_age;
    logic [3:0]  exact_pred;
    logic [3:0]  exact_urg;
    logic [4:0]  exact_conf_wide;
    logic [3:0]  exact_conf;

    always_comb begin
        // Exact match transition arithmetic (saturating Q0.8 unsigned 16-bit)
        tmp_sum = {1'b0, surv_cost[h_idx[1:0]]} + {9'd0, ed_cost};
        if (tmp_sum > {1'b0, {14'd0, cur_sym_conf}}) begin
            if ((tmp_sum - {15'd0, cur_sym_conf}) > 17'd65535)
                exact_cost = 16'd65535;
            else
                exact_cost = tmp_sum[15:0] - {14'd0, cur_sym_conf};
        end else begin
            exact_cost = 16'd0;
        end

        exact_age       = (ed_dst != surv_state[h_idx[1:0]]) ? 7'd0 : surv_age[h_idx[1:0]];
        exact_pred      = (ed_pred != 4'd0) ? ed_pred : surv_pred[h_idx[1:0]];
        exact_urg       = (ed_urg  != 4'd0) ? ed_urg  : surv_urg[h_idx[1:0]];
        exact_conf_wide = 5'd8 + {2'd0, cur_sym_conf, 1'b0};
        exact_conf      = (exact_conf_wide > 5'd15) ? 4'd15 : exact_conf_wide[3:0];

        ins_en    = 1'b0;
        ins_state = 8'd0;
        ins_cost  = 16'd0;
        ins_age   = 7'd0;
        ins_pred  = 4'd0;
        ins_urg   = 4'd0;
        ins_conf  = 4'd0;
        ins_emit  = 1'b0;

        if (fsm == ST_SCAN_EVAL && ed_in_sym == {2'b00, cur_sym_id}) begin
            ins_en    = 1'b1;
            ins_state = ed_dst;
            ins_cost  = exact_cost;
            ins_age   = exact_age;
            ins_pred  = exact_pred;
            ins_urg   = exact_urg;
            ins_conf  = exact_conf;
            ins_emit  = ed_emit;
        end else if (fsm == ST_APPLY_SKIP && !matched_exact && has_skip) begin
            ins_en    = 1'b1;
            ins_state = skip_dst;
            ins_cost  = (({1'b0, surv_cost[h_idx[1:0]]} + {9'd0, skip_cost}) > 17'd65535)
                        ? 16'd65535
                        : (surv_cost[h_idx[1:0]] + {8'd0, skip_cost});
            ins_age   = surv_age[h_idx[1:0]];
            ins_pred  = surv_pred[h_idx[1:0]];
            ins_urg   = surv_urg[h_idx[1:0]];
            ins_conf  = (surv_conf[h_idx[1:0]] > 4'd1) ? (surv_conf[h_idx[1:0]] - 4'd1) : 4'd1;
            ins_emit  = 1'b0;
        end
    end

    // Sorted top-K=4 candidate insertion with dst_state deduplication
    logic        nxt_valid [0:BEAM_K-1];
    logic [7:0]  nxt_state [0:BEAM_K-1];
    logic [15:0] nxt_cost  [0:BEAM_K-1];
    logic [6:0]  nxt_age   [0:BEAM_K-1];
    logic [3:0]  nxt_pred  [0:BEAM_K-1];
    logic [3:0]  nxt_urg   [0:BEAM_K-1];
    logic [3:0]  nxt_conf  [0:BEAM_K-1];
    logic        nxt_emit  [0:BEAM_K-1];

    // Candidate sorting temps (module scope for strict iverilog/Yosys SV-2012 portability)
    logic        dup_found;
    logic [1:0]  dup_idx;
    logic        sw_tmp_v;
    logic [7:0]  sw_tmp_s;
    logic [15:0] sw_tmp_c;
    logic [6:0]  sw_tmp_a;
    logic [3:0]  sw_tmp_p;
    logic [3:0]  sw_tmp_u;
    logic [3:0]  sw_tmp_f;
    logic        sw_tmp_e;
    logic        do_swap;
    integer      p, q;

    always_comb begin : blk_cand_sort
        dup_found = 1'b0;
        dup_idx   = 2'd0;
        sw_tmp_v  = 1'b0;
        sw_tmp_s  = 8'd0;
        sw_tmp_c  = 16'd0;
        sw_tmp_a  = 7'd0;
        sw_tmp_p  = 4'd0;
        sw_tmp_u  = 4'd0;
        sw_tmp_f  = 4'd0;
        sw_tmp_e  = 1'b0;
        do_swap   = 1'b0;
        p         = 0;
        q         = 0;

        for (p = 0; p < BEAM_K; p = p + 1) begin
            nxt_valid[p] = cand_valid[p];
            nxt_state[p] = cand_state[p];
            nxt_cost[p]  = cand_cost[p];
            nxt_age[p]   = cand_age[p];
            nxt_pred[p]  = cand_pred[p];
            nxt_urg[p]   = cand_urg[p];
            nxt_conf[p]  = cand_conf[p];
            nxt_emit[p]  = cand_emit[p];
        end

        if (ins_en) begin
            dup_found = 1'b0;
            dup_idx   = 2'd0;
            for (p = 0; p < BEAM_K; p = p + 1) begin
                if (nxt_valid[p] && nxt_state[p] == ins_state) begin
                    dup_found = 1'b1;
                    dup_idx   = p[1:0];
                end
            end

            if (dup_found) begin
                if (ins_cost < nxt_cost[dup_idx]) begin
                    nxt_cost[dup_idx] = ins_cost;
                    nxt_age[dup_idx]  = ins_age;
                    nxt_pred[dup_idx] = ins_pred;
                    nxt_urg[dup_idx]  = ins_urg;
                    nxt_conf[dup_idx] = ins_conf;
                    nxt_emit[dup_idx] = ins_emit;
                end
            end else if (!nxt_valid[BEAM_K-1] ||
                         (ins_cost < nxt_cost[BEAM_K-1]) ||
                         (ins_cost == nxt_cost[BEAM_K-1] && ins_state < nxt_state[BEAM_K-1])) begin
                nxt_valid[BEAM_K-1] = 1'b1;
                nxt_state[BEAM_K-1] = ins_state;
                nxt_cost[BEAM_K-1]  = ins_cost;
                nxt_age[BEAM_K-1]   = ins_age;
                nxt_pred[BEAM_K-1]  = ins_pred;
                nxt_urg[BEAM_K-1]   = ins_urg;
                nxt_conf[BEAM_K-1]  = ins_conf;
                nxt_emit[BEAM_K-1]  = ins_emit;
            end

            // Fixed 4-element sorting network by (valid desc, cost asc, state asc)
            for (p = 0; p < BEAM_K - 1; p = p + 1) begin
                for (q = p + 1; q < BEAM_K; q = q + 1) begin
                    do_swap = 1'b0;
                    if (!nxt_valid[p] && nxt_valid[q]) begin
                        do_swap = 1'b1;
                    end else if (nxt_valid[p] && nxt_valid[q]) begin
                        if ((nxt_cost[q] < nxt_cost[p]) ||
                            (nxt_cost[q] == nxt_cost[p] && nxt_state[q] < nxt_state[p])) begin
                            do_swap = 1'b1;
                        end
                    end
                    if (do_swap) begin
                        sw_tmp_v = nxt_valid[p]; nxt_valid[p] = nxt_valid[q]; nxt_valid[q] = sw_tmp_v;
                        sw_tmp_s = nxt_state[p]; nxt_state[p] = nxt_state[q]; nxt_state[q] = sw_tmp_s;
                        sw_tmp_c = nxt_cost[p];  nxt_cost[p]  = nxt_cost[q];  nxt_cost[q]  = sw_tmp_c;
                        sw_tmp_a = nxt_age[p];   nxt_age[p]   = nxt_age[q];   nxt_age[q]   = sw_tmp_a;
                        sw_tmp_p = nxt_pred[p];  nxt_pred[p]  = nxt_pred[q];  nxt_pred[q]  = sw_tmp_p;
                        sw_tmp_u = nxt_urg[p];   nxt_urg[p]   = nxt_urg[q];   nxt_urg[q]   = sw_tmp_u;
                        sw_tmp_f = nxt_conf[p];  nxt_conf[p]  = nxt_conf[q];  nxt_conf[q]  = sw_tmp_f;
                        sw_tmp_e = nxt_emit[p];  nxt_emit[p]  = nxt_emit[q];  nxt_emit[q]  = sw_tmp_e;
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Synchronous ROM Reads (inferred as BRAM / EBR)
    // -------------------------------------------------------------------------
    localparam int unsigned EDGE_ADDR_W = $clog2(EDGE_ROM_DEPTH);
    logic [10:0] edge_read_addr;
    assign edge_read_addr = edge_base + {6'd0, edge_idx};

    always_ff @(posedge clk) begin
        if (fsm == ST_FETCH_OFF && h_idx < BEAM_K && surv_valid[h_idx[1:0]]) begin
            off_q <= offset_rom[surv_state[h_idx[1:0]][6:0]];
        end
        if (fsm == ST_SCAN_REQ) begin
            edge_q <= edge_rom[edge_read_addr[EDGE_ADDR_W-1:0]];
        end
    end

    // -------------------------------------------------------------------------
    // Main Sequential Viterbi Beam FSM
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
                    end else if (!surv_valid[h_idx[1:0]]) begin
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
                    end else if (ed_in_sym == {2'b00, cur_sym_id}) begin
                        matched_exact <= 1'b1;
                        for (k = 0; k < BEAM_K; k = k + 1) begin
                            cand_valid[k] <= nxt_valid[k];
                            cand_state[k] <= nxt_state[k];
                            cand_cost[k]  <= nxt_cost[k];
                            cand_age[k]   <= nxt_age[k];
                            cand_pred[k]  <= nxt_pred[k];
                            cand_urg[k]   <= nxt_urg[k];
                            cand_conf[k]  <= nxt_conf[k];
                            cand_emit[k]  <= nxt_emit[k];
                        end
                    end

                    if ((edge_idx + 5'd1) < edge_cnt) begin
                        edge_idx <= edge_idx + 5'd1;
                        fsm      <= ST_SCAN_REQ;
                    end else begin
                        fsm <= ST_APPLY_SKIP;
                    end
                end

                ST_APPLY_SKIP: begin
                    cyc_cnt <= cyc_cnt + 16'd1;
                    if (!matched_exact && has_skip) begin
                        for (k = 0; k < BEAM_K; k = k + 1) begin
                            cand_valid[k] <= nxt_valid[k];
                            cand_state[k] <= nxt_state[k];
                            cand_cost[k]  <= nxt_cost[k];
                            cand_age[k]   <= nxt_age[k];
                            cand_pred[k]  <= nxt_pred[k];
                            cand_urg[k]   <= nxt_urg[k];
                            cand_conf[k]  <= nxt_conf[k];
                            cand_emit[k]  <= nxt_emit[k];
                        end
                    end
                    h_idx <= h_idx + 3'd1;
                    fsm   <= ST_FETCH_OFF;
                end

                ST_NORM_EMIT: begin
                    if (cyc_cnt > max_cycles_per_sym) begin
                        max_cycles_per_sym <= cyc_cnt;
                    end

                    if (!cand_valid[0]) begin
                        // Should never occur when wildcard skip transitions exist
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
                            // Exact 64-bit little-endian iris_scene_token_t (<BBBBHH):
                            //   byte 0: track_subject
                            //   byte 1: {4'd0, pred_id}
                            //   byte 2: sector_obj
                            //   byte 3: {urgency_tier, wfst_conf}
                            //   bytes 4..5: ttc_ms (LE)
                            //   bytes 6..7: timestamp_ms (LE)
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

endmodule : wfst_parser

`endif // IRIS_WFST_PARSER_SV
