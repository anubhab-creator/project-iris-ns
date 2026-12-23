// Project IRIS-NS (Charter v2.2) — Phase 1B
// Stage 3 Top-Level: wfst_parser -> token_ring_buf (128 x 64-bit = 1 KB).

`ifndef IRIS_STAGE3_TOP_SV
`define IRIS_STAGE3_TOP_SV

module iris_stage3_top #(
    parameter int unsigned BEAM_K          = 4,
    parameter int unsigned STATE_TTL_MS    = 50,
    parameter int unsigned EDGE_ROM_DEPTH  = 128,
    parameter              EDGE_HEX_FILE   = "rtl/wfst_edges.hex",
    parameter              OFFSET_HEX_FILE = "rtl/wfst_offsets.hex"
) (
    input  logic        clk,
    input  logic        rst_n,

    // Input terminal symbol stream (valid/ready)
    input  logic        sym_valid,
    output logic        sym_ready,
    input  logic [7:0]  sym_byte,
    input  logic [15:0] ttc_ms,
    input  logic [15:0] timestamp_ms,
    input  logic [7:0]  sector_obj,
    input  logic [7:0]  track_subject,

    // Output 64-bit scene-token ring buffer stream (valid/ready)
    output logic        tok_rd_valid,
    input  logic        tok_rd_ready,
    output logic [63:0] tok_rd_data,

    // Telemetry
    output logic [7:0]  ring_fill_count,
    output logic [15:0] ring_overflow_cnt,
    output logic [15:0] max_cycles_per_sym,
    output logic [15:0] stall_error_cnt
);

`ifdef YOSYS
    localparam int unsigned IRIS_TOKEN_RING_ENTRIES = 128;
`else
    import iris_ns_pkg::*;
`endif

    logic        parser_tok_valid;
    logic [63:0] parser_tok_data;

    wfst_parser #(
        .BEAM_K          (BEAM_K),
        .STATE_TTL_MS    (STATE_TTL_MS),
        .EDGE_ROM_DEPTH  (EDGE_ROM_DEPTH),
        .EDGE_HEX_FILE   (EDGE_HEX_FILE),
        .OFFSET_HEX_FILE (OFFSET_HEX_FILE)
    ) u_wfst_parser (
        .clk                (clk),
        .rst_n              (rst_n),
        .sym_valid          (sym_valid),
        .sym_ready          (sym_ready),
        .sym_byte           (sym_byte),
        .ttc_ms             (ttc_ms),
        .timestamp_ms       (timestamp_ms),
        .sector_obj         (sector_obj),
        .track_subject      (track_subject),
        .tok_valid          (parser_tok_valid),
        .tok_data           (parser_tok_data),
        .max_cycles_per_sym (max_cycles_per_sym),
        .stall_error_cnt    (stall_error_cnt)
    );

    token_ring_buf #(
        .DEPTH      (IRIS_TOKEN_RING_ENTRIES),
        .DATA_WIDTH (64)
    ) u_token_ring_buf (
        .clk          (clk),
        .rst_n        (rst_n),
        .wr_valid     (parser_tok_valid),
        .wr_data      (parser_tok_data),
        .rd_valid     (tok_rd_valid),
        .rd_ready     (tok_rd_ready),
        .rd_data      (tok_rd_data),
        .fill_count   (ring_fill_count),
        .overflow_cnt (ring_overflow_cnt)
    );

`ifdef FORMAL
    reg f_past_valid = 1'b0;
    reg [15:0] f_busy_cycles = 16'd0;
    always @(posedge clk) begin
        f_past_valid <= 1'b1;
        if (!rst_n) begin
            f_busy_cycles <= 16'd0;
        end else if (sym_ready) begin
            f_busy_cycles <= sym_valid ? 16'd1 : 16'd0;
        end else begin
            f_busy_cycles <= f_busy_cycles + 16'd1;
        end
    end

    always @(posedge clk) begin
        if (!f_past_valid) begin
            assume(!rst_n);
        end else begin
            assume(rst_n);
        end
    end

    always @(posedge clk) begin
        if (f_past_valid && rst_n) begin
            assert(
                (ring_fill_count <= 8'd128) &&
                (stall_error_cnt == 16'd0) &&
                (f_busy_cycles <= 16'd120)
            );
        end
    end

`ifdef COVER_TOP
    // Legal witness scenario for fast non-vacuity cover (BMC remains 100% unconstrained)
    always @(posedge clk) begin
        if (f_past_valid && rst_n) begin
            assume(sym_valid);
            assume(sym_byte == 8'h0C); // symbol_id=3 (CROSSING_FAST), conf=0
            assume(tok_rd_ready);
            cover(tok_rd_valid && tok_rd_ready);
        end
    end
`endif
`endif

endmodule : iris_stage3_top

`endif // IRIS_STAGE3_TOP_SV
