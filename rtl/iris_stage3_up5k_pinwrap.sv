// Project IRIS-NS (Charter v2.2) — Phase 1B UP5K sg48 Pin-Bounded Wrapper
//
// Wraps iris_stage3_top (182 port bits) into a lightweight byte-serial interface
// (25 pins total, well within Lattice iCE40 UP5K sg48's 39 user I/O limit):
//   - Input : 7 bytes LSB-first -> 56-bit stimulus word
//       [7:0]   = sym_byte
//       [23:8]  = timestamp_ms (LE u16)
//       [39:24] = ttc_ms (LE u16)
//       [47:40] = sector_obj
//       [55:48] = track_subject
//   - Output: 64-bit iris_scene_token_t -> 8 bytes LSB-first
//   - Sideband: irq_hazard, err_stall, busy
//
// Strictly synthesizable SystemVerilog-2012 (Yosys / iverilog / nextpnr-ice40).

`ifndef IRIS_STAGE3_UP5K_PINWRAP_SV
`define IRIS_STAGE3_UP5K_PINWRAP_SV

module iris_stage3_up5k_pinwrap #(
    parameter int unsigned BEAM_K          = 4,
    parameter int unsigned STATE_TTL_MS    = 50,
    parameter int unsigned EDGE_ROM_DEPTH  = 128,
    parameter              EDGE_HEX_FILE   = "rtl/wfst_edges.hex",
    parameter              OFFSET_HEX_FILE = "rtl/wfst_offsets.hex"
) (
    input  logic       clk,
    input  logic       rst_n,

    // Byte-serial stimulus input (7 bytes -> 56-bit stimulus word)
    input  logic       in_valid,
    output logic       in_ready,
    input  logic [7:0] in_byte,

    // Byte-serial token output (64-bit iris_scene_token_t -> 8 bytes)
    output logic       out_valid,
    input  logic       out_ready,
    output logic [7:0] out_byte,

    // Status / interrupt pins
    output logic       irq_hazard,
    output logic       err_stall,
    output logic       busy
);

    localparam logic [7:0] PRED_LOOMING_IN_LANE = 8'd2;

    // -------------------------------------------------------------------------
    // Internal Stage 3 Signals
    // -------------------------------------------------------------------------
    logic        sym_valid;
    logic        sym_ready;
    logic [7:0]  sym_byte;
    logic [15:0] ttc_ms;
    logic [15:0] timestamp_ms;
    logic [7:0]  sector_obj;
    logic [7:0]  track_subject;

    logic        tok_rd_valid;
    logic        tok_rd_ready;
    logic [63:0] tok_rd_data;

    logic [7:0]  ring_fill_count;
    logic [15:0] ring_overflow_cnt;
    logic [15:0] max_cycles_per_sym;
    logic [15:0] stall_error_cnt;

    // -------------------------------------------------------------------------
    // Input Deserializer (7 bytes LSB-first -> 56-bit stimulus word)
    // -------------------------------------------------------------------------
    logic [55:0] rx_buf;
    logic [2:0]  rx_idx;
    logic        rx_hold;

    assign in_ready      = !rx_hold;
    assign sym_valid     = rx_hold;
    assign sym_byte      = rx_buf[7:0];
    assign timestamp_ms  = rx_buf[23:8];
    assign ttc_ms        = rx_buf[39:24];
    assign sector_obj    = rx_buf[47:40];
    assign track_subject = rx_buf[55:48];

    // -------------------------------------------------------------------------
    // Output Serializer (64-bit token -> 8 bytes LSB-first)
    // -------------------------------------------------------------------------
    logic [63:0] tx_shift;
    logic [2:0]  tx_idx;
    logic        tx_active;
    logic        tx_hazard;

    assign tok_rd_ready = (!tx_active) && tok_rd_valid;
    assign out_valid    = tx_active;
    assign out_byte     = tx_shift[7:0];
    assign irq_hazard   = tx_active && tx_hazard;
    assign err_stall    = (stall_error_cnt != 16'd0);
    assign busy         = rx_hold || (!sym_ready) || tx_active || (ring_fill_count != 8'd0);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rx_buf    <= 56'd0;
            rx_idx    <= 3'd0;
            rx_hold   <= 1'b0;
            tx_shift  <= 64'd0;
            tx_idx    <= 3'd0;
            tx_active <= 1'b0;
            tx_hazard <= 1'b0;
        end else begin
            // Input deserializer
            if (rx_hold) begin
                if (sym_ready) begin
                    rx_hold <= 1'b0;
                    rx_idx  <= 3'd0;
                end
            end else if (in_valid) begin
                case (rx_idx)
                    3'd0: rx_buf[7:0]   <= in_byte;
                    3'd1: rx_buf[15:8]  <= in_byte;
                    3'd2: rx_buf[23:16] <= in_byte;
                    3'd3: rx_buf[31:24] <= in_byte;
                    3'd4: rx_buf[39:32] <= in_byte;
                    3'd5: rx_buf[47:40] <= in_byte;
                    3'd6: begin
                        rx_buf[55:48] <= in_byte;
                        rx_hold       <= 1'b1;
                    end
                    default: rx_idx <= 3'd0;
                endcase
                if (rx_idx != 3'd6) begin
                    rx_idx <= rx_idx + 3'd1;
                end
            end

            // Output serializer
            if (!tx_active) begin
                if (tok_rd_valid) begin
                    tx_shift  <= tok_rd_data;
                    tx_idx    <= 3'd0;
                    tx_active <= 1'b1;
                    tx_hazard <= (tok_rd_data[15:8] == PRED_LOOMING_IN_LANE);
                end
            end else if (out_ready) begin
                if (tx_idx == 3'd7) begin
                    tx_active <= 1'b0;
                    tx_hazard <= 1'b0;
                    tx_idx    <= 3'd0;
                end else begin
                    tx_shift <= {8'd0, tx_shift[63:8]};
                    tx_idx   <= tx_idx + 3'd1;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3 Core Instance
    // -------------------------------------------------------------------------
    iris_stage3_top #(
        .BEAM_K          (BEAM_K),
        .STATE_TTL_MS    (STATE_TTL_MS),
        .EDGE_ROM_DEPTH  (EDGE_ROM_DEPTH),
        .EDGE_HEX_FILE   (EDGE_HEX_FILE),
        .OFFSET_HEX_FILE (OFFSET_HEX_FILE)
    ) u_stage3 (
        .clk                (clk),
        .rst_n              (rst_n),
        .sym_valid          (sym_valid),
        .sym_ready          (sym_ready),
        .sym_byte           (sym_byte),
        .ttc_ms             (ttc_ms),
        .timestamp_ms       (timestamp_ms),
        .sector_obj         (sector_obj),
        .track_subject      (track_subject),
        .tok_rd_valid       (tok_rd_valid),
        .tok_rd_ready       (tok_rd_ready),
        .tok_rd_data        (tok_rd_data),
        .ring_fill_count    (ring_fill_count),
        .ring_overflow_cnt  (ring_overflow_cnt),
        .max_cycles_per_sym (max_cycles_per_sym),
        .stall_error_cnt    (stall_error_cnt)
    );

endmodule : iris_stage3_up5k_pinwrap

`endif // IRIS_STAGE3_UP5K_PINWRAP_SV
