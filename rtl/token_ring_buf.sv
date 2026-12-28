// Project IRIS-NS (Charter v2.2) — Phase 1B
// 128-entry x 64-bit (1,024 B) synchronous circular token ring buffer.
// Infers cleanly as dual-port BRAM / iCE40 EBR (SB_RAM40_4K) with write-through
// bypass register to guarantee zero-bubble, stall-free read-after-write semantics.
// Policy on full: circular overwrite-oldest, incrementing overflow_cnt.

`ifndef IRIS_TOKEN_RING_BUF_SV
`define IRIS_TOKEN_RING_BUF_SV

module token_ring_buf #(
    parameter int unsigned DEPTH      = 128,
    parameter int unsigned DATA_WIDTH = 64,
    parameter int unsigned ADDR_WIDTH = $clog2(DEPTH)
) (
    input  logic                   clk,
    input  logic                   rst_n,

    // Write port (from WFST parser)
    input  logic                   wr_valid,
    input  logic [DATA_WIDTH-1:0]  wr_data,

    // Read port (valid/ready stream to host/MCU)
    output logic                   rd_valid,
    input  logic                   rd_ready,
    output logic [DATA_WIDTH-1:0]  rd_data,

    // Telemetry
    output logic [ADDR_WIDTH:0]    fill_count,
    output logic [15:0]            overflow_cnt
);

    // Dual-port memory array (inferred as BRAM / EBR)
    logic [DATA_WIDTH-1:0] mem [0:DEPTH-1];
    logic [DATA_WIDTH-1:0] mem_q;
    logic [DATA_WIDTH-1:0] bypass_data;
    logic                  bypass_en;

    logic [ADDR_WIDTH-1:0] wr_ptr;
    logic [ADDR_WIDTH-1:0] rd_ptr;
    logic [ADDR_WIDTH-1:0] next_rd_ptr;
    logic                  rd_fire;
    logic                  is_full;
    logic                  do_overwrite;

    assign rd_valid     = (fill_count != '0);
    assign rd_fire      = rd_valid && rd_ready;
    assign is_full      = (fill_count == DEPTH[ADDR_WIDTH:0]);
    assign do_overwrite = wr_valid && is_full && !rd_fire;
    assign next_rd_ptr  = (rd_fire || do_overwrite)
                          ? (rd_ptr + {{(ADDR_WIDTH-1){1'b0}}, 1'b1})
                          : rd_ptr;
    assign rd_data      = bypass_en ? bypass_data : mem_q;

    // Synchronous BRAM write & read
    always_ff @(posedge clk) begin
        if (wr_valid) begin
            mem[wr_ptr] <= wr_data;
        end
        mem_q <= mem[next_rd_ptr];
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr       <= '0;
            rd_ptr       <= '0;
            fill_count   <= '0;
            overflow_cnt <= 16'd0;
            bypass_en    <= 1'b0;
            bypass_data  <= '0;
        end else begin
            // Write-through bypass avoids 1-cycle stale read when writing into
            // the slot that next_rd_ptr is simultaneously fetching.
            if (wr_valid && (next_rd_ptr == wr_ptr)) begin
                bypass_en   <= 1'b1;
                bypass_data <= wr_data;
            end else begin
                bypass_en   <= 1'b0;
            end

            if (wr_valid) begin
                wr_ptr <= wr_ptr + {{(ADDR_WIDTH-1){1'b0}}, 1'b1};
            end

            if (rd_fire || do_overwrite) begin
                rd_ptr <= next_rd_ptr;
            end

            if (wr_valid && !rd_fire) begin
                if (!is_full) begin
                    fill_count <= fill_count + {{ADDR_WIDTH{1'b0}}, 1'b1};
                end else begin
                    overflow_cnt <= overflow_cnt + 16'd1;
                end
            end else if (!wr_valid && rd_fire) begin
                fill_count <= fill_count - {{ADDR_WIDTH{1'b0}}, 1'b1};
            end
        end
    end

`ifdef FORMAL
    reg f_past_valid = 1'b0;
    always @(posedge clk) begin
        f_past_valid <= 1'b1;
    end

    initial assume(!rst_n);

`ifdef COVER_RING
    always @(posedge clk) begin
        if (f_past_valid) assume(rst_n);
    end
`endif

    // Symbolic FIFO data-integrity scoreboard (Dan Gisselquist / SymbiYosys pattern):
    // Nondeterministically picks ONE written 64-bit token via (* anyseq *) and
    // tracks its exact slot, value, and distance from rd_ptr across normal pops,
    // simultaneous read+write, empty-buffer bypass, and overwrite-oldest wraps.
    (* anyseq *) wire f_select;

    logic                  f_tracked_valid;
    logic [ADDR_WIDTH-1:0] f_tracked_addr;
    logic [DATA_WIDTH-1:0] f_tracked_data;
    logic [ADDR_WIDTH:0]   f_tracked_pos;

    wire [ADDR_WIDTH:0] f_new_pos = fill_count - ((rd_fire || do_overwrite) ? {{ADDR_WIDTH{1'b0}}, 1'b1} : '0);
    wire                f_tracked_evict = f_tracked_valid && (f_tracked_pos == '0) && (rd_fire || do_overwrite);

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            f_tracked_valid <= 1'b0;
            f_tracked_addr  <= '0;
            f_tracked_data  <= '0;
            f_tracked_pos   <= '0;
        end else begin
            if (!f_tracked_valid) begin
                if (wr_valid && f_select) begin
                    f_tracked_valid <= 1'b1;
                    f_tracked_addr  <= wr_ptr;
                    f_tracked_data  <= wr_data;
                    f_tracked_pos   <= f_new_pos;
                end
            end else if (f_tracked_evict) begin
                f_tracked_valid <= 1'b0;
            end else if (rd_fire || do_overwrite) begin
                f_tracked_pos <= f_tracked_pos - {{ADDR_WIDTH{1'b0}}, 1'b1};
            end
        end
    end

    // 1-inductive structural + data-integrity invariants (all states & transitions)
    always @(posedge clk) begin
        if (rst_n) begin
            assert(fill_count <= DEPTH[ADDR_WIDTH:0]);
            assert(rd_valid == (fill_count != '0));
            if (fill_count < DEPTH[ADDR_WIDTH:0]) begin
                assert(((wr_ptr - rd_ptr) & {ADDR_WIDTH{1'b1}}) == fill_count[ADDR_WIDTH-1:0]);
            end
            if ((fill_count == '0) || (fill_count == DEPTH[ADDR_WIDTH:0])) begin
                assert(wr_ptr == rd_ptr);
            end

            // Output data register / write-through bypass matches mem[rd_ptr]
            if (rd_valid) begin
                assert(rd_data == mem[rd_ptr]);
            end

            // Tracked symbolic token preserves exact slot, ordering, and 64-bit value
            if (f_tracked_valid) begin
                assert(fill_count != '0);
                assert(f_tracked_pos < fill_count);
                assert(f_tracked_addr == ((rd_ptr + f_tracked_pos[ADDR_WIDTH-1:0]) & {ADDR_WIDTH{1'b1}}));
                assert(mem[f_tracked_addr] == f_tracked_data);
                if (f_tracked_pos == '0) begin
                    assert(rd_data == f_tracked_data);
                end
            end
        end
    end

`ifdef COVER_RING
    // Non-vacuity cover checks (including symbolic token write -> read integrity)
    always @(posedge clk) begin
        if (f_past_valid && rst_n) begin
            cover(wr_valid && rd_valid && rd_ready);              // simultaneous read + write
            cover(do_overwrite);                                  // full-buffer overwrite-oldest
            cover(bypass_en && rd_valid && (fill_count == 'd1));  // empty-to-nonempty bypass
            cover(f_tracked_valid && (f_tracked_pos == '0) && rd_fire && (rd_data == f_tracked_data));
            cover(f_tracked_valid && (f_tracked_pos == '0) && rd_fire && bypass_en && (rd_data == f_tracked_data));
            cover(f_tracked_valid && (f_tracked_pos == '0) && do_overwrite);
        end
    end
`endif
`endif

endmodule : token_ring_buf

`endif // IRIS_TOKEN_RING_BUF_SV
