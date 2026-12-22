// Project IRIS-NS (Charter v2.2) — Phase 1B
// Self-checking SystemVerilog testbench for iris_stage3_top @ 24 MHz (41.67 ns).
//
// Loads golden stimulus (rtl/vectors/stim_in.hex) and expected 64-bit tokens
// (rtl/vectors/expected_tokens.hex), asserts 100% bit-for-bit equality,
// asserts stall_error_cnt == 0, and verifies worst-case latency < 100 us
// (< 2,400 cycles @ 24 MHz).

`timescale 1ns / 1ps

module tb_iris_stage3;

    import iris_ns_pkg::*;

    localparam int unsigned MAX_STIM      = 4096;
    localparam int unsigned MAX_EXP       = 2048;
    localparam real         CLK_PERIOD_NS = 41.6667; // 24 MHz

    logic        clk;
    logic        rst_n;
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

    // Golden vector storage
    logic [55:0] stim_mem [0:MAX_STIM-1];
    logic [63:0] exp_mem  [0:MAX_EXP-1];
    int          n_stim;
    int          n_exp;
    int          rx_cnt;
    int          err_cnt;
    int          fd;
    int          rc;
    logic [55:0] tmp56;
    logic [63:0] tmp64;
    real         worst_us;

    iris_stage3_top #(
        .BEAM_K          (4),
        .STATE_TTL_MS    (50),
        .EDGE_ROM_DEPTH  (128),
        .EDGE_HEX_FILE   ("rtl/wfst_edges.hex"),
        .OFFSET_HEX_FILE ("rtl/wfst_offsets.hex")
    ) dut (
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

    // 24 MHz clock generator
    initial clk = 1'b0;
    always #(CLK_PERIOD_NS / 2.0) clk = ~clk;

    // Count lines in hex files safely
    task automatic load_vectors();
        n_stim = 0;
        fd = $fopen("rtl/vectors/stim_in.hex", "r");
        if (fd == 0) begin
            $fatal(1, "ERROR: Could not open rtl/vectors/stim_in.hex");
        end
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h\n", tmp56);
            if (rc == 1 && n_stim < MAX_STIM) begin
                stim_mem[n_stim] = tmp56;
                n_stim = n_stim + 1;
            end
        end
        $fclose(fd);

        n_exp = 0;
        fd = $fopen("rtl/vectors/expected_tokens.hex", "r");
        if (fd == 0) begin
            $fatal(1, "ERROR: Could not open rtl/vectors/expected_tokens.hex");
        end
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h\n", tmp64);
            if (rc == 1 && n_exp < MAX_EXP) begin
                exp_mem[n_exp] = tmp64;
                n_exp = n_exp + 1;
            end
        end
        $fclose(fd);
    endtask

    // Continuous token checker
    always @(posedge clk) begin
        if (rst_n && tok_rd_valid && tok_rd_ready) begin
            if (rx_cnt >= n_exp) begin
                $display("FAIL: Unexpected extra token #%0d: %016h", rx_cnt, tok_rd_data);
                err_cnt = err_cnt + 1;
            end else if (tok_rd_data !== exp_mem[rx_cnt]) begin
                $display("FAIL: Token #%0d mismatch! got=%016h exp=%016h",
                         rx_cnt, tok_rd_data, exp_mem[rx_cnt]);
                err_cnt = err_cnt + 1;
            end
            rx_cnt = rx_cnt + 1;
        end
    end

    initial begin
        rx_cnt        = 0;
        err_cnt       = 0;
        rst_n         = 1'b0;
        sym_valid     = 1'b0;
        sym_byte      = 8'd0;
        ttc_ms        = 16'hFFFF;
        timestamp_ms  = 16'd0;
        sector_obj    = 8'd0;
        track_subject = 8'd0;
        tok_rd_ready  = 1'b1;

        load_vectors();
        $display("TB: Loaded %0d stimulus symbols and %0d expected 64-bit tokens.", n_stim, n_exp);

        repeat (6) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        for (int i = 0; i < n_stim; i = i + 1) begin
            while (!sym_ready) @(posedge clk);
            track_subject <= stim_mem[i][55:48];
            sector_obj    <= stim_mem[i][47:40];
            ttc_ms        <= stim_mem[i][39:24];
            timestamp_ms  <= stim_mem[i][23:8];
            sym_byte      <= stim_mem[i][7:0];
            sym_valid     <= 1'b1;
            @(posedge clk);
            sym_valid     <= 1'b0;
            @(posedge clk);
        end

        // Drain pipeline and ring buffer
        repeat (300) @(posedge clk);

        worst_us = real'(max_cycles_per_sym) * (CLK_PERIOD_NS / 1000.0);
        $display("TB: Bit-exact tokens matched : %0d / %0d (errors=%0d)", rx_cnt, n_exp, err_cnt);
        $display("TB: stall_error_cnt          : %0d", stall_error_cnt);
        $display("TB: ring_overflow_cnt        : %0d", ring_overflow_cnt);
        $display("TB: max_cycles_per_sym       : %0d cycles (%.2f us @ 24 MHz)",
                 max_cycles_per_sym, worst_us);

        if (rx_cnt != n_exp) begin
            $fatal(1, "FAIL: Token count mismatch (%0d != %0d)", rx_cnt, n_exp);
        end
        if (err_cnt != 0) begin
            $fatal(1, "FAIL: %0d bit-exact token mismatches!", err_cnt);
        end
        if (stall_error_cnt != 0) begin
            $fatal(1, "FAIL: stall_error_cnt=%0d (must be 0)", stall_error_cnt);
        end
        if (max_cycles_per_sym >= 2400) begin
            $fatal(1, "FAIL: max_cycles_per_sym=%0d >= 2400 (100 us @ 24 MHz)", max_cycles_per_sym);
        end

        $display("PASS: All Phase 1B RTL verification assertions PASSED!");
        $finish;
    end

endmodule : tb_iris_stage3
