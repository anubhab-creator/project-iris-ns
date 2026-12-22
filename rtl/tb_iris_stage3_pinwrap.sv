// Project IRIS-NS (Charter v2.2) — Phase 1B
// Self-checking testbench for the 25-pin UP5K byte-serial wrapper.
// Verifies 100% bit-for-bit equality across all 131 golden 64-bit tokens.

`timescale 1ns / 1ps

module tb_iris_stage3_pinwrap;

    localparam int unsigned MAX_STIM      = 4096;
    localparam int unsigned MAX_EXP       = 2048;
    localparam real         CLK_PERIOD_NS = 41.6667; // 24 MHz

    logic        clk;
    logic        rst_n;
    logic        in_valid;
    logic        in_ready;
    logic [7:0]  in_byte;
    logic        out_valid;
    logic        out_ready;
    logic [7:0]  out_byte;
    logic        irq_hazard;
    logic        err_stall;
    logic        busy;

    logic [55:0] stim_mem [0:MAX_STIM-1];
    logic [63:0] exp_mem  [0:MAX_EXP-1];
    logic [63:0] rx_tok;
    int          rx_byte_idx;
    int          n_stim;
    int          n_exp;
    int          rx_cnt;
    int          err_cnt;
    int          fd;
    int          rc;
    logic [55:0] tmp56;
    logic [63:0] tmp64;

    iris_stage3_up5k_pinwrap #(
        .BEAM_K          (4),
        .STATE_TTL_MS    (50),
        .EDGE_ROM_DEPTH  (128),
        .EDGE_HEX_FILE   ("rtl/wfst_edges.hex"),
        .OFFSET_HEX_FILE ("rtl/wfst_offsets.hex")
    ) dut (
        .clk        (clk),
        .rst_n      (rst_n),
        .in_valid   (in_valid),
        .in_ready   (in_ready),
        .in_byte    (in_byte),
        .out_valid  (out_valid),
        .out_ready  (out_ready),
        .out_byte   (out_byte),
        .irq_hazard (irq_hazard),
        .err_stall  (err_stall),
        .busy       (busy)
    );

    initial clk = 1'b0;
    always #(CLK_PERIOD_NS / 2.0) clk = ~clk;

    task automatic load_vectors();
        n_stim = 0;
        fd = $fopen("rtl/vectors/stim_in.hex", "r");
        if (fd == 0) $fatal(1, "ERROR: Cannot open rtl/vectors/stim_in.hex");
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
        if (fd == 0) $fatal(1, "ERROR: Cannot open rtl/vectors/expected_tokens.hex");
        while (!$feof(fd)) begin
            rc = $fscanf(fd, "%h\n", tmp64);
            if (rc == 1 && n_exp < MAX_EXP) begin
                exp_mem[n_exp] = tmp64;
                n_exp = n_exp + 1;
            end
        end
        $fclose(fd);
    endtask

    // Reassemble 8-byte LSB-first tokens
    always @(posedge clk) begin
        if (rst_n && out_valid && out_ready) begin
            rx_tok[rx_byte_idx*8 +: 8] = out_byte;
            if (rx_byte_idx == 7) begin
                if (rx_cnt >= n_exp) begin
                    $display("FAIL: Extra pinwrap token #%0d: %016h", rx_cnt, rx_tok);
                    err_cnt = err_cnt + 1;
                end else if (rx_tok !== exp_mem[rx_cnt]) begin
                    $display("FAIL: Pinwrap token #%0d mismatch! got=%016h exp=%016h",
                             rx_cnt, rx_tok, exp_mem[rx_cnt]);
                    err_cnt = err_cnt + 1;
                end
                rx_cnt      = rx_cnt + 1;
                rx_byte_idx = 0;
            end else begin
                rx_byte_idx = rx_byte_idx + 1;
            end
        end
    end

    task automatic send_byte(input logic [7:0] b);
        while (!in_ready) @(posedge clk);
        in_byte  <= b;
        in_valid <= 1'b1;
        @(posedge clk);
        in_valid <= 1'b0;
        @(posedge clk);
    endtask

    initial begin
        rst_n       = 1'b0;
        in_valid    = 1'b0;
        in_byte     = 8'd0;
        out_ready   = 1'b1;
        rx_tok      = 64'd0;
        rx_byte_idx = 0;
        rx_cnt      = 0;
        err_cnt     = 0;

        load_vectors();
        $display("PINWRAP TB: Loaded %0d stimuli, %0d expected tokens.", n_stim, n_exp);

        repeat (6) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        for (int i = 0; i < n_stim; i = i + 1) begin
            for (int j = 0; j < 7; j = j + 1) begin
                send_byte(stim_mem[i][j*8 +: 8]);
            end
        end

        // Drain pipeline and byte serializer
        repeat (1500) @(posedge clk);

        $display("PINWRAP TB: Matched %0d / %0d tokens (errors=%0d, err_stall=%0b)",
                 rx_cnt, n_exp, err_cnt, err_stall);

        if (rx_cnt != n_exp) $fatal(1, "FAIL: Pinwrap token count mismatch (%0d != %0d)", rx_cnt, n_exp);
        if (err_cnt != 0)    $fatal(1, "FAIL: %0d pinwrap token mismatches!", err_cnt);
        if (err_stall)       $fatal(1, "FAIL: err_stall asserted!");

        $display("PASS: Pinwrap bit-exact verification PASSED!");
        $finish;
    end

endmodule : tb_iris_stage3_pinwrap
