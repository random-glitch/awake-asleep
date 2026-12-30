`timescale 1ns/1ps
`default_nettype none

module tb;
    `include "cfg.svh"
    localparam int DW = $clog2(D_CFG);
    localparam int WW = LANES * VAL_BITS;

    logic clk = 0;
    always #2 clk = ~clk;

    logic               rst;
    logic               tok_start, finish, busy, done;
    logic               exp_start;
    logic [31:0]        exp_gate;
    logic [12:0]        exp_mant;
    logic [5:0]         exp_sh;
    logic               w_valid, w_ready;
    logic [WW-1:0]      w_data;
    logic               out_valid;
    logic [DW-1:0]      out_addr;
    logic signed [31:0] out_data;

    expert_acc #(.D(D_CFG), .LANES(LANES), .VAL_BITS(VAL_BITS)) dut (
        .clk, .rst,
        .tok_start, .finish, .busy, .done,
        .exp_start, .exp_gate, .exp_mant, .exp_sh,
        .w_valid, .w_ready, .w_data,
        .out_valid, .out_addr, .out_data
    );

    logic [31:0]   hdr_gate [TOT_EXP];
    logic [15:0]   hdr_mant [TOT_EXP];
    logic [7:0]    hdr_sh   [TOT_EXP];
    logic [WW-1:0] w_mem    [TOT_EXP * NGRP];
    logic [31:0]   exp_out  [NTOK * D_CFG];

    logic signed [31:0] got_out [D_CFG];
    int                 got_cnt;

    always @(posedge clk) begin
        if (out_valid) begin
            got_out[out_addr] <= out_data;
            got_cnt <= got_cnt + 1;
        end
    end

    integer fd, rc;
    int errs, tot_cyc;

    initial begin
        fd = $fopen("hdrs.hex", "r");
        if (!fd) $fatal(1, "cannot open hdrs.hex");
        for (int i = 0; i < TOT_EXP; i++) begin
            rc = $fscanf(fd, "%h %h %h\n", hdr_gate[i], hdr_mant[i], hdr_sh[i]);
            if (rc != 3) $fatal(1, "short read hdrs.hex at %0d", i);
        end
        $fclose(fd);
        $readmemh("weights.hex", w_mem);
        $readmemh("exp_out.hex", exp_out);

        rst       = 1;
        tok_start = 0;
        finish    = 0;
        exp_start = 0;
        exp_gate  = 0;
        exp_mant  = 0;
        exp_sh    = 0;
        w_valid   = 0;
        w_data    = 0;
        errs      = 0;
        tot_cyc   = 0;
        repeat (4) @(posedge clk);
        rst = 0;
        @(posedge clk);

        fd = $fopen("toks.txt", "r");
        if (!fd) $fatal(1, "cannot open toks.txt");

        for (int t = 0; t < NTOK; t++) begin
            int n_exp, exp_off, cyc;
            rc = $fscanf(fd, "%d %d\n", n_exp, exp_off);
            if (rc != 2) $fatal(1, "short read toks.txt at %0d", t);

            cyc = 0;
            // 1. Clear accumulators
            tok_start <= 1'b1;
            @(posedge clk);
            tok_start <= 1'b0;
            cyc++;
            while (!done) begin @(posedge clk); cyc++; end
            @(posedge clk); cyc++;

            // 2. Accumulate all active experts for this token
            for (int e = 0; e < n_exp; e++) begin
                int g_idx, b_cnt, eid;
                eid = exp_off + e;
                exp_start <= 1'b1;
                exp_gate  <= hdr_gate[eid];
                exp_mant  <= hdr_mant[eid][12:0];
                exp_sh    <= hdr_sh[eid][5:0];
                @(posedge clk);
                exp_start <= 1'b0;
                cyc++;

                g_idx = 0;
                b_cnt = 0;
                while (g_idx < NGRP) begin
                    // Inject occasional bubbles on odd tokens to verify w_valid/w_ready
                    if ((t[0] == 1'b1) && ((b_cnt % 7) == 3)) begin
                        w_valid <= 1'b0;
                    end else begin
                        w_valid <= 1'b1;
                        w_data  <= w_mem[eid * NGRP + g_idx];
                    end
                    @(posedge clk);
                    cyc++;
                    b_cnt++;
                    if (w_valid && w_ready) g_idx++;
                end
                w_valid <= 1'b0;

                while (!done) begin @(posedge clk); cyc++; end
                @(posedge clk); cyc++;
            end

            // 3. Emit final rsr(acc, 8) output stream
            got_cnt = 0;
            finish <= 1'b1;
            @(posedge clk);
            finish <= 1'b0;
            cyc++;
            while (!done) begin @(posedge clk); cyc++; end
            @(posedge clk); cyc++;

            tot_cyc += cyc;
            if (got_cnt != D_CFG) begin
                $display("FAIL tok %0d: got %0d outputs, exp %0d", t, got_cnt, D_CFG);
                errs++;
            end
            for (int j = 0; j < D_CFG; j++) begin
                if (got_out[j] !== $signed(exp_out[t * D_CFG + j])) begin
                    if (errs < 20)
                        $display("FAIL tok %0d j=%0d: got %0d exp %0d",
                                 t, j, got_out[j], $signed(exp_out[t * D_CFG + j]));
                    errs++;
                end
            end
        end
        $fclose(fd);

        if (errs != 0) $fatal(1, "FAIL: expert_acc had %0d mismatches", errs);
        $display("PASS: expert_acc (%0d tokens, %0d experts, D=%0d, LANES=%0d, VB=%0d), 0 mismatches; avg %0d cycles/tok",
                 NTOK, TOT_EXP, D_CFG, LANES, VAL_BITS, tot_cyc / NTOK);
        $finish;
    end
endmodule
`default_nettype wire
