`timescale 1ns/1ps
`default_nettype none

module tb;
    `include "cfg.svh"
    localparam int DW          = $clog2(D_CFG);
    localparam int WBEATS      = (D_CFG * VAL_BITS) / 512;
    localparam int BURST_BEATS = 1 + WBEATS;
    localparam int STRIDE_LOG2 = $clog2(BURST_BEATS);
    localparam int STRIDE      = 1 << STRIDE_LOG2;
    localparam int SLICE_W     = LANES * VAL_BITS;
    localparam int SUB_BEATS   = 512 / SLICE_W;
    localparam int AW_ADDR     = 26;
    localparam int SLOT_W      = 20;

    logic clk = 0;
    always #2 clk = ~clk;

    logic               rst;
    logic               round_start, busy, done;
    logic [AW_ADDR-1:0] layer_base;
    logic [7:0]         n_experts;
    logic               req_valid, req_ready;
    logic [SLOT_W-1:0]  req_slot;
    logic [31:0]        req_gate;

    logic               avmm_read;
    logic [AW_ADDR-1:0] avmm_address;
    logic [3:0]         avmm_burstcount;
    logic               avmm_waitrequest;
    logic               avmm_readdatavalid;
    logic [511:0]       avmm_readdata;

    logic               out_valid;
    logic [DW-1:0]      out_addr;
    logic signed [31:0] out_data;

    ddr3_expert_fetch #(
        .D(D_CFG), .LANES(LANES), .VAL_BITS(VAL_BITS),
        .AW_ADDR(AW_ADDR), .SLOT_W(SLOT_W), .FIFO_DEPTH(64), .REQ_DEPTH(128)
    ) dut (
        .clk, .rst,
        .round_start, .layer_base, .n_experts, .busy, .done,
        .req_valid, .req_ready, .req_slot, .req_gate,
        .avmm_read, .avmm_address, .avmm_burstcount,
        .avmm_waitrequest, .avmm_readdatavalid, .avmm_readdata,
        .out_valid, .out_addr, .out_data
    );

    // ---------------------------------------------------------------- Behavioral DDR3 EMIF model
    // Stores all TOT_EXP rows at stride STRIDE starting at base 26'h0100000
    localparam logic [AW_ADDR-1:0] BASE_ADDR = 26'h0100000;
    logic [511:0] ddr3_mem [TOT_EXP * STRIDE];

    // Read command queue with realistic ~45-cycle latency and pseudo-random waitrequest
    logic [AW_ADDR-1:0] q_addr [256];
    logic [3:0]         q_bcnt [256];
    int                 q_rdy  [256];
    int                 q_head, q_tail;
    logic [3:0]         ret_beat;
    int                 sim_cyc;
    logic [31:0]        lfsr;

    assign avmm_waitrequest = (lfsr[2:0] == 3'b101) || ((q_tail - q_head) >= 200);

    always @(posedge clk) begin
        if (rst) begin
            q_head             <= 0;
            q_tail             <= 0;
            ret_beat           <= 0;
            sim_cyc            <= 0;
            lfsr               <= 32'hCAFE_BABE;
            avmm_readdatavalid <= 1'b0;
            avmm_readdata      <= '0;
        end else begin
            sim_cyc <= sim_cyc + 1;
            lfsr    <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};

            if (avmm_read && !avmm_waitrequest) begin
                q_addr[q_tail & 255] <= avmm_address;
                q_bcnt[q_tail & 255] <= avmm_burstcount;
                q_rdy [q_tail & 255] <= sim_cyc + 40 + int'(lfsr[4:0]);
                q_tail               <= q_tail + 1;
            end

            avmm_readdatavalid <= 1'b0;
            if ((q_head != q_tail) && (sim_cyc >= q_rdy[q_head & 255]) && (lfsr[7:5] != 3'b011)) begin
                logic [AW_ADDR-1:0] beat_addr;
                int idx;
                beat_addr = q_addr[q_head & 255] + AW_ADDR'(ret_beat);
                idx = int'(beat_addr - BASE_ADDR);
                avmm_readdatavalid <= 1'b1;
                avmm_readdata      <= ddr3_mem[idx];
                if (ret_beat == (q_bcnt[q_head & 255] - 4'd1)) begin
                    ret_beat <= 4'd0;
                    q_head   <= q_head + 1;
                end else begin
                    ret_beat <= ret_beat + 4'd1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- Test vectors & checker
    logic [31:0]        hdr_gate [TOT_EXP];
    logic [15:0]        hdr_mant [TOT_EXP];
    logic [7:0]         hdr_sh   [TOT_EXP];
    logic [SLICE_W-1:0] w_mem    [TOT_EXP * NGRP];
    logic [31:0]        exp_out  [NTOK * D_CFG];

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

        // Pack every expert into behavioral DDR3 memory at BASE_ADDR + (eid << STRIDE_LOG2)
        for (int i = 0; i < TOT_EXP; i++) begin
            ddr3_mem[i * STRIDE + 0] = {493'd0, hdr_sh[i][5:0], hdr_mant[i][12:0]};
            for (int b = 0; b < WBEATS; b++) begin
                logic [511:0] beat;
                beat = '0;
                for (int s = 0; s < SUB_BEATS; s++) begin
                    beat[s*SLICE_W +: SLICE_W] = w_mem[i * NGRP + b * SUB_BEATS + s];
                end
                ddr3_mem[i * STRIDE + 1 + b] = beat;
            end
        end

        rst         = 1;
        round_start = 0;
        layer_base  = BASE_ADDR;
        n_experts   = 0;
        req_valid   = 0;
        req_slot    = 0;
        req_gate    = 0;
        errs        = 0;
        tot_cyc     = 0;
        repeat (5) @(posedge clk);
        rst = 0;
        @(posedge clk);

        fd = $fopen("toks.txt", "r");
        if (!fd) $fatal(1, "cannot open toks.txt");

        for (int t = 0; t < NTOK; t++) begin
            int n_exp, exp_off, cyc, pushed;
            rc = $fscanf(fd, "%d %d\n", n_exp, exp_off);
            if (rc != 2) $fatal(1, "short read toks.txt at %0d", t);

            got_cnt = 0;
            cyc     = 0;
            pushed  = 0;

            round_start <= 1'b1;
            layer_base  <= BASE_ADDR;
            n_experts   <= n_exp[7:0];
            @(posedge clk);
            round_start <= 1'b0;
            cyc++;

            // Stream (slot, gate) requests concurrently while DDR3 fetches & expert_acc accumulates!
            while (!done) begin
                if (pushed < n_exp) begin
                    req_valid <= 1'b1;
                    req_slot  <= SLOT_W'(exp_off + pushed);
                    req_gate  <= hdr_gate[exp_off + pushed];
                end else begin
                    req_valid <= 1'b0;
                end
                @(posedge clk);
                cyc++;
                if (req_valid && req_ready) pushed++;
                if (cyc > 200000) $fatal(1, "timeout on tok %0d (pushed=%0d/%0d)", t, pushed, n_exp);
            end
            req_valid <= 1'b0;
            @(posedge clk);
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

        if (errs != 0) $fatal(1, "FAIL: ddr3_expert_fetch had %0d mismatches", errs);
        $display("PASS: ddr3_expert_fetch (%0d tokens, %0d experts, D=%0d, VB=%0d, BURST=%0d), 0 mismatches; avg %0d cycles/tok",
                 NTOK, TOT_EXP, D_CFG, VAL_BITS, BURST_BEATS, tot_cyc / NTOK);
        $finish;
    end
endmodule
`default_nettype wire
