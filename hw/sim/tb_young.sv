// tb_young: young_match bit-exact against aa/young_card.py (vectors from gen_young.py).
// Behavioural DDR3: in-order burst reads with 40-71 cycle latency, random waitrequest and gaps; writes
// (the trace) land in the same memory and are compared beat for beat with the reference.
`timescale 1ns/1ps
`default_nettype none
module tb_young;
    `include "params.svh"
    localparam int D = 512, NL = 6, AW = 26, NBEAT = D / 64, MEMW = 1 << 16;

    logic clk = 1'b0, rst = 1'b1;
    always #2 clk = ~clk;

    logic               mu_we;
    logic [2:0]         mu_layer;
    logic [8:0]         mu_addr;
    logic signed [31:0] mu_data;
    logic               q_clr, q_we;
    logic [2:0]         q_layer;
    logic [8:0]         q_addr;
    logic signed [31:0] q_data;
    logic               start, trace_start;
    logic [79:0]        buckets;
    logic [AW-1:0]      trace_addr;
    logic               busy, done, trace_done;
    logic [2:0]         n_hit;
    logic [79:0]        hit_idx;
    logic [67:0]        hit_w;
    logic signed [31:0] cmax;
    logic [7:0]         n_cand;
    logic               avmm_read, avmm_write, avmm_waitrequest, avmm_readdatavalid;
    logic [AW-1:0]      avmm_address;
    logic [3:0]         avmm_burstcount;
    logic [511:0]       avmm_writedata, avmm_readdata;

    young_match #(.D(D), .NL(NL), .AW(AW)) dut (
        .clk, .rst, .mu_we, .mu_layer, .mu_addr, .mu_data,
        .q_clr, .q_layer, .q_we, .q_addr, .q_data,
        .start, .buckets, .bkt_base(AW'(BKT_BASE)), .key_base(AW'(KEY_BASE)),
        .theta_q(17'(TH_Q)), .inv1mt_q(20'(INV1MT)),
        .busy, .done, .n_hit, .hit_idx, .hit_w, .cmax, .n_cand,
        .trace_start, .trace_addr, .trace_done,
        .avmm_read, .avmm_write, .avmm_address, .avmm_burstcount, .avmm_writedata,
        .avmm_waitrequest, .avmm_readdatavalid, .avmm_readdata
    );

    // ---------------------------------------------------------------- DDR3 model
    logic [511:0] mem [MEMW];
    logic [AW-1:0] qa [256];
    logic [3:0]    qb [256];
    int            qr [256];
    int            qh, qt, cyc;
    logic [3:0]    rb;
    logic [31:0]   lfsr;
    assign avmm_waitrequest = (lfsr[2:0] == 3'b101) || ((qt - qh) >= 200);

    always @(posedge clk) begin
        if (rst) begin
            qh <= 0; qt <= 0; rb <= 0; cyc <= 0; lfsr <= 32'h1234_5678;
            avmm_readdatavalid <= 1'b0;
        end else begin
            cyc  <= cyc + 1;
            lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            if (avmm_read && avmm_write) begin
                $display("FAIL read and write together"); $finish;
            end
            if (avmm_read && !avmm_waitrequest) begin
                qa[qt & 255] <= avmm_address; qb[qt & 255] <= avmm_burstcount;
                qr[qt & 255] <= cyc + 40 + int'(lfsr[4:0]);
                qt <= qt + 1;
            end
            if (avmm_write && !avmm_waitrequest) mem[avmm_address] <= avmm_writedata;
            avmm_readdatavalid <= 1'b0;
            if (qh != qt && cyc >= qr[qh & 255] && lfsr[7:5] != 3'b011) begin
                avmm_readdatavalid <= 1'b1;
                avmm_readdata      <= mem[qa[qh & 255] + AW'(rb)];
                if (rb == qb[qh & 255] - 4'd1) begin rb <= 0; qh <= qh + 1; end
                else rb <= rb + 4'd1;
            end
        end
    end

    // ---------------------------------------------------------------- vectors
    logic [31:0]  mu_v  [NL * D];
    logic [31:0]  q_v   [NT * D];
    logic [83:0]  tok_v [NT];
    logic [511:0] exp_v [NT * (2 * NBEAT + 1)];
    int errs = 0, max_cyc = 0;

    task automatic step; @(posedge clk); #0.1; endtask

    initial begin
        $readmemh("mem.hex", mem);
        $readmemh("mu.hex", mu_v);
        $readmemh("q.hex", q_v);
        $readmemh("tok.hex", tok_v);
        $readmemh("exp_trace.hex", exp_v);
        {mu_we, q_clr, q_we, start, trace_start} = '0;
        repeat (5) step();
        rst = 1'b0;
        for (int i = 0; i < NL * D; i++) begin
            mu_we = 1'b1; mu_layer = 3'(i / D); mu_addr = 9'(i % D); mu_data = mu_v[i];
            step();
        end
        mu_we = 1'b0;
        for (int t = 0; t < NT; t++) begin
            int c0;
            q_layer = 3'(tok_v[t][83:80]);
            q_clr = 1'b1; step(); q_clr = 1'b0;
            for (int i = 0; i < D; i++) begin                  // reversed order with gaps
                q_we = 1'b1; q_addr = 9'(D - 1 - i); q_data = q_v[t * D + D - 1 - i];
                step();
                if (i % 7 == 3) begin q_we = 1'b0; step(); end
            end
            q_we = 1'b0;
            repeat (4) step();
            buckets = tok_v[t][79:0];
            start = 1'b1; c0 = cyc; step(); start = 1'b0;
            while (!done) step();
            if (cyc - c0 > max_cyc) max_cyc = cyc - c0;
            trace_addr = AW'(TR_BASE + 32 * t);
            trace_start = 1'b1; step(); trace_start = 1'b0;
            while (!trace_done) step();
            repeat (2) step();
            for (int r = 0; r <= 2 * NBEAT; r++) begin
                logic [511:0] got, want;
                got  = mem[TR_BASE + 32 * t + r];
                want = exp_v[t * (2 * NBEAT + 1) + r];
                if (got !== want) begin
                    errs++;
                    if (errs < 8) $display("FAIL tok %0d trace beat %0d\n  got  %h\n  want %h", t, r, got, want);
                end
            end
            begin                                              // outputs agree with the meta beat
                logic [511:0] mb;
                mb = exp_v[t * (2 * NBEAT + 1) + 2 * NBEAT];
                if (n_hit !== mb[90:88] || cmax !== mb[127:96] || n_cand !== mb[87:80]) begin
                    errs++; $display("FAIL tok %0d outputs n_hit %0d cmax %0d n_cand %0d", t, n_hit, cmax, n_cand);
                end
                for (int k = 0; k < 4; k++)
                    if (hit_idx[20*k +: 20] !== mb[128+20*k +: 20] || hit_w[17*k +: 17] !== mb[208+20*k +: 17]) begin
                        errs++; $display("FAIL tok %0d hit %0d idx %0d w %0d", t, k, hit_idx[20*k +: 20], hit_w[17*k +: 17]);
                    end
            end
        end
        if (errs == 0) $display("PASS young_match: %0d tokens bit-exact (trace + outputs), worst match %0d cycles", NT, max_cyc);
        else $display("FAIL young_match: %0d mismatches", errs);
        $finish;
    end

    initial begin
        #4000000 $display("FAIL timeout"); $finish;
    end
endmodule
`default_nettype wire
