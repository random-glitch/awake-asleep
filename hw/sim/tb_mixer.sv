// Testbench for hw/rtl/gdr_mixer.sv (gdr_head) against golden vectors from hw/sim/gen_mixer.py
// (aa/intref.py + aa/statebits.py --rows on real e2-t2 sequences).
// iverilog -g2012 -I $OUT -I hw/rtl -o tb_mixer hw/sim/tb_mixer.sv hw/rtl/gdr_mixer.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
`timescale 1ns/1ps
`default_nettype none
`include "mixer_params.svh"
module tb #(parameter int LANES_CFG = 8);
    localparam int DK = `DK, DV = `DV, SB = `SB, NTOK = `NTOK, QSCALE = `QSCALE;
    localparam int DVW = $clog2(DV);

    logic clk = 0, rst = 1;
    always #2 clk = ~clk;

    logic               s20_we = 0, s16_we = 0, sig_we = 0, dec_we = 0;
    logic        [11:0] lut_wa = 0;
    logic signed [25:0] s20_wd = 0, s16_wd = 0, sig_wd = 0, dec_wd = 0;

    logic               tap_we = 0, in_we = 0;
    logic        [1:0]  tap_sel = 0, in_sel = 0;
    logic [DVW-1:0]     tap_addr = 0, in_addr = 0;
    logic        [63:0] tap_data = 0;
    logic signed [31:0] in_data = 0, in_a = 0, in_b = 0;
    logic               state_clr = 0, start = 0, busy, done, out_valid;
    logic [DVW-1:0]     out_addr;
    logic signed [31:0] out_data;

    gdr_head #(.DK(DK), .DV(DV), .LANES(LANES_CFG), .SB(SB), .QSCALE(QSCALE)) dut (
        .clk, .rst, .cfg_layer(1'b0), .run_layer(1'b0),
        .silu20_we(s20_we), .silu20_wa(lut_wa), .silu20_wd(s20_wd),
        .silu16_we(s16_we), .silu16_wa(lut_wa), .silu16_wd(s16_wd),
        .sig_we(sig_we),    .sig_wa(lut_wa),    .sig_wd(sig_wd),
        .dec_we(dec_we),    .dec_wa(lut_wa),    .dec_wd(dec_wd),
        .tap_we, .tap_sel, .tap_addr, .tap_data,
        .in_we, .in_sel, .in_addr, .in_data, .in_a, .in_b,
        .state_clr, .start,
        .sv_save(1'b0), .sv_load(1'b0), .sv_ack(1'b0), .sv_ovalid(), .sv_need(),
        .sv_ost(), .sv_osh(), .sv_oh(), .sv_ist('0), .sv_ish('0), .sv_ih('0),
        .busy, .done, .out_valid, .out_addr, .out_data
    );

    logic [25:0] t_s20 [2049], t_s16 [2049], t_sig [2049], t_dec [2049];
    logic [63:0] w_cq [DK], w_ck [DK], w_cv [DV];
    logic [15:0] w_onorm [DV];
    logic [31:0] v_q [NTOK * DK], v_k [NTOK * DK], v_v [NTOK * DV], v_g [NTOK * DV];
    logic [31:0] v_a [NTOK], v_b [NTOK], exp_o [NTOK * DV];

    int errs = 0, cur_t = 0, got_v = 0, cyc = 0, tot_cyc = 0;

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (!rst && out_valid) begin
            int idx;
            idx = cur_t * DV + int'(out_addr);
            if (out_addr !== got_v[DVW-1:0] || out_data !== $signed(exp_o[idx])) begin
                if (errs < 16)
                    $display("FAIL tok %0d j=%0d: got addr=%0d val=%0d | exp %0d",
                             cur_t, got_v, out_addr, out_data, $signed(exp_o[idx]));
                errs++;
            end
            got_v <= got_v + 1;
        end
    end

    initial begin
        int fd, i, t, t0;
        $readmemh("t_silu20.hex",  t_s20);
        $readmemh("t_silu16.hex",  t_s16);
        $readmemh("t_sigmoid.hex", t_sig);
        $readmemh("t_decay.hex",   t_dec);
        $readmemh("cq.hex",        w_cq);
        $readmemh("ck.hex",        w_ck);
        $readmemh("cv.hex",        w_cv);
        $readmemh("onorm.hex",     w_onorm);
        $readmemh("in_q.hex",      v_q);
        $readmemh("in_k.hex",      v_k);
        $readmemh("in_v.hex",      v_v);
        $readmemh("in_g.hex",      v_g);
        $readmemh("expect.hex",    exp_o);

        fd = $fopen("in_ab.hex", "r");
        if (!fd) $fatal(1, "cannot open in_ab.hex");
        for (t = 0; t < NTOK; t++)
            if ($fscanf(fd, "%h %h", v_a[t], v_b[t]) != 2) $fatal(1, "short in_ab.hex");
        $fclose(fd);

        repeat (4) @(posedge clk);
        rst <= 0;
        @(posedge clk);

        // Load all 4 LUTs in parallel
        for (i = 0; i < 2049; i++) begin
            @(posedge clk);
            s20_we <= 1; s16_we <= 1; sig_we <= 1; dec_we <= 1;
            lut_wa <= i[11:0];
            s20_wd <= $signed(t_s20[i]);
            s16_wd <= $signed(t_s16[i]);
            sig_wd <= $signed(t_sig[i]);
            dec_wd <= $signed(t_dec[i]);
        end
        @(posedge clk);
        s20_we <= 0; s16_we <= 0; sig_we <= 0; dec_we <= 0;

        // Load conv taps & onorm
        for (i = 0; i < DK; i++) begin
            @(posedge clk); tap_we <= 1; tap_sel <= 2'd0; tap_addr <= i[DVW-1:0]; tap_data <= w_cq[i];
            @(posedge clk); tap_we <= 1; tap_sel <= 2'd1; tap_addr <= i[DVW-1:0]; tap_data <= w_ck[i];
        end
        for (i = 0; i < DV; i++) begin
            @(posedge clk); tap_we <= 1; tap_sel <= 2'd2; tap_addr <= i[DVW-1:0]; tap_data <= w_cv[i];
            @(posedge clk); tap_we <= 1; tap_sel <= 2'd3; tap_addr <= i[DVW-1:0]; tap_data <= {48'b0, w_onorm[i]};
        end
        @(posedge clk); tap_we <= 0;

        // Clear state RAM + conv history
        @(posedge clk); state_clr <= 1;
        @(posedge clk); state_clr <= 0;
        do @(posedge clk); while (!done);
        @(posedge clk);

        // Run NTOK sequential tokens (state + conv history carry across tokens!)
        for (t = 0; t < NTOK; t++) begin
            cur_t = t;
            got_v = 0;
            for (i = 0; i < DK; i++) begin
                @(posedge clk); in_we <= 1; in_sel <= 2'd0; in_addr <= i[DVW-1:0]; in_data <= $signed(v_q[t * DK + i]);
                @(posedge clk); in_we <= 1; in_sel <= 2'd1; in_addr <= i[DVW-1:0]; in_data <= $signed(v_k[t * DK + i]);
            end
            for (i = 0; i < DV; i++) begin
                @(posedge clk); in_we <= 1; in_sel <= 2'd2; in_addr <= i[DVW-1:0]; in_data <= $signed(v_v[t * DV + i]);
                @(posedge clk); in_we <= 1; in_sel <= 2'd3; in_addr <= i[DVW-1:0]; in_data <= $signed(v_g[t * DV + i]);
            end
            @(posedge clk); in_we <= 0; in_a <= $signed(v_a[t]); in_b <= $signed(v_b[t]);
            t0 = cyc;
            @(posedge clk); start <= 1;
            @(posedge clk); start <= 0;
            do @(posedge clk); while (!done);
            @(posedge clk);
            tot_cyc = tot_cyc + (cyc - t0 - 1);
            if (got_v != DV) begin
                $display("FAIL tok %0d: got %0d outputs, expected %0d", t, got_v, DV);
                errs++;
            end
        end

        if (errs == 0)
            $display("PASS: gdr_head (%0d tokens, DK=%0d, DV=%0d, SB=%0d), 0 mismatches; avg %0d cycles/token",
                     NTOK, DK, DV, SB, tot_cyc / NTOK);
        else
            $fatal(1, "FAIL: gdr_head had %0d mismatches", errs);
        $finish;
    end
endmodule
`default_nettype wire
