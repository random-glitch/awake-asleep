// Testbench for hw/rtl/pkm_router.sv against golden vectors from hw/sim/gen_pkm.py (aa/intref.py).
// iverilog -g2012 -I $OUT -I hw/rtl -o tb_pkm hw/sim/tb_pkm.sv hw/rtl/pkm_router.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
`timescale 1ns/1ps
`default_nettype none
`include "pkm_params.svh"
module tb;
    localparam int PK = `PK, P = `P, NCASES = `NCASES;
    localparam int PKW = $clog2(PK);

    logic clk = 0, rst = 1;
    always #2 clk = ~clk;

    logic               exp_we = 0;
    logic        [11:0] exp_wa = 0;
    logic signed [25:0] exp_wd = 0;
    logic               start = 0, sc_valid = 0, sc_ready, busy, done, out_valid;
    logic signed [31:0] sc_data = 0;
    logic [$clog2(P)-1:0] out_k;
    logic [2*PKW-1:0]   out_slot;
    logic [31:0]        out_gate;

    pkm_router #(.PK(PK), .P(P), .SW(32)) dut (
        .clk, .rst,
        .exp_we, .exp_waddr(exp_wa), .exp_wdata(exp_wd),
        .start, .sc_valid, .sc_data, .sc_ready, .busy, .done,
        .out_valid, .out_k, .out_slot, .out_gate
    );

    logic [25:0] t_exp [2049];
    logic [31:0] scores [NCASES * 2 * PK];
    logic [2*PKW-1:0] exp_slot [NCASES * P];
    logic [31:0]      exp_gate [NCASES * P];

    int errs = 0, cur_case = 0, got_p = 0, cyc = 0, tot_cyc = 0;

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (!rst && out_valid) begin
            int idx;
            idx = cur_case * P + got_p;
            if (out_k !== got_p[$clog2(P)-1:0] || out_slot !== exp_slot[idx] || out_gate !== exp_gate[idx]) begin
                $display("FAIL case %0d k=%0d: got k=%0d slot=%0d gate=%0d | exp slot=%0d gate=%0d",
                         cur_case, got_p, out_k, out_slot, out_gate, exp_slot[idx], exp_gate[idx]);
                errs++;
            end
            got_p <= got_p + 1;
        end
    end

    initial begin
        int fd, i, c, t0;
        logic [23:0] sl_tmp;
        logic [31:0] gt_tmp;

        $readmemh("t_exp.hex", t_exp);
        $readmemh("scores.hex", scores);
        fd = $fopen("expect.hex", "r");
        if (!fd) $fatal(1, "cannot open expect.hex");
        for (i = 0; i < NCASES * P; i++) begin
            if ($fscanf(fd, "%h %h", sl_tmp, gt_tmp) != 2) $fatal(1, "short expect.hex");
            exp_slot[i] = sl_tmp[2*PKW-1:0];
            exp_gate[i] = gt_tmp;
        end
        $fclose(fd);

        repeat (4) @(posedge clk);
        rst <= 0;
        @(posedge clk);

        // Load T_EXP table
        for (i = 0; i < 2049; i++) begin
            @(posedge clk); exp_we <= 1; exp_wa <= i[11:0]; exp_wd <= $signed(t_exp[i]);
        end
        @(posedge clk); exp_we <= 0;
        @(posedge clk);

        for (c = 0; c < NCASES; c++) begin
            cur_case = c;
            got_p = 0;
            t0 = cyc;
            @(posedge clk); start <= 1;
            @(posedge clk); start <= 0;

            // Stream both halves with valid/ready handshaking (plus bubbles on odd cases)
            for (i = 0; i < 2 * PK; i++) begin
                if ((c & 1) && (i % 19 == 5)) begin
                    sc_valid <= 0;
                    @(posedge clk);
                end
                sc_valid <= 1; sc_data <= $signed(scores[c * 2 * PK + i]);
                do @(posedge clk); while (!sc_ready);
            end
            sc_valid <= 0;

            do @(posedge clk); while (!done);
            @(posedge clk); // let NBA update of got_p from final out_valid settle
            tot_cyc = tot_cyc + (cyc - t0 - 1);
            if (got_p != P) begin
                $display("FAIL case %0d: got %0d outputs, expected %0d", c, got_p, P);
                errs++;
            end
        end

        if (errs == 0)
            $display("PASS: pkm_router (%0d heads, PK=%0d, P=%0d), 0 mismatches; avg %0d cycles/head",
                     NCASES, PK, P, tot_cyc / NCASES);
        else
            $fatal(1, "FAIL: pkm_router had %0d mismatches", errs);
        $finish;
    end
endmodule
`default_nettype wire
