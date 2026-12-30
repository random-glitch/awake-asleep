// Bit-exact check of tmv against vectors from gen_tmv.py (aa/intref.py ILin).
// iverilog -g2012 -I $OUT -o tb hw/sim/tb_tmv.sv hw/rtl/tmv.sv && vvp tb +dir=$OUT
`timescale 1ns/1ps
`include "params.svh"
module tb;
    localparam int U = `UNITS, NW = `NW, NL = `NL, ROWS = `ROWS, NTOK = `NTOK;
    localparam int DEPTH = `DEPTH, RDEPTH = `RDEPTH, MAXW = 32;
    localparam int UB = (U > 1) ? $clog2(U) : 1, AW = $clog2(DEPTH), RW = $clog2(RDEPTH);
    localparam int WW = $clog2(MAXW);
    logic clk = 0, rst = 1;
    always #2 clk = ~clk;

    logic w_we = 0, s_we = 0, c_we = 0, start = 0;
    logic [UB-1:0] w_unit, s_unit;
    logic [AW-1:0] w_addr;
    logic [39:0] w_data;
    logic [RW-1:0] s_row;
    logic [18:0] s_data;
    logic [WW-1:0] c_addr;
    logic [199:0] c_data;
    logic [31:0] ka;
    logic busy, y_valid;
    logic [RW-1:0] y_row;
    logic [U*18-1:0] y_acc;
    logic [U*48-1:0] y_out;

    tmv #(.UNITS(U), .DEPTH(DEPTH), .RDEPTH(RDEPTH), .MAXW(MAXW)) dut (
        .clk, .rst, .w_we, .w_unit, .w_addr, .w_data, .s_we, .s_unit, .s_row, .s_data,
        .c_we, .c_addr, .c_data, .start, .base('0), .sbase('0), .nwords((WW+1)'(NW)), .nrows((RW+1)'(NL)),
        .ka, .adj(6'(`ADJ)), .busy, .y_valid, .y_row, .y_acc, .y_out);

    logic [39:0]  wmem [U*NL*NW];
    logic [18:0]  smem [U*NL];
    logic [199:0] cmem [NTOK*NW];
    logic [31:0]  kmem [NTOK];
    logic [17:0]  e_acc [NTOK*ROWS];
    logic [47:0]  e_y [NTOK*ROWS];
    string dir;
    int fd, bad = 0, seen, cyc0, cycles = 0, r;

    initial begin
        if (!$value$plusargs("dir=%s", dir)) dir = ".";
        $readmemh({dir, "/weights.hex"}, wmem);
        $readmemh({dir, "/scales.hex"}, smem);
        $readmemh({dir, "/codes.hex"}, cmem);
        $readmemh({dir, "/ka.hex"}, kmem);
        fd = $fopen({dir, "/expect.hex"}, "r");
        for (int i = 0; i < NTOK * ROWS; i++) void'($fscanf(fd, "%h %h", e_acc[i], e_y[i]));
        $fclose(fd);
        repeat (3) @(posedge clk);
        rst <= 0;
        for (int u = 0; u < U; u++) for (int i = 0; i < NL * NW; i++) begin
            @(posedge clk); w_we <= 1; w_unit <= u; w_addr <= i; w_data <= wmem[u*NL*NW + i];
        end
        for (int u = 0; u < U; u++) for (int i = 0; i < NL; i++) begin
            @(posedge clk); w_we <= 0; s_we <= 1; s_unit <= u; s_row <= i; s_data <= smem[u*NL + i];
        end
        @(posedge clk); s_we <= 0;
        for (int t = 0; t < NTOK; t++) begin
            for (int j = 0; j < NW; j++) begin
                @(posedge clk); c_we <= 1; c_addr <= j; c_data <= cmem[t*NW + j];
            end
            @(posedge clk); c_we <= 0; ka <= kmem[t]; start <= 1;
            @(posedge clk); start <= 0; cyc0 = $time;
            seen = 0;
            while (busy || seen < NL) begin
                @(posedge clk);
                if (y_valid) begin
                    for (int u = 0; u < U; u++) begin
                        r = u + U * y_row;
                        if (r < ROWS) begin
                            if (y_acc[18*u+:18] !== e_acc[t*ROWS + r] || y_out[48*u+:48] !== e_y[t*ROWS + r]) begin
                                if (bad < 10) $display("tok %0d row %0d: acc %h y %h, want %h %h", t, r,
                                    y_acc[18*u+:18], y_out[48*u+:48], e_acc[t*ROWS + r], e_y[t*ROWS + r]);
                                bad++;
                            end
                        end
                    end
                    seen++;
                end
                if ($time - cyc0 > 4 * (NL * NW + 100) * 4) begin $display("timeout"); $finish; end
            end
            if (seen != NL) begin $display("tok %0d: %0d passes, want %0d", t, seen, NL); bad++; end
            cycles += ($time - cyc0) / 4;
        end
        $display("%s: %0d tokens x %0d rows, %0d mismatches; %0d cycles a token (%0d issue)",
                 bad ? "FAIL" : "PASS", NTOK, ROWS, bad, cycles / NTOK, NL * NW);
        $finish;
    end
endmodule
