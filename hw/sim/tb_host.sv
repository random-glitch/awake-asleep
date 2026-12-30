// tmv_host over its Avalon slave, driven the way the System Console script drives the card:
// stream weights/scales/codes in, then one run per pass with cap_row = pass, read the captures
// back and check every row against gen_tmv.py's expect.hex; check the per-unit hash too.
// iverilog -g2012 -I $OUT -I hw/rtl -o tb hw/sim/tb_host.sv hw/board/tmv_host.sv hw/rtl/tmv.sv hw/rtl/sdp_ram.sv
`timescale 1ns/1ps
`include "params.svh"
module tb;
    localparam int U = `UNITS, NW = `NW, NL = `NL, ROWS = `ROWS, NTOK = `NTOK;
    localparam int DEPTH = `DEPTH, RDEPTH = `RDEPTH;
    logic clk = 0, rst = 1;
    always #2 clk = ~clk;

    logic [17:0] address; logic read = 0, write = 0; logic [31:0] writedata;
    logic waitrequest, readdatavalid; logic [31:0] readdata; logic led; logic [3:0] be = 4'hF;
    tmv_host #(.UNITS(U), .DEPTH(DEPTH), .RDEPTH(RDEPTH)) dut (
        .clk, .rst, .av_address(address), .av_read(read), .av_write(write), .av_writedata(writedata),
        .av_byteenable(be), .av_waitrequest(waitrequest), .av_readdata(readdata), .av_readdatavalid(readdatavalid),
        .led_busy(led), .pcie_rst(), .ext_status(32'h5A5A_0C3F));

    task automatic wr(input int w, input logic [31:0] d);
        @(posedge clk); address <= 18'(4 * w); write <= 1; writedata <= d;
        do @(posedge clk); while (waitrequest);
        write <= 0;
    endtask
    task automatic rd(input int w, output logic [31:0] d);
        @(posedge clk); address <= 18'(4 * w); read <= 1;
        do @(posedge clk); while (waitrequest);
        read <= 0;
        do @(posedge clk); while (!readdatavalid);
        d = readdata;
    endtask

    logic [39:0]  wmem [U*NL*NW];
    logic [18:0]  smem [U*NL];
    logic [199:0] cmem [NTOK*NW];
    logic [31:0]  kmem [NTOK];
    logic [17:0]  e_acc [NTOK*ROWS];
    logic [47:0]  e_y [NTOK*ROWS];
    string dir;
    int fd, bad = 0, r, a;
    logic [17:0] ea; logic [47:0] ey;
    logic [31:0] d, d1, d2, cyc;
    logic [63:0] eh [U], hh;

    initial begin
        if (!$value$plusargs("dir=%s", dir)) dir = ".";
        $readmemh({dir, "/weights.hex"}, wmem);
        $readmemh({dir, "/scales.hex"}, smem);
        $readmemh({dir, "/codes.hex"}, cmem);
        $readmemh({dir, "/ka.hex"}, kmem);
        fd = $fopen({dir, "/expect.hex"}, "r");
        for (int i = 0; i < NTOK * ROWS; i++) void'($fscanf(fd, "%h %h", e_acc[i], e_y[i]));
        $fclose(fd);
        repeat (4) @(posedge clk); rst <= 0;
        rd(0, d); if (d !== 32'hAA7E0001) begin $display("bad ID %h", d); bad++; end
        rd(6, d); if (d !== 32'h5A5A_0C3F) begin $display("bad ext_status %h", d); bad++; end
        for (int u = 0; u < U; u++) begin
            wr('h18, u); wr('h19, 0);
            be = 0; wr('h1001, 32'hFFFF_FFFF); wr('h2000, 32'hFFFF_FFFF); be = 4'hF;  // empty beats: dropped
            for (int i = 0; i < NL * NW; i++) begin
                wr('h1000 + 2 * (i % 2048), wmem[u*NL*NW + i][31:0]);
                wr('h1000 + 2 * (i % 2048) + 1, 32'(wmem[u*NL*NW + i][39:32]));
            end
            wr('h1A, u); wr('h1B, 0);
            for (int i = 0; i < NL; i++) wr('h2000 + i, 32'(smem[u*NL + i]));
        end
        wr('h11, 0); wr('h12, NW); wr('h13, NL); wr('h15, `ADJ);
        for (int t = 0; t < NTOK; t++) begin
            wr('h1C, 0);
            for (int j = 0; j < NW; j++) begin
                for (int k = 0; k < 7; k++) wr('h2800 + 8 * j + k, 32'(cmem[t*NW + j] >> (32 * k)));
                wr('h2800 + 8 * j + 7, 0);
            end
            wr('h14, kmem[t]);
            for (int u = 0; u < U; u++) eh[u] = 0;
            for (int p = 0; p < NL; p++) begin
                wr('h16, p); wr('h10, 1);
                do rd(1, d); while (d[0]);
                repeat (8) @(posedge clk);                       // capture pipeline
                rd(3, d); if (d != NL) begin $display("tok %0d: %0d passes", t, d); bad++; end
                rd(2, cyc);
                for (int u = 0; u < U; u++) begin
                    a = 'h4000 + 128 * (u / 9) + 8 * (u % 9);
                    r = u + U * p;
                    ea = (r < ROWS) ? e_acc[t*ROWS + r] : 18'h0;  // rows past ROWS: zero weights
                    ey = (r < ROWS) ? e_y[t*ROWS + r] : 48'h0;
                    eh[u] = {eh[u][56:0], eh[u][63:57]} ^ {ea, 46'b0} ^ {16'b0, ey};
                    rd(a, d); rd(a + 1, d1); rd(a + 2, d2);
                    if (r < ROWS && (d[17:0] !== ea || {d2[15:0], d1} !== ey)) begin
                        if (bad < 10) $display("tok %0d row %0d: acc %h y %h, want %h %h", t, r,
                            d[17:0], {d2[15:0], d1}, ea, ey);
                        bad++;
                    end
                    if (p == NL - 1) begin
                        rd(a + 3, d); rd(a + 4, d1); hh = {d1, d};
                        if (hh !== eh[u]) begin
                            if (bad < 10) $display("tok %0d unit %0d: hash %h want %h", t, u, hh, eh[u]);
                            bad++;
                        end
                    end
                end
            end
        end
        $display("%s: host path, %0d tokens x %0d rows, %0d mismatches; %0d busy cycles a run",
                 bad ? "FAIL" : "PASS", NTOK, ROWS, bad, cyc);
        $finish;
    end
endmodule
