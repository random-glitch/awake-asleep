`timescale 1ns/1ps
`default_nettype none

// Fast standalone unit test for pcie_dma_mover:
//   1) Bulk Host RAM -> DDR3 (1, 5, 8, 13, 32 beats; aligned + unaligned 64B offsets; heavy stalls)
//   2) Full autonomous token cycle (x_in Host->x_ram -> eng_done -> x_out x_ram->Host + 16B footer)
module tb;
    localparam int D       = 512;
    localparam int AW_ADDR = 26;
    localparam int DW      = $clog2(D);

    logic clk = 0;
    always #2.5 clk = ~clk;

    logic                rst;
    logic                go_h2d, go_d2h, go_tok;
    logic [29:0]         txs_addr_in, xin_addr_in, xout_addr_in;
    logic [AW_ADDR-1:0]  ddr_addr_in;
    logic [23:0]         n_beats_in;
    logic                eng_busy, eng_done;
    logic [31:0]         cycles_in, ddr_rd_cnt_in, cold_rd_cnt_in;
    logic                busy, dma_tok_start, ddr_ptr_inc;
    logic [31:0]         dma_seq;
    logic                x_in_we;
    logic [DW-1:0]       x_in_addr, x_rd_addr;
    logic signed [31:0]  x_in_data, x_rd_data;
    logic                ddr_read, ddr_write, ddr_waitrequest;
    logic                ddr_readdatavalid;
    logic [AW_ADDR-1:0]  ddr_address;
    logic [511:0]        ddr_writedata, ddr_readdata;
    logic                dma_read, dma_write, dma_waitrequest, dma_readdatavalid;
    logic [29:0]         dma_address;
    logic [5:0]          dma_burstcount;
    logic [127:0]        dma_writedata, dma_readdata;
    logic [15:0]         dma_byteenable;

    pcie_dma_mover #(.D(D), .AW_ADDR(AW_ADDR), .TXS_AW(30)) dut (.*);

    // Mock x_ram (1-cycle synchronous read, matching aa_layer.u_x_ram)
    logic signed [31:0] x_ram [D];
    always_ff @(posedge clk) begin
        if (x_in_we) x_ram[x_in_addr] <= x_in_data;
        x_rd_data <= x_ram[x_rd_addr];
    end

    // Mock engine: on dma_tok_start, transform x_ram[j] <= x_ram[j] ^ 32'h5A5A_0000 + j, pulse eng_done
    int eng_cnt;
    always_ff @(posedge clk) begin
        eng_done <= 1'b0;
        if (rst) begin
            eng_busy <= 1'b0; eng_cnt <= 0;
        end else if (dma_tok_start) begin
            eng_busy <= 1'b1; eng_cnt <= 20;
            for (int j = 0; j < D; j++) x_ram[j] <= x_ram[j] ^ (32'h5A5A_0000 + j);
        end else if (eng_busy) begin
            if (eng_cnt == 1) begin
                eng_busy <= 1'b0;
                eng_done <= 1'b1;
            end
            eng_cnt <= eng_cnt - 1;
        end
    end

    // Mock Host RAM (64 KiB = 4096 x 128-bit) and DDR3 (1024 x 512-bit)
    logic [127:0] hmem [0:4095];
    logic [511:0] dmem [0:1023];
    logic [31:0]  lfsr;
    int           sim_cyc;

    logic [29:0] rq_addr [64];
    logic [5:0]  rq_bcnt [64];
    int          rq_rdy  [64];
    int          rq_h, rq_t;
    logic [5:0]  rq_beat;
    logic        wr_act;
    logic [29:0] wr_addr;
    logic [5:0]  wr_rem;

    assign ddr_waitrequest = (lfsr[2:0] == 3'b101);
    assign dma_waitrequest = (lfsr[6:4] == 3'b011);

    always_ff @(posedge clk) begin
        if (rst) begin
            lfsr <= 32'h1234_5678; sim_cyc <= 0;
            rq_h <= 0; rq_t <= 0; rq_beat <= 0;
            wr_act <= 0; wr_addr <= 0; wr_rem <= 0;
            dma_readdatavalid <= 0; dma_readdata <= 0;
        end else begin
            sim_cyc <= sim_cyc + 1;
            lfsr    <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
            if (ddr_write && !ddr_waitrequest) dmem[ddr_address[9:0]] <= ddr_writedata;
            if (dma_read && !dma_waitrequest) begin
                if (({1'b0, dma_address[11:0]} + ({7'd0, dma_burstcount} << 4)) > 13'd4096)
                    $fatal(1, "4KiB read cross! addr=%08x bcnt=%0d", dma_address, dma_burstcount);
                rq_addr[rq_t & 63] <= dma_address;
                rq_bcnt[rq_t & 63] <= dma_burstcount;
                rq_rdy [rq_t & 63] <= sim_cyc + 15 + int'(lfsr[3:0]);
                rq_t               <= rq_t + 1;
            end
            dma_readdatavalid <= 0;
            if ((rq_h != rq_t) && (sim_cyc >= rq_rdy[rq_h & 63]) && (lfsr[9:8] != 2'b11)) begin
                logic [29:0] a;
                a = rq_addr[rq_h & 63] + ({24'd0, rq_beat} << 4);
                dma_readdatavalid <= 1'b1;
                dma_readdata      <= hmem[a[15:4]];
                if (rq_beat == rq_bcnt[rq_h & 63] - 6'd1) begin
                    rq_beat <= 0; rq_h <= rq_h + 1;
                end else rq_beat <= rq_beat + 6'd1;
            end
            if (dma_write && !dma_waitrequest) begin
                if (!wr_act) begin
                    if (({1'b0, dma_address[11:0]} + ({7'd0, dma_burstcount} << 4)) > 13'd4096)
                        $fatal(1, "4KiB write cross! addr=%08x bcnt=%0d", dma_address, dma_burstcount);
                    hmem[dma_address[15:4]] <= dma_writedata;
                    if (dma_burstcount > 6'd1) begin
                        wr_act  <= 1'b1;
                        wr_addr <= dma_address + 30'd16;
                        wr_rem  <= dma_burstcount - 6'd1;
                    end
                end else begin
                    hmem[wr_addr[15:4]] <= dma_writedata;
                    wr_addr <= wr_addr + 30'd16;
                    if (wr_rem == 6'd1) begin wr_act <= 0; wr_rem <= 0; end
                    else wr_rem <= wr_rem - 6'd1;
                end
            end
        end
    end

    task automatic run_h2d(input logic [29:0] src, input logic [AW_ADDR-1:0] dst, input int n);
        int ptr_incs;
        ptr_incs = 0;
        txs_addr_in <= src; ddr_addr_in <= dst; n_beats_in <= n;
        go_h2d <= 1'b1; @(posedge clk); go_h2d <= 1'b0;
        @(posedge clk);
        while (busy) begin
            if (ddr_ptr_inc) ptr_incs++;
            @(posedge clk);
        end
        if (ptr_incs != n) $fatal(1, "H2D n=%0d: ddr_ptr_inc=%0d", n, ptr_incs);
        for (int b = 0; b < n; b++) begin
            logic [511:0] exp;
            for (int q = 0; q < 4; q++) exp[q*128 +: 128] = hmem[(src >> 4) + b*4 + q];
            if (dmem[(dst + b) & 1023] !== exp)
                $fatal(1, "H2D FAIL n=%0d b=%0d: got %h exp %h", n, b, dmem[(dst + b) & 1023], exp);
        end
        $display("  H2D PASS: src=0x%05x dst=%0d n=%0d beats (seq=%0d)", src, dst, n, dma_seq);
    endtask

    initial begin
        rst = 1; go_h2d = 0; go_d2h = 0; go_tok = 0;
        ddr_readdatavalid = 0; ddr_readdata = '0;
        txs_addr_in = 0; ddr_addr_in = 0; n_beats_in = 0;
        xin_addr_in = 0; xout_addr_in = 0;
        cycles_in = 32'd183631; ddr_rd_cnt_in = 32'd2800; cold_rd_cnt_in = 32'd560;
        for (int i = 0; i < 4096; i++) hmem[i] = {32'(i), 32'(~i), 64'(64'hF00D_CAFE_0000_0000 + i)};
        repeat (5) @(posedge clk);
        rst = 0;
        repeat (3) @(posedge clk);

        // 1. H2D tests: 1, 5, 8, 13 (big+tail), 37 (unaligned start -> 64B -> 512B -> 64B!), 64
        run_h2d(30'h00000, 26'd0,   1);
        run_h2d(30'h00040, 26'd10,  5);
        run_h2d(30'h00200, 26'd20,  8);
        run_h2d(30'h00400, 26'd40,  13);
        run_h2d(30'h00140, 26'd100, 37); // unaligned 0x140 -> 3x64B to 0x200, then 4x512B, then 2x64B!
        run_h2d(30'h02000, 26'd200, 64);

        // 2. Autonomous token DMA cycle (2 back-to-back tokens!)
        for (int t = 0; t < 2; t++) begin
            logic [31:0] exp_seq;
            exp_seq = dma_seq + 32'd1;
            xin_addr_in  <= 30'h04000;
            xout_addr_in <= 30'h05000;
            for (int q = 0; q < D/4; q++) begin
                hmem[(30'h04000 >> 4) + q] = {
                    32'((t+1)*10000 + q*4 + 3),
                    32'((t+1)*10000 + q*4 + 2),
                    32'((t+1)*10000 + q*4 + 1),
                    32'((t+1)*10000 + q*4 + 0)
                };
            end
            go_tok <= 1'b1; @(posedge clk); go_tok <= 1'b0;
            while (hmem[(30'h05000 + D*4) >> 4][31:0] !== exp_seq) @(posedge clk);
            if (hmem[(30'h05000 + D*4) >> 4] !== {cold_rd_cnt_in, ddr_rd_cnt_in, cycles_in, exp_seq})
                $fatal(1, "Footer mismatch: got %h", hmem[(30'h05000 + D*4) >> 4]);
            for (int q = 0; q < D/4; q++) begin
                logic [127:0] got;
                got = hmem[(30'h05000 >> 4) + q];
                for (int l = 0; l < 4; l++) begin
                    logic [31:0] exp_v;
                    exp_v = ((t+1)*10000 + q*4 + l) ^ (32'h5A5A_0000 + q*4 + l);
                    if (got[l*32 +: 32] !== exp_v)
                        $fatal(1, "TOK %0d x_out[%0d] mismatch: got %08x exp %08x", t, q*4+l, got[l*32 +: 32], exp_v);
                end
            end
            $display("  TOK %0d DMA PASS: x_in -> eng -> x_out (2KB) + footer verified! (seq=%0d)", t, exp_seq);
        end
        $display("PASS: tb_pcie_dma all H2D + TOK DMA tests passed with 0 errors!");
        $finish;
    end
endmodule
`default_nettype wire
