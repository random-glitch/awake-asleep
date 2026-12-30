`timescale 1ns/1ps
`default_nettype none

module tb_dma_d2h;
    localparam int D = 512, AW = 26, TAW = 36, DW = 9;
    logic clk = 0; always #2.5 clk = ~clk;
    logic rst = 1;

    logic go_h2d = 0, go_d2h = 0, go_tok = 0;
    logic [TAW-1:0] txs_addr_in = 0, xin_addr_in = 0, xout_addr_in = 0;
    logic [AW-1:0]  ddr_addr_in = 0;
    logic [23:0]    n_beats_in = 0;
    logic           busy, dma_tok_start, ddr_ptr_inc;
    logic [31:0]    dma_seq;
    logic           x_in_we;
    logic [DW-1:0]  x_in_addr, x_rd_addr;
    logic signed [31:0] x_in_data;
    logic           ddr_read, ddr_write;
    logic [AW-1:0]  ddr_address;
    logic [511:0]   ddr_writedata, ddr_readdata = 0;
    logic           ddr_waitrequest, ddr_readdatavalid = 0;
    logic           dma_read, dma_write;
    logic [TAW-1:0] dma_address;
    logic [5:0]     dma_burstcount;
    logic [127:0]   dma_writedata, dma_readdata = 0;
    logic [15:0]    dma_byteenable;
    logic           dma_waitrequest, dma_readdatavalid = 0;

    pcie_dma_mover #(.D(D), .AW_ADDR(AW), .TXS_AW(TAW)) dut (
        .clk, .rst, .go_h2d, .go_d2h, .go_tok,
        .txs_addr_in, .ddr_addr_in, .n_beats_in, .xin_addr_in, .xout_addr_in,
        .eng_busy(eng_busy), .eng_done(eng_done), .cycles_in(32'd42), .ddr_rd_cnt_in(32'd7), .cold_rd_cnt_in(32'd3),
        .busy, .dma_seq, .dma_tok_start, .ddr_ptr_inc,
        .x_in_we, .x_in_addr, .x_in_data, .x_rd_addr, .x_rd_data(x_rd_data_r),
        .ddr_read, .ddr_write, .ddr_address, .ddr_writedata,
        .ddr_waitrequest, .ddr_readdatavalid, .ddr_readdata,
        .dma_read, .dma_write, .dma_address, .dma_burstcount,
        .dma_writedata, .dma_byteenable, .dma_waitrequest, .dma_readdatavalid, .dma_readdata
    );

    logic [31:0] lfsr = 32'h1234_5678;
    logic [511:0] ddr [0:1023];
    logic [127:0] host [0:4095];
    int rd_q_lat = 0;
    logic [AW-1:0] rd_q_addr;
    logic rd_q_v = 0;
    logic wr_act = 0;
    logic [TAW-1:0] wr_addr;
    logic [5:0] wr_rem;
    logic [TAW-1:0] pq_addr [0:15];
    logic [5:0]     pq_bcnt [0:15];
    int pq_h = 0, pq_t = 0, prd_lat = 0;
    logic [5:0] prd_beat = 0;
    logic eng_busy = 0, eng_done = 0;
    int eng_cnt = 0;
    logic [31:0] xmem [0:D-1];
    logic [31:0] x_rd_data_r = 0;

    assign ddr_waitrequest = (lfsr[2:0] == 3'b101);
    assign dma_waitrequest = (lfsr[5:3] == 3'b011);

    always @(posedge clk) begin
        if (rst) begin
            ddr_readdatavalid <= 0; rd_q_v <= 0; wr_act <= 0; pq_h <= 0; pq_t <= 0; prd_beat <= 0; dma_readdatavalid <= 0;
            eng_busy <= 0; eng_done <= 0; eng_cnt <= 0;
        end else begin
            lfsr <= {lfsr[30:0], lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]};
            ddr_readdatavalid <= 0;
            dma_readdatavalid <= 0;
            eng_done <= 0;
            if (x_in_we) xmem[x_in_addr] <= x_in_data ^ 32'h0001_0001;
            x_rd_data_r <= xmem[x_rd_addr];
            if (dma_tok_start) begin eng_busy <= 1; eng_cnt <= 5; end
            else if (eng_busy) begin
                if (eng_cnt == 0) begin eng_busy <= 0; eng_done <= 1; end
                else eng_cnt <= eng_cnt - 1;
            end
            if (ddr_write && !ddr_waitrequest)
                ddr[ddr_address[9:0]] <= ddr_writedata;
            if (dma_read && !dma_waitrequest) begin
                pq_addr[pq_t & 15] <= dma_address;
                pq_bcnt[pq_t & 15] <= dma_burstcount;
                pq_t <= pq_t + 1;
            end
            if (pq_h != pq_t) begin
                if (prd_lat == 0) begin
                    logic [TAW-1:0] a;
                    a = pq_addr[pq_h & 15] + ({30'd0, prd_beat} << 4);
                    dma_readdatavalid <= 1;
                    dma_readdata <= host[a[15:4]];
                    if (prd_beat == pq_bcnt[pq_h & 15] - 1) begin
                        prd_beat <= 0; pq_h <= pq_h + 1; prd_lat <= 2 + lfsr[1:0];
                    end else begin
                        prd_beat <= prd_beat + 1; prd_lat <= lfsr[0];
                    end
                end else prd_lat <= prd_lat - 1;
            end
            if (ddr_read && !ddr_waitrequest) begin
                if (rd_q_v) $fatal(1, "unexpected pipelined ddr_read");
                rd_q_v <= 1; rd_q_addr <= ddr_address; rd_q_lat <= 3 + lfsr[1:0];
            end else if (rd_q_v) begin
                if (rd_q_lat == 0) begin
                    rd_q_v <= 0;
                    ddr_readdatavalid <= 1;
                    ddr_readdata <= ddr[rd_q_addr[9:0]];
                end else rd_q_lat <= rd_q_lat - 1;
            end
            if (dma_write && !dma_waitrequest) begin
                if (!wr_act) begin
                    if (dma_address[3:0] != 0) $fatal(1, "unaligned dma_write %h", dma_address);
                    if (({1'b0, dma_address[11:0]} + ({7'd0, dma_burstcount} << 4)) > 13'd4096)
                        $fatal(1, "4KiB crossing addr=%h bcnt=%d", dma_address, dma_burstcount);
                    host[dma_address[15:4]] <= dma_writedata;
                    if (dma_burstcount > 1) begin
                        wr_act <= 1; wr_addr <= dma_address + 16; wr_rem <= dma_burstcount - 1;
                    end
                end else begin
                    host[wr_addr[15:4]] <= dma_writedata;
                    wr_addr <= wr_addr + 16;
                    if (wr_rem == 1) wr_act <= 0; else wr_rem <= wr_rem - 1;
                end
            end
        end
    end

    task automatic run_case(input int src, input int dst, input int n);
        int s0, errs;
        for (int i = 0; i < 4096; i++) host[i] = 128'hDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF;
        s0 = dma_seq;
        @(posedge clk);
        ddr_addr_in <= src; txs_addr_in <= dst; n_beats_in <= n; go_d2h <= 1;
        @(posedge clk);
        go_d2h <= 0;
        @(posedge clk);
        while (busy) @(posedge clk);
        if (dma_seq != s0 + 1) $fatal(1, "seq mismatch %0d -> %0d", s0, dma_seq);
        errs = 0;
        for (int b = 0; b < n; b++) begin
            for (int q = 0; q < 4; q++) begin
                logic [127:0] got, exp;
                got = host[(dst + b*64 + q*16) >> 4];
                exp = ddr[(src + b) & 1023][q*128 +: 128];
                if (got !== exp) begin
                    $display("FAIL n=%0d dst=%h b=%0d q=%0d got=%h exp=%h", n, dst, b, q, got, exp);
                    errs++;
                end
            end
        end
        if (errs != 0) $fatal(1, "case failed");
        $display("PASS D2H src=%0d dst=%0h n=%0d", src, dst, n);
    endtask

    initial begin
        for (int i = 0; i < 1024; i++)
            for (int w = 0; w < 16; w++)
                ddr[i][w*32 +: 32] = 32'hA000_0000 ^ (i * 31) ^ (w * 997);
        repeat (4) @(posedge clk); rst <= 0; repeat (2) @(posedge clk);
        run_case(10, 36'h0000, 0);
        run_case(10, 36'h0000, 1);
        run_case(10, 36'h0040, 1);
        run_case(10, 36'h0000, 2);
        run_case(10, 36'h0040, 2);
        run_case(10, 36'h0000, 13);
        run_case(10, 36'h0040, 13);
        run_case(5,  36'h0FC0, 17);  // crosses 4 KiB boundary mid-transfer!
        run_case(3,  36'h1000, 177); // full 6-layer trace span!
        // H2D test (13 beats: 512B + 64B tail bursts, stresses pipelined u_fifo write!)
        begin
            int s0;
            for (int b = 0; b < 13; b++)
                for (int q = 0; q < 4; q++)
                    host[(36'h2000 + b*64 + q*16) >> 4] = {32'(b), 32'(q), 64'(64'h1122_3344_5566_7788 ^ (b*17 + q))};
            s0 = dma_seq;
            @(posedge clk); ddr_addr_in <= 200; txs_addr_in <= 36'h2000; n_beats_in <= 13; go_h2d <= 1;
            @(posedge clk); go_h2d <= 0; @(posedge clk);
            while (busy) @(posedge clk);
            if (dma_seq != s0 + 1) $fatal(1, "H2D seq mismatch");
            for (int b = 0; b < 13; b++)
                for (int q = 0; q < 4; q++)
                    if (ddr[200 + b][q*128 +: 128] !== host[(36'h2000 + b*64 + q*16) >> 4])
                        $fatal(1, "H2D mismatch b=%0d q=%0d", b, q);
            $display("PASS H2D 13 beats (pipelined u_fifo write)");
        end
        // TOK_XIN -> XOUT shift-register test (512 words + 16B footer!)
        begin
            int s0;
            for (int j = 0; j < D; j++) host[(36'h3000 + j*4) >> 4][(j & 3)*32 +: 32] = 32'h5500_0000 + j;
            s0 = dma_seq;
            @(posedge clk); xin_addr_in <= 36'h3000; xout_addr_in <= 36'h4000; go_tok <= 1;
            @(posedge clk); go_tok <= 0; @(posedge clk);
            while (busy) @(posedge clk);
            if (dma_seq != s0 + 1) $fatal(1, "TOK seq mismatch");
            for (int j = 0; j < D; j++) begin
                logic [31:0] got, exp;
                got = host[(36'h4000 + j*4) >> 4][(j & 3)*32 +: 32];
                exp = (32'h5500_0000 + j) ^ 32'h0001_0001;
                if (got !== exp) $fatal(1, "TOK mismatch j=%0d got=%08x exp=%08x", j, got, exp);
            end
            if (host[(36'h4000 + D*4) >> 4] !== {32'd3, 32'd7, 32'd42, 32'(s0 + 1)})
                $fatal(1, "TOK footer mismatch: %h", host[(36'h4000 + D*4) >> 4]);
            $display("PASS TOK_XIN/XOUT shift-register (512 words + footer)");
        end
        $display("ALL DMA MOVER TESTS PASSED (0 mismatches)!");
        $finish;
    end
endmodule
`default_nettype wire
