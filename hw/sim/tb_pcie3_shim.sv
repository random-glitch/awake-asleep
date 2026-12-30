// tb_pcie3_shim: pcie3_txs_shim against behavioural Read/Write Data Movers.
// Host memory is a byte array; the read mover answers each descriptor with 256-bit bursts of
// random size (1..16 lines) in a random order across descriptors; the write mover reads its
// source in random bursts. Checks: read data returns in command order and matches host memory;
// written bytes land at the right addresses; posted writes stay in descriptor order.
`timescale 1ns/1ps
`default_nettype none

// stand-in for altera_mf dcfifo (show-ahead, single clock domain is enough for function)
module dcfifo #(parameter intended_device_family = "", lpm_type = "", lpm_width = 8,
                lpm_numwords = 16, lpm_widthu = 4, lpm_showahead = "ON",
                overflow_checking = "ON", underflow_checking = "ON", use_eab = "ON",
                write_aclr_synch = "ON", read_aclr_synch = "ON",
                rdsync_delaypipe = 4, wrsync_delaypipe = 4) (
    input  wire aclr, input wire wrclk, input wire wrreq, input wire [lpm_width-1:0] data,
    output wire wrfull, output wire [lpm_widthu-1:0] wrusedw,
    input  wire rdclk, input wire rdreq, output wire [lpm_width-1:0] q, output wire rdempty,
    output wire rdfull, output wire [lpm_widthu-1:0] rdusedw, output wire wrempty);
    logic [lpm_width-1:0] m [lpm_numwords];
    integer wp = 0, rp = 0;
    wire [31:0] n = wp - rp;
    assign wrfull = (n == lpm_numwords);
    assign wrusedw = n[lpm_widthu-1:0];
    assign rdempty = (n == 0);
    assign q = m[rp % lpm_numwords];
    assign rdfull = wrfull; assign rdusedw = wrusedw; assign wrempty = rdempty;
    always @(posedge wrclk) if (aclr) wp <= 0; else if (wrreq) begin
        if (n == lpm_numwords) $fatal(1, "dcfifo overflow");
        m[wp % lpm_numwords] <= data; wp <= wp + 1; end
    always @(posedge rdclk) if (aclr) rp <= 0; else if (rdreq) begin
        if (n == 0) $fatal(1, "dcfifo underflow"); rp <= rp + 1; end
endmodule

module tb;
    logic clk = 0, cclk = 0, rst = 1, crst_n = 0;
    always #2.5 clk = ~clk;      // 200 MHz
    always #2.0 cclk = ~cclk;    // 250 MHz

    localparam int HM = 1 << 20; // 1 MiB of "host memory"
    byte unsigned host [HM];
    byte unsigned want [HM];     // expected host contents after writes

    // ---- DUT
    logic        txs_read = 0, txs_write = 0;
    logic [39:0] txs_address = 0;
    logic [5:0]  txs_burstcount = 0;
    logic [127:0] txs_writedata = 0;
    wire         txs_waitrequest, txs_readdatavalid;
    wire [127:0] txs_readdata;
    logic        rdm_write = 0;
    logic [12:0] rdm_address = 0;
    logic [4:0]  rdm_burstcount = 0;
    logic [255:0] rdm_writedata = 0;
    wire         rdm_waitrequest;
    logic        wrm_read = 0;
    logic [12:0] wrm_address = 0;
    logic [4:0]  wrm_burstcount = 0;
    wire         wrm_waitrequest, wrm_readdatavalid;
    wire [255:0] wrm_readdata;
    logic        rd_ready = 0, wr_ready = 0;
    wire         rd_valid, wr_valid;
    wire [159:0] rd_desc, wr_desc;
    wire [31:0]  dbg;

    pcie3_txs_shim dut (
        .clk, .rst, .txs_read, .txs_write, .txs_address, .txs_burstcount, .txs_writedata,
        .txs_waitrequest, .txs_readdatavalid, .txs_readdata,
        .rdm_write, .rdm_address, .rdm_burstcount, .rdm_writedata, .rdm_waitrequest,
        .wrm_read, .wrm_address, .wrm_burstcount, .wrm_waitrequest, .wrm_readdatavalid,
        .wrm_readdata, .core_clk(cclk), .core_rst_n(crst_n),
        .rd_desc_ready(rd_ready), .rd_desc_valid(rd_valid), .rd_desc_data(rd_desc),
        .wr_desc_ready(wr_ready), .wr_desc_valid(wr_valid), .wr_desc_data(wr_desc), .dbg);

    // ---- descriptor sinks with readyLatency 3, FIFO depth 6, ready = count < 3
    typedef logic [159:0] desc_t;   // {src[159:96], dst[95:32], dw[31:0]}
    desc_t rq[$], wq[$];
    integer rd_cnt_fifo = 0, wr_cnt_fifo = 0;
    logic [2:0] rr_sr = 0, wr_sr = 0;
    always @(posedge cclk) begin
        rr_sr <= {rr_sr[1:0], rd_ready};
        wr_sr <= {wr_sr[1:0], wr_ready};
        if (rd_valid) begin
            if (!rr_sr[2]) $fatal(1, "rd desc valid without ready 3 cycles earlier");
            if (rq.size() >= 6) $fatal(1, "rd desc fifo overflow");
            rq.push_back({rd_desc[63:0], rd_desc[127:64], 14'd0, rd_desc[145:128]});
        end
        if (wr_valid) begin
            if (!wr_sr[2]) $fatal(1, "wr desc valid without ready 3 cycles earlier");
            if (wq.size() >= 6) $fatal(1, "wr desc fifo overflow");
            wq.push_back({wr_desc[63:0], wr_desc[127:64], 14'd0, wr_desc[145:128]});
        end
        rd_ready <= (rq.size() < 3);
        wr_ready <= (wq.size() < 3);
    end

    // ---- Read Data Mover: takes up to 4 descriptors, splits each into random bursts,
    //      and issues bursts in random order (completions out of order).
    typedef logic [159:0] burst_t;  // {src, dst, lines}
    burst_t pend[$];
    integer seed = 7;
    desc_t  rd_d; integer rd_lines, rd_off, rd_n, rd_k; burst_t rd_b;
    initial begin : rdm
        @(negedge rst);
        forever begin
            @(posedge clk);
            // pull descriptors (crossing domains is fine in a TB)
            while (rq.size() > 0 && pend.size() < 40) begin
                rd_d = rq.pop_front();
                rd_lines = (int'(rd_d[31:0]) * 4 + 31) / 32;
                rd_off = 0;
                while (rd_off < rd_lines) begin
                    rd_n = 1 + ($urandom % 16);
                    if (rd_n > rd_lines - rd_off) rd_n = rd_lines - rd_off;
                    pend.push_back({64'(rd_d[159:96] + rd_off*32), 64'(rd_d[95:32] + rd_off*32), 32'(rd_n)});
                    rd_off += rd_n;
                end
            end
            if (pend.size() > 0 && ($urandom % 3 != 0)) begin
                rd_k = $urandom % pend.size();
                rd_b = pend[rd_k];
                pend.delete(rd_k);
                for (int l = 0; l < rd_b[31:0]; l++) begin
                    while ($urandom % 4 == 0) begin rdm_write <= 0; @(posedge clk); end
                    rdm_write <= 1;
                    rdm_address <= (l == 0) ? rd_b[44:32] : 13'h1fff;   // only first beat's address counts
                    rdm_burstcount <= (l == 0) ? rd_b[4:0] : 5'h1f;
                    for (int j = 0; j < 32; j++) rdm_writedata[j*8 +: 8] <= host[rd_b[159:96] + l*32 + j];
                    @(posedge clk);
                end
                rdm_write <= 0;
            end
        end
    end

    // ---- Write Data Mover: one descriptor at a time, reads source in random bursts, writes host
    integer wr_done = 0;
    desc_t wd_d; integer wd_lines, wd_off, wd_n, wd_got; byte unsigned buf_[$];
    initial begin : wrm
        @(negedge rst);
        forever begin
            @(posedge clk);
            if (wq.size() > 0) begin
                wd_d = wq.pop_front();
                wd_lines = (int'(wd_d[31:0]) * 4 + 31) / 32;
                wd_off = 0;
                buf_.delete();
                while (wd_off < wd_lines) begin
                    wd_n = 1 + ($urandom % 16);
                    wd_got = 0;
                    if (wd_n > wd_lines - wd_off) wd_n = wd_lines - wd_off;
                    wrm_read <= 1; wrm_address <= wd_d[108:96] + 13'(wd_off*32); wrm_burstcount <= wd_n[4:0];
                    @(posedge clk);
                    while (wrm_waitrequest) @(posedge clk);
                    wrm_read <= 0;
                    while (wd_got < wd_n) begin
                        @(posedge clk);
                        if (wrm_readdatavalid) begin
                            for (int j = 0; j < 32; j++) buf_.push_back(wrm_readdata[j*8 +: 8]);
                            wd_got++;
                        end
                    end
                    wd_off += wd_n;
                end
                for (int j = 0; j < int'(wd_d[31:0]) * 4; j++) host[wd_d[95:32] + j] = buf_[j];
                wr_done++;
            end
        end
    end

    // ---- aa_host-like master: random mix of read bursts (4/20/32 beats) and write bursts
    //      (8-beat + 1-beat footer), reads checked in order.
    typedef logic [95:0] rexp_t;    // {addr[95:32], beats[31:0]}
    rexp_t rexp[$];
    integer rbeat = 0, nerr = 0, nread_beats = 0, nwrites = 0;
    rexp_t e; logic [127:0] w;
    always @(posedge clk) if (txs_readdatavalid) begin
        e = rexp[0];
        for (int j = 0; j < 16; j++) w[j*8 +: 8] = host[e[95:32] + rbeat*16 + j];
        if (txs_readdata !== w) begin
            nerr++;
            if (nerr < 8) $display("READ MISMATCH addr=%h beat=%0d got=%h want=%h", e[95:32], rbeat, txs_readdata, w);
        end
        nread_beats++;
        rbeat = rbeat + 1;
        if (rbeat == int'(e[31:0])) begin rbeat = 0; void'(rexp.pop_front()); end
    end

    task automatic do_read(longint a, int beats);
        txs_read <= 1; txs_address <= 40'(a); txs_burstcount <= 6'(beats);
        rexp.push_back({64'(a), 32'(beats)});
        @(posedge clk);
        while (txs_waitrequest) @(posedge clk);
        txs_read <= 0;
    endtask
    task automatic do_write(longint a, int beats);
        logic [127:0] ww;
        for (int b = 0; b < beats; b++) begin
            for (int j = 0; j < 16; j++) begin
                ww[j*8 +: 8] = $urandom;
                want[a + b*16 + j] = ww[j*8 +: 8];
            end
            txs_write <= 1; txs_address <= 40'(a); txs_burstcount <= 6'(beats); txs_writedata <= ww;
            @(posedge clk);
            while (txs_waitrequest) @(posedge clk);
        end
        txs_write <= 0;
        nwrites++;
    endtask

    integer kind, beats; longint aa;
    initial begin
        for (int i = 0; i < HM; i++) begin host[i] = $urandom; want[i] = host[i]; end
        repeat (10) @(posedge clk);
        rst <= 0; crst_n <= 1;
        repeat (20) @(posedge clk);
        // phase 1: read stream (64 B, 320 B, 512 B) from the lower half
        for (int i = 0; i < 600; i++) begin
            kind = $urandom % 3;
            beats = (kind == 0) ? 4 : (kind == 1) ? 20 : 32;
            aa = (longint'($urandom % (HM/2 - 1024)) & ~64'h3f);
            do_read(aa, beats);
            if ($urandom % 5 == 0) repeat ($urandom % 20) @(posedge clk);
        end
        // phase 2: writes (128 B + 16 B footer) to the upper half, interleaved with reads
        for (int i = 0; i < 300; i++) begin
            aa = HM/2 + (longint'($urandom % (HM/2 - 4096)) & ~64'h7f);
            do_write(aa, 8);
            do_write(aa + 1024, 1);
            if ($urandom % 2) do_read(longint'($urandom % (HM/2 - 1024)) & ~64'h3f, 32);
        end
        repeat (20000) @(posedge clk);
        if (rexp.size() != 0) begin $display("FAIL: %0d reads never completed", rexp.size()); nerr++; end
        if (wr_done != nwrites) begin $display("FAIL: %0d/%0d writes done", wr_done, nwrites); nerr++; end
        for (int i = HM/2; i < HM; i++) if (host[i] !== want[i]) begin
            nerr++; if (nerr < 16) $display("WRITE MISMATCH at %h got %h want %h", i, host[i], want[i]);
        end
        $display("read beats %0d, writes %0d, errors %0d", nread_beats, nwrites, nerr);
        if (nerr == 0) $display("PASS"); else $display("FAIL");
        $finish;
    end
    initial begin #20ms $display("FAIL: timeout"); $finish; end
endmodule
`default_nettype wire
