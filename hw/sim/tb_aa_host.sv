`timescale 1ns/1ps
`default_nettype none

// End-to-end testbench for aa_host + pcie_dma_mover + aa_layer over BAR0 (32-bit),
// DDR3 (512-bit), and PCIe Bus-Master DMA Txs (128-bit):
//   Phase 1: PIO BAR0 load + DDR3 512b readback + PIO token inference + 0x4800 x_pack
//   Phase 2: Bulk Host-RAM -> DDR3 DMA (dma_h2d_go) + Autonomous DMA token loop (dma_tok_go)
//   Phase 3: Hybrid Hot-DDR3 + Cold-Host-RAM streaming (layers split across DDR3 & Host RAM!)
module tb;
    `include "cfg.svh"
    localparam int AW_ADDR   = 26;
    localparam logic [AW_ADDR-1:0] BASE_ADDR = 26'h0010000;
    localparam logic [AW_ADDR-1:0] LAYER_STR = AW_ADDR'(DDR_LSTR);

    logic clk = 0;
    always #2.5 clk = ~clk; // 200 MHz afi_clk

    logic        rst;
    logic [16:0] av_address;
    logic        av_read, av_write;
    logic [31:0] av_writedata, av_readdata;
    logic [3:0]  av_byteenable;
    logic        av_waitrequest, av_readdatavalid;

    logic               ddr_read, ddr_write;
    logic [AW_ADDR-1:0] ddr_address;
    logic [3:0]         ddr_burstcount;
    logic [511:0]       ddr_writedata, ddr_readdata;
    logic [63:0]        ddr_byteenable;
    logic               ddr_waitrequest, ddr_readdatavalid;

    logic         pcie_dma_read, pcie_dma_write;
    logic [39:0]  pcie_dma_address;
    logic [5:0]   pcie_dma_burstcount;
    logic [127:0] pcie_dma_writedata, pcie_dma_readdata;
    logic [15:0]  pcie_dma_byteenable;
    logic         pcie_dma_waitrequest, pcie_dma_readdatavalid;

    logic        led_busy, pcie_rst;

    aa_host #(
        .NLAYERS(NLAY_CFG), .D(D_CFG), .H(H_CFG), .DK(DK_CFG), .DV(DV_CFG),
        .R_HEADS(RH_CFG), .DQ(DQ_CFG), .PK(PK_CFG), .P(P_CFG),
        .UNITS(UNITS_CFG), .SB(SB_CFG), .VAL_BITS(VB_CFG),
        .GDR_LANES(16), .EXP_LANES(32), .QSCALE(QSCALE_CFG),
        .AW_ADDR(AW_ADDR), .TXS_AW(36), .PHYS_AW(40), .TMV_DEPTH(TMV_D_CFG), .TMV_RDEPTH(TMV_R_CFG)
    ) dut (
        .clk, .rst,
        .av_address, .av_read, .av_write, .av_writedata, .av_byteenable,
        .av_waitrequest, .av_readdata, .av_readdatavalid,
        .ddr_read, .ddr_write, .ddr_address, .ddr_burstcount,
        .ddr_writedata, .ddr_byteenable,
        .ddr_waitrequest, .ddr_readdatavalid, .ddr_readdata,
        .pcie_dma_read, .pcie_dma_write, .pcie_dma_address, .pcie_dma_burstcount,
        .pcie_dma_writedata, .pcie_dma_byteenable,
        .pcie_dma_waitrequest, .pcie_dma_readdatavalid, .pcie_dma_readdata,
        .led_busy, .pcie_rst,
        .ext_status(32'h0002_888F),
        .board_status({8'd5, 8'd166, 1'b0, 1'b1, 1'b1})
    );

    // ---------------------------------------------------------------- Behavioral 512-bit DDR3
    localparam int MAX_BEATS = 32768;
    logic [AW_ADDR-1:0] mem_addr [MAX_BEATS];
    logic [511:0]       mem_data [MAX_BEATS];
    int                 mem_used;

    logic [AW_ADDR-1:0] q_addr [256];
    logic [3:0]         q_bcnt [256];
    int                 q_rdy  [256];
    int                 q_head, q_tail, sim_cyc;
    logic [3:0]         ret_beat;
    logic [31:0]        lfsr;

    assign ddr_waitrequest = (lfsr[2:0] == 3'b101) || ((q_tail - q_head) >= 200);

    function automatic int mem_find(input logic [AW_ADDR-1:0] a);
        for (int i = 0; i < mem_used; i++)
            if (mem_addr[i] == a) return i;
        return -1;
    endfunction

    // ---------------------------------------------------------------- Behavioral 128-bit PCIe Host RAM (Txs)
    // Sparse associative store keyed by 16-byte word address [39:4] (handles full 1 TiB 40-bit physical Txs space!)
    localparam int MAX_H128 = 131072;
    logic [35:0]  h_addr [MAX_H128];
    logic [127:0] h_data [MAX_H128];
    int           h_used;

    function automatic int h_find(input logic [35:0] a);
        for (int i = 0; i < h_used; i++)
            if (h_addr[i] == a) return i;
        return -1;
    endfunction

    task automatic h_put128(input logic [39:0] byte_addr, input logic [127:0] d);
        int idx;
        logic [35:0] wa128;
        wa128 = byte_addr[39:4];
        idx = h_find(wa128);
        if (idx < 0) begin
            if (h_used >= MAX_H128) $fatal(1, "behavioral Host RAM overflow");
            h_addr[h_used] = wa128;
            h_data[h_used] = d;
            h_used = h_used + 1;
        end else begin
            h_data[idx] = d;
        end
    endtask

    function automatic logic [127:0] h_get128(input logic [39:0] byte_addr);
        int idx;
        idx = h_find(byte_addr[39:4]);
        if (idx < 0) return 128'd0;
        return h_data[idx];
    endfunction

    logic [39:0] pq_addr [256];
    logic [5:0]  pq_bcnt [256];
    int          pq_rdy  [256];
    int          pq_head, pq_tail;
    logic [5:0]  pq_beat;
    logic        pwr_active;
    logic [39:0] pwr_addr;
    logic [5:0]  pwr_rem;

    assign pcie_dma_waitrequest = (lfsr[11:9] == 3'b010) || ((pq_tail - pq_head) >= 200);

    always @(posedge clk) begin
        if (rst) begin
            q_head <= 0; q_tail <= 0; ret_beat <= 0; sim_cyc <= 0;
            mem_used <= 0;
            pq_head <= 0; pq_tail <= 0; pq_beat <= 0;
            pwr_active <= 1'b0; pwr_addr <= 40'd0; pwr_rem <= 6'd0;
            lfsr <= 32'hCAFE_BABE;
            ddr_readdatavalid      <= 1'b0;
            ddr_readdata           <= '0;
            pcie_dma_readdatavalid <= 1'b0;
            pcie_dma_readdata      <= '0;
        end else begin
            sim_cyc <= sim_cyc + 1;
            lfsr    <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};

            // ---- DDR3 writes & reads
            if (ddr_write && !ddr_waitrequest) begin
                int idx;
                if (ddr_byteenable !== 64'hFFFF_FFFF_FFFF_FFFF)
                    $fatal(1, "DDR3 write must be full 64B ECC-clean beat! got be=%0h", ddr_byteenable);
                if (ddr_burstcount !== 4'd1)
                    $fatal(1, "DDR3 host write burstcount must be 1, got %0d", ddr_burstcount);
                idx = mem_find(ddr_address);
                if (idx < 0) begin
                    if (mem_used >= MAX_BEATS) $fatal(1, "behavioral DDR3 store overflow");
                    mem_addr[mem_used] <= ddr_address;
                    mem_data[mem_used] <= ddr_writedata;
                    mem_used <= mem_used + 1;
                end else begin
                    mem_data[idx] <= ddr_writedata;
                end
            end

            if (ddr_read && !ddr_waitrequest) begin
                q_addr[q_tail & 255] <= ddr_address;
                q_bcnt[q_tail & 255] <= ddr_burstcount;
                q_rdy [q_tail & 255] <= sim_cyc + 25 + int'(lfsr[4:0]);
                q_tail               <= q_tail + 1;
            end

            ddr_readdatavalid <= 1'b0;
            if ((q_head != q_tail) && (sim_cyc >= q_rdy[q_head & 255]) && (lfsr[7:5] != 3'b011)) begin
                logic [AW_ADDR-1:0] a;
                int idx;
                a   = q_addr[q_head & 255] + AW_ADDR'(ret_beat);
                idx = mem_find(a);
                if (idx < 0) $fatal(1, "DDR3 read of unwritten address %0h!", a);
                ddr_readdatavalid <= 1'b1;
                ddr_readdata      <= mem_data[idx];
                if (ret_beat == (q_bcnt[q_head & 255] - 4'd1)) begin
                    ret_beat <= 4'd0;
                    q_head   <= q_head + 1;
                end else begin
                    ret_beat <= ret_beat + 4'd1;
                end
            end

            // ---- PCIe Txs 128-bit burst writes (check 4 KiB boundary rule!)
            if (pcie_dma_write && !pcie_dma_waitrequest) begin
                logic [39:0] waddr;
                if (!pwr_active) begin
                    if (pcie_dma_address[3:0] != 4'b0)
                        $fatal(1, "PCIe DMA write unaligned addr %010x", pcie_dma_address);
                    if (({1'b0, pcie_dma_address[11:0]} + ({7'd0, pcie_dma_burstcount} << 4)) > 13'd4096)
                        $fatal(1, "PCIe DMA write crosses 4KiB boundary! addr=%010x bcnt=%0d",
                               pcie_dma_address, pcie_dma_burstcount);
                    waddr = pcie_dma_address;
                    h_put128(waddr, pcie_dma_writedata);
                    if (pcie_dma_burstcount > 6'd1) begin
                        pwr_active <= 1'b1;
                        pwr_addr   <= pcie_dma_address + 40'd16;
                        pwr_rem    <= pcie_dma_burstcount - 6'd1;
                    end
                end else begin
                    h_put128(pwr_addr, pcie_dma_writedata);
                    pwr_addr <= pwr_addr + 40'd16;
                    if (pwr_rem == 6'd1) begin
                        pwr_active <= 1'b0;
                        pwr_rem    <= 6'd0;
                    end else begin
                        pwr_rem <= pwr_rem - 6'd1;
                    end
                end
            end

            // ---- PCIe Txs 128-bit burst reads (higher latency than DDR3 to stress ordering!)
            if (pcie_dma_read && !pcie_dma_waitrequest) begin
                if (pcie_dma_address[3:0] != 4'b0)
                    $fatal(1, "PCIe DMA read unaligned addr %010x", pcie_dma_address);
                if (({1'b0, pcie_dma_address[11:0]} + ({7'd0, pcie_dma_burstcount} << 4)) > 13'd4096)
                    $fatal(1, "PCIe DMA read crosses 4KiB boundary! addr=%010x bcnt=%0d",
                           pcie_dma_address, pcie_dma_burstcount);
                pq_addr[pq_tail & 255] <= pcie_dma_address;
                pq_bcnt[pq_tail & 255] <= pcie_dma_burstcount;
                pq_rdy [pq_tail & 255] <= sim_cyc + 80 + int'(lfsr[5:0]);
                pq_tail                <= pq_tail + 1;
            end

            pcie_dma_readdatavalid <= 1'b0;
            if ((pq_head != pq_tail) && (sim_cyc >= pq_rdy[pq_head & 255]) && (lfsr[14:12] != 3'b101)) begin
                logic [39:0] a;
                int idx;
                a   = pq_addr[pq_head & 255] + ({34'd0, pq_beat} << 4);
                idx = h_find(a[39:4]);
                if (idx < 0) $fatal(1, "PCIe Host RAM read of unwritten address %010x!", a);
                pcie_dma_readdatavalid <= 1'b1;
                pcie_dma_readdata      <= h_data[idx];
                if (pq_beat == (pq_bcnt[pq_head & 255] - 6'd1)) begin
                    pq_beat <= 6'd0;
                    pq_head <= pq_head + 1;
                end else begin
                    pq_beat <= pq_beat + 6'd1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- BAR0 bus helper tasks
    task automatic bar_wr(input logic [14:0] word_addr, input logic [31:0] data, input logic inject_empty = 1'b0);
        if (inject_empty) begin
            av_address    <= {word_addr ^ 15'h0001, 2'b00};
            av_write      <= 1'b1;
            av_read       <= 1'b0;
            av_writedata  <= 32'hDEAD_BEEF;
            av_byteenable <= 4'b0000;
            @(posedge clk);
            while (av_waitrequest) @(posedge clk);
        end
        av_address    <= {word_addr, 2'b00};
        av_write      <= 1'b1;
        av_read       <= 1'b0;
        av_writedata  <= data;
        av_byteenable <= 4'b1111;
        @(posedge clk);
        while (av_waitrequest) @(posedge clk);
        av_write      <= 1'b0;
    endtask

    task automatic bar_rd(input logic [14:0] word_addr, output logic [31:0] data);
        av_address    <= {word_addr, 2'b00};
        av_read       <= 1'b1;
        av_write      <= 1'b0;
        av_byteenable <= 4'b1111;
        @(posedge clk);
        while (av_waitrequest) @(posedge clk);
        av_read       <= 1'b0;
        while (!av_readdatavalid) @(posedge clk);
        data = av_readdata;
    endtask

    // ---------------------------------------------------------------- Test sequence
    logic [31:0]        x_in_mem  [NTOK * D_CFG];
    logic [31:0]        x_out_mem [NTOK * D_CFG];
    logic [AW_ADDR-1:0] slot_offs [NDDR_SLOTS];
    logic [511:0]       slot_beats [NDDR_SLOTS * BURST_B];
    // Define AA_HOST_YOUNG when using gen_layer.py --young vectors; older
    // host2 vectors have no young parameters and must use the default path.
`ifdef AA_HOST_YOUNG
    logic [AW_ADDR-1:0] ym_addr [NYMEM];
    logic [511:0]       ym_beat [NYMEM];
    logic [31:0]        ymu_mem [NLAY_CFG * D_CFG];
`endif
    integer fd, rc;
    int errs;
    logic [31:0] rv;
`ifdef AA_RESET_ONLY
    integer reset_high_cycles;
`endif

    localparam logic [35:0] H_XIN_BASE  = 36'h0_0000_0000; // 2 KiB
    localparam logic [35:0] H_XOUT_BASE = 36'h0_0000_1000; // 2 KiB + 16 B footer
    localparam logic [35:0] H_H2D_BASE  = 36'h0_0001_0000; // staging buffer for bulk H2D DMA
    localparam logic [35:0] H_COLD_BASE = 36'h1_4000_0000; // 5 GiB (>4 GiB proves full 36-bit/64 GiB virtual space!)
    localparam logic [9:0]  COLD_PHYS_PG = 10'h10E;       // physical 1 GiB page 0x10E = 270 GiB (>256 GiB proves 40-bit!)
    localparam logic [39:0] H_COLD_PHYS  = {COLD_PHYS_PG, 30'd0};

`ifdef AA_RESET_ONLY
    // Sample after nonblocking assignments so the reset-pulse measurement
    // observes the actual e_rst value for each clock.
    always @(posedge clk) begin
        #0.1;
        if (dut.e_rst) reset_high_cycles = reset_high_cycles + 1;
    end
`endif

    initial begin
        $readmemh("x_in.hex", x_in_mem);
        $readmemh("x_out.hex", x_out_mem);

        // Read all sparse expert beats into testbench arrays for reuse across Phases 1, 2, 3
        fd = $fopen("ddr3_slots.hex", "r");
        if (!fd) $fatal(1, "cannot open ddr3_slots.hex");
        for (int i = 0; i < NDDR_SLOTS; i++) begin
            logic [AW_ADDR-1:0] t_off;
            logic [511:0]       t_bt;
            rc = $fscanf(fd, "%h\n", t_off);
            if (rc != 1) $fatal(1, "short ddr3_slots.hex off %0d", i);
            slot_offs[i] = t_off;
            for (int b = 0; b < BURST_B; b++) begin
                rc = $fscanf(fd, "%h\n", t_bt);
                if (rc != 1) $fatal(1, "short ddr3_slots.hex beat %0d/%0d", i, b);
                slot_beats[i * BURST_B + b] = t_bt;
            end
        end
        $fclose(fd);

`ifdef AA_HOST_YOUNG
        // The golden x_out vectors include the young-neuron read.  Keep the
        // table and per-layer query means in the same sparse DDR3 model as the
        // expert rows so the host wrapper exercises the real young path.
        begin
            fd = $fopen("ymem.hex", "r");
            if (!fd) $fatal(1, "cannot open ymem.hex");
            for (int i = 0; i < NYMEM; i++) begin
                rc = $fscanf(fd, "%h %h\n", ym_addr[i], ym_beat[i]);
                if (rc != 2) $fatal(1, "short ymem.hex at %0d", i);
            end
            $fclose(fd);
            $readmemh("ymu.hex", ymu_mem);
        end
`endif

        rst = 1; h_used = 0;
        av_address = 0; av_read = 0; av_write = 0; av_writedata = 0; av_byteenable = 4'hF;
        errs = 0;
`ifdef AA_RESET_ONLY
        reset_high_cycles = 0;
`endif
        repeat (6) @(posedge clk);
        rst = 0;
        repeat (4) @(posedge clk);

        // 0. Check ID & STATUS
        bar_rd(15'h0000, rv);
        if (rv !== 32'hAA06_0007) $fatal(1, "bad ID %08x", rv);
        bar_rd(15'h0001, rv);
        $display("ID=%08x STATUS=%08x (cal=%0d init=%0d l0=%0d temp=%0dC)",
                 32'hAA06_0007, rv, rv[3], rv[2], rv[5], int'(rv[15:8]) - 128);
        if (rv[5:2] !== 4'b1011) $fatal(1, "unexpected status flags %04b", rv[5:2]);

        // 1. Load static model weights (TMV, scales, norms, LUTs, taps)
        fd = $fopen("tmv_w.hex", "r");
        if (!fd) $fatal(1, "cannot open tmv_w.hex");
        begin
            int cur_u, cur_a; cur_u = -1; cur_a = -1;
            for (int i = 0; i < NW_LOAD; i++) begin
                int u, a; logic [39:0] wd;
                rc = $fscanf(fd, "%h %h %h\n", u, a, wd);
                if (rc != 3) $fatal(1, "short tmv_w.hex");
                if (u != cur_u) begin bar_wr(15'h0014, u); cur_u = u; end
                if (a != cur_a) begin bar_wr(15'h0015, a); cur_a = a; end
                bar_wr(15'h1000, wd[31:0]);
                bar_wr(15'h1001, {24'd0, wd[39:32]});
                cur_a = a + 1;
            end
        end
        $fclose(fd);

        fd = $fopen("tmv_s.hex", "r");
        begin
            int cur_u, cur_sr; cur_u = -1; cur_sr = -1;
            for (int i = 0; i < NS_LOAD; i++) begin
                int u, sr; logic [19:0] sd;
                rc = $fscanf(fd, "%h %h %h\n", u, sr, sd);
                if (u != cur_u)   begin bar_wr(15'h0016, u);  cur_u  = u;  end
                if (sr != cur_sr) begin bar_wr(15'h0017, sr); cur_sr = sr; end
                bar_wr(15'h2000, {13'd0, sd[18:0]});
                cur_sr = sr + 1;
            end
        end
        $fclose(fd);

        fd = $fopen("norms.hex", "r");
        begin
            logic [15:0] n1_buf [NLAY_CFG * D_CFG];
            logic [15:0] n2_buf [NLAY_CFG * D_CFG];
            for (int i = 0; i < NLAY_CFG * D_CFG; i++) begin
                int li, j; logic [15:0] n1v, n2v;
                rc = $fscanf(fd, "%d %h %h %h\n", li, j, n1v, n2v);
                n1_buf[li * D_CFG + j] = n1v;
                n2_buf[li * D_CFG + j] = n2v;
            end
            for (int li = 0; li < NLAY_CFG; li++) begin
                bar_wr(15'h0011, li);
                bar_wr(15'h0018, 32'h0000_0000);
                for (int j = 0; j < D_CFG; j++) bar_wr(15'h2800, {16'd0, n1_buf[li * D_CFG + j]});
                bar_wr(15'h0018, 32'h0001_0000);
                for (int j = 0; j < D_CFG; j++) bar_wr(15'h2800, {16'd0, n2_buf[li * D_CFG + j]});
            end
        end
        $fclose(fd);

        fd = $fopen("luts.hex", "r");
        begin
            int cur_li, cur_sel, cur_h, cur_idx; cur_li = -1; cur_sel = -1; cur_h = -1; cur_idx = -1;
            for (int i = 0; i < NLUT_LOAD; i++) begin
                int li, sel, h, idx; logic [27:0] dv;
                rc = $fscanf(fd, "%d %d %d %h %h\n", li, sel, h, idx, dv);
                if (li != cur_li) begin bar_wr(15'h0011, li); cur_li = li; end
                if (sel != cur_sel || h != cur_h || idx != cur_idx) begin
                    bar_wr(15'h0019, (sel << 16) | (h << 12) | idx);
                    cur_sel = sel; cur_h = h; cur_idx = idx;
                end
                bar_wr(15'h2C00, {6'd0, dv[25:0]});
                cur_idx = idx + 1;
            end
        end
        $fclose(fd);

        fd = $fopen("taps.hex", "r");
        begin
            int cur_li, cur_sel, cur_h, cur_idx; cur_li = -1; cur_sel = -1; cur_h = -1; cur_idx = -1;
            for (int i = 0; i < NTAP_LOAD; i++) begin
                int li, sel, h, idx; logic [63:0] dv;
                rc = $fscanf(fd, "%d %d %d %h %h\n", li, sel, h, idx, dv);
                if (li != cur_li) begin bar_wr(15'h0011, li); cur_li = li; end
                if (sel != cur_sel || h != cur_h || idx != cur_idx) begin
                    bar_wr(15'h001A, (sel << 16) | (h << 12) | idx);
                    cur_sel = sel; cur_h = h; cur_idx = idx;
                end
                bar_wr(15'h3000, dv[31:0]);
                bar_wr(15'h3001, dv[63:32]);
                cur_idx = idx + 1;
            end
        end
        $fclose(fd);

        bar_wr(15'h0012, {6'd0, BASE_ADDR});
        bar_wr(15'h0013, {6'd0, LAYER_STR});

        // ================================================================
        // PHASE 1: Load first half of experts via BULK PCIe H2D DMA, second half via PIO!
        // ================================================================
        for (int i = 0; i < NDDR_SLOTS; i++) begin
            if (i < NDDR_SLOTS / 2) begin
                // Stage BURST_B 512-bit beats in Host RAM at H_H2D_BASE, then DMA -> DDR3!
                for (int b = 0; b < BURST_B; b++) begin
                    logic [511:0] bt;
                    bt = slot_beats[i * BURST_B + b];
                    for (int q = 0; q < 4; q++)
                        h_put128(H_H2D_BASE + b * 64 + q * 16, bt[q*128 +: 128]);
                end
                bar_wr(15'h001B, {6'd0, BASE_ADDR + slot_offs[i]});
                bar_wr(15'h001C, {2'd0, H_H2D_BASE});
                bar_wr(15'h001D, BURST_B);
                bar_wr(15'h0010, 32'h0000_0040); // CTRL[6] = dma_h2d_go
                do bar_rd(15'h0001, rv); while (rv[6]);
            end else begin
                bar_wr(15'h001B, {6'd0, BASE_ADDR + slot_offs[i]});
                for (int b = 0; b < BURST_B; b++) begin
                    logic [511:0] bt;
                    bt = slot_beats[i * BURST_B + b];
                    for (int w = 0; w < 16; w++)
                        bar_wr(15'h3800 + w[14:0], bt[w*32 +: 32], (i == NDDR_SLOTS/2 && b == 0 && w == 3));
                end
            end
        end
        // Also test a 13-beat (8+5: exercises BOTH 512B big burst AND 64B tail burst!) H2D DMA to scratch DDR3
        begin
            logic [AW_ADDR-1:0] scr;
            scr = 26'h020_0000;
            for (int b = 0; b < 13; b++)
                for (int q = 0; q < 4; q++)
                    h_put128(H_H2D_BASE + b * 64 + q * 16, {32'(b), 32'(q), 64'(64'hA5A5_1234_5678_9ABC + b*4 + q)});
            bar_wr(15'h001B, {6'd0, scr});
            bar_wr(15'h001C, {2'd0, H_H2D_BASE});
            bar_wr(15'h001D, 32'd13);
            bar_wr(15'h0010, 32'h0000_0040);
            do bar_rd(15'h0001, rv); while (rv[6]);
            // Read back beat 12 via PIO DDR3 readback
            bar_wr(15'h001B, {6'd0, scr + 26'd12});
            bar_wr(15'h0010, 32'h0000_0010);
            do bar_rd(15'h0001, rv); while (rv[1]);
            bar_rd(15'h4400 + 15'd3, rv);
            if (rv !== 32'd12) $fatal(1, "13-beat H2D DMA beat 12 mismatch: got %08x exp 12", rv);
            $display("PHASE 1: Bulk H2D DMA (512B + 64B tail + %0d experts) verified!", NDDR_SLOTS/2);
        end

`ifdef AA_HOST_YOUNG
        // Program the young table through the same BAR0/DDR3 path as the
        // expert rows.  ymem.hex contains absolute 512-bit word addresses.
        begin
            for (int i = 0; i < NYMEM; i++) begin
                bar_wr(15'h001B, ym_addr[i]);
                for (int w = 0; w < 16; w++)
                    bar_wr(15'h3800 + w[14:0], ym_beat[i][w*32 +: 32]);
            end
            // Load the mean-query RAM, then enable young lookup for every
            // layer.  Trace remains off because this wrapper checks x_out.
            bar_wr(15'h002F, 0);
            for (int i = 0; i < NLAY_CFG * D_CFG; i++)
                bar_wr(15'h4C00 + i[14:0], ymu_mem[i]);
            bar_wr(15'h002A, Y_BASE);
            bar_wr(15'h002B, Y_STRIDE);
            bar_wr(15'h002C, YTR_BASE);
            bar_wr(15'h002D, Y_TH);
            bar_wr(15'h002E, Y_I1);
            bar_wr(15'h0029, 32'h7fff_ffff);
        end
`endif

`ifdef AA_RESET_ONLY
        // Initialise the gdr state RAM once. e_rst resets the sequencer, but
        // state_clr is what initialises these RAM contents; do not repeat it
        // after the soft reset below.
        bar_wr(15'h0010, 32'h0000_0002);
        do bar_rd(15'h0001, rv); while (rv[0]);

        // The model and expert table are loaded. Dirty the synchronous engine
        // state and hold the force until e_rst has asserted, so the state cannot
        // simply return to idle beforehand. The shortest pulse is two
        // back-to-back CTRL writes (bit 2 set, then clear). Phase 2 below is the
        // next token and checks every output against golden x_out, proving the
        // loaded model is still bit-exact after the reset.
        @(negedge clk);
        begin
            int reset_before;
            force dut.u_eng.lst = 5'd12; // L_YOUNG
            bar_wr(15'h0010, 32'h0000_0004);
            bar_wr(15'h0010, 32'h0000_0000);
            // Start counting after the deasserting write: the check below is
            // for post-pulse high clocks, not clocks during the two writes.
            reset_before = reset_high_cycles;
            wait (dut.e_rst === 1'b1);
            @(posedge clk);
            #0.1;
            release dut.u_eng.lst;
            repeat (12) @(posedge clk);
            @(negedge clk);
            if (reset_high_cycles - reset_before < 4)
                $fatal(1, "e_rst high for only %0d clocks after shortest soft_rst pulse",
                       reset_high_cycles - reset_before);
            if (dut.u_eng.lst !== 5'd0 || dut.eng_busy !== 1'b0)
                $fatal(1, "soft reset did not clear engine state: lst=%0d busy=%0d e_rst=%b",
                       dut.u_eng.lst, dut.eng_busy, dut.e_rst);
            if (dut.e_rst !== 1'b0)
                $fatal(1, "e_rst did not deassert after stretched soft reset");
            $display("AA_RESET_ONLY: e_rst high %0d clocks; engine state clear",
                     reset_high_cycles - reset_before);
        end
`endif

        // ================================================================
        // PHASE 2: Autonomous DMA Token Cycle (dma_tok_go) — 100% DDR3
        // ================================================================
        bar_wr(15'h001E, {2'd0, H_XIN_BASE});
        bar_wr(15'h001F, {2'd0, H_XOUT_BASE});
`ifndef AA_RESET_ONLY
        bar_wr(15'h0010, 32'h0000_0002); // state_clr
        do bar_rd(15'h0001, rv); while (rv[0]);
`endif

        for (int t = 0; t < NTOK; t++) begin
            logic [127:0] ftr;
            logic [31:0]  exp_seq;
            bar_rd(15'h0009, exp_seq);
            exp_seq = exp_seq + 32'd1;
            // Stage x_in into Host RAM
            for (int q = 0; q < D_CFG / 4; q++) begin
                h_put128(H_XIN_BASE + q * 16, {
                    x_in_mem[t * D_CFG + q*4 + 3],
                    x_in_mem[t * D_CFG + q*4 + 2],
                    x_in_mem[t * D_CFG + q*4 + 1],
                    x_in_mem[t * D_CFG + q*4 + 0]
                });
            end
            // Kick autonomous DMA token!
            bar_wr(15'h0010, 32'h0000_0080); // CTRL[7] = dma_tok_go
            // Poll ONLY Host RAM completion footer (zero MMIO reads!)
            ftr = h_get128(H_XOUT_BASE + D_CFG * 4);
            while (ftr[31:0] !== exp_seq) begin
                @(posedge clk);
                ftr = h_get128(H_XOUT_BASE + D_CFG * 4);
            end
            // Verify ALL D_CFG 32-bit outputs written to Host RAM!
            for (int q = 0; q < D_CFG / 4; q++) begin
                logic [127:0] got128;
                got128 = h_get128(H_XOUT_BASE + q * 16);
                for (int lane = 0; lane < 4; lane++) begin
                    if (got128[lane*32 +: 32] !== x_out_mem[t * D_CFG + q*4 + lane]) begin
                        if (errs < 20)
                            $display("FAIL DMA tok %0d j=%0d: got %0d exp %0d",
                                     t, q*4+lane, $signed(got128[lane*32 +: 32]),
                                     $signed(x_out_mem[t * D_CFG + q*4 + lane]));
                        errs++;
                    end
                end
            end
            $display("PHASE 2 DMA tok %0d: seq=%0d cyc=%0d ddr=%0d cold=%0d (%0d errs)",
                     t, ftr[31:0], ftr[63:32], ftr[95:64], ftr[127:96], errs);
`ifdef AA_RESET_ONLY
            if (errs != 0) $fatal(1, "AA_RESET_ONLY next token had %0d mismatches", errs);
            $display("AA_RESET_ONLY PASS: reset length/state clear; next token bit-exact");
            $finish;
`endif

            // State save/restore over BAR0 after the first token: save slot A, clear, load A,
            // save slot B (must equal A), then the next token must still be bit exact.
            if (t == 0) begin
                localparam int SVN = NLAY_CFG * DK_CFG * (DV_CFG / 16) * ((H_CFG + 1) / 2);
                localparam logic [AW_ADDR-1:0] SVA = 26'h0800000, SVB = 26'h0800000 + SVN;
                int c0, sv_errs;
                bar_wr(15'h0028, {6'd0, SVA});
                c0 = mem_used;
                bar_wr(15'h0010, 32'h0000_0100);           // CTRL[8] = state_save
                do bar_rd(15'h0001, rv); while (rv[0]);
                if (mem_used - c0 != SVN) $fatal(1, "BAR0 save wrote %0d beats, want %0d", mem_used - c0, SVN);
                bar_wr(15'h0010, 32'h0000_0002);           // state_clr
                do bar_rd(15'h0001, rv); while (rv[0]);
                bar_wr(15'h0010, 32'h0000_0200);           // CTRL[9] = state_load
                do bar_rd(15'h0001, rv); while (rv[0]);
                bar_rd(15'h0002, rv);
                $display("PHASE 2 state load: %0d cycles", rv);
                bar_wr(15'h0028, {6'd0, SVB});
                bar_wr(15'h0010, 32'h0000_0100);
                do bar_rd(15'h0001, rv); while (rv[0]);
                sv_errs = 0;
                for (int b = 0; b < SVN; b++) begin
                    int ia, ib;
                    ia = mem_find(SVA + AW_ADDR'(b));
                    ib = mem_find(SVB + AW_ADDR'(b));
                    if (ia < 0 || ib < 0 || mem_data[ia] !== mem_data[ib]) sv_errs++;
                end
                $display("PHASE 2 BAR0 state save/load round trip: %0d beats, %0d mismatches", SVN, sv_errs);
                errs += sv_errs;
            end
        end
        if (errs != 0) $fatal(1, "FAIL Phase 2 DMA had %0d mismatches", errs);

        // ================================================================
        // PHASE 3: Hybrid Hot-DDR3 + Cold-Host-RAM Streaming!
        // Put Layer 0 in on-card DDR3, Layers 1..NLAY-1 in Host RAM (Txs @ H_COLD_BASE)!
        // ================================================================
        begin
            logic [AW_ADDR-1:0] hot_lim;
            hot_lim = BASE_ADDR + LAYER_STR; // Layer 0 < hot_lim (DDR3), Layer >=1 >= hot_lim (Host RAM!)
            // Remap virtual 1 GiB page 5 (H_COLD_BASE) -> physical 1 GiB page 0x10E (270 GiB = 40'h43_8000_0000!)
            // Exercises full 40-bit physical Txs address output via aa_host ptab LUT!
            bar_wr(15'h0026, 32'd5);                   // PTAB_IDX = 5 (for H_COLD_BASE = 5 GiB)
            bar_wr(15'h0027, {22'd0, COLD_PHYS_PG});   // PTAB_VAL = 0x10E (270 GiB physical GPA!)
            // Copy all cold experts (addr >= hot_lim) into physical Host RAM at H_COLD_PHYS
            for (int i = 0; i < NDDR_SLOTS; i++) begin
                logic [AW_ADDR-1:0] full_a;
                full_a = BASE_ADDR + slot_offs[i];
                if (full_a >= hot_lim) begin
                    logic [39:0] cold_ba;
                    cold_ba = H_COLD_PHYS + ({8'd0, (full_a - hot_lim), 6'd0});
                    for (int b = 0; b < BURST_B; b++) begin
                        logic [511:0] bt;
                        bt = slot_beats[i * BURST_B + b];
                        for (int q = 0; q < 4; q++)
                            h_put128(cold_ba + 40'(b * 64 + q * 16), bt[q*128 +: 128]);
                    end
                end
            end
            bar_wr(15'h0020, {6'd0, hot_lim});           // DDR_HOT_LIMIT
            bar_wr(15'h0021, H_COLD_BASE[31:0]);         // COLD_TXS_BASE lo
            bar_wr(15'h0025, {28'd0, H_COLD_BASE[35:32]}); // COLD_TXS_BASE hi (5 GiB!)
            bar_wr(15'h0010, 32'h0000_0002);       // state_clr
            do bar_rd(15'h0001, rv); while (rv[0]);

            for (int t = 0; t < NTOK; t++) begin
                logic [127:0] ftr;
                logic [31:0]  exp_seq;
                bar_rd(15'h0009, exp_seq);
                exp_seq = exp_seq + 32'd1;
                for (int q = 0; q < D_CFG / 4; q++) begin
                    h_put128(H_XIN_BASE + q * 16, {
                        x_in_mem[t * D_CFG + q*4 + 3],
                        x_in_mem[t * D_CFG + q*4 + 2],
                        x_in_mem[t * D_CFG + q*4 + 1],
                        x_in_mem[t * D_CFG + q*4 + 0]
                    });
                end
                bar_wr(15'h0010, 32'h0000_0080); // dma_tok_go
                ftr = h_get128(H_XOUT_BASE + D_CFG * 4);
                while (ftr[31:0] !== exp_seq) begin
                    @(posedge clk);
                    ftr = h_get128(H_XOUT_BASE + D_CFG * 4);
                end
                if (NLAY_CFG > 1 && (ftr[95:64] == 32'd0 || ftr[127:96] == 32'd0))
                    $fatal(1, "Hybrid test expected BOTH hot DDR3 (%0d) and cold PCIe (%0d) beats > 0!",
                           ftr[95:64], ftr[127:96]);
                for (int q = 0; q < D_CFG / 4; q++) begin
                    logic [127:0] got128;
                    got128 = h_get128(H_XOUT_BASE + q * 16);
                    for (int lane = 0; lane < 4; lane++) begin
                        if (got128[lane*32 +: 32] !== x_out_mem[t * D_CFG + q*4 + lane]) begin
                            if (errs < 20)
                                $display("FAIL HYBRID tok %0d j=%0d: got %0d exp %0d",
                                         t, q*4+lane, $signed(got128[lane*32 +: 32]),
                                         $signed(x_out_mem[t * D_CFG + q*4 + lane]));
                            errs++;
                        end
                    end
                end
                $display("PHASE 3 HYBRID tok %0d: cyc=%0d hot_ddr=%0d cold_pcie=%0d (%0d errs)",
                         t, ftr[63:32], ftr[95:64], ftr[127:96], errs);
            end
        end

        if (errs != 0) $fatal(1, "FAIL: aa_host DMA/hybrid had %0d mismatches", errs);

        // ================================================================
        // PHASE 4: Bulk DDR3 -> Host-RAM DMA (dma_d2h_go) — 128B bursts + 64B tail + odd 64B alignment
        // ================================================================
        begin
            logic [AW_ADDR-1:0] src;
            logic [39:0]        dst;
            logic [31:0]        seq0, seq1;
            int                 d2h_errs;
            src = 26'h020_0000;
            d2h_errs = 0;
            for (int a = 0; a < 2; a++) begin
                dst = (a == 0) ? 40'h00_0001_0000 : 40'h00_0001_0840; // aligned and +64B odd aligned
                bar_rd(15'h0009, seq0);
                bar_wr(15'h001B, {6'd0, src});
                bar_wr(15'h001C, dst[31:0]);
                bar_wr(15'h0022, {28'd0, dst[35:32]});
                bar_wr(15'h001D, 32'd13);              // 13 x 512b beats (odd count -> tests 64B tail)
                bar_wr(15'h0010, 32'h0000_0400);       // CTRL[10] = dma_d2h_go
                do bar_rd(15'h0001, rv); while (rv[6]);
                bar_rd(15'h0009, seq1);
                if (seq1 !== seq0 + 32'd1)
                    $fatal(1, "D2H DMA did not bump dma_seq: %0d -> %0d", seq0, seq1);
                for (int b = 0; b < 13; b++) begin
                    for (int q = 0; q < 4; q++) begin
                        logic [127:0] got, exp;
                        got = h_get128(dst + 40'(b * 64 + q * 16));
                        exp = {32'(b), 32'(q), 64'(64'hA5A5_1234_5678_9ABC + b*4 + q)};
                        if (got !== exp) begin
                            if (d2h_errs < 10)
                                $display("FAIL D2H align=%0d b=%0d q=%0d got=%032x exp=%032x", a, b, q, got, exp);
                            d2h_errs++;
                        end
                    end
                end
            end
            if (d2h_errs != 0) $fatal(1, "FAIL Phase 4 D2H DMA had %0d mismatches", d2h_errs);
            $display("PHASE 4: Bulk D2H DMA (13 beats, aligned + odd-64B aligned) verified, 0 mismatches!");
        end

        $display("PASS: aa_host v7 (H2D + D2H + Token DMA + Hybrid Hot-DDR3/Cold-Host-RAM), 0 mismatches!");
        $finish;
    end
endmodule
`default_nettype wire
