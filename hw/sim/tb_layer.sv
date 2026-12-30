`timescale 1ns/1ps
`default_nettype none

module tb #(parameter int GDR_LANES_CFG = 16);
    `include "cfg.svh"
    localparam int LAYW        = (NLAY_CFG > 1) ? $clog2(NLAY_CFG) : 1;
    localparam int DW          = $clog2(D_CFG);
    localparam int UB          = (UNITS_CFG > 1) ? $clog2(UNITS_CFG) : 1;
    localparam int TAW         = $clog2(TMV_D_CFG);
    localparam int TRW         = $clog2(TMV_R_CFG);
    localparam int HW_IDX      = $clog2(H_CFG);
    localparam int DVW         = $clog2(DV_CFG);
    localparam int AW_ADDR     = 26;
    localparam logic [AW_ADDR-1:0] BASE_ADDR = 26'h0100000;
    localparam logic [AW_ADDR-1:0] LAYER_STR = AW_ADDR'(DDR_LSTR);

    logic clk = 0;
    always #2 clk = ~clk;

    logic               rst;
    logic [LAYW-1:0]    cfg_layer;
    logic               w_we, s_we, norm_we, norm_sel, lut_we, tap_we;
    logic [UB-1:0]      w_unit, s_unit;
    logic [TAW-1:0]     w_addr;
    logic [39:0]        w_data;
    logic [TRW-1:0]     s_row;
    logic [18:0]        s_data;
    logic [DW-1:0]      norm_addr;
    logic signed [15:0] norm_data;
    logic [2:0]         lut_sel;
    logic [HW_IDX-1:0]  lut_head, tap_head;
    logic [11:0]        lut_addr;
    logic signed [25:0] lut_data;
    logic [1:0]         tap_sel;
    logic [DVW-1:0]     tap_addr;
    logic [63:0]        tap_data;

    logic               x_in_we;
    logic [DW-1:0]      x_in_addr, x_rd_addr;
    logic signed [31:0] x_in_data, x_rd_data;
    logic               state_clr, tok_start, busy, done;
    logic               state_save, state_load;
    logic [AW_ADDR-1:0] sv_base;
    logic               avmm_write;
    logic [511:0]       avmm_writedata;
    // State slots live above SV_REGION in the behavioral DDR3 (sparse, write-backed)
    localparam logic [AW_ADDR-1:0] SV_REGION = 26'h2000000;
    localparam int SV_BEATS = NLAY_CFG * DK_CFG * (DV_CFG / GDR_LANES_CFG) * ((H_CFG + 1) / 2);
    logic [511:0]       sv_mem [2 * SV_BEATS];   // two slots at SV_REGION
    logic               sv_wr  [2 * SV_BEATS];
    int                 sv_nwr;

    logic               avmm_read;
    // young neurons
    logic [NLAY_CFG-1:0] young_en;
    logic               ymu_we;
    logic [LAYW-1:0]    ymu_layer;
    logic [DW-1:0]      ymu_addr;
    logic signed [31:0] ymu_data;
    logic [AW_ADDR-1:0] ym_addr [NYMEM];
    logic [511:0]       ym_data [NYMEM];
    logic [511:0]       tr_mem  [NLAY_CFG * 32];
    logic [511:0]       tr_exp  [(YOUNG ? NTOK : 1) * NLAY_CFG * 17];
    int                 tr_nwr;
    logic [AW_ADDR-1:0] avmm_address;
    logic [3:0]         avmm_burstcount;
    logic               avmm_waitrequest;
    logic               avmm_readdatavalid;
    logic [511:0]       avmm_readdata;

    aa_layer #(
        .NLAYERS(NLAY_CFG), .D(D_CFG), .H(H_CFG), .DK(DK_CFG), .DV(DV_CFG),
        .R_HEADS(RH_CFG), .DQ(DQ_CFG), .PK(PK_CFG), .P(P_CFG),
        .UNITS(UNITS_CFG), .SB(SB_CFG), .VAL_BITS(VB_CFG),
        .GDR_LANES(GDR_LANES_CFG), .EXP_LANES(32), .QSCALE(QSCALE_CFG),
        .AW_ADDR(AW_ADDR), .TMV_DEPTH(TMV_D_CFG), .TMV_RDEPTH(TMV_R_CFG)
    ) dut (
        .clk, .rst,
        .cfg_layer,
        .w_we, .w_unit, .w_addr, .w_data,
        .s_we, .s_unit, .s_row, .s_data,
        .norm_we, .norm_sel, .norm_addr, .norm_data,
        .lut_we, .lut_sel, .lut_head, .lut_addr, .lut_data,
        .tap_we, .tap_head, .tap_sel, .tap_addr, .tap_data,
        .x_in_we, .x_in_addr, .x_in_data, .x_rd_addr, .x_rd_data,
        .state_clr, .tok_start, .ddr_base(BASE_ADDR), .ddr_layer_stride(LAYER_STR), .busy, .done,
        .state_save, .state_load, .sv_base,
        .young_en, .young_trace_en(YOUNG != 0), .young_base(AW_ADDR'(Y_BASE)), .young_stride(AW_ADDR'(Y_STRIDE)),
        .young_trace_base(AW_ADDR'(YTR_BASE)), .young_theta(17'(Y_TH)), .young_inv1mt(20'(Y_I1)),
        .ymu_we, .ymu_layer, .ymu_addr, .ymu_data,
        .avmm_read, .avmm_address, .avmm_burstcount,
        .avmm_waitrequest,
        .avmm_ddr3_waitrequest(avmm_waitrequest), .avmm_readdatavalid, .avmm_readdata,
        .avmm_write, .avmm_writedata
    );

    // ---------------------------------------------------------------- Sparse behavioral DDR3 EMIF
    logic [AW_ADDR-1:0] ddr_slot_off [NDDR_SLOTS];
    logic [511:0]       ddr_beats    [NDDR_SLOTS * BURST_B];

    logic [AW_ADDR-1:0] q_addr [256];
    logic [3:0]         q_bcnt [256];
    int                 q_rdy  [256];
    int                 q_head, q_tail, sim_cyc;
    logic [3:0]         ret_beat;
    logic [31:0]        lfsr;

    assign avmm_waitrequest = (lfsr[2:0] == 3'b101) || ((q_tail - q_head) >= 200);

    function automatic int find_ym(input logic [AW_ADDR-1:0] ad);   // ymem.hex is sorted by address
        int lo, hi, mid;
        lo = 0; hi = NYMEM - 1;
        while (lo <= hi) begin
            mid = (lo + hi) / 2;
            if (ym_addr[mid] == ad) return mid;
            if (ym_addr[mid] < ad) lo = mid + 1; else hi = mid - 1;
        end
        return -1;
    endfunction

    function automatic int find_slot(input logic [AW_ADDR-1:0] off);
        for (int i = 0; i < NDDR_SLOTS; i++)
            if (ddr_slot_off[i] == off) return i;
        return -1;
    endfunction

    always @(posedge clk) begin
        if (rst) begin
            q_head <= 0; q_tail <= 0; ret_beat <= 0; sim_cyc <= 0;
            lfsr <= 32'h1234_5678;
            avmm_readdatavalid <= 1'b0;
            avmm_readdata      <= '0;
        end else begin
            sim_cyc <= sim_cyc + 1;
            lfsr    <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};

            if (avmm_write && !avmm_waitrequest && YOUNG != 0 && avmm_address >= AW_ADDR'(YTR_BASE)
                    && avmm_address < AW_ADDR'(YTR_BASE + NLAY_CFG * 32)) begin
                if (avmm_read) $fatal(1, "DDR3 read and write in the same cycle");
                tr_mem[avmm_address - AW_ADDR'(YTR_BASE)] = avmm_writedata;
                tr_nwr = tr_nwr + 1;
            end else if (avmm_write && !avmm_waitrequest) begin
                if (avmm_address < SV_REGION || avmm_address >= SV_REGION + 2 * SV_BEATS)
                    $fatal(1, "DDR3 write outside state region: %0h", avmm_address);
                if (avmm_read) $fatal(1, "DDR3 read and write in the same cycle");
                sv_mem[avmm_address - SV_REGION] = avmm_writedata;
                sv_wr [avmm_address - SV_REGION] = 1'b1;
                sv_nwr = sv_nwr + 1;
            end
            if (avmm_read && !avmm_waitrequest) begin
                q_addr[q_tail & 255] <= avmm_address;
                q_bcnt[q_tail & 255] <= avmm_burstcount;
                q_rdy [q_tail & 255] <= sim_cyc + 40 + int'(lfsr[4:0]);
                q_tail               <= q_tail + 1;
            end

            avmm_readdatavalid <= 1'b0;
            if ((q_head != q_tail) && (sim_cyc >= q_rdy[q_head & 255]) && (lfsr[7:5] != 3'b011)) begin
                logic [AW_ADDR-1:0] off;
                int sidx;
                avmm_readdatavalid <= 1'b1;
                if (q_addr[q_head & 255] >= SV_REGION) begin
                    logic [AW_ADDR-1:0] sa;
                    sa = q_addr[q_head & 255] + AW_ADDR'(ret_beat);
                    if (sa >= SV_REGION + 2 * SV_BEATS || !sv_wr[sa - SV_REGION])
                        $fatal(1, "state load read unwritten word %0h", sa);
                    avmm_readdata <= sv_mem[sa - SV_REGION];
                end else if (YOUNG != 0 && q_addr[q_head & 255] >= AW_ADDR'(Y_BASE)) begin
                    int yi;
                    yi = find_ym(q_addr[q_head & 255] + AW_ADDR'(ret_beat));
                    if (yi < 0) $fatal(1, "young read of unknown word %0h", q_addr[q_head & 255] + AW_ADDR'(ret_beat));
                    avmm_readdata <= ym_data[yi];
                end else begin
                    off  = q_addr[q_head & 255] - BASE_ADDR;
                    sidx = find_slot(off);
                    if (sidx < 0) $fatal(1, "DDR3 requested unexpected offset %0h (addr %0h)", off, q_addr[q_head & 255]);
                    avmm_readdata <= ddr_beats[sidx * BURST_B + int'(ret_beat)];
                end
                if (ret_beat == (q_bcnt[q_head & 255] - 4'd1)) begin
                    ret_beat <= 4'd0;
                    q_head   <= q_head + 1;
                end else begin
                    ret_beat <= ret_beat + 4'd1;
                end
            end
        end
    end

    // ---------------------------------------------------------------- Vector storage & test runner
    logic [31:0] x_in_mem  [NTOK * D_CFG];
    logic [31:0] x_out_mem [NTOK * D_CFG];

    integer fd, rc;
    int errs, tot_cyc;

    initial begin
        // Load sparse DDR3 expert table
        fd = $fopen("ddr3_slots.hex", "r");
        if (!fd) $fatal(1, "cannot open ddr3_slots.hex");
        for (int i = 0; i < NDDR_SLOTS; i++) begin
            logic [AW_ADDR-1:0] tmp_off;
            logic [511:0]       tmp_b;
            rc = $fscanf(fd, "%h\n", tmp_off);
            if (rc != 1) $fatal(1, "short ddr3_slots.hex slot off %0d", i);
            ddr_slot_off[i] = tmp_off;
            for (int b = 0; b < BURST_B; b++) begin
                rc = $fscanf(fd, "%h\n", tmp_b);
                if (rc != 1) $fatal(1, "short ddr3_slots.hex beat %0d/%0d", i, b);
                ddr_beats[i * BURST_B + b] = tmp_b;
            end
        end
        $fclose(fd);

        $readmemh("x_in.hex", x_in_mem);
        $readmemh("x_out.hex", x_out_mem);
        tr_nwr = 0;
        if (YOUNG != 0) begin
            fd = $fopen("ymem.hex", "r");
            if (!fd) $fatal(1, "cannot open ymem.hex");
            for (int i = 0; i < NYMEM; i++) begin
                logic [AW_ADDR-1:0] ta; logic [511:0] tb;
                rc = $fscanf(fd, "%h %h\n", ta, tb);
                if (rc != 2) $fatal(1, "short ymem.hex at %0d", i);
                ym_addr[i] = ta; ym_data[i] = tb;
            end
            $fclose(fd);
            $readmemh("ytrace.hex", tr_exp);
        end

        rst       = 1;
        cfg_layer = 0;
        w_we      = 0; w_unit = 0; w_addr = 0; w_data = 0;
        s_we      = 0; s_unit = 0; s_row  = 0; s_data = 0;
        norm_we   = 0; norm_sel = 0; norm_addr = 0; norm_data = 0;
        lut_we    = 0; lut_sel = 0; lut_head = 0; lut_addr = 0; lut_data = 0;
        tap_we    = 0; tap_head = 0; tap_sel = 0; tap_addr = 0; tap_data = 0;
        x_in_we   = 0; x_in_addr = 0; x_in_data = 0; x_rd_addr = 0;
        state_clr = 0; tok_start = 0;
        young_en  = '0; ymu_we = 0; ymu_layer = 0; ymu_addr = 0; ymu_data = 0;
        state_save = 0; state_load = 0; sv_base = SV_REGION; sv_nwr = 0;
        for (int b = 0; b < 2 * SV_BEATS; b++) sv_wr[b] = 1'b0;
        errs      = 0; tot_cyc = 0;

        repeat (5) @(posedge clk);
        rst = 0;
        @(posedge clk);

        // 1. Load tmv weights
        fd = $fopen("tmv_w.hex", "r");
        if (!fd) $fatal(1, "cannot open tmv_w.hex");
        for (int i = 0; i < NW_LOAD; i++) begin
            int u, a; logic [39:0] wd;
            rc = $fscanf(fd, "%h %h %h\n", u, a, wd);
            if (rc != 3) $fatal(1, "short tmv_w.hex at %0d", i);
            w_we <= 1'b1; w_unit <= UB'(u); w_addr <= TAW'(a); w_data <= wd;
            @(posedge clk);
        end
        w_we <= 1'b0;
        $fclose(fd);

        // 2. Load tmv scales
        fd = $fopen("tmv_s.hex", "r");
        if (!fd) $fatal(1, "cannot open tmv_s.hex");
        for (int i = 0; i < NS_LOAD; i++) begin
            int u, sr; logic [19:0] sd;
            rc = $fscanf(fd, "%h %h %h\n", u, sr, sd);
            if (rc != 3) $fatal(1, "short tmv_s.hex at %0d", i);
            s_we <= 1'b1; s_unit <= UB'(u); s_row <= TRW'(sr); s_data <= sd[18:0];
            @(posedge clk);
        end
        s_we <= 1'b0;
        $fclose(fd);
        repeat (4) @(posedge clk);  // flush tmv 2-stage write broadcast tree

        // 3. Load n1 & n2 norms across all layers
        fd = $fopen("norms.hex", "r");
        if (!fd) $fatal(1, "cannot open norms.hex");
        for (int i = 0; i < NLAY_CFG * D_CFG; i++) begin
            int li, j; logic [15:0] n1v, n2v;
            rc = $fscanf(fd, "%d %h %h %h\n", li, j, n1v, n2v);
            if (rc != 4) $fatal(1, "short norms.hex at %0d", i);
            cfg_layer <= LAYW'(li);
            norm_we <= 1'b1; norm_sel <= 1'b0; norm_addr <= DW'(j); norm_data <= $signed(n1v);
            @(posedge clk);
            norm_we <= 1'b1; norm_sel <= 1'b1; norm_addr <= DW'(j); norm_data <= $signed(n2v);
            @(posedge clk);
        end
        norm_we <= 1'b0;
        $fclose(fd);

        // 4. Load LUTs (shared + per-layer decay)
        fd = $fopen("luts.hex", "r");
        if (!fd) $fatal(1, "cannot open luts.hex");
        for (int i = 0; i < NLUT_LOAD; i++) begin
            int li, sel, h, idx; logic [27:0] dv;
            rc = $fscanf(fd, "%d %d %d %h %h\n", li, sel, h, idx, dv);
            if (rc != 5) $fatal(1, "short luts.hex at %0d", i);
            cfg_layer <= LAYW'(li);
            lut_we <= 1'b1; lut_sel <= sel[2:0]; lut_head <= HW_IDX'(h);
            lut_addr <= idx[11:0]; lut_data <= $signed(dv[25:0]);
            @(posedge clk);
        end
        lut_we <= 1'b0;
        $fclose(fd);

        // 5. Load conv taps & onorm across all layers
        fd = $fopen("taps.hex", "r");
        if (!fd) $fatal(1, "cannot open taps.hex");
        for (int i = 0; i < NTAP_LOAD; i++) begin
            int li, sel, h, idx; logic [63:0] dv;
            rc = $fscanf(fd, "%d %d %d %h %h\n", li, sel, h, idx, dv);
            if (rc != 5) $fatal(1, "short taps.hex at %0d", i);
            cfg_layer <= LAYW'(li);
            tap_we <= 1'b1; tap_sel <= sel[1:0]; tap_head <= HW_IDX'(h);
            tap_addr <= DVW'(idx); tap_data <= dv;
            @(posedge clk);
        end
        tap_we <= 1'b0;
        $fclose(fd);

        // 5b. Young: per-layer mean query mu, then switch young on for every layer
        if (YOUNG != 0) begin
            logic [31:0] mu_mem [NLAY_CFG * D_CFG];
            $readmemh("ymu.hex", mu_mem);
            for (int i = 0; i < NLAY_CFG * D_CFG; i++) begin
                ymu_we <= 1'b1; ymu_layer <= LAYW'(i / D_CFG); ymu_addr <= DW'(i % D_CFG);
                ymu_data <= $signed(mu_mem[i]);
                @(posedge clk);
            end
            ymu_we <= 1'b0;
            young_en <= '1;
        end

        // 6. Clear recurrent states
        state_clr <= 1'b1;
        @(posedge clk);
        state_clr <= 1'b0;
        while (!done) @(posedge clk);
        @(posedge clk);

        // 7. Stream NTOK consecutive tokens through the ENTIRE layer!
        for (int t = 0; t < NTOK; t++) begin
            int cyc;
            for (int j = 0; j < D_CFG; j++) begin
                x_in_we <= 1'b1; x_in_addr <= DW'(j); x_in_data <= $signed(x_in_mem[t * D_CFG + j]);
                @(posedge clk);
            end
            x_in_we <= 1'b0;
            @(posedge clk);

            cyc = 0;
            tok_start <= 1'b1;
            @(posedge clk);
            tok_start <= 1'b0;
            cyc++;
            while (!done) begin
                @(posedge clk);
                cyc++;
                if (cyc > 300000 * NLAY_CFG)
                    $fatal(1, "timeout on tok %0d (lay=%0d lst=%0d step=%0d)", t, dut.cur_layer, dut.lst, dut.step);
            end
            @(posedge clk);
            tot_cyc += cyc;

            // Read back x_ram[0..D-1] and compare BIT FOR BIT against golden x_out!
            for (int j = 0; j < D_CFG; j++) begin
                x_rd_addr <= DW'(j);
                @(posedge clk);
                @(posedge clk);
                if (x_rd_data !== $signed(x_out_mem[t * D_CFG + j])) begin
                    if (errs < 20)
                        $display("FAIL tok %0d j=%0d: got %0d exp %0d",
                                 t, j, x_rd_data, $signed(x_out_mem[t * D_CFG + j]));
                    errs++;
                end
            end
            if (YOUNG != 0) begin
                int nh;
                nh = 0;
                for (int l = 0; l < NLAY_CFG; l++)
                    for (int b = 0; b < 17; b++)
                        if (tr_mem[l * 32 + b] !== tr_exp[(t * NLAY_CFG + l) * 17 + b]) begin
                            if (errs < 20) $display("FAIL tok %0d layer %0d trace beat %0d\n got %h\n exp %h", t, l, b,
                                                    tr_mem[l * 32 + b], tr_exp[(t * NLAY_CFG + l) * 17 + b]);
                            errs++;
                        end
                for (int l = 0; l < NLAY_CFG; l++) nh += int'(tr_exp[(t * NLAY_CFG + l) * 17 + 16][91:88]);
                $display("tok %0d: %0d young hits across %0d layers, trace beats written %0d", t, nh, NLAY_CFG, tr_nwr);
            end
            $display("tok %0d done in %0d cycles (%0d mismatches so far)", t, cyc, errs);

            // State save/restore round trip after token SV_AT: save slot A, clear, load A, save slot B (must equal A word for word), then keep going --
            // the remaining tokens must still match the golden outputs bit for bit.
            if (t == ((NTOK - 1) / 2)) begin
                int c;
                sv_base <= SV_REGION;
                state_save <= 1'b1; @(posedge clk); state_save <= 1'b0;
                c = 0;
                while (!done) begin @(posedge clk); c++; if (c > 2000000) $fatal(1, "save timeout lst=%0d", dut.lst); end
                @(posedge clk);
                $display("state save: %0d cycles, %0d beats written", c, sv_nwr);
                if (sv_nwr != SV_BEATS) $fatal(1, "save wrote %0d beats, want %0d", sv_nwr, SV_BEATS);

                // (No perturbing token: the sparse DDR3 model only holds the golden run's experts.
                //  The clear below zeroes every state word, so later tokens only match if load restores.)
                state_clr <= 1'b1; @(posedge clk); state_clr <= 1'b0;
                while (!done) @(posedge clk);
                @(posedge clk);

                state_load <= 1'b1; @(posedge clk); state_load <= 1'b0;
                c = 0;
                while (!done) begin @(posedge clk); c++; if (c > 2000000) $fatal(1, "load timeout lst=%0d", dut.lst); end
                @(posedge clk);
                $display("state load: %0d cycles", c);

                sv_base <= SV_REGION + AW_ADDR'(SV_BEATS);
                state_save <= 1'b1; @(posedge clk); state_save <= 1'b0;
                while (!done) @(posedge clk);
                @(posedge clk);
                for (int b = 0; b < SV_BEATS; b++)
                    if (sv_mem[b] !== sv_mem[SV_BEATS + b]) begin
                        if (errs < 20) $display("FAIL state round trip beat %0d differs", b);
                        errs++;
                    end
                $display("state round trip: %0d mismatching beats so far", errs);
            end
        end

        if (errs != 0) $fatal(1, "FAIL: aa_layer had %0d mismatches", errs);
        $display("PASS: aa_layer (%0d layers x %0d tokens, D=%0d, PK=%0d, VB=%0d, SB=%0d, UNITS=%0d), 0 mismatches; avg %0d cycles/tok",
                 NLAY_CFG, NTOK, D_CFG, PK_CFG, VB_CFG, SB_CFG, UNITS_CFG, tot_cyc / NTOK);
        $finish;
    end
endmodule
`default_nettype wire
