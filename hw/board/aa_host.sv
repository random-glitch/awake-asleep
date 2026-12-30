// aa_host: Avalon-MM register, 512-bit DDR3, and 128-bit PCIe Bus-Master DMA wrapper around aa_layer.
// Runs in the DDR3 EMIF afi_clk (200 MHz) domain so aa_layer talks directly to DDR3 with zero CDC.
//
// Register / stream word map (byte address = 4 * word, 17-bit byte address = 128 KiB window;
// pcie1.Cra sits at BAR0 + 0x20000..0x23FFF inside the same 256 KiB BAR0):
//   0x0000 R  ID               = 32'hAA06_0007 (v7: + bulk DDR3->Host D2H DMA CTRL[10]; v6: + young neurons, 0x0029-0x002F + YMU stream; v5: + mixer state save/load, CTRL[9:8] + SV_BASE; v4: 64-bit 1GiB-hugepage DMA)
//   0x0001 R  STATUS           : [0] eng_busy, [1] ddr_host_busy (PIO or DMA), [2] ddr_init_done,
//                                [3] ddr_cal_success, [4] ddr_cal_fail, [5] pcie_l0, [6] dma_busy,
//                                [15:8] tsd_code (deg C = code - 128), [23:16] tsd_samples
//   0x0002 R  CYCLES           : cycles of the last tok_start / state_clr run
//   0x0003 R  CFG0             : {8'(NLAYERS), 8'(UNITS), 16'(D)}
//   0x0004 R  CFG1             : {8'(SB), 8'(VAL_BITS), 16'(PK)}
//   0x0005 R  CFG2             : {16'(TMV_RDEPTH), 16'(TMV_DEPTH)}
//   0x0006 R  EXT_STATUS       : board PCIe link status (resynchronized)
//   0x0007 R  DDR_RD_CNT       : 512-bit hot on-card DDR3 beats returned during the last token
//   0x0008 R  COLD_RD_CNT      : 512-bit cold Host-RAM PCIe DMA beats returned during the last token
//   0x0009 R  DMA_SEQ          : increments on every completed bulk DMA or autonomous DMA token
//
//   0x0010 W  CTRL             : [0] tok_start (pulse), [1] state_clr (pulse),
//                                [2] soft_rst (level), [3] pcie_rst (level),
//                                [4] ddr_rd_go (pulse), [5] ddr_wr_go (pulse),
//                                [6] dma_h2d_go (pulse: Host RAM -> DDR3 bulk DMA),
//                                [7] dma_tok_go (pulse: x_in DMA -> run -> x_out + footer DMA),
//                                [8] state_save (pulse: all mixer state -> DDR3 at SV_BASE),
//                                [9] state_load (pulse: DDR3 at SV_BASE -> all mixer state),
//                                [10] dma_d2h_go (pulse: DDR3 -> Host RAM bulk DMA)
//   0x0011 W  CFG_LAYER        : layer select for norm, decay lut, tap loads
//   0x0012 W  DDR_BASE         : layer 0 expert table base (26-bit 512b word addr)
//   0x0013 W  DDR_LAYER_STRIDE : per-layer expert table stride (26-bit 512b words)
//   0x0014 W  W_UNIT           : tmv weight target unit
//   0x0015 W  W_ADDR           : tmv weight word address (auto-increments)
//   0x0016 W  S_UNIT           : tmv scale target unit
//   0x0017 W  S_ROW            : tmv scale row address (auto-increments)
//   0x0018 W  NORM_PTR         : [DW-1:0] addr, [16] sel (0=n1, 1=n2); auto-inc addr
//   0x0019 W  LUT_CFG          : [11:0] addr, [15:12] head, [18:16] sel; auto-inc addr
//   0x001A W  TAP_CFG          : [DVW-1:0] addr, [15:12] head, [17:16] sel; auto-inc addr
//   0x001B W  DDR_PTR          : 26-bit 512b word address for host/DMA DDR3 R/W (auto-inc)
//   0x001C W  DMA_TXS_ADDR     : low 32-bit Txs byte addr (64B aligned) for dma_h2d_go
//   0x001D W  DMA_BEATS        : 24-bit count of 512-bit beats for dma_h2d_go
//   0x001E W  DMA_XIN_ADDR     : low 32-bit Txs byte addr (64B aligned) for x_in in dma_tok_go
//   0x001F W  DMA_XOUT_ADDR    : low 32-bit Txs byte addr (128B aligned) for x_out + 16B footer
//   0x0020 W  DDR_HOT_LIMIT    : 26-bit 512b word threshold (default all-1s = 100% DDR3);
//                                lay_avmm_addr >= DDR_HOT_LIMIT streams via PCIe Txs from Host RAM
//   0x0028 W  SV_BASE          : 26-bit 512b word address of the state slot for state_save/load
//                                (NLAYERS*DK*(DV/GDR_LANES)*ceil(H/2) beats; must sit below DDR_HOT_LIMIT)
//   0x0029 W  YOUNG_EN         : [NLAYERS-1:0] per-layer young lookup enable, [31] trace enable
//   0x002A W  YOUNG_BASE       : layer 0 young table (buckets at +bucket, keys at +2^20 + 8*idx)
//   0x002B W  YOUNG_STRIDE     : per-layer young table stride (512b words)
//   0x002C W  YOUNG_TRACE_BASE : trace (16 qc beats + meta beat) at +32*layer, written per token
//   0x002D W  YOUNG_THETA      : [16:0] fire threshold, F16 cosine
//   0x002E W  YOUNG_INV1MT     : [19:0] round(65536 / (1 - theta))
//   0x002F W  YMU_PTR          : flat layer*D + j index into the mean-query RAM (auto-inc); engine idle only
//                                (young value rows live in the expert table at slot 2^18 + idx: DDR_LAYER_STRIDE
//                                 must cover 2 * PK^2 rows)
//   0x0021 W  COLD_TXS_BASE    : low 32-bit Txs byte base for cold expert table (64B aligned)
//   0x0022 W  DMA_TXS_ADDR_HI  : upper bits [TXS_AW-1:32] for DMA_TXS_ADDR (default 0)
//   0x0023 W  DMA_XIN_ADDR_HI  : upper bits [TXS_AW-1:32] for DMA_XIN_ADDR (default 0)
//   0x0024 W  DMA_XOUT_ADDR_HI : upper bits [TXS_AW-1:32] for DMA_XOUT_ADDR (default 0)
//   0x0025 W  COLD_TXS_BASE_HI : upper bits [TXS_AW-1:32] for COLD_TXS_BASE (default 0)
//   0x0026 W  PTAB_IDX         : 6-bit index into 64-entry 1 GiB virtual->physical page LUT (auto-inc)
//   0x0027 W  PTAB_VAL         : 10-bit physical 1 GiB page number (GPA[39:30]) for ptab[PTAB_IDX]
//
//   0x1000-0x1FFF W  TMV weight stream : even=w[31:0], odd=w[39:32]+write, W_ADDR++
//   0x2000-0x27FF W  TMV scale stream  : each word writes s[18:0], S_ROW++
//   0x2800-0x2BFF W  RMSNorm stream    : each word writes norm[15:0], NORM_PTR++
//   0x2C00-0x2FFF W  LUT stream        : each word writes lut[25:0], LUT_ADDR++
//   0x3000-0x37FF W  Tap/onorm stream  : even=tap[31:0], odd=tap[63:32]+write, TAP_ADDR++
//   0x3800-0x3FFF W  512b DDR3 stream  : wa[3:0] 0..14 stage wbuf; 15 commits 512b beat & DDR_PTR++
//   0x4000-0x43FF RW x_ram[0..D-1]     : token residual F16 input (W) / exact 32b output (R)
//   0x4400-0x440F R  ddr_rbuf[0..15]   : 16 x 32b words from last host 512b DDR3 read
//   0x4C00-0x4FFF W  YMU stream        : each word writes mu[YMU_PTR] (F16), YMU_PTR++
//   0x4800-0x49FF R  x_pack[0..D/2-1]  : packed 2x signed 16b F10 {x[2k+1]>>>6, x[2k]>>>6}
`default_nettype none

module aa_host #(
    parameter int NLAYERS    = 6,
    parameter int D          = 512,
    parameter int H          = 4,
    parameter int DK         = 128,
    parameter int DV         = 128,
    parameter int R_HEADS    = 4,
    parameter int DQ         = 128,
    parameter int PK         = 512,
    parameter int P          = 28,
    parameter int UNITS      = 64,
    parameter int SB         = 10,
    parameter int VAL_BITS   = 4,
    parameter int GDR_LANES  = 16,
    parameter int EXP_LANES  = 32,
    parameter int QSCALE     = 5793,
    parameter int AW_ADDR    = 26,
    parameter int TXS_AW     = 36,
    parameter int PHYS_AW    = 40,
    parameter int TMV_DEPTH  = 8192,
    parameter int TMV_RDEPTH = 1024,
    parameter int LAYW       = (NLAYERS > 1) ? $clog2(NLAYERS) : 1,
    parameter int DW         = $clog2(D),
    parameter int UB         = (UNITS > 1) ? $clog2(UNITS) : 1,
    parameter int TAW        = $clog2(TMV_DEPTH),
    parameter int TRW        = $clog2(TMV_RDEPTH),
    parameter int HW_IDX     = $clog2(H),
    parameter int DVW        = $clog2(DV)
) (
    input  wire                   clk,
    input  wire                   rst,
    // ---- 32-bit Avalon-MM host register slave (BAR0 0x00000..0x1FFFF / JTAG)
    input  wire  [16:0]           av_address,        // byte address (128 KiB)
    input  wire                   av_read,
    input  wire                   av_write,
    input  wire  [31:0]           av_writedata,
    input  wire  [3:0]            av_byteenable,
    output logic                  av_waitrequest,
    output logic [31:0]           av_readdata,
    output logic                  av_readdatavalid,
    // ---- 512-bit Avalon-MM DDR3 master (word-addressed, full 64B beats)
    output logic                  ddr_read,
    output logic                  ddr_write,
    output logic [AW_ADDR-1:0]    ddr_address,
    output logic [3:0]            ddr_burstcount,
    output logic [511:0]          ddr_writedata,
    output logic [63:0]           ddr_byteenable,
    input  wire                   ddr_waitrequest,
    input  wire                   ddr_readdatavalid,
    input  wire  [511:0]          ddr_readdata,
    // ---- 128-bit Avalon-MM PCIe Bus-Master DMA (40-bit direct physical Txs = 1 TiB via 64x1GiB LUT)
    output logic                  pcie_dma_read,
    output logic                  pcie_dma_write,
    output logic [PHYS_AW-1:0]    pcie_dma_address,
    output logic [5:0]            pcie_dma_burstcount,
    output logic [127:0]          pcie_dma_writedata,
    output logic [15:0]           pcie_dma_byteenable,
    input  wire                   pcie_dma_waitrequest,
    input  wire                   pcie_dma_readdatavalid,
    input  wire  [127:0]          pcie_dma_readdata,
    // ---- Board status & control
    output logic                  led_busy,
    output logic                  pcie_rst,
    input  wire  [31:0]           ext_status,        // PCIe link status (async)
    input  wire  [18:0]           board_status       // {tsd_n[7:0], tsd_last[7:0], cal_fail, cal_success, init_done}
);
    // ---------------------------------------------------------------- Engine wiring
    logic               e_rst, soft_rst;
    logic [2:0]         soft_rst_hold;
    logic [LAYW-1:0]    cfg_layer;
    logic               w_we, s_we, norm_we, norm_sel, lut_we, tap_we;
    logic               pio_x_in_we;
    logic [UB-1:0]      w_unit, s_unit;
    logic [TAW-1:0]     w_addr, wptr;
    logic [39:0]        w_data;
    logic [31:0]        wlo;
    logic [TRW-1:0]     s_row, sptr;
    logic [18:0]        s_data;
    logic [DW-1:0]      norm_addr, norm_ptr;
    logic signed [15:0] norm_data;
    logic [2:0]         lut_sel;
    logic [HW_IDX-1:0]  lut_head, tap_head;
    logic [11:0]        lut_addr, lut_ptr;
    (* maxfan = 16 *) logic signed [25:0] lut_data;
    logic [1:0]         tap_sel;
    logic [DVW-1:0]     tap_addr, tap_ptr;
    logic [63:0]        tap_data;
    logic [31:0]        tlo;
    logic [DW-1:0]      pio_x_in_addr, pio_x_rd_addr;
    logic signed [31:0] pio_x_in_data, x_rd_data;
    logic               state_clr, pio_tok_start, eng_busy, eng_done;
    logic               state_save, state_load;
    logic [AW_ADDR-1:0] sv_base;
    logic               lay_avmm_write;
    logic [511:0]       lay_avmm_wdata;
    logic [AW_ADDR-1:0] ddr_base, ddr_layer_stride;
    logic [NLAYERS-1:0] young_en;
    logic               young_trace_en, ymu_we;
    logic [AW_ADDR-1:0] young_base, young_stride, young_trace_base;
    logic [16:0]        young_theta;
    logic [19:0]        young_inv1mt;
    logic [LAYW+DW-1:0] ymu_ptr, ymu_wi;
    logic signed [31:0] ymu_data;

    logic               lay_avmm_read, lay_avmm_ddr3_only;
    logic [AW_ADDR-1:0] lay_avmm_addr, lay_fx_addr;
    logic [3:0]         lay_avmm_bcnt;
    logic               lay_waitrequest, lay_ddr3_waitrequest, lay_readdatavalid;
    logic [511:0]       lay_readdata;

    // ---------------------------------------------------------------- DMA Mover wiring
    logic               dma_go_h2d, dma_go_d2h, dma_go_tok, dma_busy, dma_tok_start, dma_ddr_ptr_inc;
    logic [31:0]        dma_seq;
    logic [TXS_AW-1:0]  dma_txs_addr, dma_xin_addr, dma_xout_addr, cold_txs_base;
    logic [23:0]        dma_beats;
    logic [AW_ADDR-1:0] ddr_hot_limit;
    logic [5:0]         ptab_idx;
    logic [PHYS_AW-31:0] ptab [0:63]; // 64 x 1 GiB virtual->physical GPA[39:30] scatter-gather LUT

    logic               dma_x_in_we;
    logic [DW-1:0]      dma_x_in_addr, dma_x_rd_addr;
    logic signed [31:0] dma_x_in_data;

    logic               dma_ddr_read, dma_ddr_write;
    logic [AW_ADDR-1:0] dma_ddr_address;
    logic [511:0]       dma_ddr_writedata;

    logic               mov_dma_read, mov_dma_write;
    logic [TXS_AW-1:0]  mov_dma_address;
    logic [5:0]         mov_dma_burstcount;
    logic [127:0]       mov_dma_writedata;
    logic [15:0]        mov_dma_byteenable;

    logic [31:0]        cycles, ddr_rd_cnt, cold_rd_cnt;

    // A registered CTRL write can make soft_rst one clock wide. Keep e_rst
    // asserted for at least four clocks after that shortest possible pulse.
    always_ff @(posedge clk) begin
        if (rst) begin
            soft_rst_hold <= 3'd0;
            e_rst         <= 1'b1;
        end else if (soft_rst) begin
            soft_rst_hold <= 3'd4;
            e_rst         <= 1'b1;
        end else if (soft_rst_hold != 3'd0) begin
            soft_rst_hold <= soft_rst_hold - 3'd1;
            e_rst         <= 1'b1;
        end else begin
            e_rst <= 1'b0;
        end
    end

    wire                tok_start_any = pio_tok_start | dma_tok_start;
    wire                x_in_we_mux   = dma_busy ? dma_x_in_we   : pio_x_in_we;
    wire [DW-1:0]       x_in_addr_mux = dma_busy ? dma_x_in_addr : pio_x_in_addr;
    wire signed [31:0]  x_in_data_mux = dma_busy ? dma_x_in_data : pio_x_in_data;
    wire [DW-1:0]       x_rd_addr_mux = dma_busy ? dma_x_rd_addr : pio_x_rd_addr;

    aa_layer #(
        .NLAYERS(NLAYERS), .D(D), .H(H), .DK(DK), .DV(DV),
        .R_HEADS(R_HEADS), .DQ(DQ), .PK(PK), .P(P),
        .UNITS(UNITS), .SB(SB), .VAL_BITS(VAL_BITS),
        .GDR_LANES(GDR_LANES), .EXP_LANES(EXP_LANES), .QSCALE(QSCALE),
        .AW_ADDR(AW_ADDR), .TMV_DEPTH(TMV_DEPTH), .TMV_RDEPTH(TMV_RDEPTH)
    ) u_eng (
        .clk, .rst(e_rst),
        .cfg_layer,
        .w_we, .w_unit, .w_addr, .w_data,
        .s_we, .s_unit, .s_row, .s_data,
        .norm_we, .norm_sel, .norm_addr, .norm_data,
        .lut_we, .lut_sel, .lut_head, .lut_addr, .lut_data,
        .tap_we, .tap_head, .tap_sel, .tap_addr, .tap_data,
        .x_in_we(x_in_we_mux), .x_in_addr(x_in_addr_mux), .x_in_data(x_in_data_mux),
        .x_rd_addr(x_rd_addr_mux), .x_rd_data(x_rd_data),
        .state_clr, .tok_start(tok_start_any), .ddr_base, .ddr_layer_stride,
        .state_save, .state_load, .sv_base,
        .young_en, .young_trace_en, .young_base, .young_stride, .young_trace_base,
        .young_theta, .young_inv1mt,
        .ymu_we, .ymu_layer(LAYW'(ymu_wi >> DW)), .ymu_addr(ymu_wi[DW-1:0]), .ymu_data,
        .avmm_write(lay_avmm_write), .avmm_writedata(lay_avmm_wdata),
        .busy(eng_busy), .done(eng_done),
        .avmm_read(lay_avmm_read), .avmm_address(lay_avmm_addr), .avmm_burstcount(lay_avmm_bcnt),
        .avmm_waitrequest(lay_waitrequest),
        .avmm_ddr3_waitrequest(lay_ddr3_waitrequest),
        .avmm_readdatavalid(lay_readdatavalid),
        .avmm_readdata(lay_readdata),
        .avmm_ddr3_only(lay_avmm_ddr3_only),
        .avmm_fx_addr(lay_fx_addr)
    );
    assign led_busy = eng_busy | dma_busy;

    logic [AW_ADDR-1:0] ddr_ptr, ddr_req_addr;

    pcie_dma_mover #(.D(D), .AW_ADDR(AW_ADDR), .TXS_AW(TXS_AW)) u_dma (
        .clk, .rst(rst),
        .go_h2d(dma_go_h2d), .go_d2h(dma_go_d2h), .go_tok(dma_go_tok),
        .txs_addr_in(dma_txs_addr), .ddr_addr_in(ddr_ptr), .n_beats_in(dma_beats),
        .xin_addr_in(dma_xin_addr), .xout_addr_in(dma_xout_addr),
        .eng_busy(eng_busy), .eng_done(eng_done),
        .cycles_in(cycles), .ddr_rd_cnt_in(ddr_rd_cnt), .cold_rd_cnt_in(cold_rd_cnt),
        .busy(dma_busy), .dma_seq(dma_seq), .dma_tok_start(dma_tok_start),
        .ddr_ptr_inc(dma_ddr_ptr_inc),
        .x_in_we(dma_x_in_we), .x_in_addr(dma_x_in_addr), .x_in_data(dma_x_in_data),
        .x_rd_addr(dma_x_rd_addr), .x_rd_data(x_rd_data),
        .ddr_read(dma_ddr_read), .ddr_write(dma_ddr_write), .ddr_address(dma_ddr_address),
        .ddr_writedata(dma_ddr_writedata), .ddr_waitrequest(eng_busy ? 1'b1 : ddr_waitrequest),
        .ddr_readdatavalid(!eng_busy && dma_busy && ddr_readdatavalid), .ddr_readdata(ddr_readdata),
        .dma_read(mov_dma_read), .dma_write(mov_dma_write),
        .dma_address(mov_dma_address), .dma_burstcount(mov_dma_burstcount),
        .dma_writedata(mov_dma_writedata), .dma_byteenable(mov_dma_byteenable),
        .dma_waitrequest(eng_busy ? 1'b1 : pcie_dma_waitrequest),
        .dma_readdatavalid(eng_busy ? 1'b0 : pcie_dma_readdatavalid),
        .dma_readdata(pcie_dma_readdata)
    );

    // ---------------------------------------------------------------- Hot DDR3 / Cold Host-RAM Expert Split
    // Strict FIFO ordering between on-card DDR3 (hot) and PCIe Host RAM (cold):
    // consecutive hot reads pipeline at full DDR3 speed, consecutive cold reads pipeline at full PCIe speed,
    // and domain switches drain the other domain's in-flight beats before issuing.
    logic [6:0]   hot_inflight, cold_inflight;
    logic [383:0] cold_pack;
    logic [1:0]   cold_sub;
    logic         cold_rvalid;
    logic [511:0] cold_rdata;

    wire          lay_is_cold   = !lay_avmm_ddr3_only && (lay_fx_addr >= ddr_hot_limit);
    wire          hot_ok        = eng_busy && !lay_is_cold && (cold_inflight == 7'd0);
    wire          cold_ok       = eng_busy &&  lay_is_cold && (hot_inflight  == 7'd0);
    wire          hot_rd_req    = hot_ok  && lay_avmm_read;
    wire          cold_rd_req   = cold_ok && lay_avmm_read;
    wire          hot_fire      = hot_rd_req  && !ddr_waitrequest;
    wire          cold_fire     = cold_rd_req && !pcie_dma_waitrequest;
    wire          hot_rvalid    = eng_busy && ddr_readdatavalid;

    wire [AW_ADDR-1:0] cold_word_off = lay_fx_addr - ddr_hot_limit;
    wire [TXS_AW-1:0]  cold_dma_addr = cold_txs_base + {{(TXS_AW-AW_ADDR-6){1'b0}}, cold_word_off, 6'b0};
    wire [5:0]         cold_dma_bcnt = {lay_avmm_bcnt, 2'b00}; // 5 x 512b = 20 x 128b = 320 B

    assign lay_ddr3_waitrequest = !eng_busy ? 1'b1 : (cold_inflight != 7'd0 || ddr_waitrequest);
    assign lay_waitrequest      = !eng_busy ? 1'b1
                                : (lay_is_cold ? (hot_inflight  != 7'd0 || pcie_dma_waitrequest)
                                               : (cold_inflight != 7'd0 || ddr_waitrequest));
    assign lay_readdatavalid = eng_busy && (cold_rvalid || ddr_readdatavalid);
    assign lay_readdata      = cold_rvalid ? cold_rdata : ddr_readdata;

    always_ff @(posedge clk) begin
        cold_rvalid <= 1'b0;
        if (rst || e_rst || tok_start_any) begin
            hot_inflight  <= 7'd0;
            cold_inflight <= 7'd0;
            cold_sub      <= 2'd0;
            cold_pack     <= 384'd0;
            cold_rdata    <= 512'd0;
        end else if (eng_busy) begin
            if (pcie_dma_readdatavalid) begin
                case (cold_sub)
                    2'd0: cold_pack[127:0]   <= pcie_dma_readdata;
                    2'd1: cold_pack[255:128] <= pcie_dma_readdata;
                    2'd2: cold_pack[383:256] <= pcie_dma_readdata;
                    2'd3: begin
                        cold_rvalid <= 1'b1;
                        cold_rdata  <= {pcie_dma_readdata, cold_pack};
                    end
                endcase
                cold_sub <= cold_sub + 2'd1;
            end
            hot_inflight  <= hot_inflight  + (hot_fire  ? {3'b0, lay_avmm_bcnt} : 7'd0)
                                           - (hot_rvalid  ? 7'd1 : 7'd0);
            cold_inflight <= cold_inflight + (cold_fire ? {3'b0, lay_avmm_bcnt} : 7'd0)
                                           - (cold_rvalid ? 7'd1 : 7'd0);
        end
    end

    // ---- Mux PCIe 128-bit Txs master & translate 36-bit virtual (64x1GiB) -> 40-bit physical GPA
    wire [TXS_AW-1:0]   virt_dma_addr = eng_busy ? cold_dma_addr : mov_dma_address;
    assign pcie_dma_read       = eng_busy ? cold_rd_req   : mov_dma_read;
    assign pcie_dma_write      = eng_busy ? 1'b0          : mov_dma_write;
    assign pcie_dma_address    = {ptab[virt_dma_addr[35:30]], virt_dma_addr[29:0]};
    assign pcie_dma_burstcount = eng_busy ? cold_dma_bcnt : mov_dma_burstcount;
    assign pcie_dma_writedata  = mov_dma_writedata;
    assign pcie_dma_byteenable = eng_busy ? 16'hFFFF      : mov_dma_byteenable;

    // ---------------------------------------------------------------- Host 512-bit DDR3 bridge (PIO + DMA)
    logic [511:0]       ddr_wbuf, ddr_wdata_r, ddr_rbuf;
    logic               ddr_wr_req, ddr_rd_req, ddr_rd_wait;
    wire                ddr_pio_busy  = ddr_wr_req || ddr_rd_req || ddr_rd_wait;
    wire                ddr_host_busy = ddr_pio_busy || dma_busy;

    assign ddr_read       = eng_busy ? hot_rd_req    : (dma_busy ? dma_ddr_read      : ddr_rd_req);
    assign ddr_write      = eng_busy ? lay_avmm_write : (dma_busy ? dma_ddr_write     : ddr_wr_req);
    assign ddr_address    = eng_busy ? lay_avmm_addr : (dma_busy ? dma_ddr_address   : ddr_req_addr);
    assign ddr_burstcount = eng_busy ? lay_avmm_bcnt : 4'd1;
    assign ddr_writedata  = eng_busy ? lay_avmm_wdata : (dma_busy ? dma_ddr_writedata : ddr_wdata_r);
    assign ddr_byteenable = 64'hFFFF_FFFF_FFFF_FFFF;

    // ---------------------------------------------------------------- Status synchronizers
    (* preserve *) logic [31:0] xs1, xs2;
    (* preserve *) logic [18:0] bs1, bs2;
    always_ff @(posedge clk) begin
        xs1 <= ext_status;   xs2 <= xs1;
        bs1 <= board_status; bs2 <= bs1;
    end

    // ---------------------------------------------------------------- Avalon-MM slave FSM
    typedef enum logic [1:0] {IDLE, RD, ACK} st_t;
    st_t st;
    logic [1:0]  rcnt;
    logic [14:0] wa, ar;
    assign wa = av_address[16:2];

    // Stall writes only if a host PIO 512b DDR3 transfer is still pending acceptance
    wire wr_ok = (st == IDLE) && av_write && !av_read && !ddr_pio_busy;
    assign av_waitrequest = !(wr_ok || (st == ACK));
    wire wr = wr_ok && (|av_byteenable);

    wire is_xpack = (ar[14:9] == 6'b100_100);
    assign pio_x_rd_addr = is_xpack ? {ar[DW-2:0], (rcnt != 2'd2)} : ar[DW-1:0];

    function automatic logic [15:0] sat_f10(input logic signed [31:0] v);
        logic signed [31:0] s;
        s = (v + 32'sd32) >>> 6;
        if (s > 32'sd32767)       return 16'h7FFF;
        else if (s < -32'sd32768) return 16'h8000;
        else                      return s[15:0];
    endfunction

    logic [31:0] rdata, regq, rbuf_w;
    logic [15:0] x_lo16;

    always_ff @(posedge clk) begin
        w_we             <= 1'b0;
        s_we             <= 1'b0;
        norm_we          <= 1'b0;
        lut_we           <= 1'b0;
        tap_we           <= 1'b0;
        pio_x_in_we      <= 1'b0;
        ymu_we           <= 1'b0;
        pio_tok_start    <= 1'b0;
        state_clr        <= 1'b0;
        state_save       <= 1'b0;
        state_load       <= 1'b0;
        dma_go_h2d       <= 1'b0;
        dma_go_d2h       <= 1'b0;
        dma_go_tok       <= 1'b0;
        av_readdatavalid <= 1'b0;

        if (rst) begin
            st               <= IDLE;
            rcnt             <= '0;
            ar               <= '0;
            soft_rst         <= 1'b0;
            pcie_rst         <= 1'b0;
            cfg_layer        <= '0;
            ddr_base         <= '0;
            ddr_layer_stride <= '0;
            young_en         <= '0;
            young_trace_en   <= 1'b0;
            young_base       <= '0;
            young_stride     <= '0;
            young_trace_base <= '0;
            young_theta      <= '0;
            young_inv1mt     <= '0;
            ymu_ptr          <= '0;
            w_unit           <= '0;
            wptr             <= '0;
            wlo              <= '0;
            s_unit           <= '0;
            sptr             <= '0;
            norm_ptr         <= '0;
            norm_sel         <= 1'b0;
            lut_ptr          <= '0;
            lut_head         <= '0;
            lut_sel          <= '0;
            tap_ptr          <= '0;
            tap_head         <= '0;
            tap_sel          <= '0;
            tlo              <= '0;
            ddr_ptr          <= '0;
            ddr_req_addr     <= '0;
            ddr_wr_req       <= 1'b0;
            ddr_rd_req       <= 1'b0;
            ddr_rd_wait      <= 1'b0;
            ddr_wbuf         <= '0;
            ddr_wdata_r      <= '0;
            ddr_rbuf         <= '0;
            dma_txs_addr     <= '0;
            dma_beats        <= '0;
            dma_xin_addr     <= '0;
            dma_xout_addr    <= '0;
            ddr_hot_limit    <= {AW_ADDR{1'b1}}; // default: 100% on-card DDR3
            cold_txs_base    <= '0;
            ptab_idx         <= 6'd0;
            for (int pi = 0; pi < 64; pi++) ptab[pi] <= (PHYS_AW-30)'(pi);
            cycles           <= '0;
            ddr_rd_cnt       <= '0;
            cold_rd_cnt      <= '0;
        end else begin
            // ---- Host PIO DDR3 master handshake
            if (!eng_busy && !dma_busy) begin
                if (ddr_wr_req && !ddr_waitrequest)
                    ddr_wr_req <= 1'b0;
                if (ddr_rd_req && !ddr_waitrequest) begin
                    ddr_rd_req  <= 1'b0;
                    ddr_rd_wait <= 1'b1;
                end
                if (ddr_rd_wait && ddr_readdatavalid) begin
                    ddr_rbuf    <= ddr_readdata;
                    ddr_rd_wait <= 1'b0;
                end
            end

            // Auto-increment ddr_ptr during bulk DMA H2D writes
            if (dma_ddr_ptr_inc)
                ddr_ptr <= ddr_ptr + 1'b1;

            // ---- Telemetry counters
            if (tok_start_any || state_clr || state_save || state_load) begin
                cycles      <= 32'd0;
                ddr_rd_cnt  <= 32'd0;
                cold_rd_cnt <= 32'd0;
            end else if (eng_busy) begin
                cycles <= cycles + 32'd1;
                if (hot_rvalid)  ddr_rd_cnt  <= ddr_rd_cnt  + 32'd1;
                if (cold_rvalid) cold_rd_cnt <= cold_rd_cnt + 32'd1;
            end

            // ---- Read pipeline FSM
            case (st)
                IDLE: if (av_read) begin st <= RD; rcnt <= 2'd2; ar <= wa; end
                RD:   begin rcnt <= rcnt - 2'd1; if (rcnt == 2'd0) st <= ACK; end
                ACK:  begin st <= IDLE; av_readdatavalid <= 1'b1; av_readdata <= rdata; end
                default: st <= IDLE;
            endcase

            // ---- Write decode
            if (wr) begin
                if (wa[14:12] == 3'h1) begin
                    // TMV weight stream (40-bit: even=lo32, odd=hi8 + commit)
                    if (!wa[0]) begin
                        wlo <= av_writedata;
                    end else begin
                        w_we   <= 1'b1;
                        w_addr <= wptr;
                        wptr   <= wptr + 1'b1;
                        w_data <= {av_writedata[7:0], wlo};
                    end
                end else if (wa[14:11] == 4'b010_0) begin
                    // TMV scale stream (19-bit)
                    s_we   <= 1'b1;
                    s_row  <= sptr;
                    sptr   <= sptr + 1'b1;
                    s_data <= av_writedata[18:0];
                end else if (wa[14:10] == 5'b010_10) begin
                    // RMSNorm stream (16-bit Q12)
                    norm_we   <= 1'b1;
                    norm_addr <= norm_ptr;
                    norm_ptr  <= norm_ptr + 1'b1;
                    norm_data <= $signed(av_writedata[15:0]);
                end else if (wa[14:10] == 5'b010_11) begin
                    // LUT stream (26-bit signed)
                    lut_we   <= 1'b1;
                    lut_addr <= lut_ptr;
                    lut_ptr  <= lut_ptr + 1'b1;
                    lut_data <= $signed(av_writedata[25:0]);
                end else if (wa[14:11] == 4'b011_0) begin
                    // Conv tap / onorm stream (64-bit: even=lo32, odd=hi32 + commit)
                    if (!wa[0]) begin
                        tlo <= av_writedata;
                    end else begin
                        tap_we   <= 1'b1;
                        tap_addr <= tap_ptr;
                        tap_ptr  <= tap_ptr + 1'b1;
                        tap_data <= {av_writedata, tlo};
                    end
                end else if (wa[14:11] == 4'b011_1) begin
                    // 512-bit DDR3 PIO write stream: words 0..14 stage, word 15 commits full 64B beat
                    if (wa[3:0] != 4'd15) begin
                        ddr_wbuf[wa[3:0]*32 +: 32] <= av_writedata;
                    end else if (!eng_busy && !dma_busy) begin
                        ddr_wbuf[480 +: 32] <= av_writedata;
                        ddr_wdata_r         <= {av_writedata, ddr_wbuf[479:0]};
                        ddr_req_addr        <= ddr_ptr;
                        ddr_ptr             <= ddr_ptr + 1'b1;
                        ddr_wr_req          <= 1'b1;
                    end
                end else if (wa[14:10] == 5'b100_11) begin
                    // Young mean-query stream (aa_layer takes it only while idle)
                    ymu_we   <= 1'b1;
                    ymu_wi   <= ymu_ptr;
                    ymu_data <= $signed(av_writedata);
                    ymu_ptr  <= ymu_ptr + 1'b1;
                end else if (wa[14:10] == 5'b100_00) begin
                    // Token residual input x_ram[0..D-1]
                    pio_x_in_we   <= 1'b1;
                    pio_x_in_addr <= wa[DW-1:0];
                    pio_x_in_data <= $signed(av_writedata);
                end else case (wa)
                    15'h0010: begin
                        if (!eng_busy && !dma_busy) begin
                            pio_tok_start <= av_writedata[0];
                            state_clr     <= av_writedata[1];
                            state_save    <= av_writedata[8];
                            state_load    <= av_writedata[9];
                            dma_go_h2d    <= av_writedata[6];
                            dma_go_d2h    <= av_writedata[10];
                            dma_go_tok    <= av_writedata[7];
                            if (av_writedata[4]) begin
                                ddr_req_addr <= ddr_ptr;
                                ddr_ptr      <= ddr_ptr + 1'b1;
                                ddr_rd_req   <= 1'b1;
                            end else if (av_writedata[5]) begin
                                ddr_wdata_r  <= ddr_wbuf;
                                ddr_req_addr <= ddr_ptr;
                                ddr_ptr      <= ddr_ptr + 1'b1;
                                ddr_wr_req   <= 1'b1;
                            end
                        end
                        soft_rst <= av_writedata[2];
                        pcie_rst <= av_writedata[3];
                    end
                    15'h0011: cfg_layer        <= av_writedata[LAYW-1:0];
                    15'h0012: ddr_base         <= av_writedata[AW_ADDR-1:0];
                    15'h0013: ddr_layer_stride <= av_writedata[AW_ADDR-1:0];
                    15'h0014: w_unit           <= av_writedata[UB-1:0];
                    15'h0015: wptr             <= av_writedata[TAW-1:0];
                    15'h0016: s_unit           <= av_writedata[UB-1:0];
                    15'h0017: sptr             <= av_writedata[TRW-1:0];
                    15'h0018: begin
                        norm_ptr <= av_writedata[DW-1:0];
                        norm_sel <= av_writedata[16];
                    end
                    15'h0019: begin
                        lut_ptr  <= av_writedata[11:0];
                        lut_head <= av_writedata[12 +: HW_IDX];
                        lut_sel  <= av_writedata[18:16];
                    end
                    15'h001A: begin
                        tap_ptr  <= av_writedata[DVW-1:0];
                        tap_head <= av_writedata[12 +: HW_IDX];
                        tap_sel  <= av_writedata[17:16];
                    end
                    15'h001B: ddr_ptr          <= av_writedata[AW_ADDR-1:0];
                    15'h001C: dma_txs_addr[31:0]          <= av_writedata;
                    15'h001D: dma_beats                   <= av_writedata[23:0];
                    15'h001E: dma_xin_addr[31:0]          <= av_writedata;
                    15'h001F: dma_xout_addr[31:0]         <= av_writedata;
                    15'h0020: ddr_hot_limit               <= av_writedata[AW_ADDR-1:0];
                    15'h0028: sv_base                     <= av_writedata[AW_ADDR-1:0];
                    15'h0029: begin
                        young_en       <= av_writedata[NLAYERS-1:0];
                        young_trace_en <= av_writedata[31];
                    end
                    15'h002A: young_base                  <= av_writedata[AW_ADDR-1:0];
                    15'h002B: young_stride                <= av_writedata[AW_ADDR-1:0];
                    15'h002C: young_trace_base            <= av_writedata[AW_ADDR-1:0];
                    15'h002D: young_theta                 <= av_writedata[16:0];
                    15'h002E: young_inv1mt                <= av_writedata[19:0];
                    15'h002F: ymu_ptr                     <= av_writedata[LAYW+DW-1:0];
                    15'h0021: cold_txs_base[31:0]         <= av_writedata;
                    15'h0022: dma_txs_addr[TXS_AW-1:32]   <= av_writedata[TXS_AW-33:0];
                    15'h0023: dma_xin_addr[TXS_AW-1:32]   <= av_writedata[TXS_AW-33:0];
                    15'h0024: dma_xout_addr[TXS_AW-1:32]  <= av_writedata[TXS_AW-33:0];
                    15'h0025: cold_txs_base[TXS_AW-1:32]  <= av_writedata[TXS_AW-33:0];
                    15'h0026: ptab_idx                    <= av_writedata[5:0];
                    15'h0027: begin
                        ptab[ptab_idx] <= av_writedata[PHYS_AW-31:0];
                        ptab_idx       <= ptab_idx + 6'd1;
                    end
                    default: ;
                endcase
            end
        end
    end

    // ---- Pipelined read mux (ar held constant across RD cycles)
    always_ff @(posedge clk) begin
        case (ar[3:0])
            4'h0: regq <= 32'hAA06_0007;
            4'h1: regq <= {8'd0, bs2[18:11], bs2[10:3], 1'b0, dma_busy, xs2[7], bs2[2], bs2[1], bs2[0], ddr_host_busy, eng_busy};
            4'h2: regq <= cycles;
            4'h3: regq <= {8'(NLAYERS), 8'(UNITS), 16'(D)};
            4'h4: regq <= {8'(SB), 8'(VAL_BITS), 16'(PK)};
            4'h5: regq <= {16'(TMV_RDEPTH), 16'(TMV_DEPTH)};
            4'h6: regq <= xs2;
            4'h7: regq <= ddr_rd_cnt;
            4'h8: regq <= cold_rd_cnt;
            4'h9: regq <= dma_seq;
            default: regq <= 32'h0;
        endcase
        rbuf_w <= ddr_rbuf[ar[3:0]*32 +: 32];
        if (st == RD && rcnt == 2'd1 && is_xpack)
            x_lo16 <= sat_f10(x_rd_data);

        if (ar[14:8] == 7'h00)            rdata <= regq;
        else if (ar[14:10] == 5'b100_00)  rdata <= x_rd_data;
        else if (ar[14:4]  == 11'h440)    rdata <= rbuf_w;
        else if (is_xpack)                rdata <= {sat_f10(x_rd_data), x_lo16};
        else                              rdata <= 32'h0;
    end
endmodule
`default_nettype wire
