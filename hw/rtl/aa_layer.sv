// aa_layer: Full single- or multi-layer Awake-Asleep Design A sequencer tying all 6 RTL blocks:
//   For layer = 0 .. NLAYERS-1:
//     x = x + mixer(x)   (norm_codes -> tmv(q,k,v,g,a,b) -> H parallel gdr_head -> plain_codes -> tmv(o))
//     x = x + memory(x)  (norm_codes -> tmv(query) -> 4x (plain_codes -> tmv(sk) -> pkm_router) -> ddr3_expert_fetch)
//
// Matches aa/intref.py + aa/statebits.py --rows bit for bit across arbitrary token sequences & layers.
`default_nettype none

module aa_layer #(
    parameter int NLAYERS   = 1,       // sequential layers executed per tok_start (1..6+)
    parameter int D         = 512,     // model dimension (512 for e2-t4, 768 for Design A)
    parameter int H         = 4,       // mixer heads
    parameter int DK        = 128,     // mixer key dim per head
    parameter int DV        = 128,     // mixer value dim per head (= DK)
    parameter int R_HEADS   = 4,       // PKM router heads
    parameter int DQ        = 128,     // PKM query dim per head (even)
    parameter int PK        = 512,     // PKM sub-keys per half (512 for e2-t4, 1024 for Design A)
    parameter int P         = 28,      // experts per router head
    parameter int UNITS     = 16,      // tmv parallel units (16 for sim, 32-82 for Stratix V)
    parameter int SB        = 10,      // GDR block-float state bits (8 or 10)
    parameter int VAL_BITS  = 4,       // expert value bits (2 = ternary, 4 = int4)
    parameter int GDR_LANES = 8,       // parallel lanes per gdr_head
    parameter int EXP_LANES = 32,      // parallel lanes in expert_acc
    parameter int QSCALE    = 5793,    // round(65536 / sqrt(DK))
    parameter int AW_ADDR   = 26,      // 512-bit DDR3 word address width (4 GiB)
    parameter int TMV_DEPTH = 8192,    // tmv weight words per unit (across all NLAYERS)
    parameter int TMV_RDEPTH = 512,    // tmv scale rows per unit (across all NLAYERS)
    parameter bit YOUNG      = 1'b1,   // 0: no young-neuron logic (ports ignored)
    parameter int LAYW      = (NLAYERS > 1) ? $clog2(NLAYERS) : 1,
    parameter int DW        = $clog2(D),
    parameter int UB        = (UNITS > 1) ? $clog2(UNITS) : 1,
    parameter int TAW       = $clog2(TMV_DEPTH),
    parameter int TRW       = $clog2(TMV_RDEPTH),
    parameter int HW_IDX    = $clog2(H),
    parameter int DVW       = $clog2(DV)
) (
    input  wire                   clk,
    input  wire                   rst,
    // ---- Load static layer weights & LUTs (while idle)
    // Layer select for per-layer loads (norm_we, decay lut_we, tap_we)
    input  wire [LAYW-1:0]        cfg_layer,
    // tmv weights & per-row scales (addresses span all NLAYERS)
    input  wire                   w_we,
    input  wire [UB-1:0]          w_unit,
    input  wire [TAW-1:0]         w_addr,
    input  wire [39:0]            w_data,
    input  wire                   s_we,
    input  wire [UB-1:0]          s_unit,
    input  wire [TRW-1:0]         s_row,
    input  wire [18:0]            s_data,
    // RMSNorm weights: norm_sel 0=n1, 1=n2 (Q12 signed 16b), banked by cfg_layer
    input  wire                   norm_we,
    input  wire                   norm_sel,
    input  wire [DW-1:0]          norm_addr,
    input  wire signed [15:0]     norm_data,
    // Shared LUTs: lut_sel 0=silu20, 1=silu16, 2=sigmoid, 3=exp, 4=decay(cfg_layer, lut_head)
    input  wire                   lut_we,
    input  wire [2:0]             lut_sel,
    input  wire [HW_IDX-1:0]      lut_head,
    input  wire [11:0]            lut_addr,
    input  wire signed [25:0]     lut_data,
    // Mixer conv taps & onorm (banked by cfg_layer; tap_sel: 0=cq, 1=ck, 2=cv, 3=onorm)
    input  wire                   tap_we,
    input  wire [HW_IDX-1:0]      tap_head,
    input  wire [1:0]             tap_sel,
    input  wire [DVW-1:0]         tap_addr,
    input  wire [63:0]            tap_data,
    // ---- Per-token residual activation I/O (F16)
    input  wire                   x_in_we,
    input  wire [DW-1:0]          x_in_addr,
    input  wire signed [31:0]     x_in_data,
    input  wire [DW-1:0]          x_rd_addr,
    output logic signed [31:0]    x_rd_data,
    // ---- Control
    input  wire                   state_clr,         // zero all NLAYERS x H gdr_head states & conv hist
    input  wire                   tok_start,         // run one token through layers 0 .. NLAYERS-1
    input  wire [AW_ADDR-1:0]     ddr_base,          // base 512-bit word address of layer 0 expert table
    input  wire [AW_ADDR-1:0]     ddr_layer_stride,  // 512-bit word stride between consecutive layers in DDR3
    input  wire                   state_save,        // write every layer's mixer state to DDR3 at sv_base
    input  wire                   state_load,        // read it back from DDR3 at sv_base
    input  wire [AW_ADDR-1:0]     sv_base,           // slot base (512-bit words; NLAYERS*DK*NGRP*ceil(H/2) beats)
    // Young neurons (young_match): after a layer's memory round, look up young neurons filed under the
    // router heads' top slots and fetch the hits as a second round. Their value rows sit in the layer's
    // expert table at slot YSLOT0 + index (ddr_layer_stride must leave room); bucket and key tables at
    // young_base + layer * young_stride (+ YKEY_OFF for keys).
    input  wire [NLAYERS-1:0]     young_en,
    input  wire                   young_trace_en,    // write qc + hits per layer at young_trace_base + layer * 32
    input  wire [AW_ADDR-1:0]     young_base,
    input  wire [AW_ADDR-1:0]     young_stride,
    input  wire [AW_ADDR-1:0]     young_trace_base,
    input  wire [16:0]            young_theta,
    input  wire [19:0]            young_inv1mt,
    input  wire                   ymu_we,            // per-layer mean router query (F16), while idle
    input  wire [LAYW-1:0]        ymu_layer,
    input  wire [DW-1:0]          ymu_addr,
    input  wire signed [31:0]     ymu_data,
    output logic                  busy,
    output logic                  done,
    // ---- 512-bit Avalon-MM DDR3 read master (expert table)
    output logic                  avmm_read,
    output logic [AW_ADDR-1:0]    avmm_address,
    output logic [3:0]            avmm_burstcount,
    input  wire                   avmm_waitrequest,
    input  wire                   avmm_ddr3_waitrequest,
    input  wire                   avmm_readdatavalid,
    input  wire [511:0]           avmm_readdata,
    // ---- 512-bit write (state save only; burstcount 1)
    output logic                  avmm_write,
    output logic [511:0]          avmm_writedata,
    // ---- Timing isolation: young/state accesses are always on-card DDR3 (below DDR_HOT_LIMIT)
    output wire                   avmm_ddr3_only,
    output wire [AW_ADDR-1:0]     avmm_fx_addr
);
    // ---------------------------------------------------------------- Compile-time matrix map
    localparam int NW_D   = (D + 24) / 25;
    localparam int NW_O   = (H * DV + 24) / 25;
    localparam int NW_H   = (DQ / 2 + 24) / 25;

    localparam int NL_Q   = (H * DK + UNITS - 1) / UNITS;
    localparam int NL_K   = NL_Q;
    localparam int NL_V   = (H * DV + UNITS - 1) / UNITS;
    localparam int NL_G   = NL_V;
    localparam int NL_A   = (H + UNITS - 1) / UNITS;
    localparam int NL_B   = NL_A;
    localparam int NL_O   = (D + UNITS - 1) / UNITS;
    localparam int NL_QRY = (R_HEADS * DQ + UNITS - 1) / UNITS;
    localparam int NL_SK  = (PK + UNITS - 1) / UNITS;

    localparam int WB_Q   = 0;
    localparam int WB_K   = WB_Q   + NL_Q   * NW_D;
    localparam int WB_V   = WB_K   + NL_K   * NW_D;
    localparam int WB_G   = WB_V   + NL_V   * NW_D;
    localparam int WB_A   = WB_G   + NL_G   * NW_D;
    localparam int WB_B   = WB_A   + NL_A   * NW_D;
    localparam int WB_O   = WB_B   + NL_B   * NW_D;
    localparam int WB_QRY = WB_O   + NL_O   * NW_O;
    localparam int WB_SK0 = WB_QRY + NL_QRY * NW_D;
    localparam int LAYER_W_WORDS = WB_SK0 + 2 * R_HEADS * NL_SK * NW_H;

    localparam int SB_Q   = 0;
    localparam int SB_K   = SB_Q   + NL_Q;
    localparam int SB_V   = SB_K   + NL_K;
    localparam int SB_G   = SB_V   + NL_V;
    localparam int SB_A   = SB_G   + NL_G;
    localparam int SB_B   = SB_A   + NL_A;
    localparam int SB_O   = SB_B   + NL_B;
    localparam int SB_QRY = SB_O   + NL_O;
    localparam int SB_SK0 = SB_QRY + NL_QRY;
    localparam int LAYER_S_ROWS = SB_SK0 + 2 * R_HEADS * NL_SK;

    localparam int NRM_D  = NLAYERS * D;
    localparam int NRM_AW = $clog2(NRM_D);

    localparam int MAXN   = (D > 1024) ? D : 1024;
    localparam int NQW    = $clog2(MAXN);
    localparam int MAXW   = (MAXN + 24) / 25;
    localparam int NQWW   = $clog2(MAXW);
    localparam int PKW    = $clog2(PK);
    localparam int SLOT_W = 2 * PKW;
    localparam int QRY_N  = R_HEADS * DQ;
    localparam int QRY_W  = $clog2(QRY_N);
    localparam int RHW    = $clog2(R_HEADS);
    localparam int O_N    = H * DV;

    // ---------------------------------------------------------------- Local RAMs
    // Residual vector x_ram (D x 32 F16)
    logic               x_we;
    logic [DW-1:0]      x_wa, x_ra;
    logic signed [31:0] x_wd, x_rd;
    sdp_ram #(.W(32), .D(D)) u_x_ram (
        .clk, .we(x_we), .wa(x_wa), .wd(x_wd), .ra(x_ra), .rd(x_rd)
    );
    assign x_rd_data = x_rd;

    // RMSNorm weight RAMs (n1 and n2, NLAYERS * D x 16 Q12)
    logic [LAYW-1:0]    cur_layer;
    logic [TAW-1:0]     lay_wbase;
    logic [TRW-1:0]     lay_sbase;
    logic [NRM_AW-1:0]  lay_nbase;
    logic [AW_ADDR-1:0] lay_ddr_base;

    wire [NRM_AW-1:0] norm_wa_b = (NLAYERS == 1) ? NRM_AW'(norm_addr)
                                                 : (NRM_AW'(cfg_layer) * NRM_AW'(D) + NRM_AW'(norm_addr));
    logic [NRM_AW-1:0]  norm_ra;
    logic signed [15:0] n1_rd, n2_rd;
    sdp_ram #(.W(16), .D(NRM_D)) u_n1_ram (
        .clk, .we(norm_we && !norm_sel), .wa(norm_wa_b), .wd(norm_data), .ra(norm_ra), .rd(n1_rd)
    );
    sdp_ram #(.W(16), .D(NRM_D)) u_n2_ram (
        .clk, .we(norm_we &&  norm_sel), .wa(norm_wa_b), .wd(norm_data), .ra(norm_ra), .rd(n2_rd)
    );

    // Parallel mixer head output buffers (H banks of DV x 32 F16)
    logic               gdr_ov   [H];
    logic [DVW-1:0]     gdr_oa   [H];
    logic signed [31:0] gdr_od   [H];
    logic [DVW-1:0]     o_ra;
    logic signed [31:0] o_rd     [H];
    genvar oh;
    generate for (oh = 0; oh < H; oh++) begin : g_o_ram
        sdp_ram #(.W(32), .D(DV)) u_o_bank (
            .clk, .we(gdr_ov[oh]), .wa(gdr_oa[oh]), .wd(gdr_od[oh]), .ra(o_ra), .rd(o_rd[oh])
        );
    end endgenerate

    // Memory query vector buffer (R_HEADS * DQ x 32 F16)
    logic               qr_we;
    logic [QRY_W-1:0]   qr_wa, qr_ra;
    logic signed [31:0] qr_wd, qr_rd;
    sdp_ram #(.W(32), .D(QRY_N)) u_q_ram (
        .clk, .we(qr_we), .wa(qr_wa), .wd(qr_wd), .ra(qr_ra), .rd(qr_rd)
    );

    // ---------------------------------------------------------------- Sub-module 1: fx_norm_quant
    logic               nq_start, nq_use_norm, nq_iv, nq_ir, nq_cwe, nq_busy, nq_done;
    logic [NQW:0]       nq_len;
    logic signed [31:0] nq_ix;
    logic signed [15:0] nq_iw;
    logic [NQWW-1:0]    nq_ca;
    logic [199:0]       nq_cd;
    logic [31:0]        nq_ka;
    logic [NQWW:0]      nq_nw;

    fx_norm_quant #(.MAXN(MAXN)) u_nq (
        .clk, .rst,
        .start(nq_start), .use_norm(nq_use_norm), .vec_len(nq_len),
        .in_valid(nq_iv), .in_ready(nq_ir), .in_x(nq_ix), .in_w12(nq_iw),
        .c_we(nq_cwe), .c_addr(nq_ca), .c_data(nq_cd),
        .busy(nq_busy), .done(nq_done), .ka_out(nq_ka), .nwords_out(nq_nw)
    );

    // ---------------------------------------------------------------- Sub-module 2: tmv
    logic                  tmv_start, tmv_busy, tmv_yv;
    logic [TAW-1:0]        tmv_base;
    logic [TRW-1:0]        tmv_sbase, tmv_yrow;
    logic [5:0]            tmv_nwords;
    logic [TRW:0]          tmv_nrows;
    logic [5:0]            tmv_adj;
    logic [UNITS*18-1:0]   tmv_yacc;
    logic [UNITS*48-1:0]   tmv_yout;

    tmv #(.UNITS(UNITS), .DEPTH(TMV_DEPTH), .RDEPTH(TMV_RDEPTH), .MAXW(32)) u_tmv (
        .clk, .rst,
        .w_we, .w_unit, .w_addr, .w_data,
        .s_we, .s_unit, .s_row, .s_data,
        .c_we(nq_cwe), .c_addr(nq_ca[4:0]), .c_data(nq_cd),
        .start(tmv_start), .base(tmv_base), .sbase(tmv_sbase),
        .nwords(tmv_nwords), .nrows(tmv_nrows),
        .ka(nq_ka), .adj(tmv_adj),
        .busy(tmv_busy), .y_valid(tmv_yv), .y_row(tmv_yrow),
        .y_acc(tmv_yacc), .y_out(tmv_yout)
    );

    // ---------------------------------------------------------------- Sub-module 3: H parallel gdr_head
    logic               gdr_in_we   [H];
    logic [1:0]         gdr_in_sel;
    logic [DVW-1:0]     gdr_in_addr;
    logic signed [31:0] gdr_in_data;
    logic signed [31:0] gdr_in_a    [H];
    logic signed [31:0] gdr_in_b    [H];
    logic               gdr_clr_p, gdr_start_p;
    logic [H-1:0]       gdr_busy_v, gdr_done_v;
    logic               gdr_sv_save_p, gdr_sv_load_p, gdr_sv_ack;
    logic [H-1:0]       sv_ovalid_v, sv_need_v;
    wire  [GDR_LANES*SB-1:0] sv_ost [H];
    wire  [4:0]              sv_osh [H];
    wire  [3*27-1:0]         sv_oh  [H];

    genvar gh;
    generate for (gh = 0; gh < H; gh++) begin : g_gdr
        gdr_head #(.DK(DK), .DV(DV), .LANES(GDR_LANES), .SB(SB), .QSCALE(QSCALE), .NLAYERS(NLAYERS)) u_head (
            .clk, .rst,
            .cfg_layer, .run_layer(cur_layer),
            .silu20_we(lut_we && (lut_sel == 3'd0)), .silu20_wa(lut_addr), .silu20_wd(lut_data),
            .silu16_we(lut_we && (lut_sel == 3'd1)), .silu16_wa(lut_addr), .silu16_wd(lut_data),
            .sig_we   (lut_we && (lut_sel == 3'd2)), .sig_wa   (lut_addr), .sig_wd   (lut_data),
            .dec_we   (lut_we && (lut_sel == 3'd4) && (lut_head == HW_IDX'(gh))),
            .dec_wa   (lut_addr), .dec_wd(lut_data),
            .tap_we   (tap_we && ((tap_sel == 2'd3) || (tap_head == HW_IDX'(gh)))),
            .tap_sel, .tap_addr, .tap_data,
            .in_we    (gdr_in_we[gh]), .in_sel(gdr_in_sel), .in_addr(gdr_in_addr), .in_data(gdr_in_data),
            .in_a     (gdr_in_a[gh]),  .in_b(gdr_in_b[gh]),
            .state_clr(gdr_clr_p), .start(gdr_start_p),
            .sv_save  (gdr_sv_save_p), .sv_load(gdr_sv_load_p), .sv_ack(gdr_sv_ack),
            .sv_ovalid(sv_ovalid_v[gh]), .sv_need(sv_need_v[gh]),
            .sv_ost   (sv_ost[gh]), .sv_osh(sv_osh[gh]), .sv_oh(sv_oh[gh]),
            .sv_ist   (ld_buf[gh / 2][(gh % 2) * GDR_LANES * SB +: GDR_LANES * SB]),
            .sv_ish   (ld_buf[gh / 2][2 * GDR_LANES * SB + (gh % 2) * 5 +: 5]),
            .sv_ih    (ld_buf[gh / 2][2 * GDR_LANES * SB + 10 + (gh % 2) * 81 +: 81]),
            .busy     (gdr_busy_v[gh]), .done(gdr_done_v[gh]),
            .out_valid(gdr_ov[gh]), .out_addr(gdr_oa[gh]), .out_data(gdr_od[gh])
        );
    end endgenerate

    // ---------------------------------------------------------------- Sub-module 4: R_HEADS parallel pkm_router + MLAB skid FIFOs
    logic [R_HEADS-1:0]  pkm_start_v, pkm_scr_v, pkm_busy_v, pkm_done_v, pkm_ov_v;
    logic [$clog2(P)-1:0] pkm_ok_v   [R_HEADS];
    logic [SLOT_W-1:0]   pkm_slot_v  [R_HEADS];
    logic [31:0]         pkm_gate_v  [R_HEADS];

    wire                 pkm_scv = (lst == L_TMV_DRAIN) && (mat_dst == 4'd8) && (cap_rem != 0) && (grow < mat_rows);
    wire  signed [31:0]  pkm_scd = y_cap[0];
    wire                 pkm_scr = pkm_scr_v[rh_idx];

    localparam int PKM_FW = SLOT_W + 32;
    logic [4:0]          pf_wp [R_HEADS];
    logic [4:0]          pf_rp [R_HEADS];
    logic [5:0]          pf_cnt [R_HEADS];
    logic [PKM_FW-1:0]   pf_rd [R_HEADS];

    genvar pr;
    generate for (pr = 0; pr < R_HEADS; pr++) begin : g_pkm
        pkm_router #(.PK(PK), .P(P), .SW(32)) u_pkm (
            .clk, .rst,
            .exp_we(lut_we && (lut_sel == 3'd3)), .exp_waddr(lut_addr), .exp_wdata(lut_data),
            .start(pkm_start_v[pr]),
            .sc_valid(pkm_scv && (rh_idx == RHW'(pr))),
            .sc_data(pkm_scd),
            .sc_ready(pkm_scr_v[pr]),
            .busy(pkm_busy_v[pr]), .done(pkm_done_v[pr]),
            .out_valid(pkm_ov_v[pr]), .out_k(pkm_ok_v[pr]),
            .out_slot(pkm_slot_v[pr]), .out_gate(pkm_gate_v[pr])
        );
        mlab_ram #(.W(PKM_FW), .D(32)) u_pfifo (
            .clk,
            .we(pkm_ov_v[pr]),
            .wa(pf_wp[pr]),
            .wd({pkm_slot_v[pr], pkm_gate_v[pr]}),
            .ra(pf_rp[pr]),
            .rd(pf_rd[pr])
        );
    end endgenerate

    // 2-cycle MLAB skid FIFO collector -> u_ddr3 (drains all R_HEADS heads safely into REQ_DEPTH=128)
    logic               pf_pop1;
    logic [RHW-1:0]     pf_sel;
    logic               ddr_req_v;
    localparam int FSLOT_W = SLOT_W + 1;                       // fetch slot: old table + young rows
    logic [FSLOT_W-1:0] ddr_req_slot;
    logic [31:0]        ddr_req_gate;

    // ---------------------------------------------------------------- Sub-module 6: young_match
    localparam int SLOTB    = 2 * $clog2(PK);                 // router slot bits (18 for PK = 512)
    localparam int YBKW     = RHW + SLOTB;                     // bucket = {head, top slot}
    localparam int YW       = 20;
    localparam logic [FSLOT_W-1:0] YSLOT0 = FSLOT_W'(1) << SLOTB; // young value rows after the old table (idx < 2^SLOTB)
    localparam int YKEY_OFF = 1 << YBKW;                       // key table after the bucket table
    initial if (R_HEADS != 4 || R_HEADS * DQ != D || SLOT_W != SLOTB) $fatal(1, "young_match wiring assumes 4 router heads, R_HEADS*DQ == D");

    wire                 ym_mode = (lst == L_YOUNG) || (lst == L_YTRACE);
    logic                ym_read, ym_write, ym_busy, ym_done, ym_tdone, ym_start, ym_tstart, y_qclr;
    logic [AW_ADDR-1:0]  ym_addr, y_lbase;
    logic [3:0]          ym_bcnt;
    logic [511:0]        ym_wdata;
    logic [2:0]          ym_nhit;
    logic [4*YW-1:0]     ym_idx;
    logic [4*17-1:0]     ym_w;
    logic signed [31:0]  ym_cmax;
    logic [7:0]          ym_ncand;
    logic [4*YBKW-1:0]   y_bkt;
    logic                y_round;                              // the fetch round in flight is the young one
    logic [2:0]          y_fed;

    generate
    if (YOUNG) begin : g_young
    young_match #(.D(D), .NL(NLAYERS), .AW(AW_ADDR), .YW(YW), .BKW(YBKW), .NB(4)) u_young (
        .clk, .rst,
        .mu_we(ymu_we && lst == L_IDLE), .mu_layer(ymu_layer), .mu_addr(ymu_addr), .mu_data(ymu_data),
        .q_clr(y_qclr), .q_layer(cur_layer), .q_we(qr_we), .q_addr(DW'(qr_wa)), .q_data(qr_wd),
        .start(ym_start), .buckets(y_bkt), .bkt_base(y_lbase), .key_base(y_lbase + AW_ADDR'(YKEY_OFF)),
        .theta_q(young_theta), .inv1mt_q(young_inv1mt),
        .busy(ym_busy), .done(ym_done), .n_hit(ym_nhit), .hit_idx(ym_idx), .hit_w(ym_w),
        .cmax(ym_cmax), .n_cand(ym_ncand),
        .trace_start(ym_tstart), .trace_addr(young_trace_base + AW_ADDR'(int'(cur_layer) * 32)), .trace_done(ym_tdone),
        .avmm_read(ym_read), .avmm_write(ym_write), .avmm_address(ym_addr), .avmm_burstcount(ym_bcnt),
        .avmm_writedata(ym_wdata), .avmm_waitrequest(avmm_ddr3_waitrequest || !ym_mode),
        .avmm_readdatavalid(avmm_readdatavalid && ym_mode), .avmm_readdata
    );
    end else begin : g_no_young
        assign {ym_read, ym_write, ym_busy, ym_done, ym_tdone} = '0;
        assign {ym_addr, ym_bcnt, ym_wdata, ym_nhit, ym_idx, ym_w, ym_cmax, ym_ncand} = '0;
    end
    endgenerate

    // ---------------------------------------------------------------- Sub-module 5: ddr3_expert_fetch
    logic               ddr_start, ddr_busy, ddr_done, ddr_rrdy, ddr_ov;
    logic [DW-1:0]      ddr_oa;
    logic signed [31:0] ddr_od;

    ddr3_expert_fetch #(
        .D(D), .LANES(EXP_LANES), .VAL_BITS(VAL_BITS),
        .AW_ADDR(AW_ADDR), .SLOT_W(FSLOT_W), .FIFO_DEPTH(64), .REQ_DEPTH(128)
    ) u_ddr3 (
        .clk, .rst,
        .round_start(ddr_start), .layer_base(lay_ddr_base), .n_experts(y_round ? 8'(ym_nhit) : 8'(R_HEADS * P)),
        .busy(ddr_busy), .done(ddr_done),
        .req_valid(ddr_req_v), .req_ready(ddr_rrdy), .req_slot(ddr_req_slot), .req_gate(ddr_req_gate),
        .avmm_read(fx_read), .avmm_address(fx_address), .avmm_burstcount(fx_bcnt),
        .avmm_waitrequest(avmm_waitrequest || sv_mode || ym_mode),
        .avmm_readdatavalid(avmm_readdatavalid && !sv_mode && !ym_mode), .avmm_readdata,
        .out_valid(ddr_ov), .out_addr(ddr_oa), .out_data(ddr_od)
    );

    // ---------------------------------------------------------------- State save/restore port
    // Slot layout: for every layer, for every row r of the head state (DK*NGRP rows), SV_NB beats;
    // beat k holds heads 2k and 2k+1: {hist[b], hist[a], shift[b], shift[a], state[b], state[a]}.
    localparam int SV_SW   = GDR_LANES * SB;
    localparam int SV_HB   = 3 * 27;
    localparam int SV_NB   = (H + 1) / 2;
    localparam int SV_ROWS = NLAYERS * DK * (DV / GDR_LANES);
    initial if (2 * SV_SW + 10 + 2 * SV_HB > 512) $fatal(1, "state row pair does not fit a 512-bit beat");

    wire                 sv_mode = (lst == L_SAVE) || (lst == L_LOAD);
    logic                fx_read;
    logic [AW_ADDR-1:0]  fx_address;
    logic [3:0]          fx_bcnt;
    logic                sv_rd;
    logic [AW_ADDR-1:0]  sv_addr;
    logic                sv_wr;
    logic [511:0]        sv_wd;
    assign avmm_read       = ym_mode ? ym_read  : sv_mode ? sv_rd   : fx_read;
    assign avmm_address    = ym_mode ? ym_addr  : sv_mode ? sv_addr : fx_address;
    assign avmm_burstcount = ym_mode ? ym_bcnt  : sv_mode ? ((lst == L_SAVE) ? 4'd1 : 4'(SV_NB)) : fx_bcnt;
    assign avmm_write      = ym_mode ? ym_write : sv_wr;
    assign avmm_writedata  = ym_mode ? ym_wdata : sv_wd;
    assign avmm_ddr3_only  = ym_mode || sv_mode;
    assign avmm_fx_addr    = fx_address;

    logic [3:0]          sv_b, sv_rx;
    logic [1:0]          sv_ph;
    logic [15:0]         sv_rows;
    logic [511:0]        ld_buf [SV_NB];
    wire  [511:0]        sv_beat [SV_NB];
    genvar sb;
    generate for (sb = 0; sb < SV_NB; sb++) begin : g_svb
        localparam int HA = 2 * sb, HB = 2 * sb + 1;
        if (HB < H) begin : g_pair
            assign sv_beat[sb] = 512'({sv_oh[HB], sv_oh[HA], sv_osh[HB], sv_osh[HA], sv_ost[HB], sv_ost[HA]});
        end else begin : g_one
            assign sv_beat[sb] = 512'({sv_oh[HA], 5'd0, sv_osh[HA], {SV_SW{1'b0}}, sv_ost[HA]});
        end
    end endgenerate

    // ---------------------------------------------------------------- Layer Sequencer FSM
    typedef enum logic [4:0] {
        L_IDLE,
        L_CLR_WAIT,
        // Quantize helper states (feed vector -> wait nq_done)
        L_NQ_FEED,
        L_NQ_WAIT,
        // TMV pass-by-pass helper states (issue 1 pass -> capture y_cap -> drain to dest)
        L_TMV_ISSUE,
        L_TMV_WAIT,
        L_TMV_DRAIN,
        // Mixer & Memory coordination states
        L_GDR_WAIT,
        L_PKM_WAIT,
        L_DDR_WAIT,
        // State save/restore to DDR3
        L_SAVE,
        L_LOAD,
        L_YOUNG,
        L_YTRACE
    } lstate_t;
    lstate_t lst;

    // High-level step index in the layer:
    //   0: norm_codes(x, n1)
    //   1: tmv(q) -> gdr[0..H-1] sel 0
    //   2: tmv(k) -> gdr[0..H-1] sel 1
    //   3: tmv(v) -> gdr[0..H-1] sel 2
    //   4: tmv(g) -> gdr[0..H-1] sel 3
    //   5: tmv(a) -> gdr_in_a
    //   6: tmv(b) -> gdr_in_b
    //   7: run H parallel gdr_head -> o_ram
    //   8: plain_codes(o)
    //   9: tmv(o) -> x_ram += y
    //  10: norm_codes(x, n2) (+ launch ddr_start)
    //  11: tmv(query) -> q_ram
    //  12: PKM loop (rh=0..R_HEADS-1, half=0..1):
    //        plain_codes(q[rh, half]) -> tmv(sk[half][rh]) -> pkm_router -> (on half==1) L_PKM_WAIT
    //  13: L_DDR_WAIT -> x_ram += ddr_od -> DONE
    logic [3:0] step;
    logic [RHW-1:0] rh_idx;
    logic           half_idx;

    // Quantize feeder state
    logic [10:0]  nq_cnt, nq_tot;
    logic         nq_rd_v1;
    logic [1:0]   nq_src;     // 0=x+n1, 1=o_ram, 2=x+n2, 3=q_ram
    logic [QRY_W-1:0] nq_qbase;
    logic [HW_IDX-1:0] nq_oh_d1;

    // TMV pass-by-pass & double-buffered y_cap / y_next overlap state
    logic [TAW-1:0] pass_waddr;
    logic [TRW-1:0] pass_srow, pass_idx, mat_nl;
    logic [5:0]     mat_nw, mat_adj;
    logic [11:0]    mat_rows, grow;
    logic [3:0]     mat_dst;  // 0=q,1=k,2=v,3=g,4=a,5=b,6=x_add,7=q_ram,8=pkm
    logic [UB:0]    cap_rem;
    logic signed [31:0] y_cap  [UNITS];
    logic signed [31:0] y_next [UNITS];
    logic           tmv_got_y, next_issued, next_ready;

    // Pipelined residual add for tmv(o) -> x_ram (1 elem/cyc)
    logic               xadd_v1;
    logic [DW-1:0]      xadd_a1;
    logic signed [31:0] xadd_d1;

    // Lookahead read address for ddr_ov -> x_ram residual add
    logic [DW-1:0]      ddr_next_ra;
    logic               ddr_res_v1;
    logic [DW-1:0]      ddr_res_a1;
    logic signed [31:0] ddr_res_d1;

    // Wait-for-all gdr_done latches
    logic [H-1:0]       gdr_done_seen;

    // ---------------------------------------------------------------- Combinational RAM read muxes
    assign norm_ra = (NLAYERS == 1) ? NRM_AW'(nq_cnt[DW-1:0]) : (lay_nbase + NRM_AW'(nq_cnt[DW-1:0]));
    assign o_ra    = nq_cnt[DVW-1:0];
    assign qr_ra   = nq_qbase + QRY_W'(nq_cnt);

    always @* begin
        x_ra = x_rd_addr;
        if (lst == L_NQ_FEED && (nq_src == 2'd0 || nq_src == 2'd2)) begin
            x_ra = nq_cnt[DW-1:0];
        end else if (lst == L_TMV_DRAIN && mat_dst == 4'd6) begin
            x_ra = grow[DW-1:0];
        end else if (lst == L_DDR_WAIT) begin
            x_ra = ddr_ov ? (ddr_oa + 1'b1) : ddr_next_ra;
        end
    end

    assign busy = (lst != L_IDLE);

    // Helper task: configure and launch a matrix run on u_tmv
    task automatic launch_mat(
        input logic [TAW-1:0] wb,
        input logic [TRW-1:0] sb,
        input logic [5:0]     nw,
        input logic [TRW-1:0] nl,
        input logic [5:0]     adj_v,
        input logic [11:0]    nrows_tot,
        input logic [3:0]     dst
    );
        pass_waddr  <= wb;
        pass_srow   <= sb;
        pass_idx    <= '0;
        mat_nw      <= nw;
        mat_nl      <= nl;
        mat_adj     <= adj_v;
        mat_rows    <= nrows_tot;
        mat_dst     <= dst;
        grow        <= '0;
        next_issued <= 1'b0;
        next_ready  <= 1'b0;
        lst         <= L_TMV_ISSUE;
    endtask

    // ---------------------------------------------------------------- Main sequential logic
    always_ff @(posedge clk) begin
        x_we        <= 1'b0;
        qr_we       <= 1'b0;
        nq_start    <= 1'b0;
        nq_iv       <= 1'b0;
        tmv_start   <= 1'b0;
        gdr_clr_p   <= 1'b0;
        gdr_start_p <= 1'b0;
        gdr_sv_save_p <= 1'b0;
        gdr_sv_load_p <= 1'b0;
        gdr_sv_ack    <= 1'b0;
        pkm_start_v <= '0;
        ddr_start   <= 1'b0;
        ddr_req_v   <= 1'b0;
        done        <= 1'b0;
        ym_start    <= 1'b0;
        ym_tstart   <= 1'b0;
        y_qclr      <= 1'b0;
        for (int h = 0; h < H; h++) gdr_in_we[h] <= 1'b0;

        // External x_ram load when idle
        if (x_in_we && lst == L_IDLE) begin
            x_we <= 1'b1;
            x_wa <= x_in_addr;
            x_wd <= x_in_data;
        end

        // Pipelined residual add for tmv(o)
        if (xadd_v1) begin
            x_we <= 1'b1;
            x_wa <= xadd_a1;
            x_wd <= x_rd + xadd_d1;
        end
        xadd_v1 <= 1'b0;

        // Residual add for ddr3_expert_fetch output stream (runs during L_DDR_WAIT)
        if (ddr_res_v1) begin
            x_we <= 1'b1;
            x_wa <= ddr_res_a1;
            x_wd <= ddr_res_d1;
        end
        ddr_res_v1 <= 1'b0;

        if (ddr_ov) begin
            ddr_res_v1  <= 1'b1;
            ddr_res_a1  <= ddr_oa;
            ddr_res_d1  <= x_rd + ddr_od;
            ddr_next_ra <= ddr_oa + 1'b1;
        end

        if (rst) begin
            lst           <= L_IDLE;
            sv_wr    <= 1'b0;
            sv_rd         <= 1'b0;
            sv_ph         <= '0;
            step          <= '0;
            cur_layer     <= '0;
            lay_wbase     <= '0;
            lay_sbase     <= '0;
            lay_nbase     <= '0;
            lay_ddr_base  <= '0;
            rh_idx        <= '0;
            half_idx      <= 1'b0;
            nq_cnt        <= '0;
            nq_tot        <= '0;
            nq_rd_v1      <= 1'b0;
            nq_src        <= '0;
            nq_qbase      <= '0;
            nq_oh_d1      <= '0;
            nq_use_norm   <= 1'b0;
            nq_len        <= '0;
            nq_ix         <= '0;
            nq_iw         <= '0;
            pass_waddr    <= '0;
            pass_srow     <= '0;
            pass_idx      <= '0;
            mat_nw        <= '0;
            mat_nl        <= '0;
            mat_adj       <= '0;
            mat_rows      <= '0;
            mat_dst       <= '0;
            grow          <= '0;
            cap_rem       <= '0;
            tmv_got_y     <= 1'b0;
            next_issued   <= 1'b0;
            next_ready    <= 1'b0;
            pf_pop1       <= 1'b0;
            pf_sel        <= '0;
            ddr_req_v     <= 1'b0;
            ddr_req_slot  <= '0;
            ddr_req_gate  <= '0;
            y_round       <= 1'b0;
            y_fed         <= '0;
            y_bkt         <= '0;
            y_lbase       <= '0;
            for (int r = 0; r < R_HEADS; r++) begin
                pf_wp[r]  <= '0;
                pf_rp[r]  <= '0;
                pf_cnt[r] <= '0;
            end
            tmv_base      <= '0;
            tmv_sbase     <= '0;
            tmv_nwords    <= '0;
            tmv_nrows     <= '0;
            tmv_adj       <= '0;
            gdr_in_sel    <= '0;
            gdr_in_addr   <= '0;
            gdr_in_data   <= '0;
            gdr_done_seen <= '0;
            xadd_v1       <= 1'b0;
            xadd_a1       <= '0;
            xadd_d1       <= '0;
            ddr_next_ra   <= '0;
            ddr_res_v1    <= 1'b0;
            ddr_res_a1    <= '0;
            ddr_res_d1    <= '0;
            for (int h = 0; h < H; h++) begin
                gdr_in_a[h] <= '0;
                gdr_in_b[h] <= '0;
            end
        end else begin
            // ---- Parallel pkm_router skid FIFO push & 2-cycle collector -> u_ddr3
            begin
                logic [R_HEADS-1:0] pf_pop_en;
                pf_pop_en = '0;
                if (ddr_start) begin
                    pf_pop1 <= 1'b0;
                    for (int r = 0; r < R_HEADS; r++) begin
                        pf_wp[r]  <= '0;
                        pf_rp[r]  <= '0;
                        pf_cnt[r] <= '0;
                    end
                end else begin
                    if (pf_pop1) begin
                        // MLAB pf_rd[pf_sel] is now valid -> emit to u_ddr3 and pop!
                        ddr_req_v    <= 1'b1;
                        ddr_req_slot <= FSLOT_W'(pf_rd[pf_sel][32 +: SLOT_W]);
                        ddr_req_gate <= pf_rd[pf_sel][31:0];
                        pf_pop_en[pf_sel] = 1'b1;
                        pf_rp[pf_sel] <= pf_rp[pf_sel] + 5'd1;
                        pf_pop1      <= 1'b0;
                    end else if (ddr_rrdy) begin
                        // Pick lowest-index non-empty head FIFO
                        logic found;
                        logic [RHW-1:0] pick;
                        found = 1'b0;
                        pick  = '0;
                        for (int r = R_HEADS - 1; r >= 0; r--) begin
                            if (pf_cnt[r] != 6'd0) begin
                                found = 1'b1;
                                pick  = RHW'(r);
                            end
                        end
                        if (found) begin
                            pf_sel  <= pick;
                            pf_pop1 <= 1'b1;
                        end
                    end
                    for (int r = 0; r < R_HEADS; r++) begin
                        // young bucket = {head, the head's top slot} (router emits best first)
                        if (pkm_ov_v[r] && pkm_ok_v[r] == '0)
                            y_bkt[YBKW * r +: YBKW] <= {RHW'(r), pkm_slot_v[r][SLOTB-1:0]};
                        if (pkm_ov_v[r]) pf_wp[r] <= pf_wp[r] + 5'd1;
                        pf_cnt[r] <= pf_cnt[r] + (pkm_ov_v[r] ? 6'd1 : 6'd0) - (pf_pop_en[r] ? 6'd1 : 6'd0);
                    end
                end
            end

            // ---- young round: feed the hits (value rows at YSLOT0 + index, gate = young weight)
            if (y_round && y_fed < ym_nhit && ddr_rrdy && !ddr_req_v && !ddr_start) begin
                ddr_req_v    <= 1'b1;
                ddr_req_slot <= YSLOT0 + FSLOT_W'(ym_idx[YW * y_fed +: YW]);
                ddr_req_gate <= 32'(ym_w[17 * y_fed +: 17]);
                y_fed        <= y_fed + 3'd1;
            end

            case (lst)
                L_IDLE: begin
                    if (state_clr) begin
                        gdr_clr_p     <= 1'b1;
                        gdr_done_seen <= '0;
                        lst           <= L_CLR_WAIT;
                    end else if (state_save || state_load) begin
                        gdr_sv_save_p <= state_save;
                        gdr_sv_load_p <= state_load && !state_save;
                        gdr_done_seen <= '0;
                        sv_addr       <= sv_base;
                        sv_rd         <= 1'b0;
                        sv_b          <= '0;
                        sv_ph         <= '0;
                        sv_rows       <= '0;
                        sv_wr    <= 1'b0;
                        lst           <= state_save ? L_SAVE : L_LOAD;
                    end else if (tok_start) begin
                        // Layer 0, Step 0: norm_codes(x, n1)
                        cur_layer    <= '0;
                        lay_wbase    <= '0;
                        lay_sbase    <= '0;
                        lay_nbase    <= '0;
                        lay_ddr_base <= ddr_base;
                        step         <= 4'd0;
                        nq_start     <= 1'b1;
                        nq_use_norm  <= 1'b1;
                        nq_len       <= (NQW+1)'(D);
                        nq_src       <= 2'd0;
                        nq_cnt       <= '0;
                        nq_tot       <= 11'(D);
                        nq_rd_v1     <= 1'b0;
                        ddr_next_ra  <= '0;
                        lst          <= L_NQ_FEED;
                    end
                end

                L_SAVE: begin
                    logic [H-1:0] nxt;
                    nxt = gdr_done_seen | gdr_done_v;
                    gdr_done_seen <= nxt;
                    if (sv_wr) begin
                        if (!avmm_waitrequest) begin
                            sv_wr <= 1'b0;
                            sv_addr    <= sv_addr + 1'b1;
                            if (sv_b == 4'(SV_NB - 1)) begin
                                sv_b       <= '0;
                                gdr_sv_ack <= 1'b1;
                            end else begin
                                sv_b <= sv_b + 1'b1;
                            end
                        end
                    end else if (&nxt) begin
                        done <= 1'b1;
                        lst  <= L_IDLE;
                    end else if ((&sv_ovalid_v) && !gdr_sv_ack) begin
                        sv_wr     <= 1'b1;
                        sv_wd <= sv_beat[sv_b];
                    end
                end

                L_LOAD: begin
                    logic [H-1:0] nxt;
                    nxt = gdr_done_seen | gdr_done_v;
                    gdr_done_seen <= nxt;
                    case (sv_ph)
                        2'd0: begin
                            if (sv_rows == 16'(SV_ROWS)) begin
                                if (&nxt) begin
                                    done <= 1'b1;
                                    lst  <= L_IDLE;
                                end
                            end else begin
                                sv_rd <= 1'b1;
                                sv_rx <= '0;
                                sv_ph <= 2'd1;
                            end
                        end
                        2'd1: begin
                            if (sv_rd && !avmm_waitrequest) begin
                                sv_rd   <= 1'b0;
                                sv_addr <= sv_addr + AW_ADDR'(SV_NB);
                            end
                            if (avmm_readdatavalid) begin
                                ld_buf[sv_rx] <= avmm_readdata;
                                sv_rx         <= sv_rx + 1'b1;
                                if (sv_rx == 4'(SV_NB - 1)) sv_ph <= 2'd2;
                            end
                        end
                        2'd2: if (&sv_need_v) begin
                            gdr_sv_ack <= 1'b1;
                            sv_rows    <= sv_rows + 1'b1;
                            sv_ph      <= 2'd3;
                        end
                        default: sv_ph <= 2'd0;
                    endcase
                end

                L_CLR_WAIT: begin
                    logic [H-1:0] nxt;
                    nxt = gdr_done_seen | gdr_done_v;
                    gdr_done_seen <= nxt;
                    if (&nxt) begin
                        done <= 1'b1;
                        lst  <= L_IDLE;
                    end
                end

                // ---- Feed vector into fx_norm_quant (1-cycle RAM read latency)
                L_NQ_FEED: begin
                    if (nq_cnt < nq_tot) begin
                        nq_rd_v1 <= 1'b1;
                        nq_oh_d1 <= nq_cnt[DVW +: HW_IDX];
                        nq_cnt   <= nq_cnt + 1'b1;
                    end else begin
                        nq_rd_v1 <= 1'b0;
                    end

                    if (nq_rd_v1) begin
                        nq_iv <= 1'b1;
                        case (nq_src)
                            2'd0: begin nq_ix <= x_rd;           nq_iw <= n1_rd; end
                            2'd1: begin nq_ix <= o_rd[nq_oh_d1]; nq_iw <= 16'sd0; end
                            2'd2: begin nq_ix <= x_rd;           nq_iw <= n2_rd; end
                            2'd3: begin nq_ix <= qr_rd;          nq_iw <= 16'sd0; end
                        endcase
                    end

                    if (!nq_rd_v1 && (nq_cnt == nq_tot)) begin
                        lst <= L_NQ_WAIT;
                    end
                end

                L_NQ_WAIT: begin
                    if (nq_done) begin
                        case (step)
                            4'd0: begin
                                // Launch mixer Q projection (MX=20 -> adj=4)
                                step <= 4'd1;
                                launch_mat(lay_wbase + TAW'(WB_Q), lay_sbase + TRW'(SB_Q), 6'(NW_D), TRW'(NL_Q), 6'd4, 12'(H * DK), 4'd0);
                            end
                            4'd8: begin
                                // Launch mixer O projection (FX=16 -> adj=8) -> residual add to x_ram
                                step <= 4'd9;
                                launch_mat(lay_wbase + TAW'(WB_O), lay_sbase + TRW'(SB_O), 6'(NW_O), TRW'(NL_O), 6'd8, 12'(D), 4'd6);
                            end
                            4'd10: begin
                                // Launch memory query projection (FX=16 -> adj=8) + start DDR3 round
                                ddr_start   <= 1'b1;
                                ddr_next_ra <= '0;
                                y_qclr      <= 1'b1;
                                y_round     <= 1'b0;
                                y_lbase     <= young_base + AW_ADDR'(young_stride * cur_layer);
                                step        <= 4'd11;
                                launch_mat(lay_wbase + TAW'(WB_QRY), lay_sbase + TRW'(SB_QRY), 6'(NW_D), TRW'(NL_QRY), 6'd8, 12'(QRY_N), 4'd7);
                            end
                            4'd12: begin
                                // Launch PKM sub-key matmul sk[half_idx][rh_idx] -> parallel g_pkm[rh_idx]
                                int sk_k;
                                sk_k = (int'(half_idx) * R_HEADS) + int'(rh_idx);
                                if (!half_idx) pkm_start_v[rh_idx] <= 1'b1;
                                launch_mat(
                                    lay_wbase + TAW'(WB_SK0 + sk_k * NL_SK * NW_H),
                                    lay_sbase + TRW'(SB_SK0 + sk_k * NL_SK),
                                    6'(NW_H), TRW'(NL_SK), 6'd8, 12'(PK), 4'd8
                                );
                            end
                            default: lst <= L_IDLE;
                        endcase
                    end
                end

                // ---- Issue one pass (nrows=1) of u_tmv
                L_TMV_ISSUE: begin
                    if (!tmv_busy) begin
                        tmv_start  <= 1'b1;
                        tmv_base   <= pass_waddr;
                        tmv_sbase  <= pass_srow;
                        tmv_nwords <= mat_nw;
                        tmv_nrows  <= (TRW+1)'(1);
                        tmv_adj    <= mat_adj;
                        tmv_got_y  <= 1'b0;
                        lst        <= L_TMV_WAIT;
                    end
                end

                // ---- Capture UNITS outputs on tmv_yv into shift-register y_cap
                L_TMV_WAIT: begin
                    if (tmv_yv) begin
                        for (int u = 0; u < UNITS; u++)
                            y_cap[u] <= $signed(tmv_yout[48*u +: 32]);
                        tmv_got_y <= 1'b1;
                        cap_rem   <= (UB+1)'(UNITS);
                    end
                    if (tmv_got_y && !tmv_busy) begin
                        lst <= L_TMV_DRAIN;
                    end
                end

                // ---- Drain y_cap[0] element-by-element while overlapping next tmv pass into y_next!
                L_TMV_DRAIN: begin
                    // Background pre-issue pass_idx + 1 while current pass drains
                    if ((pass_idx < (mat_nl - 1'b1)) && !next_issued && !tmv_busy) begin
                        tmv_start   <= 1'b1;
                        tmv_base    <= pass_waddr + TAW'(mat_nw);
                        tmv_sbase   <= pass_srow + 1'b1;
                        tmv_nwords  <= mat_nw;
                        tmv_nrows   <= (TRW+1)'(1);
                        tmv_adj     <= mat_adj;
                        next_issued <= 1'b1;
                        next_ready  <= 1'b0;
                    end
                    if (tmv_yv) begin
                        for (int u = 0; u < UNITS; u++)
                            y_next[u] <= $signed(tmv_yout[48*u +: 32]);
                        next_ready <= 1'b1;
                    end

                    if (cap_rem == 0 || grow >= mat_rows) begin
                        // Pass drained! Wait 1 cycle if xadd_v1 still committing, then swap or advance step
                        if (!xadd_v1) begin
                            if (pass_idx == (mat_nl - 1'b1)) begin
                                // Entire matrix complete — advance layer step
                                case (step)
                                    4'd1: begin // Q done -> K
                                        step <= 4'd2;
                                        launch_mat(lay_wbase + TAW'(WB_K), lay_sbase + TRW'(SB_K), 6'(NW_D), TRW'(NL_K), 6'd4, 12'(H * DK), 4'd1);
                                    end
                                    4'd2: begin // K done -> V
                                        step <= 4'd3;
                                        launch_mat(lay_wbase + TAW'(WB_V), lay_sbase + TRW'(SB_V), 6'(NW_D), TRW'(NL_V), 6'd4, 12'(H * DV), 4'd2);
                                    end
                                    4'd3: begin // V done -> G
                                        step <= 4'd4;
                                        launch_mat(lay_wbase + TAW'(WB_G), lay_sbase + TRW'(SB_G), 6'(NW_D), TRW'(NL_G), 6'd8, 12'(H * DV), 4'd3);
                                    end
                                    4'd4: begin // G done -> A
                                        step <= 4'd5;
                                        launch_mat(lay_wbase + TAW'(WB_A), lay_sbase + TRW'(SB_A), 6'(NW_D), TRW'(NL_A), 6'd8, 12'(H), 4'd4);
                                    end
                                    4'd5: begin // A done -> B
                                        step <= 4'd6;
                                        launch_mat(lay_wbase + TAW'(WB_B), lay_sbase + TRW'(SB_B), 6'(NW_D), TRW'(NL_B), 6'd8, 12'(H), 4'd5);
                                    end
                                    4'd6: begin // B done -> launch H parallel gdr_head!
                                        step          <= 4'd7;
                                        gdr_start_p   <= 1'b1;
                                        gdr_done_seen <= '0;
                                        lst           <= L_GDR_WAIT;
                                    end
                                    4'd9: begin // O residual add done -> norm_codes(x, n2)
                                        step        <= 4'd10;
                                        nq_start    <= 1'b1;
                                        nq_use_norm <= 1'b1;
                                        nq_len      <= (NQW+1)'(D);
                                        nq_src      <= 2'd2;
                                        nq_cnt      <= '0;
                                        nq_tot      <= 11'(D);
                                        nq_rd_v1    <= 1'b0;
                                        lst         <= L_NQ_FEED;
                                    end
                                    4'd11: begin // Query done -> start PKM router head 0 half 0
                                        step        <= 4'd12;
                                        rh_idx      <= '0;
                                        half_idx    <= 1'b0;
                                        nq_start    <= 1'b1;
                                        nq_use_norm <= 1'b0;
                                        nq_len      <= (NQW+1)'(DQ / 2);
                                        nq_src      <= 2'd3;
                                        nq_qbase    <= '0;
                                        nq_cnt      <= '0;
                                        nq_tot      <= 11'(DQ / 2);
                                        nq_rd_v1    <= 1'b0;
                                        lst         <= L_NQ_FEED;
                                    end
                                    4'd12: begin // PKM sub-key half done — immediately feed next half/head in parallel!
                                        if (!half_idx) begin
                                            // Quantize half 1 of same router head rh_idx
                                            half_idx    <= 1'b1;
                                            nq_start    <= 1'b1;
                                            nq_use_norm <= 1'b0;
                                            nq_len      <= (NQW+1)'(DQ / 2);
                                            nq_src      <= 2'd3;
                                            nq_qbase    <= QRY_W'(int'(rh_idx) * DQ + (DQ / 2));
                                            nq_cnt      <= '0;
                                            nq_tot      <= 11'(DQ / 2);
                                            nq_rd_v1    <= 1'b0;
                                            lst         <= L_NQ_FEED;
                                        end else if (rh_idx == RHW'(R_HEADS - 1)) begin
                                            // All 4 parallel pkm_routers fed! Wait directly for u_ddr3 to finish all 112 experts!
                                            step <= 4'd13;
                                            lst  <= L_DDR_WAIT;
                                        end else begin
                                            // Immediately advance to next parallel pkm_router head (no L_PKM_WAIT!)
                                            rh_idx      <= rh_idx + 1'b1;
                                            half_idx    <= 1'b0;
                                            nq_start    <= 1'b1;
                                            nq_use_norm <= 1'b0;
                                            nq_len      <= (NQW+1)'(DQ / 2);
                                            nq_src      <= 2'd3;
                                            nq_qbase    <= QRY_W'((int'(rh_idx) + 1) * DQ);
                                            nq_cnt      <= '0;
                                            nq_tot      <= 11'(DQ / 2);
                                            nq_rd_v1    <= 1'b0;
                                            lst         <= L_NQ_FEED;
                                        end
                                    end
                                    default: lst <= L_IDLE;
                                endcase
                            end else if (next_ready && !tmv_busy) begin
                                // Zero-cycle handoff from overlapped y_next -> y_cap!
                                for (int u = 0; u < UNITS; u++)
                                    y_cap[u] <= y_next[u];
                                cap_rem     <= (UB+1)'(UNITS);
                                pass_idx    <= pass_idx + 1'b1;
                                pass_waddr  <= pass_waddr + TAW'(mat_nw);
                                pass_srow   <= pass_srow + 1'b1;
                                next_issued <= 1'b0;
                                next_ready  <= 1'b0;
                            end
                        end
                    end else begin
                        // Emit y_cap[0] to current destination (pkm_scv/pkm_scd driven combinationally)
                        logic take;
                        take = (mat_dst != 4'd8) || pkm_scr;
                        if (take) begin
                            case (mat_dst)
                                4'd0, 4'd1, 4'd2, 4'd3: begin
                                    gdr_in_we[grow[DVW +: HW_IDX]] <= 1'b1;
                                    gdr_in_sel  <= mat_dst[1:0];
                                    gdr_in_addr <= grow[DVW-1:0];
                                    gdr_in_data <= y_cap[0];
                                end
                                4'd4: gdr_in_a[grow[HW_IDX-1:0]] <= y_cap[0];
                                4'd5: gdr_in_b[grow[HW_IDX-1:0]] <= y_cap[0];
                                4'd6: begin
                                    // x_ra = grow driven combinationally; commit add next cycle!
                                    xadd_v1 <= 1'b1;
                                    xadd_a1 <= grow[DW-1:0];
                                    xadd_d1 <= y_cap[0];
                                end
                                4'd7: begin
                                    qr_we <= 1'b1;
                                    qr_wa <= grow[QRY_W-1:0];
                                    qr_wd <= y_cap[0];
                                end
                                default: ;
                            endcase
                            // Shift y_cap down by 1 (zero wide mux!)
                            for (int u = 0; u < UNITS - 1; u++)
                                y_cap[u] <= y_cap[u+1];
                            cap_rem <= cap_rem - 1'b1;
                            grow    <= grow + 1'b1;
                        end
                    end
                end

                // ---- Wait for all H parallel gdr_head engines to finish
                L_GDR_WAIT: begin
                    logic [H-1:0] nxt;
                    nxt = gdr_done_seen | gdr_done_v;
                    gdr_done_seen <= nxt;
                    if (&nxt) begin
                        // Step 8: plain_codes(o[0..H*DV-1])
                        step        <= 4'd8;
                        nq_start    <= 1'b1;
                        nq_use_norm <= 1'b0;
                        nq_len      <= (NQW+1)'(O_N);
                        nq_src      <= 2'd1;
                        nq_cnt      <= '0;
                        nq_tot      <= 11'(O_N);
                        nq_rd_v1    <= 1'b0;
                        lst         <= L_NQ_FEED;
                    end
                end

                // ---- Wait for ddr3_expert_fetch to finish emitting D residual updates
                L_DDR_WAIT: begin
                    if (ddr_done) begin
                        // Wait until ddr_res_v1 commits the final x_ram write before advancing
                        step <= 4'd14;
                    end else if (step == 4'd14 && !ddr_res_v1 && !y_round && YOUNG && young_en[cur_layer]) begin
                        ym_start <= 1'b1;
                        lst      <= L_YOUNG;
                    end else if (step == 4'd14 && !ddr_res_v1) begin
                        y_round <= 1'b0;
                        if (cur_layer == LAYW'(NLAYERS - 1)) begin
                            done <= 1'b1;
                            lst  <= L_IDLE;
                        end else begin
                            // Advance seamlessly to next layer!
                            cur_layer    <= cur_layer + 1'b1;
                            lay_wbase    <= lay_wbase + TAW'(LAYER_W_WORDS);
                            lay_sbase    <= lay_sbase + TRW'(LAYER_S_ROWS);
                            lay_nbase    <= lay_nbase + NRM_AW'(D);
                            lay_ddr_base <= lay_ddr_base + ddr_layer_stride;
                            step         <= 4'd0;
                            nq_start     <= 1'b1;
                            nq_use_norm  <= 1'b1;
                            nq_len       <= (NQW+1)'(D);
                            nq_src       <= 2'd0;
                            nq_cnt       <= '0;
                            nq_tot       <= 11'(D);
                            nq_rd_v1     <= 1'b0;
                            ddr_next_ra  <= '0;
                            lst          <= L_NQ_FEED;
                        end
                    end
                end

                // ---- Young neurons: match, optional trace, then a fetch round over the hits
                L_YOUNG, L_YTRACE: begin
                    logic go;
                    go = 1'b0;
                    if (lst == L_YOUNG && ym_done) begin
                        if (young_trace_en) begin
                            ym_tstart <= 1'b1;
                            lst       <= L_YTRACE;
                        end else go = 1'b1;
                    end
                    if (lst == L_YTRACE && ym_tdone) go = 1'b1;
                    if (go) begin
                        y_round <= 1'b1;
                        y_fed   <= '0;
                        lst     <= L_DDR_WAIT;
                        if (ym_nhit != 3'd0) begin
                            ddr_start   <= 1'b1;
                            ddr_next_ra <= '0;
                            step        <= 4'd13;
                        end else step <= 4'd14;
                    end
                end

                default: lst <= L_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
