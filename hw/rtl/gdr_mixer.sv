// gdr_head: One Gated Delta-Rule mixer head matching aa/intref.py::mixer + aa/statebits.py --rows
// bit for bit (between tmv(q,k,v,a,b,g) and plain_codes -> tmv(o)).
//
// RAM-backed, Stratix-V >=250 MHz pipelined architecture:
//   - All 128-entry buffers in M20K/MLAB (no wide FF arrays)
//   - Unconditional shared LANES-wide DSP banks with registered inputs & outputs:
//       * Mult A (LANES x 10x26 = 1 DSP/lane): (w_l * dec) shifted by (sh - 24)
//       * Mult B (LANES x 18x40 split 18x17 + 18x23 = 2 DSPs/lane): k*S_d, k*u, q*S_st
//   - Pipelined binary max-tree for row_max, 6-cycle S_P2_SH, coarse+fine barrel shifters
`default_nettype none

module mlab_ram #(parameter int W = 32, D = 16, AW = $clog2(D)) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] wa,
    input  wire [W-1:0]  wd,
    input  wire [AW-1:0] ra,
    output logic [W-1:0] rd
);
    (* ramstyle = "MLAB, no_rw_check" *) logic [W-1:0] mem [D];
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd <= mem[ra];
    end
endmodule

// Same as mlab_ram (registered read, 1 cycle) but in a block RAM: for the deep, narrow per-layer tables
// (768 x 16, 768 x 5), where an M20K holds what takes 12-24 LABs of MLAB. At 99% ALMs the logic matters more.
module m20k_small_ram #(parameter int W = 16, D = 768, AW = $clog2(D)) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] wa,
    input  wire [W-1:0]  wd,
    input  wire [AW-1:0] ra,
    output logic [W-1:0] rd
);
    (* ramstyle = "M20K, no_rw_check" *) logic [W-1:0] mem [D];
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd <= mem[ra];
    end
endmodule

module gdr_head #(
    parameter int DK      = 128,       // key dimension per head (power of 2)
    parameter int DV      = 128,       // value dimension per head (power of 2, = DK)
    parameter int LANES   = 8,         // parallel dv lanes per cycle (divides DV)
    parameter int SB      = 10,        // block-float state bits per element (8 or 10)
    parameter int QSCALE  = 5793,      // round(65536 / sqrt(DK))
    parameter int NLAYERS = 1,         // banked layers sharing this head engine
    parameter int LAYW    = (NLAYERS > 1) ? $clog2(NLAYERS) : 1,
    parameter int DKW     = $clog2(DK),
    parameter int DVW     = $clog2(DV)
) (
    input  wire                   clk,
    input  wire                   rst,
    // Layer select for config writes (dec_we, tap_we) and token execution (start)
    input  wire        [LAYW-1:0] cfg_layer,
    input  wire        [LAYW-1:0] run_layer,
    // Load LUT tables (2049 entries each, 26-bit signed)
    input  wire                   silu20_we,
    input  wire        [11:0]     silu20_wa,
    input  wire signed [25:0]     silu20_wd,
    input  wire                   silu16_we,
    input  wire        [11:0]     silu16_wa,
    input  wire signed [25:0]     silu16_wd,
    input  wire                   sig_we,
    input  wire        [11:0]     sig_wa,
    input  wire signed [25:0]     sig_wd,
    input  wire                   dec_we,
    input  wire        [11:0]     dec_wa,
    input  wire signed [25:0]     dec_wd,
    // Load conv taps ({w3, w2, w1, w0} Q14, 4x16b) and onorm (Q12, 16b in [15:0])
    // tap_sel: 0=cq, 1=ck, 2=cv, 3=onorm
    input  wire                   tap_we,
    input  wire        [1:0]      tap_sel,
    input  wire        [DVW-1:0]  tap_addr,
    input  wire        [63:0]     tap_data,
    // Load per-token vector inputs (in_sel: 0=q F20, 1=k F20, 2=v F20, 3=g F16)
    input  wire                   in_we,
    input  wire        [1:0]      in_sel,
    input  wire        [DVW-1:0]  in_addr,
    input  wire signed [31:0]     in_data,
    input  wire signed [31:0]     in_a,
    input  wire signed [31:0]     in_b,
    // Control
    input  wire                   state_clr,  // pulse to zero conv history and state RAM
    // ---- State save/restore (every layer's rows r = 0 .. DK*NGRP-1, in order):
    //   sv_save: sv_ovalid rises once row r's {state, shift (r<DK), conv hist (r<3DK)} sit on
    //            sv_o*; held until an sv_ack pulse moves on to the next row. done at the end.
    //   sv_load: the state_clr walk, writing sv_i* instead of zeros; sv_need is high while it
    //            waits for row r, and an sv_ack pulse writes it. done at the end.
    input  wire                   sv_save,
    input  wire                   sv_load,
    input  wire                   sv_ack,
    output logic                  sv_ovalid,
    output wire                   sv_need,
    output wire  [LANES*SB-1:0]   sv_ost,
    output wire  [4:0]            sv_osh,
    output wire  [3*27-1:0]       sv_oh,
    input  wire  [LANES*SB-1:0]   sv_ist,
    input  wire  [4:0]            sv_ish,
    input  wire  [3*27-1:0]       sv_ih,
    input  wire                   start,      // pulse to process loaded token
    output logic                  busy,
    output logic                  done,
    // Output stream (DV F16 words)
    output logic                  out_valid,
    output logic       [DVW-1:0]  out_addr,
    output logic signed [31:0]    out_data
);
    localparam int NGRP  = DV / LANES;
    localparam int GRPW  = $clog2(NGRP);
    localparam int LW    = $clog2(LANES);
    localparam int SAW   = DKW + GRPW;
    localparam int SW    = LANES * SB;
    localparam int HW    = 27;         // signed conv history width (27x16 = 1 DSP, >5x e2-t2 peak)
    localparam logic [39:0]        LIM_U = (40'd1 << (SB - 1)) - 40'd1;
    localparam logic signed [39:0] LIM_S = $signed(LIM_U);
    localparam logic [63:0]        EPS40 = 64'd1099512; // round(1e-6 * 2^40)

    function automatic logic signed [63:0] rsr64(input logic signed [63:0] v, input int s);
        logic signed [63:0] h;
        if (s <= 0) return v;
        h = 64'sd1 <<< (s - 1);
        return (v + h) >>> s;
    endfunction

    // ---------------------------------------------------------------- RAMs (banked across NLAYERS)
    localparam int ST_D  = NLAYERS * DK * NGRP;
    localparam int ST_AW = $clog2(ST_D);
    localparam int SH_D  = NLAYERS * DK;
    localparam int SH_AW = $clog2(SH_D);
    localparam int TH_D  = NLAYERS * 3 * DK;
    localparam int TH_AW = $clog2(TH_D);
    localparam int ON_D  = NLAYERS * DV;
    localparam int ON_AW = $clog2(ON_D);

    logic [LAYW-1:0] lay_r;
    // Precomputed 3*lay_r and 3*cfg_layer for exact 3*DK stride without wasted M20K
    wire [LAYW+1:0] lay3_run = ({2'b0, lay_r}     << 1) + {2'b0, lay_r};
    wire [LAYW+1:0] lay3_cfg = ({2'b0, cfg_layer} << 1) + {2'b0, cfg_layer};

    logic            st_we;
    logic [SAW-1:0]  st_wa, st_ra;
    logic [SW-1:0]   st_wd, st_rd;
    wire [ST_AW-1:0] st_wa_b = (NLAYERS == 1) ? ST_AW'(st_wa) : ST_AW'({lay_r, st_wa});
    wire [ST_AW-1:0] st_ra_b = (NLAYERS == 1) ? ST_AW'(st_ra) : ST_AW'({lay_r, st_ra});
    sdp_ram #(.W(SW), .D(ST_D)) u_state_ram (
        .clk, .we(st_we), .wa(st_wa_b), .wd(st_wd), .ra(st_ra_b), .rd(st_rd)
    );

    logic            sh_we;
    logic [DKW-1:0]  sh_wa, sh_ra;
    logic [4:0]      sh_wd, sh_rd;
    wire [SH_AW-1:0] sh_wa_b = (NLAYERS == 1) ? SH_AW'(sh_wa) : SH_AW'({lay_r, sh_wa});
    wire [SH_AW-1:0] sh_ra_b = (NLAYERS == 1) ? SH_AW'(sh_ra) : SH_AW'({lay_r, sh_ra});
    m20k_small_ram #(.W(5), .D(SH_D)) u_sh_ram (
        .clk, .we(sh_we), .wa(sh_wa_b), .wd(sh_wd), .ra(sh_ra_b), .rd(sh_rd)
    );

    logic              t_we, h_we;
    logic [DKW+1:0]    t_wa, t_ra, h_wa, h_ra;
    logic [63:0]       t_wd, t_rd;
    logic [3*HW-1:0]   h_wd, h_rd;
    wire [TH_AW-1:0] t_wa_b = (NLAYERS == 1) ? TH_AW'(t_wa) : TH_AW'({lay3_cfg + {LAYW'(0), t_wa[DKW+1:DKW]}, t_wa[DKW-1:0]});
    wire [TH_AW-1:0] t_ra_b = (NLAYERS == 1) ? TH_AW'(t_ra) : TH_AW'({lay3_run + {LAYW'(0), t_ra[DKW+1:DKW]}, t_ra[DKW-1:0]});
    wire [TH_AW-1:0] h_wa_b = (NLAYERS == 1) ? TH_AW'(h_wa) : TH_AW'({lay3_run + {LAYW'(0), h_wa[DKW+1:DKW]}, h_wa[DKW-1:0]});
    wire [TH_AW-1:0] h_ra_b = (NLAYERS == 1) ? TH_AW'(h_ra) : TH_AW'({lay3_run + {LAYW'(0), h_ra[DKW+1:DKW]}, h_ra[DKW-1:0]});
    sdp_ram #(.W(64), .D(TH_D)) u_tap_ram (
        .clk, .we(t_we), .wa(t_wa_b), .wd(t_wd), .ra(t_ra_b), .rd(t_rd)
    );
    sdp_ram #(.W(3 * HW), .D(TH_D)) u_hist_ram (
        .clk, .we(h_we), .wa(h_wa_b), .wd(h_wd), .ra(h_ra_b), .rd(h_rd)
    );

    logic               qk_we, vg_we;
    logic [DKW:0]       qk_wa, qk_ra;
    logic [DVW+1:0]     vg_wa, vg_ra;
    logic signed [31:0] qk_wd, qk_rd, vg_wd, vg_rd;
    sdp_ram #(.W(32), .D(2 * DK)) u_qk_ram (
        .clk, .we(qk_we), .wa(qk_wa), .wd(qk_wd), .ra(qk_ra), .rd(qk_rd)
    );
    sdp_ram #(.W(32), .D(3 * DV)) u_vg_ram (
        .clk, .we(vg_we), .wa(vg_wa), .wd(vg_wd), .ra(vg_ra), .rd(vg_rd)
    );

    logic               on_we;
    logic [DVW-1:0]     on_wa, on_ra;
    logic signed [15:0] on_wd, on_rd;
    wire [ON_AW-1:0] on_wa_b = (NLAYERS == 1) ? ON_AW'(on_wa) : ON_AW'({cfg_layer, on_wa});
    wire [ON_AW-1:0] on_ra_b = (NLAYERS == 1) ? ON_AW'(on_ra) : ON_AW'({lay_r, on_ra});
    m20k_small_ram #(.W(16), .D(ON_D)) u_onorm_ram (
        .clk, .we(on_we), .wa(on_wa_b), .wd(on_wd), .ra(on_ra_b), .rd(on_rd)
    );

    logic                  acc_we, row_we, u_we;
    logic [GRPW-1:0]       acc_wa, acc_ra, row_wa, row_ra, u_wa, u_ra;
    logic [LANES*64-1:0]   acc_wd, acc_rd;
    logic [LANES*40-1:0]   row_wd, row_rd;
    logic [LANES*32-1:0]   u_wd, u_rd;
    // Per-lane MLABs for acc/row/u RAMs (gives each lane its own rdaddr_reg, avoids wide fanout)
    genvar rl;
    generate for (rl = 0; rl < LANES; rl++) begin : g_lane_ram
        mlab_ram #(.W(64), .D(NGRP)) u_acc (
            .clk, .we(acc_we), .wa(acc_wa), .wd(acc_wd[rl*64 +: 64]),
            .ra(acc_ra), .rd(acc_rd[rl*64 +: 64])
        );
        mlab_ram #(.W(40), .D(NGRP)) u_row (
            .clk, .we(row_we), .wa(row_wa), .wd(row_wd[rl*40 +: 40]),
            .ra(row_ra), .rd(row_rd[rl*40 +: 40])
        );
        mlab_ram #(.W(32), .D(NGRP)) u_u (
            .clk, .we(u_we), .wa(u_wa), .wd(u_wd[rl*32 +: 32]),
            .ra(u_ra), .rd(u_rd[rl*32 +: 32])
        );
    end endgenerate

    // ---------------------------------------------------------------- shared fx_ops instances
    logic               s20_vin, s20_vout;
    logic signed [31:0] s20_x, s20_y;
    fx_lut #(.FRAC(20), .TW(26), .XW(32)) u_silu20 (
        .clk, .rst, .we(silu20_we), .wbank(1'b0), .waddr(silu20_wa), .wdata(silu20_wd),
        .valid_in(s20_vin), .rbank(1'b0), .x(s20_x), .mode(2'd1), .valid_out(s20_vout), .y(s20_y)
    );

    logic               s16_vin, s16_vout;
    logic signed [31:0] s16_x, s16_y;
    fx_lut #(.FRAC(16), .TW(26), .XW(32)) u_silu16 (
        .clk, .rst, .we(silu16_we), .wbank(1'b0), .waddr(silu16_wa), .wdata(silu16_wd),
        .valid_in(s16_vin), .rbank(1'b0), .x(s16_x), .mode(2'd1), .valid_out(s16_vout), .y(s16_y)
    );

    logic               sig_vin, sig_vout;
    logic signed [31:0] sig_x, sig_y;
    fx_lut #(.FRAC(16), .TW(26), .XW(32)) u_sig (
        .clk, .rst, .we(sig_we), .wbank(1'b0), .waddr(sig_wa), .wdata(sig_wd),
        .valid_in(sig_vin), .rbank(1'b0), .x(sig_x), .mode(2'd0), .valid_out(sig_vout), .y(sig_y)
    );

    logic               dec_vin, dec_vout;
    logic signed [31:0] dec_x, dec_y;
    fx_lut #(.FRAC(16), .TW(26), .XW(32), .NBANKS(NLAYERS)) u_dec (
        .clk, .rst, .we(dec_we), .wbank(cfg_layer), .waddr(dec_wa), .wdata(dec_wd),
        .valid_in(dec_vin), .rbank(lay_r), .x(dec_x), .mode(2'd0), .valid_out(dec_vout), .y(dec_y)
    );

    logic        sq_start, sq_busy, sq_done;
    logic [63:0] sq_rad;
    logic [31:0] sq_root;
    fx_isqrt #(.W(64)) u_isqrt (
        .clk, .rst, .start(sq_start), .rad(sq_rad), .busy(sq_busy), .done(sq_done), .root(sq_root)
    );

    logic               rv_prep, rv_pbusy, rv_pdone, rv_vin, rv_vout;
    logic [47:0]        rv_den;
    logic signed [63:0] rv_num, rv_quot;
    fx_rdiv_vec #(.NW(64), .DW(48)) u_rdiv (
        .clk, .rst,
        .prep_start(rv_prep), .den(rv_den), .prep_busy(rv_pbusy), .prep_done(rv_pdone),
        .valid_in(rv_vin), .num(rv_num), .valid_out(rv_vout), .quot(rv_quot)
    );

    // ---------------------------------------------------------------- FSM
    typedef enum logic [4:0] {
        S_IDLE, S_CLR, S_SCALAR,
        S_CONV_Q, S_L2Q_SQ, S_L2Q_PREP, S_L2Q_RUN,
        S_CONV_K, S_L2K_SQ, S_L2K_PREP, S_L2K_RUN,
        S_CONV_V,
        S_P1_LOAD, S_PASS1,
        S_VEC_U_RD, S_VEC_U,
        S_P2_LOAD, S_P2A, S_P2_SH, S_P2B,
        S_OUT_SQ_RD, S_OUT_SQ, S_OUT_SQ_FIN, S_OUT_ISQRT, S_OUT_PREP, S_OUT_RUN,
        S_SAVE
    } state_t;
    state_t st;
    logic               ld_mode;   // S_CLR writes sv_i* (state load) instead of zeros
    logic [1:0]         sv_ph;     // S_SAVE: 0 set read address, 1-2 RAM latency, 3 hold for ack
    assign sv_need = (st == S_CLR) && ld_mode && (clr_cnt < (DK * NGRP));
    assign sv_ost  = st_rd;
    assign sv_osh  = sh_rd;
    assign sv_oh   = h_rd;

    logic signed [31:0] beta_r, dec_r;
    logic signed [31:0] qk_row_r;
    logic [4:0]         sh_row_r;
    logic               sh_ge24;
    logic [4:0]         sh_l24, sh_r24;
    logic signed [35:0] sh_rnd24;
    logic [63:0]        sum_sq;
    logic [SAW:0]       clr_cnt;
    logic [DVW:0]       scnt, rcnt;
    logic [DKW-1:0]     row_i;
    logic [GRPW-1:0]    grp_g;
    logic [3:0]         flush_cnt;
    logic               rd_v1, rd_v2, rd_v3;
    logic [DVW-1:0]     rd_c1;

    // ---- Pipelined 4-tap conv (registered inputs -> 4x 27x16 DSP -> 2-stage adder)
    logic               conv_v1, conv_v2, conv_v3;
    (* maxfan = 8 *) logic signed [HW-1:0] ch0, ch1, ch2, ch3;
    logic signed [15:0]   ct0, ct1, ct2, ct3;
    logic signed [43:0]   conv_p0, conv_p1, conv_p2, conv_p3;
    logic signed [45:0]   conv_s0, conv_s1;

    // ---- Pipelined shared 32x32 squarer (abs -> lo16/hi16 -> 3x 16x16 DSP -> sum)
    logic               sq_v1, sq_v2, sq_v3;
    logic               sq_last1, sq_last2, sq_last3;
    logic [31:0]        sq_abs1;
    logic [31:0]        sq_ll2, sq_lh2, sq_hh2;
    logic [63:0]        sq_prod3;

    // ---- Shared unconditional LANES-wide DSP banks (registered I/O -> >350 MHz)
    // Mult A: w_r[l] (SB-bit signed) * dec_s26 (26-bit signed) = 1 DSP/lane
    // Mult B: mb_in[l] (40-bit signed, split 17u + 23s) * qk_s18 (18-bit signed) = 2 DSPs/lane
    logic signed [SB-1:0] w_r    [LANES];
    logic signed [35:0]   ma_p   [LANES];
    logic signed [39:0]   ma_c   [LANES];
    logic signed [39:0]   p_sd5  [LANES];
    logic signed [39:0]   p_mb5  [LANES];

    logic signed [39:0]   mb_in  [LANES];
    logic signed [35:0]   mb_lo  [LANES];
    logic signed [40:0]   mb_hi  [LANES];
    logic signed [57:0]   mb_out [LANES];

    logic signed [63:0]   acc_r9 [LANES];
    logic signed [57:0]   mb_r9  [LANES];

    wire signed [25:0]    dec_s26 = dec_r[25:0];
    wire signed [17:0]    qk_s18  = qk_row_r[17:0];

    always_ff @(posedge clk) begin
        for (int l = 0; l < LANES; l++) begin
            ma_p[l]   <= w_r[l] * dec_s26;
            mb_lo[l]  <= $signed({1'b0, mb_in[l][16:0]}) * qk_s18;
            mb_hi[l]  <= $signed(mb_in[l][39:17])        * qk_s18;
            mb_out[l] <= (58'(mb_hi[l]) <<< 17) + 58'(mb_lo[l]);
        end
    end

    // ---- Row sweep pipeline tracking (stages 1..11)
    logic [11:1]     p_v;
    logic [GRPW-1:0] p_g [1:11];

    // ---- S_P2A binary max-tree registers (supports LANES = 8 or 16)
    logic signed [39:0] s_new6 [LANES];
    logic [39:0]        mag7   [LANES];
    logic [39:0]        m7b    [8];
    logic [39:0]        m8     [4];
    logic [39:0]        m9     [2];
    logic [39:0]        m10;

    // ---- S_P2_SH 6-cycle shift calculation
    logic [39:0]        row_max, lim_sh0, rsr_a, rsr_b;
    logic [2:0]         sh_step;
    logic               rm_le_lim;
    logic [5:0]         rm_msb_r;
    logic [4:0]         sh0_r, sh1_r, sh_new;
    logic signed [39:0] sh_half_r;

    // Split 40-bit priority encoder into two 20-bit halves
    logic [4:0] msb_lo, msb_hi;
    logic       hi_nz;
    always @* begin
        msb_lo = 5'd0;
        msb_hi = 5'd0;
        hi_nz  = 1'b0;
        for (int b = 0; b < 20; b++) begin
            if (row_max[b])      msb_lo = b[4:0];
            if (row_max[20 + b]) begin msb_hi = b[4:0]; hi_nz = 1'b1; end
        end
    end

    // ---- S_P2B quantize/clip pipeline
    logic signed [39:0] q_s2  [LANES];
    logic signed [39:0] q_s3  [LANES];
    logic signed [SB-1:0] q_cl4 [LANES];

    // ---- S_VEC_U / S_OUT_SQ group buffer & lane pipeline
    logic [LANES*64-1:0] acc_grp_r;
    logic [LANES*32-1:0] u_grp_r;
    logic [LW:0]         lane_l;
    logic [5:1]          vu_v;
    logic [LW-1:0]       vu_l1, vu_l2, vu_l3, vu_l4, vu_l5;
    logic signed [31:0]  vu_ks1, vu_v1;
    logic signed [35:0]  vu_diff2;
    logic signed [35:0]  vu_plo3;
    logic signed [36:0]  vu_phi3;
    logic signed [53:0]  vu_prod4;

    logic                os_v1;
    logic [LW-1:0]       os_l1;
    logic signed [31:0]  os_oj1;

    // ---- S_L2Q_RUN output multiply pipeline
    logic                l2q_v1;
    logic [DKW-1:0]      l2q_c1;
    logic signed [35:0]  l2q_p1;

    // ---- S_OUT_RUN input & output multiply pipelines + 7-cycle s16 delay (13 - 6 = 7)
    logic signed [31:0]  qk_r1, vg_r1, vg_r2;
    logic signed [15:0]  on_r1;
    logic signed [33:0]  om_lo;
    logic signed [30:0]  om_hi;

    logic signed [31:0]  s16_d [8];
    logic                ov1, ov2, ov3;
    logic                olast1, olast2, olast3;
    logic [DVW-1:0]      oa1, oa2, oa3;
    logic signed [31:0]  oq_r;
    logic signed [26:0]  og_r;
    logic signed [44:0]  op_lo;
    logic signed [41:0]  op_hi;
    logic signed [63:0]  op_sum;

    // ---------------------------------------------------------------- RAM address muxes
    assign t_we  = tap_we && (tap_sel != 2'd3);
    assign t_wa  = {tap_sel, tap_addr[DKW-1:0]};
    assign t_wd  = tap_data;
    assign on_we = tap_we && (tap_sel == 2'd3);
    assign on_wa = tap_addr;
    assign on_wd = $signed(tap_data[15:0]);

    assign st_ra  = (st == S_SAVE) ? clr_cnt[SAW-1:0] : {row_i, grp_g};
    assign sh_ra  = (st == S_SAVE) ? clr_cnt[DKW-1:0] : row_i;
    assign u_ra   = grp_g;
    assign row_ra = grp_g;

    always @* begin
        t_ra   = '0;
        h_ra   = '0;
        qk_ra  = '0;
        vg_ra  = '0;
        on_ra  = scnt[DVW-1:0];
        acc_ra = grp_g;

        case (st)
            S_CONV_Q: begin
                t_ra  = {2'd0, scnt[DKW-1:0]};
                h_ra  = {2'd0, scnt[DKW-1:0]};
                qk_ra = {1'b0, scnt[DKW-1:0]};
            end
            S_L2Q_RUN: qk_ra = {1'b0, scnt[DKW-1:0]};
            S_CONV_K: begin
                t_ra  = {2'd1, scnt[DKW-1:0]};
                h_ra  = {2'd1, scnt[DKW-1:0]};
                qk_ra = {1'b1, scnt[DKW-1:0]};
            end
            S_L2K_RUN: qk_ra = {1'b1, scnt[DKW-1:0]};
            S_CONV_V: begin
                t_ra  = {2'd2, scnt[DVW-1:0]};
                h_ra  = {2'd2, scnt[DVW-1:0]};
                vg_ra = {2'd0, scnt[DVW-1:0]};
            end
            S_P1_LOAD: qk_ra  = {1'b1, row_i};
            S_PASS1:   acc_ra = p_g[7];
            S_VEC_U_RD: begin
                acc_ra = grp_g;
                vg_ra  = {2'd0, grp_g, {LW{1'b0}}};
            end
            S_VEC_U: begin
                acc_ra = grp_g;
                vg_ra  = {2'd0, grp_g, lane_l[LW-1:0] + LW'(1)};
            end
            S_P2_LOAD: qk_ra  = {1'b1, row_i};
            S_P2_SH:   qk_ra  = {1'b0, row_i};
            S_P2B:     acc_ra = p_g[6];
            S_OUT_SQ_RD, S_OUT_SQ: acc_ra = grp_g;
            S_OUT_RUN: begin
                qk_ra = {1'b0, scnt[DVW-1:0]};
                vg_ra = {2'd1, scnt[DVW-1:0]};
                on_ra = scnt[DVW-1:0];
            end
            default: ;
        endcase
        if (st == S_SAVE) h_ra = clr_cnt[DKW+1:0];
    end

    assign busy = (st != S_IDLE);

    // ---------------------------------------------------------------- main sequential block
    always_ff @(posedge clk) begin
        done      <= 1'b0;
        st_we     <= 1'b0;
        sh_we     <= 1'b0;
        h_we      <= 1'b0;
        qk_we     <= 1'b0;
        vg_we     <= 1'b0;
        acc_we    <= 1'b0;
        row_we    <= 1'b0;
        u_we      <= 1'b0;
        s20_vin   <= 1'b0;
        s16_vin   <= 1'b0;
        sig_vin   <= 1'b0;
        dec_vin   <= 1'b0;
        sq_start  <= 1'b0;
        rv_prep   <= 1'b0;
        rv_vin    <= 1'b0;
        out_valid <= 1'b0;

        // External per-token input writes when idle
        if (in_we && st == S_IDLE) begin
            case (in_sel)
                2'd0: begin qk_we <= 1'b1; qk_wa <= {1'b0, in_addr[DKW-1:0]}; qk_wd <= in_data; end
                2'd1: begin qk_we <= 1'b1; qk_wa <= {1'b1, in_addr[DKW-1:0]}; qk_wd <= in_data; end
                2'd2: begin vg_we <= 1'b1; vg_wa <= {2'd0, in_addr[DVW-1:0]}; vg_wd <= in_data; end
                2'd3: begin vg_we <= 1'b1; vg_wa <= {2'd1, in_addr[DVW-1:0]}; vg_wd <= in_data; end
            endcase
        end

        // 8-cycle delay line aligning fx_lut (6 cyc) with fx_rdiv_vec (14 cyc)
        s16_d[0] <= s16_y;
        for (int i = 1; i < 8; i++) s16_d[i] <= s16_d[i-1];

        // Unconditional 4-tap conv DSP + adder stages (fed by ch0..3, ct0..3)
        conv_p0 <= ch0 * ct0;
        conv_p1 <= ch1 * ct1;
        conv_p2 <= ch2 * ct2;
        conv_p3 <= ch3 * ct3;
        conv_s0 <= 46'(conv_p0) + 46'(conv_p1);
        conv_s1 <= 46'(conv_p2) + 46'(conv_p3);

        // Unconditional 32x32 squarer DSP stages (lo16/hi16 -> 3x 16x16)
        sq_ll2   <= sq_abs1[15:0]  * sq_abs1[15:0];
        sq_lh2   <= sq_abs1[15:0]  * sq_abs1[31:16];
        sq_hh2   <= sq_abs1[31:16] * sq_abs1[31:16];
        sq_prod3 <= {sq_hh2, sq_ll2} + ({15'd0, sq_lh2, 17'd0});

        if (rst) begin
            st        <= S_IDLE;
            lay_r     <= '0;
            clr_cnt   <= '0;
            ld_mode   <= 1'b0;
            sv_ph     <= '0;
            sv_ovalid <= 1'b0;
            scnt      <= '0;
            rcnt      <= '0;
            row_i     <= '0;
            grp_g     <= '0;
            lane_l    <= '0;
            flush_cnt <= '0;
            rd_v1     <= 1'b0;
            rd_v2     <= 1'b0;
            rd_v3     <= 1'b0;
            rd_c1     <= '0;
            conv_v1   <= 1'b0;
            conv_v2   <= 1'b0;
            conv_v3   <= 1'b0;
            sq_v1     <= 1'b0;
            sq_v2     <= 1'b0;
            sq_v3     <= 1'b0;
            sq_last1  <= 1'b0;
            sq_last2  <= 1'b0;
            sq_last3  <= 1'b0;
            p_v       <= '0;
            vu_v      <= '0;
            os_v1     <= 1'b0;
            l2q_v1    <= 1'b0;
            ov1       <= 1'b0;
            ov2       <= 1'b0;
            ov3       <= 1'b0;
            sum_sq    <= '0;
            row_max   <= '0;
            sh_new    <= '0;
            sh_half_r <= '0;
            sh_step   <= '0;
            beta_r    <= '0;
            dec_r     <= '0;
            qk_row_r  <= '0;
            sh_row_r  <= '0;
            sh_ge24   <= 1'b0;
            sh_l24    <= '0;
            sh_r24    <= '0;
            sh_rnd24  <= '0;
            out_addr  <= '0;
            out_data  <= '0;
        end else begin
            case (st)
                S_IDLE: begin
                    if (state_clr || sv_load) begin
                        st      <= S_CLR;
                        lay_r   <= '0;
                        clr_cnt <= '0;
                        ld_mode <= sv_load && !state_clr;
                    end else if (sv_save) begin
                        st      <= S_SAVE;
                        lay_r   <= '0;
                        clr_cnt <= '0;
                        sv_ph   <= 2'd0;
                    end else if (start) begin
                        lay_r   <= (NLAYERS == 1) ? '0 : run_layer;
                        st      <= S_SCALAR;
                        sig_vin <= 1'b1; sig_x <= in_b;
                        dec_vin <= 1'b1; dec_x <= in_a;
                    end
                end

                S_CLR: begin
                    if (clr_cnt < (DK * NGRP)) begin
                        if (!ld_mode || sv_ack) begin
                            st_we <= 1'b1;
                            st_wa <= clr_cnt[SAW-1:0];
                            st_wd <= ld_mode ? sv_ist : '0;
                            if (clr_cnt < DK) begin
                                sh_we <= 1'b1; sh_wa <= clr_cnt[DKW-1:0]; sh_wd <= ld_mode ? sv_ish : 5'd0;
                            end
                            if (clr_cnt < (3 * DK)) begin
                                h_we <= 1'b1; h_wa <= clr_cnt[DKW+1:0]; h_wd <= ld_mode ? sv_ih : '0;
                            end
                            clr_cnt <= clr_cnt + 1'b1;
                        end
                    end else begin
                        // One idle cycle lets the final st_we commit under the current lay_r
                        if (lay_r == LAYW'(NLAYERS - 1)) begin
                            st   <= S_IDLE;
                            done <= 1'b1;
                        end else begin
                            lay_r   <= lay_r + 1'b1;
                            clr_cnt <= '0;
                        end
                    end
                end

                S_SAVE: begin
                    case (sv_ph)
                        2'd0: sv_ph <= 2'd1;   // h_ra follows clr_cnt (comb block)
                        2'd1: sv_ph <= 2'd2;
                        2'd2: begin
                            sv_ovalid <= 1'b1;
                            sv_ph     <= 2'd3;
                        end
                        default: if (sv_ack) begin
                            sv_ovalid <= 1'b0;
                            sv_ph     <= 2'd0;
                            if (clr_cnt == (SAW+1)'(DK * NGRP - 1)) begin
                                clr_cnt <= '0;
                                if (lay_r == LAYW'(NLAYERS - 1)) begin
                                    st   <= S_IDLE;
                                    done <= 1'b1;
                                end else begin
                                    lay_r <= lay_r + 1'b1;
                                end
                            end else begin
                                clr_cnt <= clr_cnt + 1'b1;
                            end
                        end
                    endcase
                end

                S_SCALAR: begin
                    if (sig_vout) beta_r <= sig_y;
                    if (dec_vout) begin
                        dec_r   <= dec_y;
                        st      <= S_CONV_Q;
                        scnt    <= '0;
                        rcnt    <= '0;
                        rd_v1   <= 1'b0;
                        conv_v1 <= 1'b0;
                        conv_v2 <= 1'b0;
                        conv_v3 <= 1'b0;
                        sq_v1   <= 1'b0;
                        sq_v2   <= 1'b0;
                        sq_v3   <= 1'b0;
                        sum_sq  <= '0;
                    end
                end

                // ---- Conv + silu(F20) + pipelined sum_sq for Q
                S_CONV_Q: begin
                    if (scnt < DK) begin
                        rd_v1 <= 1'b1;
                        rd_c1 <= scnt[DVW-1:0];
                        scnt  <= scnt + 1'b1;
                    end else begin
                        rd_v1 <= 1'b0;
                    end

                    conv_v1 <= rd_v1;
                    conv_v2 <= conv_v1;
                    conv_v3 <= conv_v2;
                    if (rd_v1) begin
                        logic signed [HW-1:0] cur_q;
                        cur_q = qk_rd[HW-1:0];
                        ch0  <= $signed(h_rd[0*HW +: HW]);
                        ch1  <= $signed(h_rd[1*HW +: HW]);
                        ch2  <= $signed(h_rd[2*HW +: HW]);
                        ch3  <= cur_q;
                        ct0  <= $signed(t_rd[15:0]);
                        ct1  <= $signed(t_rd[31:16]);
                        ct2  <= $signed(t_rd[47:32]);
                        ct3  <= $signed(t_rd[63:48]);
                        h_we <= 1'b1; h_wa <= {2'd0, rd_c1[DKW-1:0]};
                        h_wd <= {cur_q, h_rd[2*HW +: HW], h_rd[1*HW +: HW]};
                    end
                    if (conv_v3) begin
                        logic signed [47:0] acc;
                        acc     = 48'(conv_s0) + 48'(conv_s1);
                        s20_vin <= 1'b1;
                        s20_x   <= 32'((acc + 48'sd8192) >>> 14);
                    end

                    // Capture silu20 output -> write qk_ram & feed 3-stage squarer
                    sq_v1    <= s20_vout;
                    sq_last1 <= s20_vout && (rcnt == (DK - 1));
                    if (s20_vout) begin
                        qk_we   <= 1'b1; qk_wa <= {1'b0, rcnt[DKW-1:0]}; qk_wd <= s20_y;
                        sq_abs1 <= s20_y[31] ? 32'(-s20_y) : 32'(s20_y);
                        if (rcnt != (DK - 1)) rcnt <= rcnt + 1'b1;
                    end
                    sq_v2    <= sq_v1;    sq_last2 <= sq_last1;
                    sq_v3    <= sq_v2;    sq_last3 <= sq_last2;
                    if (sq_v3) begin
                        logic [63:0] next_sq;
                        next_sq = sum_sq + sq_prod3;
                        sum_sq <= next_sq;
                        if (sq_last3) begin
                            st       <= S_L2Q_SQ;
                            sq_start <= 1'b1;
                            sq_rad   <= next_sq;
                        end
                    end
                end

                S_L2Q_SQ: begin
                    if (sq_done) begin
                        st      <= S_L2Q_PREP;
                        rv_prep <= 1'b1;
                        rv_den  <= (sq_root == 32'd0) ? 48'd1 : {16'd0, sq_root};
                    end
                end

                S_L2Q_PREP: begin
                    if (rv_pdone) begin
                        st     <= S_L2Q_RUN;
                        scnt   <= '0;
                        rcnt   <= '0;
                        rd_v1  <= 1'b0;
                        l2q_v1 <= 1'b0;
                    end
                end

                S_L2Q_RUN: begin
                    if (scnt < DK) begin
                        rd_v1 <= 1'b1;
                        scnt  <= scnt + 1'b1;
                    end else begin
                        rd_v1 <= 1'b0;
                    end
                    if (rd_v1) begin
                        rv_vin <= 1'b1;
                        rv_num <= $signed({{16{qk_rd[31]}}, qk_rd, 16'b0});
                    end
                    l2q_v1 <= rv_vout;
                    if (rv_vout) begin
                        l2q_c1 <= rcnt[DKW-1:0];
                        l2q_p1 <= $signed(rv_quot[17:0]) * 18'(QSCALE);
                        rcnt   <= rcnt + 1'b1;
                    end
                    if (l2q_v1) begin
                        qk_we <= 1'b1;
                        qk_wa <= {1'b0, l2q_c1};
                        qk_wd <= 32'((l2q_p1 + 36'sd32768) >>> 16);
                        if (l2q_c1 == DKW'(DK - 1)) begin
                            st      <= S_CONV_K;
                            scnt    <= '0;
                            rcnt    <= '0;
                            rd_v1   <= 1'b0;
                            conv_v1 <= 1'b0;
                            conv_v2 <= 1'b0;
                            conv_v3 <= 1'b0;
                            sq_v1   <= 1'b0;
                            sq_v2   <= 1'b0;
                            sq_v3   <= 1'b0;
                            sum_sq  <= '0;
                        end
                    end
                end

                // ---- Conv + silu(F20) + pipelined sum_sq for K
                S_CONV_K: begin
                    if (scnt < DK) begin
                        rd_v1 <= 1'b1;
                        rd_c1 <= scnt[DVW-1:0];
                        scnt  <= scnt + 1'b1;
                    end else begin
                        rd_v1 <= 1'b0;
                    end

                    conv_v1 <= rd_v1;
                    conv_v2 <= conv_v1;
                    conv_v3 <= conv_v2;
                    if (rd_v1) begin
                        logic signed [HW-1:0] cur_k;
                        cur_k = qk_rd[HW-1:0];
                        ch0  <= $signed(h_rd[0*HW +: HW]);
                        ch1  <= $signed(h_rd[1*HW +: HW]);
                        ch2  <= $signed(h_rd[2*HW +: HW]);
                        ch3  <= cur_k;
                        ct0  <= $signed(t_rd[15:0]);
                        ct1  <= $signed(t_rd[31:16]);
                        ct2  <= $signed(t_rd[47:32]);
                        ct3  <= $signed(t_rd[63:48]);
                        h_we <= 1'b1; h_wa <= {2'd1, rd_c1[DKW-1:0]};
                        h_wd <= {cur_k, h_rd[2*HW +: HW], h_rd[1*HW +: HW]};
                    end
                    if (conv_v3) begin
                        logic signed [47:0] acc;
                        acc     = 48'(conv_s0) + 48'(conv_s1);
                        s20_vin <= 1'b1;
                        s20_x   <= 32'((acc + 48'sd8192) >>> 14);
                    end

                    sq_v1    <= s20_vout;
                    sq_last1 <= s20_vout && (rcnt == (DK - 1));
                    if (s20_vout) begin
                        qk_we   <= 1'b1; qk_wa <= {1'b1, rcnt[DKW-1:0]}; qk_wd <= s20_y;
                        sq_abs1 <= s20_y[31] ? 32'(-s20_y) : 32'(s20_y);
                        if (rcnt != (DK - 1)) rcnt <= rcnt + 1'b1;
                    end
                    sq_v2    <= sq_v1;    sq_last2 <= sq_last1;
                    sq_v3    <= sq_v2;    sq_last3 <= sq_last2;
                    if (sq_v3) begin
                        logic [63:0] next_sq;
                        next_sq = sum_sq + sq_prod3;
                        sum_sq <= next_sq;
                        if (sq_last3) begin
                            st       <= S_L2K_SQ;
                            sq_start <= 1'b1;
                            sq_rad   <= next_sq;
                        end
                    end
                end

                S_L2K_SQ: begin
                    if (sq_done) begin
                        st      <= S_L2K_PREP;
                        rv_prep <= 1'b1;
                        rv_den  <= (sq_root == 32'd0) ? 48'd1 : {16'd0, sq_root};
                    end
                end

                S_L2K_PREP: begin
                    if (rv_pdone) begin
                        st    <= S_L2K_RUN;
                        scnt  <= '0;
                        rcnt  <= '0;
                        rd_v1 <= 1'b0;
                    end
                end

                S_L2K_RUN: begin
                    if (scnt < DK) begin
                        rd_v1 <= 1'b1;
                        scnt  <= scnt + 1'b1;
                    end else begin
                        rd_v1 <= 1'b0;
                    end
                    if (rd_v1) begin
                        rv_vin <= 1'b1;
                        rv_num <= $signed({{16{qk_rd[31]}}, qk_rd, 16'b0});
                    end
                    if (rv_vout) begin
                        qk_we <= 1'b1;
                        qk_wa <= {1'b1, rcnt[DKW-1:0]};
                        qk_wd <= rv_quot[31:0];
                        if (rcnt == (DK - 1)) begin
                            st      <= S_CONV_V;
                            scnt    <= '0;
                            rcnt    <= '0;
                            rd_v1   <= 1'b0;
                            conv_v1 <= 1'b0;
                            conv_v2 <= 1'b0;
                            conv_v3 <= 1'b0;
                        end else begin
                            rcnt <= rcnt + 1'b1;
                        end
                    end
                end

                // ---- Conv + silu(F20) for V (also zeros u_acc_ram for Pass 1)
                S_CONV_V: begin
                    if (scnt < NGRP) begin
                        acc_we <= 1'b1;
                        acc_wa <= scnt[GRPW-1:0];
                        acc_wd <= '0;
                    end
                    if (scnt < DV) begin
                        rd_v1 <= 1'b1;
                        rd_c1 <= scnt[DVW-1:0];
                        scnt  <= scnt + 1'b1;
                    end else begin
                        rd_v1 <= 1'b0;
                    end

                    conv_v1 <= rd_v1;
                    conv_v2 <= conv_v1;
                    conv_v3 <= conv_v2;
                    if (rd_v1) begin
                        logic signed [HW-1:0] cur_v;
                        cur_v = vg_rd[HW-1:0];
                        ch0  <= $signed(h_rd[0*HW +: HW]);
                        ch1  <= $signed(h_rd[1*HW +: HW]);
                        ch2  <= $signed(h_rd[2*HW +: HW]);
                        ch3  <= cur_v;
                        ct0  <= $signed(t_rd[15:0]);
                        ct1  <= $signed(t_rd[31:16]);
                        ct2  <= $signed(t_rd[47:32]);
                        ct3  <= $signed(t_rd[63:48]);
                        h_we <= 1'b1; h_wa <= {2'd2, rd_c1[DVW-1:0]};
                        h_wd <= {cur_v, h_rd[2*HW +: HW], h_rd[1*HW +: HW]};
                    end
                    if (conv_v3) begin
                        logic signed [47:0] acc;
                        acc     = 48'(conv_s0) + 48'(conv_s1);
                        s20_vin <= 1'b1;
                        s20_x   <= 32'((acc + 48'sd8192) >>> 14);
                    end

                    if (s20_vout) begin
                        vg_we <= 1'b1; vg_wa <= {2'd0, rcnt[DVW-1:0]}; vg_wd <= s20_y;
                        if (rcnt == (DV - 1)) begin
                            row_i <= '0;
                            grp_g <= '0;
                            rd_v1 <= 1'b0;
                            rd_v2 <= 1'b0;
                            st    <= S_P1_LOAD;
                        end else begin
                            rcnt <= rcnt + 1'b1;
                        end
                    end
                end

                // ---- Pass 1 load: 1 cycle RAM read + 1 cycle precompute shift constants
                S_P1_LOAD: begin
                    if (!rd_v1 && !rd_v2) begin
                        rd_v1 <= 1'b1;
                    end else if (rd_v1) begin
                        rd_v1    <= 1'b0;
                        rd_v2    <= 1'b1;
                        qk_row_r <= qk_rd;
                        sh_row_r <= sh_rd;
                    end else begin
                        rd_v2     <= 1'b0;
                        sh_ge24   <= (sh_row_r >= 5'd24);
                        sh_l24    <= (sh_row_r >= 5'd24) ? (sh_row_r - 5'd24) : 5'd0;
                        sh_r24    <= (sh_row_r >= 5'd24) ? 5'd0 : (5'd24 - sh_row_r);
                        sh_rnd24  <= (sh_row_r >= 5'd24) ? 36'sd0 : (36'sd1 <<< (5'd23 - sh_row_r));
                        grp_g     <= '0;
                        flush_cnt <= '0;
                        p_v       <= '0;
                        st        <= S_PASS1;
                    end
                end

                // ---- Pass 1: S_d = rsr(S * dec, 24), kS_acc += k[row_i] * S_d (10-stage pipeline)
                S_PASS1: begin
                    if (flush_cnt == 4'd0) begin
                        p_v[1] <= 1'b1;
                        p_g[1] <= grp_g;
                        if (grp_g == GRPW'(NGRP - 1)) flush_cnt <= 4'd1;
                        else grp_g <= grp_g + 1'b1;
                    end else begin
                        p_v[1]    <= 1'b0;
                        flush_cnt <= flush_cnt + 4'd1;
                    end
                    for (int s = 2; s <= 11; s++) begin
                        p_v[s] <= p_v[s-1];
                        p_g[s] <= p_g[s-1];
                    end

                    // Stage 1 -> 2: register state RAM unpack -> feeds unconditional Mult A
                    if (p_v[1]) begin
                        for (int l = 0; l < LANES; l++)
                            w_r[l] <= $signed(st_rd[l*SB +: SB]);
                    end
                    // Stage 2 -> 3: ma_p[l] = w_r[l] * dec_s26 (unconditional above)
                    // Stage 3 -> 4: coarse shift + rounding half
                    if (p_v[3]) begin
                        for (int l = 0; l < LANES; l++)
                            ma_c[l] <= sh_ge24 ? (40'(ma_p[l]) <<< sh_l24)
                                               : 40'((ma_p[l] + sh_rnd24) >>> {sh_r24[4:3], 3'b0});
                    end
                    // Stage 4 -> 5: fine shift -> p_sd5
                    if (p_v[4]) begin
                        for (int l = 0; l < LANES; l++)
                            p_sd5[l] <= sh_ge24 ? ma_c[l] : (ma_c[l] >>> sh_r24[2:0]);
                    end
                    // Stage 5 -> 6: load Mult B input reg
                    if (p_v[5]) begin
                        for (int l = 0; l < LANES; l++)
                            mb_in[l] <= p_sd5[l];
                    end
                    // Stage 6 -> 7: mb_lo/mb_hi; Stage 7 -> 8: mb_out (acc_ra = p_g[7])
                    // Stage 8 -> 9: register acc_rd & mb_out
                    if (p_v[8]) begin
                        for (int l = 0; l < LANES; l++) begin
                            acc_r9[l] <= $signed(acc_rd[l*64 +: 64]);
                            mb_r9[l]  <= mb_out[l];
                        end
                    end
                    // Stage 9 -> 10: add & write back u_acc_ram
                    if (p_v[9]) begin
                        logic [LANES*64-1:0] wd_v;
                        for (int l = 0; l < LANES; l++)
                            wd_v[l*64 +: 64] = acc_r9[l] + 64'(mb_r9[l]);
                        acc_we <= 1'b1;
                        acc_wa <= p_g[9];
                        acc_wd <= wd_v;
                    end

                    if (flush_cnt == 4'd10) begin
                        if (row_i == DKW'(DK - 1)) begin
                            grp_g  <= '0;
                            lane_l <= '0;
                            rd_v1  <= 1'b0;
                            st     <= S_VEC_U_RD;
                        end else begin
                            row_i <= row_i + 1'b1;
                            rd_v1 <= 1'b0;
                            rd_v2 <= 1'b0;
                            st    <= S_P1_LOAD;
                        end
                    end
                end

                // ---- Vector step: u = rsr((v - rsr(kS_acc, 20)) * beta, 16) (5-stage lane pipeline)
                S_VEC_U_RD: begin
                    if (!rd_v1) begin
                        rd_v1 <= 1'b1;
                    end else begin
                        rd_v1     <= 1'b0;
                        acc_grp_r <= acc_rd;
                        acc_we    <= 1'b1;
                        acc_wa    <= grp_g;
                        acc_wd    <= '0;
                        lane_l    <= '0;
                        vu_v      <= '0;
                        st        <= S_VEC_U;
                    end
                end

                S_VEC_U: begin
                    // Stage 0 -> 1: unpack kS[lane_l] and register v[grp_g, lane_l] from vg_rd
                    if (lane_l < (LW+1)'(LANES)) begin
                        vu_v[1] <= 1'b1;
                        vu_l1   <= lane_l[LW-1:0];
                        vu_ks1  <= 32'(rsr64($signed(acc_grp_r[int'(lane_l[LW-1:0])*64 +: 64]), 20));
                        vu_v1   <= vg_rd;
                        lane_l  <= lane_l + 1'b1;
                    end else begin
                        vu_v[1] <= 1'b0;
                    end

                    // Stage 1 -> 2: subtract v - kS
                    vu_v[2] <= vu_v[1];
                    vu_l2   <= vu_l1;
                    if (vu_v[1]) vu_diff2 <= 36'($signed(vu_v1)) - 36'($signed(vu_ks1));

                    // Stage 2 -> 3: split 36x18 DSP multiply (17u + 19s) * beta_r[17:0]
                    vu_v[3] <= vu_v[2];
                    vu_l3   <= vu_l2;
                    if (vu_v[2]) begin
                        vu_plo3 <= $signed({1'b0, vu_diff2[16:0]}) * $signed(beta_r[17:0]);
                        vu_phi3 <= $signed(vu_diff2[35:17])        * $signed(beta_r[17:0]);
                    end

                    // Stage 3 -> 4: combine product
                    vu_v[4] <= vu_v[3];
                    vu_l4   <= vu_l3;
                    if (vu_v[3]) vu_prod4 <= (54'(vu_phi3) <<< 17) + 54'(vu_plo3);

                    // Stage 4 -> 5: round shift & pack u_grp_r -> write u_u_ram on last lane
                    if (vu_v[4]) begin
                        logic [LANES*32-1:0] next_ug;
                        next_ug = u_grp_r;
                        next_ug[int'(vu_l4)*32 +: 32] = 32'((vu_prod4 + 54'sd32768) >>> 16);
                        u_grp_r <= next_ug;
                        if (vu_l4 == LW'(LANES - 1)) begin
                            u_we <= 1'b1;
                            u_wa <= grp_g;
                            u_wd <= next_ug;
                            if (grp_g == GRPW'(NGRP - 1)) begin
                                row_i <= '0;
                                rd_v1 <= 1'b0;
                                rd_v2 <= 1'b0;
                                st    <= S_P2_LOAD;
                            end else begin
                                grp_g  <= grp_g + 1'b1;
                                lane_l <= '0;
                                rd_v1  <= 1'b0;
                                st     <= S_VEC_U_RD;
                            end
                        end
                    end
                end

                // ---- Pass 2 load
                S_P2_LOAD: begin
                    if (!rd_v1 && !rd_v2) begin
                        rd_v1 <= 1'b1;
                    end else if (rd_v1) begin
                        rd_v1    <= 1'b0;
                        rd_v2    <= 1'b1;
                        qk_row_r <= qk_rd;
                        sh_row_r <= sh_rd;
                    end else begin
                        rd_v2     <= 1'b0;
                        sh_ge24   <= (sh_row_r >= 5'd24);
                        sh_l24    <= (sh_row_r >= 5'd24) ? (sh_row_r - 5'd24) : 5'd0;
                        sh_r24    <= (sh_row_r >= 5'd24) ? 5'd0 : (5'd24 - sh_row_r);
                        sh_rnd24  <= (sh_row_r >= 5'd24) ? 36'sd0 : (36'sd1 <<< (5'd23 - sh_row_r));
                        grp_g     <= '0;
                        flush_cnt <= '0;
                        p_v       <= '0;
                        row_max   <= '0;
                        st        <= S_P2A;
                    end
                end

                // ---- Pass 2a: S_new = S_d + rsr(k*u, 12) -> u_row_ram + pipelined binary max-tree
                S_P2A: begin
                    if (flush_cnt == 4'd0) begin
                        p_v[1] <= 1'b1;
                        p_g[1] <= grp_g;
                        if (grp_g == GRPW'(NGRP - 1)) flush_cnt <= 4'd1;
                        else grp_g <= grp_g + 1'b1;
                    end else begin
                        p_v[1]    <= 1'b0;
                        flush_cnt <= flush_cnt + 4'd1;
                    end
                    for (int s = 2; s <= 11; s++) begin
                        p_v[s] <= p_v[s-1];
                        p_g[s] <= p_g[s-1];
                    end

                    // Stage 1 -> 2: register st_rd -> Mult A, and u_rd -> Mult B
                    if (p_v[1]) begin
                        for (int l = 0; l < LANES; l++) begin
                            w_r[l]   <= $signed(st_rd[l*SB +: SB]);
                            mb_in[l] <= 40'($signed(u_rd[l*32 +: 32]));
                        end
                    end
                    // Stage 3 -> 4: Mult A coarse shift (Mult B finishes mb_out at end of Stage 3)
                    if (p_v[3]) begin
                        for (int l = 0; l < LANES; l++)
                            ma_c[l] <= sh_ge24 ? (40'(ma_p[l]) <<< sh_l24)
                                               : 40'((ma_p[l] + sh_rnd24) >>> {sh_r24[4:3], 3'b0});
                    end
                    // Stage 4 -> 5: Mult A fine shift AND Mult B rsr(12) arrive together at Stage 5!
                    if (p_v[4]) begin
                        for (int l = 0; l < LANES; l++) begin
                            p_sd5[l] <= sh_ge24 ? ma_c[l] : (ma_c[l] >>> sh_r24[2:0]);
                            p_mb5[l] <= 40'((mb_out[l] + 58'sd2048) >>> 12);
                        end
                    end
                    // Stage 5 -> 6: S_new = p_sd5 + p_mb5
                    if (p_v[5]) begin
                        for (int l = 0; l < LANES; l++)
                            s_new6[l] <= p_sd5[l] + p_mb5[l];
                    end
                    // Stage 6 -> 7: write u_row_ram & compute abs(s_new6)
                    if (p_v[6]) begin
                        logic [LANES*40-1:0] rwd;
                        for (int l = 0; l < LANES; l++) begin
                            rwd[l*40 +: 40] = s_new6[l];
                            mag7[l] <= s_new6[l][39] ? 40'(-s_new6[l]) : 40'(s_new6[l]);
                        end
                        row_we <= 1'b1;
                        row_wa <= p_g[6];
                        row_wd <= rwd;
                    end
                    // Pipelined binary max-tree (3 levels for LANES=8, 4 levels for LANES=16)
                    if (LANES == 16) begin
                        if (p_v[7]) begin
                            for (int k = 0; k < 8; k++)
                                m7b[k] <= (mag7[2*k] >= mag7[2*k+1]) ? mag7[2*k] : mag7[2*k+1];
                        end
                        if (p_v[8]) begin
                            for (int k = 0; k < 4; k++)
                                m8[k] <= (m7b[2*k] >= m7b[2*k+1]) ? m7b[2*k] : m7b[2*k+1];
                        end
                        if (p_v[9]) begin
                            m9[0] <= (m8[0] >= m8[1]) ? m8[0] : m8[1];
                            m9[1] <= (m8[2] >= m8[3]) ? m8[2] : m8[3];
                        end
                        if (p_v[10]) begin
                            m10 <= (m9[0] >= m9[1]) ? m9[0] : m9[1];
                        end
                        if (p_v[11]) begin
                            if (m10 > row_max) row_max <= m10;
                        end
                        if (flush_cnt == 4'd12) begin
                            sh_step <= 3'd0;
                            st      <= S_P2_SH;
                        end
                    end else begin
                        if (p_v[7]) begin
                            for (int k = 0; k < 4; k++)
                                m8[k] <= (mag7[2*k] >= mag7[2*k+1]) ? mag7[2*k] : mag7[2*k+1];
                        end
                        if (p_v[8]) begin
                            m9[0] <= (m8[0] >= m8[1]) ? m8[0] : m8[1];
                            m9[1] <= (m8[2] >= m8[3]) ? m8[2] : m8[3];
                        end
                        if (p_v[9]) begin
                            m10 <= (m9[0] >= m9[1]) ? m9[0] : m9[1];
                        end
                        if (p_v[10]) begin
                            if (m10 > row_max) row_max <= m10;
                        end
                        if (flush_cnt == 4'd11) begin
                            sh_step <= 3'd0;
                            st      <= S_P2_SH;
                        end
                    end
                end

                // ---- Pass 2 shift: 6-cycle pipelined exact exponent + prefetch q[row_i]
                S_P2_SH: begin
                    case (sh_step)
                        3'd0: begin
                            rm_le_lim <= (row_max <= LIM_U);
                            rm_msb_r  <= hi_nz ? (6'd20 + {1'b0, msb_hi}) : {1'b0, msb_lo};
                            sh_step   <= 3'd1;
                        end
                        3'd1: begin
                            logic [4:0] s0;
                            s0      = 5'(rm_msb_r - 6'(SB - 2));
                            sh0_r   <= s0;
                            lim_sh0 <= LIM_U << s0;
                            sh_step <= 3'd2;
                        end
                        3'd2: begin
                            sh1_r   <= rm_le_lim ? 5'd0 :
                                       ((row_max > lim_sh0) ? (sh0_r + 5'd1) : sh0_r);
                            sh_step <= 3'd3;
                        end
                        3'd3: begin
                            rsr_a   <= (sh1_r == 5'd0) ? row_max
                                       : ((row_max + (40'd1 << (sh1_r - 5'd1))) >> {sh1_r[4:3], 3'b0});
                            sh_step <= 3'd4;
                        end
                        3'd4: begin
                            rsr_b   <= (sh1_r == 5'd0) ? rsr_a : (rsr_a >> sh1_r[2:0]);
                            sh_step <= 3'd5;
                        end
                        default: begin
                            logic [4:0] sh_f;
                            sh_f      = rm_le_lim ? 5'd0 :
                                        ((rsr_b > LIM_U) ? (sh1_r + 5'd1) : sh1_r);
                            sh_new    <= sh_f;
                            sh_half_r <= (sh_f == 5'd0) ? 40'sd0 : (40'sd1 <<< (sh_f - 5'd1));
                            sh_we     <= 1'b1; sh_wa <= row_i; sh_wd <= sh_f;
                            qk_row_r  <= qk_rd;    // q[row_i] read during S_P2_SH
                            grp_g     <= '0;
                            flush_cnt <= '0;
                            p_v       <= '0;
                            st        <= S_P2B;
                        end
                    endcase
                end

                // ---- Pass 2b: quantize u_row_ram -> u_state_ram & accumulate out_acc (9-stage)
                S_P2B: begin
                    if (flush_cnt == 4'd0) begin
                        p_v[1] <= 1'b1;
                        p_g[1] <= grp_g;
                        if (grp_g == GRPW'(NGRP - 1)) flush_cnt <= 4'd1;
                        else grp_g <= grp_g + 1'b1;
                    end else begin
                        p_v[1]    <= 1'b0;
                        flush_cnt <= flush_cnt + 4'd1;
                    end
                    for (int s = 2; s <= 9; s++) begin
                        p_v[s] <= p_v[s-1];
                        p_g[s] <= p_g[s-1];
                    end

                    // Stage 1 -> 2: add rounding half
                    if (p_v[1]) begin
                        for (int l = 0; l < LANES; l++)
                            q_s2[l] <= $signed(row_rd[l*40 +: 40]) + sh_half_r;
                    end
                    // Stage 2 -> 3: coarse right shift (multiples of 8)
                    if (p_v[2]) begin
                        for (int l = 0; l < LANES; l++)
                            q_s3[l] <= q_s2[l] >>> {sh_new[4:3], 3'b0};
                    end
                    // Stage 3 -> 4: fine right shift (0..7) + clip -> write u_state_ram
                    if (p_v[3]) begin
                        logic [SW-1:0] pk_w;
                        pk_w = '0;
                        for (int l = 0; l < LANES; l++) begin
                            logic signed [39:0] r_f, r_cl;
                            r_f  = q_s3[l] >>> sh_new[2:0];
                            r_cl = (r_f > LIM_S) ? LIM_S : ((r_f < -LIM_S) ? -LIM_S : r_f);
                            pk_w[l*SB +: SB] = r_cl[SB-1:0];
                            q_cl4[l] <= r_cl[SB-1:0];
                        end
                        st_we <= 1'b1;
                        st_wa <= {row_i, p_g[3]};
                        st_wd <= pk_w;
                    end
                    // Stage 4 -> 5: unpack quantized S_st -> load shared Mult B input reg
                    if (p_v[4]) begin
                        for (int l = 0; l < LANES; l++)
                            mb_in[l] <= 40'(q_cl4[l]) <<< sh_new;
                    end
                    // Stage 5 -> 6: mb_lo/mb_hi; Stage 6 -> 7: mb_out (acc_ra = p_g[6])
                    // Stage 7 -> 8: register acc_rd & mb_out
                    if (p_v[7]) begin
                        for (int l = 0; l < LANES; l++) begin
                            acc_r9[l] <= $signed(acc_rd[l*64 +: 64]);
                            mb_r9[l]  <= mb_out[l];
                        end
                    end
                    // Stage 8 -> 9: add & write back out_acc to u_acc_ram
                    if (p_v[8]) begin
                        logic [LANES*64-1:0] wd_v;
                        for (int l = 0; l < LANES; l++)
                            wd_v[l*64 +: 64] = acc_r9[l] + 64'(mb_r9[l]);
                        acc_we <= 1'b1;
                        acc_wa <= p_g[8];
                        acc_wd <= wd_v;
                    end

                    if (flush_cnt == 4'd9) begin
                        if (row_i == DKW'(DK - 1)) begin
                            grp_g   <= '0;
                            lane_l  <= '0;
                            sum_sq  <= '0;
                            rd_v1   <= 1'b0;
                            os_v1   <= 1'b0;
                            sq_v1   <= 1'b0;
                            sq_v2   <= 1'b0;
                            sq_v3   <= 1'b0;
                            st      <= S_OUT_SQ_RD;
                        end else begin
                            row_i <= row_i + 1'b1;
                            rd_v1 <= 1'b0;
                            rd_v2 <= 1'b0;
                            st    <= S_P2_LOAD;
                        end
                    end
                end

                // ---- Output rms_norm sum_sq + store out_j into u_qk_ram[0..DV-1]
                S_OUT_SQ_RD: begin
                    if (!rd_v1) begin
                        rd_v1 <= 1'b1;
                    end else begin
                        rd_v1     <= 1'b0;
                        acc_grp_r <= acc_rd;
                        lane_l    <= '0;
                        os_v1     <= 1'b0;
                        sq_v1     <= 1'b0;
                        sq_v2     <= 1'b0;
                        sq_v3     <= 1'b0;
                        st        <= S_OUT_SQ;
                    end
                end

                S_OUT_SQ: begin
                    // Stage 0 -> 1: unpack & rsr(20)
                    if (lane_l < (LW+1)'(LANES)) begin
                        os_v1  <= 1'b1;
                        os_l1  <= lane_l[LW-1:0];
                        os_oj1 <= 32'(rsr64($signed(acc_grp_r[int'(lane_l[LW-1:0])*64 +: 64]), 20));
                        lane_l <= lane_l + 1'b1;
                    end else begin
                        os_v1 <= 1'b0;
                    end

                    // Stage 1 -> 2: write u_qk_ram & feed shared 3-stage squarer
                    sq_v1    <= os_v1;
                    sq_last1 <= os_v1 && (os_l1 == LW'(LANES - 1));
                    if (os_v1) begin
                        qk_we   <= 1'b1;
                        qk_wa   <= {1'b0, grp_g, os_l1};
                        qk_wd   <= os_oj1;
                        sq_abs1 <= os_oj1[31] ? 32'(-os_oj1) : 32'(os_oj1);
                    end

                    sq_v2 <= sq_v1; sq_last2 <= sq_last1;
                    sq_v3 <= sq_v2; sq_last3 <= sq_last2;
                    if (sq_v3) begin
                        sum_sq <= sum_sq + sq_prod3;
                        if (sq_last3) begin
                            if (grp_g == GRPW'(NGRP - 1)) begin
                                st <= S_OUT_SQ_FIN;
                            end else begin
                                grp_g <= grp_g + 1'b1;
                                rd_v1 <= 1'b0;
                                st    <= S_OUT_SQ_RD;
                            end
                        end
                    end
                end

                S_OUT_SQ_FIN: begin
                    sq_start <= 1'b1;
                    sq_rad   <= (sum_sq >> DVW) + EPS40;
                    st       <= S_OUT_ISQRT;
                end

                S_OUT_ISQRT: begin
                    if (sq_done) begin
                        st      <= S_OUT_PREP;
                        rv_prep <= 1'b1;
                        rv_den  <= {16'd0, sq_root};
                    end
                end

                S_OUT_PREP: begin
                    if (rv_pdone) begin
                        st     <= S_OUT_RUN;
                        scnt   <= '0;
                        rcnt   <= '0;
                        rd_v1  <= 1'b0;
                        rd_v2  <= 1'b0;
                        rd_v3  <= 1'b0;
                        ov1    <= 1'b0;
                        ov2    <= 1'b0;
                        ov3    <= 1'b0;
                    end
                end

                S_OUT_RUN: begin
                    // Input pipeline: RAM read -> reg -> split 32x16 DSP -> sum -> rv_vin & s16_vin
                    if (scnt < DV) begin
                        rd_v1 <= 1'b1;
                        scnt  <= scnt + 1'b1;
                    end else begin
                        rd_v1 <= 1'b0;
                    end

                    rd_v2 <= rd_v1;
                    if (rd_v1) begin
                        qk_r1 <= qk_rd;
                        on_r1 <= on_rd;
                        vg_r1 <= vg_rd;
                    end

                    rd_v3 <= rd_v2;
                    if (rd_v2) begin
                        om_lo <= $signed({1'b0, qk_r1[16:0]}) * on_r1;
                        om_hi <= $signed(qk_r1[31:17])        * on_r1;
                        vg_r2 <= vg_r1;
                    end

                    if (rd_v3) begin
                        rv_vin  <= 1'b1;
                        rv_num  <= ((64'(om_hi) <<< 17) + 64'(om_lo)) <<< 4;
                        s16_vin <= 1'b1;
                        s16_x   <= vg_r2;
                    end

                    // Output pipeline: rv_vout & s16_d[7] -> split 32x27 DSP -> sum -> rsr(16)
                    ov1 <= rv_vout;
                    if (rv_vout) begin
                        oq_r   <= rv_quot[31:0];
                        og_r   <= s16_d[7][26:0];
                        oa1    <= rcnt[DVW-1:0];
                        olast1 <= (rcnt == (DV - 1));
                        if (rcnt != (DV - 1)) rcnt <= rcnt + 1'b1;
                    end

                    ov2    <= ov1;
                    oa2    <= oa1;
                    olast2 <= olast1;
                    if (ov1) begin
                        op_lo <= $signed({1'b0, oq_r[16:0]}) * og_r;
                        op_hi <= $signed(oq_r[31:17])        * og_r;
                    end

                    ov3    <= ov2;
                    oa3    <= oa2;
                    olast3 <= olast2;
                    if (ov2) begin
                        op_sum <= (64'(op_hi) <<< 17) + 64'(op_lo);
                    end

                    if (ov3) begin
                        out_valid <= 1'b1;
                        out_addr  <= oa3;
                        out_data  <= 32'((op_sum + 64'sd32768) >>> 16);
                        if (olast3) begin
                            st   <= S_IDLE;
                            done <= 1'b1;
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
