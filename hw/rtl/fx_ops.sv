// Shared fixed-point primitives matching aa/intref.py bit for bit (pipelined for >=250 MHz on Stratix V):
//   fx_isqrt    - exact floor(sqrt(rad)) (W-bit unsigned -> W/2-bit unsigned, W/2 cycles)
//   fx_rdiv     - exact round-half-up signed division (2*n + d) // (2*d) (d > 0)
//   fx_rdiv_vec - 1-element/cycle pipelined constant-divisor rdiv (13-cycle latency, exact for |q| < 2^32)
//   fx_lut      - 1-lookup/cycle piecewise-linear LUT over [-16, 16) in 1/64 steps (6-cycle latency)
`default_nettype none

// ---------------------------------------------------------------- fx_isqrt
module fx_isqrt #(parameter int W = 64) (
    input  wire            clk,
    input  wire            rst,
    input  wire            start,
    input  wire  [W-1:0]   rad,
    output logic           busy,
    output logic           done,
    output logic [W/2-1:0] root
);
    localparam int RW = W / 2;
    logic [W-1:0]     x;
    logic [RW+1:0]    rem;
    logic [RW-1:0]    q;
    logic [$clog2(RW+1)-1:0] cnt;

    wire [RW+1:0] rem_next = {rem[RW-1:0], x[W-1:W-2]};
    wire [RW+1:0] trial    = {q, 2'b01};
    wire [RW+2:0] sub      = {1'b0, rem_next} - {1'b0, trial};
    wire          ge       = !sub[RW+2];
    wire [RW-1:0] q_next   = {q[RW-2:0], ge};

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            busy <= 1'b0;
            root <= '0;
            cnt  <= '0;
        end else if (start) begin
            x    <= rad;
            rem  <= '0;
            q    <= '0;
            cnt  <= RW[$clog2(RW+1)-1:0];
            busy <= 1'b1;
        end else if (busy) begin
            rem <= ge ? sub[RW+1:0] : rem_next;
            q   <= q_next;
            x   <= {x[W-3:0], 2'b00};
            if (cnt == 1) begin
                busy <= 1'b0;
                done <= 1'b1;
                root <= q_next;
            end else begin
                cnt <= cnt - 1'b1;
            end
        end
    end
endmodule

// ---------------------------------------------------------------- fx_rdiv
// Exact Python floor division: (2*num + den) // (2*den) for signed num, positive den > 0.
module fx_rdiv #(parameter int NW = 64, parameter int DW = 48) (
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   start,
    input  wire signed [NW-1:0]   num,
    input  wire        [DW-1:0]   den,
    output logic                  busy,
    output logic                  done,
    output logic signed [NW-1:0]  quot
);
    localparam int WW = NW + 2;
    logic [WW-1:0]   dvd, den_r, q;
    logic [WW:0]     rem;
    logic            neg;
    logic [$clog2(WW+1)-1:0] cnt;

    wire signed [WW-1:0] snum_w = ($signed({{2{num[NW-1]}}, num}) <<< 1) +
                                  $signed({{(WW-DW){1'b0}}, den});
    wire        [WW-1:0] uden_w = {{(WW-DW-1){1'b0}}, den, 1'b0};

    wire [WW:0]   rem_next = {rem[WW-1:0], dvd[WW-1]};
    wire [WW+1:0] sub      = {1'b0, rem_next} - {2'b0, den_r};
    wire          ge       = !sub[WW+1];
    wire [WW-1:0] q_next   = {q[WW-2:0], ge};

    always_ff @(posedge clk) begin
        done <= 1'b0;
        if (rst) begin
            busy <= 1'b0;
            quot <= '0;
            cnt  <= '0;
        end else if (start) begin
            neg   <= snum_w[WW-1];
            dvd   <= snum_w[WW-1] ? ((~snum_w) + uden_w) : WW'(snum_w);
            den_r <= uden_w;
            rem   <= '0;
            q     <= '0;
            cnt   <= WW[$clog2(WW+1)-1:0];
            busy  <= 1'b1;
        end else if (busy) begin
            rem <= ge ? sub[WW:0] : rem_next;
            q   <= q_next;
            dvd <= {dvd[WW-2:0], 1'b0};
            if (cnt == 1) begin
                busy <= 1'b0;
                done <= 1'b1;
                quot <= neg ? -$signed(q_next[NW-1:0]) : $signed(q_next[NW-1:0]);
            end else begin
                cnt <= cnt - 1'b1;
            end
        end
    end
endmodule

// ---------------------------------------------------------------- fx_rdiv_vec
// Constant-divisor pipelined rdiv: prep computes inv = floor(2^(s+34) / (2*den)) in 71 cycles
// (2 cycles/bit for >300 MHz); stream produces exact rdiv(num, den) at 1 element/cycle
// (13-cycle pipeline latency, DSP-split multipliers & 2-stage barrel shift) for all |quot| < 2^32.
module fx_rdiv_vec #(parameter int NW = 64, parameter int DW = 48) (
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   prep_start,
    input  wire        [DW-1:0]   den,
    output logic                  prep_busy,
    output logic                  prep_done,
    input  wire                   valid_in,
    input  wire signed [NW-1:0]   num,
    output logic                  valid_out,
    output logic signed [NW-1:0]  quot
);
    localparam int WW = NW + 2;
    localparam int P  = 34;

    // Prep FSM (registered uden_r -> 1-cycle msb_s -> 2-cycle/bit restoring div)
    typedef enum logic [1:0] { P_IDLE, P_INIT, P_SUB, P_UPD } pst_t;
    pst_t p_st;

    logic [DW-1:0] den_r;
    logic [DW:0]   uden_r;
    logic [WW-1:0] uden_w;
    logic [6:0]    sh_r;
    logic [P:0]    inv_r;

    logic [DW+1:0] p_rem;
    logic [DW+2:0] p_diff;
    logic [P:0]    p_q;
    logic [5:0]    p_cnt;

    logic [6:0] msb_s;
    always @* begin
        msb_s = 7'd0;
        for (int b = 0; b <= DW; b++)
            if (uden_r[b]) msb_s = b[6:0];
    end

    assign prep_busy = (p_st != P_IDLE);

    always_ff @(posedge clk) begin
        prep_done <= 1'b0;
        if (rst) begin
            p_st   <= P_IDLE;
            den_r  <= '0;
            uden_r <= '0;
            uden_w <= '0;
            sh_r   <= '0;
            inv_r  <= '0;
            p_rem  <= '0;
            p_diff <= '0;
            p_q    <= '0;
            p_cnt  <= '0;
        end else begin
            case (p_st)
                P_IDLE: begin
                    if (prep_start) begin
                        den_r  <= den;
                        uden_r <= {den, 1'b0};
                        uden_w <= {{(WW-DW-1){1'b0}}, den, 1'b0};
                        p_st   <= P_INIT;
                    end
                end
                P_INIT: begin
                    sh_r  <= msb_s + 7'(P);
                    p_rem <= (DW+2)'(1) << msb_s;
                    p_q   <= '0;
                    p_cnt <= 6'(P + 1);
                    p_st  <= P_SUB;
                end
                P_SUB: begin
                    p_diff <= {1'b0, p_rem} - {2'b0, uden_r};
                    p_st   <= P_UPD;
                end
                P_UPD: begin
                    logic          p_ge;
                    logic [DW+1:0] rsub;
                    logic [P:0]    qnext;
                    p_ge  = !p_diff[DW+2];
                    rsub  = p_ge ? p_diff[DW+1:0] : p_rem;
                    qnext = {p_q[P-1:0], p_ge};
                    p_rem <= {rsub[DW:0], 1'b0};
                    p_q   <= qnext;
                    if (p_cnt == 6'd1) begin
                        inv_r     <= qnext;
                        prep_done <= 1'b1;
                        p_st      <= P_IDLE;
                    end else begin
                        p_cnt <= p_cnt - 6'd1;
                        p_st  <= P_SUB;
                    end
                end
            endcase
        end
    end

    // ---------------------------------------------------------------- Stream pipeline (13 cycles)
    wire signed [WW-1:0] snum0 = ($signed({{2{num[NW-1]}}, num}) <<< 1) +
                                 $signed({{(WW-DW){1'b0}}, den_r});

    logic [13:1]         v_p;
    logic [13:2]         neg_p;
    logic signed [WW-1:0] snum1;
    logic [WW-1:0]       a_p [2:10];

    // Stage 3: 6 DSP products (a2[65:0] as 3x22b * inv_r[34:0] as 18b+17b)
    wire [65:0] a2_66 = 66'(a_p[2]);
    logic [39:0] p00, p10, p20;
    logic [38:0] p01, p11, p21;
    // Stage 4-5: partial product sums
    logic [100:0] sA4, sB4, prod5;
    // Stage 6-7: 2-stage barrel shift -> q0
    logic [39:0] prod6;
    logic [32:0] q0_p [7:12];
    // Stage 8: 4 DSP products (q0_p[7] as 17b+16b * uden_r as 25b+24b)
    wire [48:0] ud_49 = 49'(uden_r);
    logic [41:0] m00;
    logic [40:0] m01, m10;
    logic [39:0] m11;
    // Stage 9-10: q0 * uden_r sum
    logic [WW-1:0] dA9, dB9, q0_den10;
    // Stage 11-13: remainder -> 1-bit compare -> increment -> sign restore
    logic [WW-1:0] rem11;
    logic          corr12;
    logic [33:0]   q_corr13;

    wire [100:0] prod5_coarse = prod5 >> {sh_r[6:3], 3'b000};
    wire [39:0]  prod6_fine   = prod6 >> sh_r[2:0];
    wire [NW-1:0] q_ext13     = {{(NW-34){1'b0}}, q_corr13};

    always_ff @(posedge clk) begin
        if (rst) begin
            v_p       <= '0;
            valid_out <= 1'b0;
            quot      <= '0;
        end else begin
            // Stage 1: snum = 2*num + den
            v_p[1] <= valid_in;
            snum1  <= snum0;

            // Stage 2: unsigned dividend a (uses identity (-s)+u-1 == (~s)+u)
            v_p[2]   <= v_p[1];
            neg_p[2] <= snum1[WW-1];
            a_p[2]   <= snum1[WW-1] ? ((~snum1) + uden_w) : WW'(snum1);

            // Stage 3: 6 DSP multiplies (<= 22x18 each)
            v_p[3]   <= v_p[2];
            neg_p[3] <= neg_p[2];
            a_p[3]   <= a_p[2];
            p00 <= a2_66[21:0]  * inv_r[17:0];
            p01 <= a2_66[21:0]  * inv_r[34:18];
            p10 <= a2_66[43:22] * inv_r[17:0];
            p11 <= a2_66[43:22] * inv_r[34:18];
            p20 <= a2_66[65:44] * inv_r[17:0];
            p21 <= a2_66[65:44] * inv_r[34:18];

            // Stage 4: disjoint concat + 2 adds
            v_p[4]   <= v_p[3];
            neg_p[4] <= neg_p[3];
            a_p[4]   <= a_p[3];
            sA4 <= {17'd0, p20, 4'd0, p00} + {p21, 5'd0, p01, 18'd0};
            sB4 <= {39'd0, p10, 22'd0}     + {22'd0, p11, 40'd0};

            // Stage 5: full product
            v_p[5]   <= v_p[4];
            neg_p[5] <= neg_p[4];
            a_p[5]   <= a_p[4];
            prod5    <= sA4 + sB4;

            // Stage 6: coarse barrel shift (multiples of 8, keep low 40 bits)
            v_p[6]   <= v_p[5];
            neg_p[6] <= neg_p[5];
            a_p[6]   <= a_p[5];
            prod6    <= prod5_coarse[39:0];

            // Stage 7: fine barrel shift (0..7) -> q0
            v_p[7]   <= v_p[6];
            neg_p[7] <= neg_p[6];
            a_p[7]   <= a_p[6];
            q0_p[7]  <= prod6_fine[32:0];

            // Stage 8: 4 DSP multiplies (q0 * uden_r, <= 17x25 each)
            v_p[8]   <= v_p[7];
            neg_p[8] <= neg_p[7];
            a_p[8]   <= a_p[7];
            q0_p[8]  <= q0_p[7];
            m00 <= q0_p[7][16:0]  * ud_49[24:0];
            m01 <= q0_p[7][16:0]  * ud_49[48:25];
            m10 <= q0_p[7][32:17] * ud_49[24:0];
            m11 <= q0_p[7][32:17] * ud_49[48:25];

            // Stage 9: disjoint concat + 1 add
            v_p[9]   <= v_p[8];
            neg_p[9] <= neg_p[8];
            a_p[9]   <= a_p[8];
            q0_p[9]  <= q0_p[8];
            dA9 <= WW'({m11, m00}) + (WW'(m01) << 25);
            dB9 <= WW'(m10) << 17;

            // Stage 10: q0 * uden_r
            v_p[10]   <= v_p[9];
            neg_p[10] <= neg_p[9];
            a_p[10]   <= a_p[9];
            q0_p[10]  <= q0_p[9];
            q0_den10  <= dA9 + dB9;

            // Stage 11: exact remainder
            v_p[11]   <= v_p[10];
            neg_p[11] <= neg_p[10];
            q0_p[11]  <= q0_p[10];
            rem11     <= a_p[10] - q0_den10;

            // Stage 12: 66-bit unsigned compare ONLY
            v_p[12]   <= v_p[11];
            neg_p[12] <= neg_p[11];
            q0_p[12]  <= q0_p[11];
            corr12    <= (rem11 >= uden_w);

            // Stage 13: 34-bit conditional increment
            v_p[13]   <= v_p[12];
            neg_p[13] <= neg_p[12];
            q_corr13  <= corr12 ? ({1'b0, q0_p[12]} + 34'd1) : {1'b0, q0_p[12]};

            // Stage 14: sign restore
            valid_out <= v_p[13];
            quot      <= neg_p[13] ? -$signed(q_ext13) : $signed(q_ext13);
        end
    end
endmodule

// ---------------------------------------------------------------- fx_lut
// Piecewise-linear LUT over [-16, 16) in 1/64 steps (2049 entries, TW-bit signed).
// Even/odd dual-bank sdp_ram + entry_2048 register -> 1 lookup/cycle, 6-cycle latency (>300 MHz).
// mode: 2'd0 = standard lut clamp, 2'd1 = silu, 2'd2 = exp_zero (x < -16<<FRAC -> 0).
module fx_lut #(
    parameter int FRAC   = 16,
    parameter int TW     = 26,
    parameter int XW     = 32,
    parameter int NBANKS = 1,
    parameter int BW     = (NBANKS > 1) ? $clog2(NBANKS) : 1
) (
    input  wire                   clk,
    input  wire                   rst,
    input  wire                   we,
    input  wire        [BW-1:0]   wbank,
    input  wire        [11:0]     waddr,
    input  wire signed [TW-1:0]   wdata,
    input  wire                   valid_in,
    input  wire        [BW-1:0]   rbank,
    input  wire signed [XW-1:0]   x,
    input  wire        [1:0]      mode,
    output logic                  valid_out,
    output logic signed [XW-1:0]  y
);
    localparam int ST = FRAC - 6;
    localparam logic signed [XW+1:0] LO_BOUND = -( (XW+2)'(1) <<< (FRAC + 4) );
    localparam logic signed [XW+1:0] HI_BOUND =  ( (XW+2)'(1) <<< (FRAC + 4) );
    localparam logic signed [XW+1:0] T_MAX    =  ( (XW+2)'(2048) <<< ST ) - (XW+2)'(1);

    // Stage 0 combinational clamp & address split -> registered in Stage 1 before M20K
    wire signed [XW+1:0] x_ext   = {{2{x[XW-1]}}, x};
    wire signed [XW+1:0] shifted = x_ext - LO_BOUND;
    wire [XW+1:0] t_clamped = (shifted < 0)     ? '0 :
                              (shifted > T_MAX) ? T_MAX[XW+1:0] : shifted[XW+1:0];
    wire [10:0]   idx0 = t_clamped[ST +: 11];
    wire [ST-1:0] fr0  = t_clamped[ST-1:0];

    wire silu_hi0 = (mode == 2'd1) && (x_ext >= HI_BOUND);
    wire zero_lo0 = ((mode == 2'd1) || (mode == 2'd2)) && (x_ext < LO_BOUND);

    // Stage 1: registered RAM addresses & metadata
    logic                 v1, silu_hi1, zero_lo1;
    logic [BW-1:0]        bank1, bank2;
    logic [9:0]           ra_even1, ra_odd1;
    logic [10:0]          idx1;
    logic [ST-1:0]        fr1;
    logic signed [XW-1:0] x1;

    // Table storage: NBANKS x (1024 even + 1024 odd) in M20K sdp_ram + entry_2048[NBANKS]
    localparam int BANK_D  = NBANKS * 1024;
    localparam int BANK_AW = $clog2(BANK_D);
    logic [TW-1:0]        rd_even, rd_odd;
    logic signed [TW-1:0] entry_2048 [NBANKS];

    wire we_even = we && !waddr[11] && !waddr[0];
    wire we_odd  = we && !waddr[11] &&  waddr[0];
    wire [BANK_AW-1:0] wa_bank  = (NBANKS == 1) ? BANK_AW'(waddr[10:1]) : BANK_AW'({wbank, waddr[10:1]});
    wire [BANK_AW-1:0] ra_ev_b  = (NBANKS == 1) ? BANK_AW'(ra_even1)    : BANK_AW'({bank1, ra_even1});
    wire [BANK_AW-1:0] ra_od_b  = (NBANKS == 1) ? BANK_AW'(ra_odd1)     : BANK_AW'({bank1, ra_odd1});

    sdp_ram #(.W(TW), .D(BANK_D)) ram_even (
        .clk, .we(we_even), .wa(wa_bank), .wd(wdata), .ra(ra_ev_b), .rd(rd_even)
    );
    sdp_ram #(.W(TW), .D(BANK_D)) ram_odd (
        .clk, .we(we_odd),  .wa(wa_bank), .wd(wdata), .ra(ra_od_b), .rd(rd_odd)
    );

    always_ff @(posedge clk) begin
        if (we && waddr == 12'd2048) entry_2048[wbank] <= wdata;
    end

    // Stage 2: aligned with sdp_ram registered read output
    logic                 v2, silu_hi2, zero_lo2;
    logic [10:0]          idx2;
    logic [ST-1:0]        fr2;
    logic signed [XW-1:0] x2;

    // Stage 3: registered a, b after even/odd select (breaks M20K -> sub path)
    logic                 v3, silu_hi3, zero_lo3;
    logic [ST-1:0]        fr3;
    logic signed [XW-1:0] x3;
    logic signed [TW-1:0] a3, b3;

    wire signed [TW-1:0] a_sel2 = idx2[0] ? $signed(rd_odd) : $signed(rd_even);
    wire signed [TW-1:0] b_sel2 = idx2[0] ? ((idx2 == 11'd2047) ? entry_2048[bank2] : $signed(rd_even))
                                          : $signed(rd_odd);

    // Stage 4: diff = b - a
    logic                 v4, silu_hi4, zero_lo4;
    logic [ST-1:0]        fr4;
    logic signed [XW-1:0] x4;
    logic signed [TW-1:0] a4;
    logic signed [TW:0]   diff4;

    // Stage 5: prod = diff * fr
    localparam int PW = TW + 1 + ST + 1;
    logic                 v5, silu_hi5, zero_lo5;
    logic signed [XW-1:0] x5;
    logic signed [TW-1:0] a5;
    logic signed [PW-1:0] prod5;

    // Stage 6: round-half-up shift and add
    wire signed [PW-1:0] half_st = (PW)'(1) <<< (ST - 1);
    wire signed [PW-1:0] delta5  = (prod5 + half_st) >>> ST;
    wire signed [XW-1:0] interp5 = XW'($signed(a5)) + delta5[XW-1:0];

    always_ff @(posedge clk) begin
        if (rst) begin
            v1 <= 0; v2 <= 0; v3 <= 0; v4 <= 0; v5 <= 0;
            valid_out <= 0;
            y <= '0;
        end else begin
            // Stage 1: register clamp & RAM addresses
            v1       <= valid_in;
            bank1    <= (NBANKS == 1) ? '0 : rbank;
            silu_hi1 <= silu_hi0;
            zero_lo1 <= zero_lo0;
            ra_even1 <= idx0[0] ? (idx0[10:1] + 10'd1) : idx0[10:1];
            ra_odd1  <= idx0[10:1];
            idx1     <= idx0;
            fr1      <= fr0;
            x1       <= x;

            // Stage 2: M20K latches rd_even / rd_odd
            v2       <= v1;
            bank2    <= bank1;
            silu_hi2 <= silu_hi1;
            zero_lo2 <= zero_lo1;
            idx2     <= idx1;
            fr2      <= fr1;
            x2       <= x1;

            // Stage 3: select a, b
            v3       <= v2;
            silu_hi3 <= silu_hi2;
            zero_lo3 <= zero_lo2;
            fr3      <= fr2;
            x3       <= x2;
            a3       <= a_sel2;
            b3       <= b_sel2;

            // Stage 4: diff = b - a
            v4       <= v3;
            silu_hi4 <= silu_hi3;
            zero_lo4 <= zero_lo3;
            fr4      <= fr3;
            x4       <= x3;
            a4       <= a3;
            diff4    <= $signed({b3[TW-1], b3}) - $signed({a3[TW-1], a3});

            // Stage 5: DSP multiply
            v5       <= v4;
            silu_hi5 <= silu_hi4;
            zero_lo5 <= zero_lo4;
            x5       <= x4;
            a5       <= a4;
            prod5    <= diff4 * $signed({1'b0, fr4});

            // Stage 6: round shift & output mux
            valid_out <= v5;
            y         <= silu_hi5 ? x5 : (zero_lo5 ? '0 : interp5);
        end
    end
endmodule
`default_nettype wire
