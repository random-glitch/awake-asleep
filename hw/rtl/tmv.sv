// tmv: ternary matrix x int8 vector engine for design A (aa/intref.py ILin, bit for bit).
//
//   y[r] = rsr(sum_c trit[r][c] * code[c] * mant[r] * ka, shift[r] + adj)
//
// Weights: 25 trits to a 40-bit word, 5 to a byte, byte = sum_i (t_i + 1) * 3^i (trit 5b+i of
// the word is digit i of byte b). Row r of the matrix lives in unit r % UNITS at local row
// r / UNITS, words base + local*nwords + j. All units run in lockstep on the same address, so
// one pass computes UNITS rows; each unit does 25 trit-MACs a cycle (UNITS*25 lanes).
// The int8 codes of the input vector are broadcast, one 25-code word per cycle.
//
// Pipeline: addr | group | unit | ram | ram reg | decode | products | 5 group sums | word sum |
// accumulate, then the scale: acc reg | acc*mant | *ka (4 stages) | round-half-up shift.
`default_nettype none
module tmv #(
    parameter int UNITS  = 82,
    parameter int DEPTH  = 9216,       // weight words per unit
    parameter int RDEPTH = 512,        // rows per unit (scale RAM)
    parameter int MAXW   = 32,         // words per row (columns <= 800)
    parameter int UB = (UNITS > 1) ? $clog2(UNITS) : 1,
    parameter int AW = $clog2(DEPTH), RW = $clog2(RDEPTH), WW = $clog2(MAXW)
) (
    input  wire              clk,
    input  wire              rst,
    // load: weights, per-row scales (mant 13 bit, shift 6 bit), input codes
    input  wire              w_we,
    input  wire [UB-1:0]     w_unit,
    input  wire [AW-1:0]     w_addr,
    input  wire [39:0]       w_data,
    input  wire              s_we,
    input  wire [UB-1:0]     s_unit,
    input  wire [RW-1:0]     s_row,
    input  wire [18:0]       s_data,       // {shift[5:0], mant[12:0]}
    input  wire              c_we,
    input  wire [WW-1:0]     c_addr,
    input  wire [199:0]      c_data,       // 25 codes, code i in bits 8i+7:8i
    // run
    input  wire              start,
    input  wire [AW-1:0]     base,
    input  wire [RW-1:0]     sbase,        // scale RAM starting row for this matrix
    input  wire [WW:0]       nwords,       // words per row, >= 1
    input  wire [RW:0]       nrows,        // local rows (passes), >= 1
    input  wire [31:0]       ka,           // activation scale, F24
    input  wire [5:0]        adj,          // 24 - output fraction bits
    output logic             busy,
    // results: one pass (UNITS rows) at a time
    output logic             y_valid,
    output logic [RW-1:0]    y_row,        // local row
    output logic [UNITS*18-1:0] y_acc,     // exact sums
    output logic [UNITS*48-1:0] y_out      // scaled
);
    // ---------------------------------------------------------------- sequencer
    logic [RW:0]   r;
    logic [RW-1:0] sr;
    logic [WW:0]   j;
    logic [AW-1:0] a;
    logic          go;
    logic          in_flight;
    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 0; go <= 0;
        end else if (start && !busy) begin
            busy <= 1; go <= 1; r <= 0; sr <= sbase; j <= 0; a <= base;
        end else if (go) begin
            a <= a + 1'b1;
            if (j == nwords - 1) begin
                j <= 0;
                if (r == nrows - 1) go <= 0; else begin r <= r + 1'b1; sr <= sr + 1'b1; end
            end else j <= j + 1'b1;
        end else if (busy && !in_flight) busy <= 0;
    end

    // Broadcast tree. The read address, the per-unit control, the codes and the load buses
    // reach the units through two register stages (one per group of GS units, one per unit),
    // so no net crosses the die in one cycle. Writes and reads take the same two stages, so
    // their order is kept. (* preserve *) stops Quartus merging the copies back into one.
    localparam int GS = 9, G = (UNITS + GS - 1) / GS;
    localparam int TD = 2;               // tree stages
    localparam int LAT = 6 + TD;         // issue -> accumulate input
    localparam int SL = 8;               // accumulate -> result (acc reg, *mant, 4 for *ka, shift)

    // shared copies of the control, for busy and the result strobe only
    logic [LAT-1:0] v_p, l_p;
    logic [RW-1:0]  r_p [LAT];
    always_ff @(posedge clk) begin
        v_p <= {v_p[LAT-2:0], go & ~rst};
        l_p <= {l_p[LAT-2:0], j == nwords - 1};
        r_p[0] <= r[RW-1:0];
        for (int i = 1; i < LAT; i++) r_p[i] <= r_p[i-1];
    end

    // ---------------------------------------------------------------- codes
    logic [199:0] c_q1, c_q2, c_q3;
    sdp_ram #(.W(200), .D(MAXW)) cram (.clk, .we(c_we), .wa(c_addr), .wd(c_data),
                                       .ra(j[WW-1:0]), .rd(c_q1));
    always_ff @(posedge clk) begin c_q2 <= c_q1; c_q3 <= c_q2; end

    // ---------------------------------------------------------------- group stage
    // read bundle: address, valid, first word, local row
    localparam int RB = AW + 2 + RW;
    // load bundle: weight write, scale write
    localparam int LB = 1 + UB + AW + 40 + 1 + UB + RW + 19;
    wire [RB-1:0] rb = {a, go & ~rst, j == 0, sr};
    wire [LB-1:0] lb = {w_we, w_unit, w_addr, w_data, s_we, s_unit, s_row, s_data};
    (* preserve *) logic [RB-1:0]  rb_g [G];
    (* preserve *) logic [LB-1:0]  lb_g [G];
    (* preserve *) logic [199:0]   c_g  [G];
    (* preserve *) logic [37:0]    k_g  [G];     // {ka, adj}: used >= 11 cycles after start
    always_ff @(posedge clk)
        for (int g = 0; g < G; g++) begin
            rb_g[g] <= rb; lb_g[g] <= lb; c_g[g] <= c_q3; k_g[g] <= {ka, adj};
        end

    // ---------------------------------------------------------------- base-3 decode
    `include "dec5.svh"

    genvar u;
    generate for (u = 0; u < UNITS; u++) begin : unit
        localparam int GI = u / GS;
        // ------------------------------------------------ unit stage (tree stage 2)
        (* preserve *) logic [AW-1:0]  a_u;
        (* preserve *) logic [199:0]   c_u;
        (* preserve *) logic           v_u, f_u;
        (* preserve *) logic [RW-1:0]  r_u;
        (* preserve *) logic           we_u, se_u;
        (* preserve *) logic [AW-1:0]  wa_u;
        (* preserve *) logic [39:0]    wd_u;
        (* preserve *) logic [RW-1:0]  sa_u;
        (* preserve *) logic [18:0]    sd_u;
        (* preserve *) logic [31:0]    ka_u;
        (* preserve *) logic [5:0]     adj_u;
        logic          lw, ls;
        logic [UB-1:0] lwu, lsu;
        logic [AW-1:0] lwa;
        logic [39:0]   lwd;
        logic [RW-1:0] lsa;
        logic [18:0]   lsd;
        assign {lw, lwu, lwa, lwd, ls, lsu, lsa, lsd} = lb_g[GI];
        always_ff @(posedge clk) begin
            {a_u, v_u, f_u, r_u} <= rb_g[GI];
            c_u <= c_g[GI];
            {ka_u, adj_u} <= k_g[GI];
            we_u <= lw && lwu == u; wa_u <= lwa; wd_u <= lwd;
            se_u <= ls && lsu == u; sa_u <= lsa; sd_u <= lsd;
        end

        // control beside the data, local to the unit: tree stage 2 -> accumulate input
        localparam int UL = LAT - TD;
        logic [UL-1:0] v_d, f_d;
        logic [RW-1:0] r_d [UL + 1];     // +1: the scale RAM is read one stage later (acc reg)
        always_ff @(posedge clk) begin
            v_d <= {v_d[UL-2:0], v_u};
            f_d <= {f_d[UL-2:0], f_u};
            r_d[0] <= r_u;
            for (int i = 1; i <= UL; i++) r_d[i] <= r_d[i-1];
        end

        // ------------------------------------------------ datapath
        logic [39:0] w_q1, w_q2;
        sdp_ram #(.W(40), .D(DEPTH)) wram (.clk, .we(we_u), .wa(wa_u), .wd(wd_u),
                                           .ra(a_u), .rd(w_q1));
        always_ff @(posedge clk) w_q2 <= w_q1;
        logic [49:0] t;                               // 25 decoded trits
        always_ff @(posedge clk)
            for (int b = 0; b < 5; b++) t[10*b+:10] <= dec5(w_q2[8*b+:8]);
        logic signed [8:0] p [25];                    // trit * code
        always_ff @(posedge clk)
            for (int i = 0; i < 25; i++) begin
                logic signed [8:0] cv;
                cv = $signed(c_u[8*i+:8]);
                p[i] <= !t[2*i] ? 9'sd0 : t[2*i+1] ? -cv : cv;
            end
        logic signed [11:0] g [5];
        always_ff @(posedge clk)
            for (int k = 0; k < 5; k++)
                g[k] <= p[5*k] + p[5*k+1] + p[5*k+2] + p[5*k+3] + p[5*k+4];
        logic signed [12:0] s;
        always_ff @(posedge clk) s <= g[0] + g[1] + g[2] + g[3] + g[4];
        logic signed [17:0] acc;
        always_ff @(posedge clk)
            if (v_d[UL-1]) acc <= f_d[UL-1] ? 18'(s) : acc + s;

        // scales: read one stage after the row's last word, so they meet the registered sum
        logic [18:0] sc_q;
        sdp_ram #(.W(19), .D(RDEPTH)) sram (.clk, .we(se_u), .wa(sa_u), .wd(sd_u),
                                            .ra(r_d[UL]), .rd(sc_q));

        // scale pipeline: acc reg | acc*mant | operand regs | *ka as four 17x17 products | middle sum |
        // full product | round shift. A 32 x 33 product is wider than one DSP block; split
        // by hand it fits two blocks' 18x18 pairs with the adds in registered stages.
        logic signed [17:0] acc_r;
        logic signed [31:0] m1;
        (* dont_merge *) logic [15:0] xll_m, xlh_m, xhl_m, xhh_m, xll_k, xlh_k, xhl_k, xhh_k;
        logic signed [33:0] pll, plh, phl, phh;      // m1 = mh*2^16 + ml, ka = kh*2^16 + kl
        logic signed [34:0] pmid;
        logic signed [33:0] phh2;
        logic        [31:0] pll2;
        logic signed [63:0] m2, rnd;
        logic [6:0] sh1, sh1d, sh2, sh3, sh4;
        logic signed [47:0] yo;
        logic signed [17:0] ad [6];                  // the exact sum, beside the scale stages
        always_ff @(posedge clk) begin
            acc_r <= acc;
            m1  <= acc_r * $signed({1'b0, sc_q[12:0]});
            sh1 <= sc_q[18:13] + adj_u;
            // one operand register per product (dont_merge), so each packs into its DSP's
            // input register; shared, they feed the multipliers from fabric (217 MHz)
            {xll_m, xlh_m, xll_k, xhl_k} <= {m1[15:0], m1[15:0], ka_u[15:0], ka_u[15:0]};
            {xhl_m, xhh_m, xlh_k, xhh_k} <= {m1[31:16], m1[31:16], ka_u[31:16], ka_u[31:16]};
            sh1d <= sh1;
            pll <= $signed({1'b0, xll_m}) * $signed({1'b0, xll_k});
            plh <= $signed({1'b0, xlh_m}) * $signed({1'b0, xlh_k});
            phl <= $signed(xhl_m)         * $signed({1'b0, xhl_k});
            phh <= $signed(xhh_m)         * $signed({1'b0, xhh_k});
            sh2 <= sh1d;
            pmid <= plh + phl;
            phh2 <= phh;
            pll2 <= pll[31:0];
            sh3 <= sh2;
            m2 <= {48'((64'(phh2) <<< 16) + 64'(pmid) + 64'(pll2[31:16])), pll2[15:0]};
            sh4 <= sh3;
            rnd <= (sh3 == 0) ? 64'sd0 : (64'sd1 <<< (sh3 - 7'd1));
            yo <= 48'((m2 + rnd) >>> sh4);
            ad[0] <= acc_r;
            for (int i = 1; i < 6; i++) ad[i] <= ad[i-1];
        end
        assign y_acc[18*u+:18] = ad[5];
        assign y_out[48*u+:48] = yo;
    end endgenerate

    // result valid: SL stages after a row's last word reaches the accumulator
    logic [SL-1:0] sv_p;
    logic [RW-1:0] sr_p [SL];
    always_ff @(posedge clk) begin
        sv_p <= {sv_p[SL-2:0], v_p[LAT-1] & l_p[LAT-1] & ~rst};
        sr_p[0] <= r_p[LAT-1];
        for (int i = 1; i < SL; i++) sr_p[i] <= sr_p[i-1];
    end
    assign in_flight = |v_p | |sv_p;
    assign y_valid = sv_p[SL-1];
    assign y_row = sr_p[SL-1];
endmodule
`default_nettype wire
