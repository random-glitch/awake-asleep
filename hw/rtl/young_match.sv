// young_match: the card side of the young-neuron lookup, bit-exact with aa/young_card.py.
//
// Young neurons are new memory slots the host grows while the model reads. Each has an int8 key (the
// centred router query it was born on) and an int4 value row in the expert table's own format. Per
// token and layer this block:
//   1. snoops the router query as aa_layer writes it to q_ram: qc = clamp((q - mu[layer]) >>> SQ, 18b),
//      kept in 64 lane RAMs (row = beat), and sum qc^2;
//   2. on start: qn = max(256, isqrt(sum)), inv = rdiv(2^32, qn);
//   3. reads the token's 4 bucket beats (one per router head, indexed by the head's top slot); each
//      holds n = bits [3:0] (<= 13) entries {ks[15:0], idx[19:0]} at bits 32 + 36 j;
//   4. reads each candidate's 8-beat key at key_base + idx * 8 and computes, 64 MACs per beat,
//      dot = sum qc * k8, t = (dot * ks) >>> 22, cos = (t * inv) >>> 16;
//   5. keeps the top 4 with cos >= theta (ties -> lower index, repeats of one neuron dropped) and gives
//      gates w = min(65536, ((cos - theta) * inv1mt) >>> 16) for aa_layer's young fetch round.
// trace_start writes 17 beats at trace_addr for the host learner: qc >>> 2 as int16 (beat 2r + h holds
// row r lanes 32h..32h+31) and one meta beat {hit_w 4x20 @208, hit_idx 4x20 @128, cmax @96, n_hit @88,
// n_cand @80, buckets 4x20 @0}.
`default_nettype none

module ym_lane_ram #(parameter int W = 18, D = 8, AW = (D > 1) ? $clog2(D) : 1) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] wa,
    input  wire [W-1:0]  wd,
    input  wire [AW-1:0] ra,
    output logic [W-1:0] rd
);
`ifdef YM_LANE_M20K   // one M20K per lane: frees ~660 ALMs of MLAB for 64 of the spare block RAMs
    (* ramstyle = "M20K, no_rw_check" *) logic [W-1:0] mem [D];
`else
    (* ramstyle = "MLAB, no_rw_check" *) logic [W-1:0] mem [D];
`endif
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd <= mem[ra];
    end
endmodule

module young_match #(
    parameter int D   = 512,             // model dimension (multiple of 64)
    parameter int NL  = 6,               // layers on this card (mu banks)
    parameter int AW  = 26,              // 512-bit DDR3 word address width
    parameter int YW  = 20,              // young neuron index width
    parameter int BKW = 20,              // bucket index width (R_HEADS * PK * PK)
    parameter int NB  = 4,               // buckets per token (one per router head)
    parameter int SQ  = 4,               // (q - mu) >>> SQ
    parameter int LW  = (NL > 1) ? $clog2(NL) : 1,
    parameter int DW  = $clog2(D)
) (
    input  wire                   clk,
    input  wire                   rst,
    // ---- per-layer mean router query (F16), loaded while idle
    input  wire                   mu_we,
    input  wire [LW-1:0]          mu_layer,
    input  wire [DW-1:0]          mu_addr,
    input  wire signed [31:0]     mu_data,
    // ---- router query snoop (aa_layer's q_ram write port)
    input  wire                   q_clr,          // pulse before a layer's query is written
    input  wire [LW-1:0]          q_layer,
    input  wire                   q_we,
    input  wire [DW-1:0]          q_addr,
    input  wire signed [31:0]     q_data,
    // ---- match
    input  wire                   start,
    input  wire [NB*BKW-1:0]      buckets,
    input  wire [AW-1:0]          bkt_base,       // this layer's bucket table (one beat per bucket)
    input  wire [AW-1:0]          key_base,       // this layer's key table (8 beats per neuron)
    input  wire [16:0]            theta_q,
    input  wire [19:0]            inv1mt_q,
    output logic                  busy,
    output logic                  done,
    output logic [2:0]            n_hit,
    output logic [4*YW-1:0]       hit_idx,
    output logic [4*17-1:0]       hit_w,
    output logic signed [31:0]    cmax,           // best cosine checked (-1 if none)
    output logic [7:0]            n_cand,         // candidates checked
    // ---- trace for the host learner
    input  wire                   trace_start,
    input  wire [AW-1:0]          trace_addr,
    output logic                  trace_done,
    // ---- 512-bit Avalon-MM master
    output logic                  avmm_read,
    output logic                  avmm_write,
    output logic [AW-1:0]         avmm_address,
    output logic [3:0]            avmm_burstcount,
    output logic [511:0]          avmm_writedata,
    input  wire                   avmm_waitrequest,
    input  wire                   avmm_readdatavalid,
    input  wire [511:0]           avmm_readdata
);
    localparam int NBEAT = D / 64;
    localparam int MAW   = $clog2(NL * D);
    localparam int BW    = (NBEAT > 1) ? $clog2(NBEAT) : 1;
    localparam int BCAP  = 13;
    localparam int QW    = 18;
    initial if (D % 64 != 0) $fatal(1, "young_match: D must be a multiple of 64");

    // ================================================================ query snoop
    logic signed [31:0] mu_rd;
    sdp_ram #(.W(32), .D(NL * D)) u_mu (
        .clk, .we(mu_we), .wa(MAW'(mu_layer * D + mu_addr)), .wd(mu_data),
        .ra(MAW'(q_layer * D + q_addr)), .rd(mu_rd)
    );

    logic                 s1_v, s2_v, s3_v;
    logic [DW-1:0]        s1_a, s2_a;
    logic signed [31:0]   s1_q;
    logic signed [32:0]   s2_sh;
    logic [2*QW-1:0]      s3_sq;
    logic [2*QW+DW-1:0]   qn2;

    // Register the shifted difference for one stage, then clamp it
    // combinationally for the existing square/lane-write stage.  This splits
    // subtract and clamp without changing any externally visible cycle.
    wire s2_pos_sat = ~s2_sh[32] & (|s2_sh[31:17]);
    wire s2_neg_sat =  s2_sh[32] & ~(&s2_sh[31:17]);
    wire signed [QW-1:0] s2_qc = s2_pos_sat ? QW'((1 << (QW - 1)) - 1) :
                                 s2_neg_sat ? QW'(1 << (QW - 1)) : s2_sh[QW-1:0];
    wire signed [2*QW-1:0] sq_full = s2_qc * s2_qc;
    wire signed [32:0] s1_diff = $signed({s1_q[31], s1_q}) - $signed({mu_rd[31], mu_rd});
    wire signed [32:0] s1_sh   = s1_diff >>> SQ;

    // 64 lane RAMs, NBEAT rows each: lane l of row r holds qc[64 r + l]
    logic [BW-1:0]        qc_ra;
    logic [QW-1:0]        qc_rd [64];
    // Lane writes go through one register stage (aligned with s3, so qn2 and the lanes finish
    // together): a one-hot enable and a copy of address/data per group of 16 lanes (timing:
    // s2_qc used to fan out to all 64 lane RAMs in the same cycle as the square).
    logic [63:0]                    lw_we;
    (* preserve, dont_merge *) logic [BW-1:0]   lw_wa [16];
    (* preserve, dont_merge *) logic [QW-1:0]   lw_wd [16];
    always_ff @(posedge clk) begin
        for (int l = 0; l < 64; l++) lw_we[l] <= !rst && s2_v && (s2_a[5:0] == 6'(l));
        for (int g = 0; g < 16; g++) begin
            lw_wa[g] <= BW'(s2_a >> 6);
            lw_wd[g] <= s2_qc;
        end
    end
    genvar gl;
    generate for (gl = 0; gl < 64; gl++) begin : g_lane
        ym_lane_ram #(.W(QW), .D(NBEAT)) u_lane (
            .clk, .we(lw_we[gl]), .wa(lw_wa[gl / 4]), .wd(lw_wd[gl / 4]),
            .ra(qc_ra), .rd(qc_rd[gl])
        );
    end endgenerate

    always_ff @(posedge clk) begin
        if (rst) begin
            s1_v <= 1'b0; s2_v <= 1'b0; s3_v <= 1'b0;
            qn2  <= '0;
        end else begin
            s1_v <= q_we; s1_a <= q_addr; s1_q <= q_data;
            s2_v <= s1_v; s2_a <= s1_a; s2_sh  <= s1_sh;
            s3_v <= s2_v; s3_sq <= sq_full;
            if (q_clr)     qn2 <= '0;
            else if (s3_v) qn2 <= qn2 + (2*QW+DW)'(s3_sq);
        end
    end

    // ================================================================ 1 / |qc|
    localparam int RW = (2 * QW + DW + 1) / 2;          // isqrt root width
    logic           sq_start, sq_busy, sq_done;
    logic [RW-1:0]  sq_root;
    fx_isqrt #(.W(2 * RW)) u_sqrt (
        .clk, .rst, .start(sq_start), .rad((2*RW)'(qn2)), .busy(sq_busy), .done(sq_done), .root(sq_root)
    );
    logic                  dv_start, dv_busy, dv_done;
    logic signed [35:0]    dv_quot;
    logic [RW-1:0]         qn_r;
    fx_rdiv #(.NW(36), .DW(RW)) u_div (
        .clk, .rst, .start(dv_start), .num(36'sh1_0000_0000), .den(qn_r),
        .busy(dv_busy), .done(dv_done), .quot(dv_quot)
    );
    logic [25:0] inv;                                   // <= 2^24 + 1 since qn >= 256

    // ================================================================ candidate queue (issued keys)
    localparam int KQD = 32;
    logic [4:0]  kq_wp, kq_rp;
    logic [5:0]  kq_cnt;
    logic        kq_room, ent_more;                 // registered issue conditions (timing)
    logic signed [37:0] wm [4];                     // subtract in M_W, multiply in M_W2, clamp in M_DONE
    logic        kq_push, kq_pop;
    logic [35:0] kq_wd, kq_rd;
    ym_lane_ram #(.W(36), .D(KQD)) u_kq (.clk, .we(kq_push), .wa(kq_wp), .wd(kq_wd), .ra(kq_rp), .rd(kq_rd));

    // ================================================================ control
    typedef enum logic [3:0] {
        M_IDLE, M_SQRT, M_DIV, M_BREQ, M_BWAIT, M_KISSUE, M_DRAIN, M_W, M_W2, M_DONE,
        T_RD, T_W0, T_W1, T_META
    } st_t;
    st_t st;

    logic [1:0]          bi;                            // bucket being worked
    logic [511:0]        bkt_reg;
    logic                bkt_got;
    logic [3:0]          ent_n, ent_j;
    logic [7:0]          c_iss, c_fin;
    logic [NB*BKW-1:0]   bkt_r;
    logic [AW-1:0]       bkt_base_r, key_base_r, tr_addr_r;
    logic [16:0]         theta_r;
    logic [19:0]         inv1mt_r;
    logic [BW:0]         tr_row;
    logic [4:0]          tr_k;

    // Master addresses come straight from registers (timing: they feed aa_layer's mux, aa_host's
    // hot/cold compare and the PCIe TXS shim combinationally).
    logic [36*BCAP-1:0] ent_sh;                         // bucket entries, current one at [35:0]
    logic [AW-1:0]      ka, ba, ta;                     // key, bucket and trace word addresses
    wire [35:0]   ent    = ent_sh[35:0];

    // top-4
    logic                top_v   [4];
    logic signed [31:0]  top_c   [4];
    logic [YW-1:0]       top_i   [4];
    logic                any_c;

    // return-side beat counter
    logic [BW-1:0]       bn;

    // ---- Avalon outputs
    always_comb begin
        avmm_read       = 1'b0;
        avmm_write      = 1'b0;
        avmm_address    = '0;
        avmm_burstcount = 4'd1;
        avmm_writedata  = '0;
        kq_push         = 1'b0;
        kq_wd           = ent;
        case (st)
            M_BREQ: begin
                avmm_read    = 1'b1;
                avmm_address = ba;
            end
            M_KISSUE: if (kq_room && ent_more) begin
                avmm_read       = 1'b1;
                avmm_address    = ka;
                avmm_burstcount = 4'(NBEAT);
                kq_push         = !avmm_waitrequest;
            end
            T_W0, T_W1: begin
                avmm_write   = 1'b1;
                avmm_address = ta;
                for (int l = 0; l < 32; l++)
                    avmm_writedata[16 * l +: 16] = 16'($signed(qc_rd[(st == T_W1) ? 32 + l : l]) >>> 2);
            end
            T_META: begin
                avmm_write   = 1'b1;
                avmm_address = ta;              // = trace base + 2*NBEAT after the 16 query beats
                avmm_writedata[NB*BKW-1:0] = bkt_r;
                avmm_writedata[87:80]      = n_cand;
                avmm_writedata[91:88]      = 4'(n_hit);
                avmm_writedata[127:96]     = cmax;
                for (int k = 0; k < 4; k++) begin
                    avmm_writedata[128 + 20 * k +: 20] = 20'(hit_idx[YW * k +: YW]);
                    avmm_writedata[208 + 20 * k +: 20] = 20'(hit_w[17 * k +: 17]);
                end
            end
            default: ;
        endcase
    end

    // lane RAM read address: return-side beat number while matching, trace row while tracing
    assign qc_ra = (st == T_RD || st == T_W0 || st == T_W1) ? tr_row[BW-1:0] : bn;

    // ================================================================ dot product pipeline
    // p0: beat arrives (lane RAMs addressed by bn) -> p1: products -> p2: 2 adder levels -> p3: 2 more
    // -> p4: rest -> accumulate over NBEAT beats -> t -> cos -> top-4.
    wire key_beat = avmm_readdatavalid && (kq_cnt != 0) && !(st == T_RD || st == T_W0 || st == T_W1 || st == T_META);

    logic               r1_v, r1_first, r1_last;
    logic [511:0]       r1_d;
    logic [35:0]        r1_tag;
    logic               p1_v, p1_first, p1_last;
    logic signed [25:0] p1 [64];
    logic [35:0]        p1_tag;
    logic               p2_v, p2_first, p2_last;
    logic signed [27:0] p2 [16];
    logic [35:0]        p2_tag;
    logic               p3_v, p3_first, p3_last;
    logic signed [29:0] p3 [4];
    logic [35:0]        p3_tag;
    logic               p4_v, p4_first, p4_last;
    logic signed [31:0] p4;
    logic [35:0]        p4_tag;
    logic signed [35:0] acc;
    logic               a_v;
    logic signed [35:0] a_dot;
    logic [35:0]        a_tag;
    logic               t_v;
    logic signed [31:0] t_t;
    logic [YW-1:0]      t_i;
    logic               c_v;
    logic signed [31:0] c_cos;
    logic [YW-1:0]      c_i;

    wire signed [52:0] mul_t = a_dot * $signed({1'b0, a_tag[35:20]});
    wire signed [58:0] mul_c = t_t * $signed({1'b0, inv});

    always_ff @(posedge clk) begin
        if (rst) begin
            r1_v <= 1'b0; p1_v <= 1'b0; p2_v <= 1'b0; p3_v <= 1'b0; p4_v <= 1'b0;
            a_v  <= 1'b0; t_v  <= 1'b0; c_v  <= 1'b0;
            bn   <= '0;
        end else begin
            // p0 -> r1: register the beat; the lane RAMs read row bn this cycle
            r1_v <= key_beat;
            if (key_beat) begin
                r1_d     <= avmm_readdata;
                r1_first <= (bn == '0);
                r1_last  <= (bn == BW'(NBEAT - 1));
                r1_tag   <= kq_rd;
                bn       <= (bn == BW'(NBEAT - 1)) ? '0 : bn + 1'b1;
            end
            // r1 -> p1: 64 products
            p1_v <= r1_v; p1_first <= r1_first; p1_last <= r1_last; p1_tag <= r1_tag;
            for (int l = 0; l < 64; l++)
                p1[l] <= $signed(r1_d[8 * l +: 8]) * $signed(qc_rd[l]);
            // p1 -> p2: 64 -> 16
            p2_v <= p1_v; p2_first <= p1_first; p2_last <= p1_last; p2_tag <= p1_tag;
            for (int k = 0; k < 16; k++)
                p2[k] <= 28'(p1[4*k]) + 28'(p1[4*k+1]) + 28'(p1[4*k+2]) + 28'(p1[4*k+3]);
            // p2 -> p3: 16 -> 4
            p3_v <= p2_v; p3_first <= p2_first; p3_last <= p2_last; p3_tag <= p2_tag;
            for (int k = 0; k < 4; k++)
                p3[k] <= 30'(p2[4*k]) + 30'(p2[4*k+1]) + 30'(p2[4*k+2]) + 30'(p2[4*k+3]);
            // p3 -> p4: 4 -> 1
            p4_v <= p3_v; p4_first <= p3_first; p4_last <= p3_last; p4_tag <= p3_tag;
            p4 <= 32'(p3[0]) + 32'(p3[1]) + 32'(p3[2]) + 32'(p3[3]);
            // accumulate the key's beats
            a_v <= 1'b0;
            if (p4_v) begin
                acc <= (p4_first ? 36'sd0 : acc) + 36'(p4);
                if (p4_last) begin
                    a_v   <= 1'b1;
                    a_dot <= (p4_first ? 36'sd0 : acc) + 36'(p4);
                    a_tag <= p4_tag;
                end
            end
            // t = (dot * ks) >>> 22
            t_v <= a_v;
            t_t <= 32'(mul_t >>> 22);
            t_i <= a_tag[YW-1:0];
            // cos = (t * inv) >>> 16
            c_v   <= t_v;
            c_cos <= 32'(mul_c >>> 16);
            c_i   <= t_i;
        end
    end

    // ================================================================ FSM, top-4, return side
    always_ff @(posedge clk) begin
        done       <= 1'b0;
        trace_done <= 1'b0;
        sq_start   <= 1'b0;
        dv_start   <= 1'b0;
        kq_pop      = 1'b0;
        if (rst) begin
            st      <= M_IDLE;
            busy    <= 1'b0;
            bkt_got <= 1'b0;
            kq_wp   <= '0; kq_rp <= '0; kq_cnt <= '0; kq_room <= 1'b1; ent_more <= 1'b0;
            n_hit   <= '0; hit_idx <= '0; hit_w <= '0; cmax <= -32'sd1; n_cand <= '0;
            for (int k = 0; k < 4; k++) top_v[k] <= 1'b0;
        end else begin
            // ---- return side: key beats are counted by the pipeline; anything else is a bucket beat
            if (avmm_readdatavalid && !key_beat && st == M_BWAIT) begin
                bkt_reg <= avmm_readdata;
                bkt_got <= 1'b1;
            end
            if (key_beat && bn == BW'(NBEAT - 1)) kq_pop = 1'b1;

            // ---- top-4 insert (one candidate per NBEAT cycles at most)
            if (c_v) begin
                logic dup;
                logic [3:0] better;
                dup = 1'b0;
                for (int k = 0; k < 4; k++) begin
                    dup |= top_v[k] && (top_i[k] == c_i);
                    better[k] = !top_v[k] || (c_cos > top_c[k]) || (c_cos == top_c[k] && c_i < top_i[k]);
                end
                if (!any_c || c_cos > cmax) cmax <= c_cos;
                any_c  <= 1'b1;
                n_cand <= n_cand + 8'd1;
                c_fin  <= c_fin + 8'd1;
                if (!dup && c_cos >= $signed({15'd0, theta_r})) begin
                    if (better[0]) begin
                        top_v[0] <= 1'b1; top_c[0] <= c_cos; top_i[0] <= c_i;
                    end
                    for (int k = 1; k < 4; k++) begin
                        if (better[k] && !better[k-1]) begin
                            top_v[k] <= 1'b1; top_c[k] <= c_cos; top_i[k] <= c_i;
                        end else if (better[k-1]) begin
                            top_v[k] <= top_v[k-1]; top_c[k] <= top_c[k-1]; top_i[k] <= top_i[k-1];
                        end
                    end
                end
            end

            case (st)
                M_IDLE: begin
                    if (start) begin
                        busy       <= 1'b1;
                        bkt_r      <= buckets;
                        bkt_base_r <= bkt_base;
                        ba         <= bkt_base + AW'(buckets[BKW-1:0]);
                        key_base_r <= key_base;
                        theta_r    <= theta_q;
                        inv1mt_r   <= inv1mt_q;
                        bi         <= '0;
                        c_iss      <= '0;
                        c_fin      <= '0;
                        n_cand     <= '0;
                        any_c      <= 1'b0;
                        cmax       <= -32'sd1;
                        for (int k = 0; k < 4; k++) top_v[k] <= 1'b0;
                        sq_start   <= 1'b1;
                        st         <= M_SQRT;
                    end else if (trace_start) begin
                        busy      <= 1'b1;
                        tr_addr_r <= trace_addr;
                        ta        <= trace_addr;
                        tr_row    <= '0;
                        st        <= T_RD;
                    end
                end
                M_SQRT: if (sq_done) begin
                    qn_r     <= (sq_root < RW'(256)) ? RW'(256) : sq_root;
                    dv_start <= 1'b1;
                    st       <= M_DIV;
                end
                M_DIV: if (dv_done) begin
                    inv <= 26'(dv_quot);
                    st  <= M_BREQ;
                end
                M_BREQ: if (!avmm_waitrequest) begin
                    bkt_got <= 1'b0;
                    st      <= M_BWAIT;
                end
                M_BWAIT: if (bkt_got) begin
                    ent_n  <= (bkt_reg[3:0] > 4'(BCAP)) ? 4'(BCAP) : bkt_reg[3:0];
                    ent_j  <= '0;
                    ent_more <= bkt_reg[3:0] != 4'd0;
                    ent_sh <= bkt_reg[32 +: 36 * BCAP];
                    ka     <= key_base_r + (AW'(bkt_reg[32 +: YW]) << 3);
                    st    <= M_KISSUE;
                end
                M_KISSUE: begin
                    if (kq_push) begin
                        ent_j  <= ent_j + 4'd1;
                        ent_more <= ent_j + 4'd1 < ent_n;
                        ent_sh <= ent_sh >> 36;
                        ka     <= key_base_r + (AW'(ent_sh[36 +: YW]) << 3);
                        c_iss <= c_iss + 8'd1;
                    end
                    if (ent_j == ent_n || (kq_push && ent_j + 4'd1 == ent_n)) begin
                        if (bi == 2'(NB - 1)) st <= M_DRAIN;
                        else begin
                            bi <= bi + 2'd1;
                            ba <= bkt_base_r + AW'(bkt_r[BKW * (bi + 2'd1) +: BKW]);
                            st <= M_BREQ;
                        end
                    end
                end
                M_DRAIN: if (c_fin == c_iss && !c_v && !t_v && !a_v) st <= M_W;
                M_W: begin
                    // Separate subtract, multiply and clamp across the existing states.
                    // The old top_c -> subtractor -> DSP -> wm path was the worst AFI path.
                    for (int k = 0; k < 4; k++)
                        wm[k] <= $signed(38'(top_c[k] - $signed({15'd0, theta_r})));
                    st <= M_W2;
                end
                M_W2: begin
                    // Reuse wm for the 38-bit product; M_DONE performs the same clamp
                    // as the original M_W2 state, so done keeps its original cycle.
                    // Only the low 38 bits are needed.  Modular multiplication makes
                    // the signed and unsigned bit patterns equivalent here, while an
                    // explicitly 38-bit unsigned product avoids a wide signed DSP/MLAB
                    // carry chain in the fitted AFI path.
                    for (int k = 0; k < 4; k++) begin
                        logic [37:0] prod;
                        prod = $unsigned(wm[k]) * $unsigned({1'b0, inv1mt_r});
                        wm[k] <= prod;
                    end
                    st <= M_DONE;
                end
                M_DONE: begin
                    logic [2:0] nh;
                    nh = '0;
                    for (int k = 0; k < 4; k++) begin
                        logic signed [37:0] w;
                        w = wm[k] >>> 16;
                        hit_idx[YW * k +: YW] <= top_v[k] ? top_i[k] : '0;
                        hit_w[17 * k +: 17]   <= !top_v[k] ? 17'd0 : (w > 38'sd65536) ? 17'd65536 :
                                                 (w < 0) ? 17'd0 : 17'(w);
                        nh += 3'(top_v[k]);
                    end
                    n_hit <= nh;
                    if (!any_c) cmax <= -32'sd1;
                    busy <= 1'b0;
                    done <= 1'b1;
                    st   <= M_IDLE;
                end
                // ---- trace: two beats per lane row, then the meta beat
                T_RD: st <= T_W0;                       // lane RAMs read tr_row
                T_W0: if (!avmm_waitrequest) begin
                    st <= T_W1;
                    ta <= ta + 1'b1;
                end
                T_W1: if (!avmm_waitrequest) begin
                    ta <= ta + 1'b1;
                    if (tr_row == (BW+1)'(NBEAT - 1)) st <= T_META;
                    else begin
                        tr_row <= tr_row + 1'b1;
                        st     <= T_RD;
                    end
                end
                T_META: if (!avmm_waitrequest) begin
                    busy       <= 1'b0;
                    trace_done <= 1'b1;
                    st         <= M_IDLE;
                end
                default: st <= M_IDLE;
            endcase

            // ---- candidate queue pointers
            if (kq_push) kq_wp <= kq_wp + 1'b1;
            if (kq_pop)  kq_rp <= kq_rp + 1'b1;
            kq_cnt  <= kq_cnt + 6'(kq_push) - 6'(kq_pop);
            kq_room <= (kq_cnt + 6'(kq_push) - 6'(kq_pop)) < 6'(KQD);
        end
    end
endmodule
`default_nettype wire
