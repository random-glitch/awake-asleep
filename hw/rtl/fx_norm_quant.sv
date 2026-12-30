// fx_norm_quant: Streaming RMSNorm + absmax int8 quantizer matching aa/intref.py
// norm_codes(x, w12) and plain_codes(x) bit for bit, packing 25 int8 codes per 200-bit
// word directly for tmv.sv's cram interface (zero-padding trailing lanes of the final word).
// Pipelined for >=250 MHz on Stratix V (DSP-split 32x16 / 32x32, single-sub restoring div).
`default_nettype none

module fx_norm_quant #(
    parameter int MAXN = 1024,                 // max vector length (>= 768)
    parameter int NW   = $clog2(MAXN),
    parameter int MAXW = (MAXN + 24) / 25,     // max 25-code words
    parameter int WW   = $clog2(MAXW)
) (
    input  wire                   clk,
    input  wire                   rst,
    // Start a vector: use_norm=1 -> norm_codes(x, w12), use_norm=0 -> plain_codes(x)
    input  wire                   start,
    input  wire                   use_norm,
    input  wire        [NW:0]     vec_len,     // 1..MAXN (e.g., 64, 512, 768)
    // Streaming input (vec_len elements accepted when in_valid && in_ready)
    input  wire                   in_valid,
    output logic                  in_ready,
    input  wire signed [31:0]     in_x,        // F16
    input  wire signed [15:0]     in_w12,      // Q12 (ignored when use_norm == 0)
    // Packed 25-code output words -> tmv.cram
    output logic                  c_we,
    output logic       [WW-1:0]   c_addr,
    output logic       [199:0]    c_data,
    // Status & scalar outputs (held from done until next start)
    output logic                  busy,
    output logic                  done,
    output logic       [31:0]     ka_out,      // F24 activation scale
    output logic       [WW:0]     nwords_out   // ceil(vec_len / 25)
);
    localparam logic [63:0] EPS32 = 64'd4295;  // round(1e-6 * 2^32)
    localparam logic [13:0] C127  = 14'd8257;  // round(2^20 / 127)

    // Buffer u[i] = use_norm ? x[i]*w12[i] : x[i] (48-bit signed, MAXN deep -> 3 M20Ks)
    logic               u_we;
    logic [NW-1:0]      u_wa, u_ra;
    logic signed [47:0] u_wd, u_rd;
    sdp_ram #(.W(48), .D(MAXN)) u_buf_ram (
        .clk, .we(u_we), .wa(u_wa), .wd(u_wd), .ra(u_ra), .rd(u_rd)
    );

    // Shared fx_ops instances
    logic        sq_start, sq_busy, sq_done;
    logic [63:0] sq_rad;
    logic [31:0] sq_root;
    fx_isqrt #(.W(64)) u_isqrt (
        .clk, .rst, .start(sq_start), .rad(sq_rad),
        .busy(sq_busy), .done(sq_done), .root(sq_root)
    );

    logic               rv_prep, rv_pbusy, rv_pdone, rv_vin, rv_vout;
    logic [47:0]        rv_den;
    logic signed [63:0] rv_num, rv_quot;
    fx_rdiv_vec #(.NW(64), .DW(48)) u_rdiv (
        .clk, .rst,
        .prep_start(rv_prep), .den(rv_den), .prep_busy(rv_pbusy), .prep_done(rv_pdone),
        .valid_in(rv_vin), .num(rv_num), .valid_out(rv_vout), .quot(rv_quot)
    );

    // 64-bit / 33-bit exact unsigned floor divider (single subtraction per cycle)
    logic        div_busy;
    logic [63:0] div_n, div_q;
    logic [32:0] div_d;
    logic [33:0] div_rem;
    logic [6:0]  div_cnt;

    wire [33:0] div_rem_next = {div_rem[32:0], div_n[63]};
    wire [34:0] div_sub      = {1'b0, div_rem_next} - {2'b0, div_d};
    wire        div_ge       = !div_sub[34];
    wire [63:0] div_q_next   = {div_q[62:0], div_ge};

    typedef enum logic [2:0] {
        S_IDLE,
        S_LOAD,
        S_LOAD_FIN,
        S_DIV_MS,
        S_ISQRT,
        S_DIV_AMAX,
        S_KA,
        S_EMIT
    } state_t;
    state_t st;

    logic               norm_r;
    logic [NW:0]        len_r, in_cnt, scnt, rcnt;
    logic               in_accept;
    logic               rv_ready;
    logic [47:0]        amax_u;
    logic [63:0]        sum_sq;
    logic [33:0]        ka_in;
    logic [30:0]        ka_lo, ka_hi;
    logic [47:0]        ka_prod;
    logic [1:0]         ka_st;

    // 4-stage input pipeline (DSP-split 32x16 and 32x32 -> >350 MHz):
    //   Stage 1: register x1, w1, abs_x1
    //   Stage 2: 2 DSP splits for x*w12 + 3 DSP splits for x*x
    //   Stage 3: combine u3 & sq3, compute abs_u3 -> write u_ram & update sum_sq
    //   Stage 4: update amax_u from registered abs_u4
    logic               v1, v2, v3, v4;
    logic               last1, last2, last3, last4;
    logic [NW-1:0]      idx1, idx2, idx3;
    logic signed [31:0] x1, x2;
    logic signed [15:0] w1;
    logic [31:0]        abs_x1;
    logic signed [33:0] xw_lo2;
    logic signed [30:0] xw_hi2;
    logic [31:0]        sq_ll2, sq_lh2, sq_hh2;
    logic signed [47:0] u3;
    logic [63:0]        sq3;
    logic [47:0]        abs_u4;

    // Emit pipeline & 25-code word packer (extra u_r1 reg breaks M20K -> 127*u sub)
    logic               rd_v1, rd_v2;
    logic signed [47:0] u_r1;
    logic [199:0]       pack_buf;
    logic [4:0]         slot_idx;
    logic [WW-1:0]      word_idx;

    assign busy     = (st != S_IDLE);
    assign in_ready = (st == S_LOAD) && in_accept;
    assign u_ra     = scnt[NW-1:0];

    always_ff @(posedge clk) begin
        u_we     <= 1'b0;
        sq_start <= 1'b0;
        rv_prep  <= 1'b0;
        rv_vin   <= 1'b0;
        c_we     <= 1'b0;
        done     <= 1'b0;

        if (rv_pdone) rv_ready <= 1'b1;

        if (rst) begin
            st         <= S_IDLE;
            norm_r     <= 1'b0;
            len_r      <= '0;
            in_cnt     <= '0;
            in_accept  <= 1'b0;
            rv_ready   <= 1'b0;
            amax_u     <= '0;
            sum_sq     <= '0;
            v1         <= 1'b0;
            v2         <= 1'b0;
            v3         <= 1'b0;
            v4         <= 1'b0;
            last1      <= 1'b0;
            last2      <= 1'b0;
            last3      <= 1'b0;
            last4      <= 1'b0;
            idx1       <= '0;
            idx2       <= '0;
            idx3       <= '0;
            x1         <= '0;
            x2         <= '0;
            w1         <= '0;
            abs_x1     <= '0;
            div_busy   <= 1'b0;
            div_n      <= '0;
            div_q      <= '0;
            div_d      <= '0;
            div_rem    <= '0;
            div_cnt    <= '0;
            ka_in      <= '0;
            ka_lo      <= '0;
            ka_hi      <= '0;
            ka_prod    <= '0;
            ka_st      <= '0;
            scnt       <= '0;
            rcnt       <= '0;
            rd_v1      <= 1'b0;
            rd_v2      <= 1'b0;
            u_r1       <= '0;
            pack_buf   <= '0;
            slot_idx   <= '0;
            word_idx   <= '0;
            c_addr     <= '0;
            c_data     <= '0;
            ka_out     <= '0;
            nwords_out <= '0;
        end else begin
            case (st)
                S_IDLE: begin
                    if (start) begin
                        st        <= S_LOAD;
                        norm_r    <= use_norm;
                        len_r     <= vec_len;
                        in_cnt    <= '0;
                        in_accept <= 1'b1;
                        rv_ready  <= 1'b0;
                        amax_u    <= '0;
                        sum_sq    <= '0;
                        v1        <= 1'b0;
                        v2        <= 1'b0;
                        v3        <= 1'b0;
                        v4        <= 1'b0;
                    end
                end

                S_LOAD: begin
                    // Stage 0 -> 1: register inputs + abs(x)
                    if (in_valid && in_accept) begin
                        v1     <= 1'b1;
                        idx1   <= in_cnt[NW-1:0];
                        x1     <= in_x;
                        w1     <= in_w12;
                        abs_x1 <= in_x[31] ? 32'(-in_x) : 32'(in_x);
                        last1  <= (in_cnt == (len_r - 1'b1));
                        if (in_cnt == (len_r - 1'b1)) begin
                            in_accept <= 1'b0;
                        end else begin
                            in_cnt <= in_cnt + 1'b1;
                        end
                    end else begin
                        v1 <= 1'b0;
                    end

                    // Stage 1 -> 2: DSP-split 32x16 & 32x32 multiplies
                    v2    <= v1;
                    idx2  <= idx1;
                    last2 <= last1;
                    x2    <= x1;
                    if (v1) begin
                        xw_lo2 <= $signed({1'b0, x1[16:0]}) * w1;
                        xw_hi2 <= $signed(x1[31:17])        * w1;
                        sq_ll2 <= abs_x1[15:0]  * abs_x1[15:0];
                        sq_lh2 <= abs_x1[15:0]  * abs_x1[31:16];
                        sq_hh2 <= abs_x1[31:16] * abs_x1[31:16];
                    end

                    // Stage 2 -> 3: combine products
                    v3    <= v2;
                    idx3  <= idx2;
                    last3 <= last2;
                    if (v2) begin
                        u3  <= norm_r ? ((48'(xw_hi2) <<< 17) + 48'(xw_lo2)) : 48'(x2);
                        sq3 <= norm_r ? ({sq_hh2, sq_ll2} + {15'd0, sq_lh2, 17'd0}) : 64'd0;
                    end

                    // Stage 3 -> 4: write u_ram, accumulate sum_sq, compute abs_u
                    v4    <= v3;
                    last4 <= last3;
                    if (v3) begin
                        u_we   <= 1'b1;
                        u_wa   <= idx3;
                        u_wd   <= u3;
                        sum_sq <= sum_sq + sq3;
                        abs_u4 <= u3[47] ? 48'(-u3) : 48'(u3);
                    end

                    // Stage 4 -> 5: update amax_u & finish on last4
                    if (v4) begin
                        if (abs_u4 > amax_u) amax_u <= abs_u4;
                        if (last4) st <= S_LOAD_FIN;
                    end
                end

                // Dedicated 1-cycle launch from registered amax_u & sum_sq
                S_LOAD_FIN: begin
                    rv_prep <= 1'b1;
                    rv_den  <= (amax_u == 48'd0) ? 48'd1 : amax_u;
                    if (norm_r) begin
                        div_busy <= 1'b1;
                        div_n    <= sum_sq;
                        div_d    <= {{(33-NW-1){1'b0}}, len_r};
                        div_rem  <= '0;
                        div_q    <= '0;
                        div_cnt  <= 7'd64;
                        st       <= S_DIV_MS;
                    end else begin
                        ka_in <= amax_u[33:0];
                        ka_st <= 2'd1;
                        st    <= S_KA;
                    end
                end

                S_DIV_MS: begin
                    if (div_busy) begin
                        div_rem <= div_ge ? div_sub[33:0] : div_rem_next;
                        div_q   <= div_q_next;
                        div_n   <= {div_n[62:0], 1'b0};
                        if (div_cnt == 7'd1) begin
                            div_busy <= 1'b0;
                            sq_start <= 1'b1;
                            sq_rad   <= div_q_next + EPS32;
                            st       <= S_ISQRT;
                        end else begin
                            div_cnt <= div_cnt - 7'd1;
                        end
                    end
                end

                S_ISQRT: begin
                    if (sq_done) begin
                        div_busy <= 1'b1;
                        div_n    <= {11'd0, amax_u, 5'd0} + {32'd0, sq_root};
                        div_d    <= {sq_root, 1'b0};
                        div_rem  <= '0;
                        div_q    <= '0;
                        div_cnt  <= 7'd64;
                        st       <= S_DIV_AMAX;
                    end
                end

                S_DIV_AMAX: begin
                    if (div_busy) begin
                        div_rem <= div_ge ? div_sub[33:0] : div_rem_next;
                        div_q   <= div_q_next;
                        div_n   <= {div_n[62:0], 1'b0};
                        if (div_cnt == 7'd1) begin
                            div_busy <= 1'b0;
                            ka_in    <= div_q_next[33:0];
                            ka_st    <= 2'd1;
                            st       <= S_KA;
                        end else begin
                            div_cnt <= div_cnt - 7'd1;
                        end
                    end
                end

                // 3-stage pipelined ka = rsr(ka_in * C127, 12) (split 17x14 + 17x14 -> reg -> add -> shift)
                S_KA: begin
                    if (ka_st == 2'd1) begin
                        ka_lo <= ka_in[16:0]  * C127;
                        ka_hi <= ka_in[33:17] * C127;
                        ka_st <= 2'd2;
                    end else if (ka_st == 2'd2) begin
                        ka_prod <= {17'd0, ka_lo} + {ka_hi, 17'd0};
                        ka_st   <= 2'd3;
                    end else if (ka_st == 2'd3) begin
                        ka_out <= 32'((ka_prod + 48'd2048) >> 12);
                        ka_st  <= 2'd0;
                    end else if (rv_ready || rv_pdone) begin
                        scnt     <= '0;
                        rcnt     <= '0;
                        rd_v1    <= 1'b0;
                        rd_v2    <= 1'b0;
                        pack_buf <= '0;
                        slot_idx <= '0;
                        word_idx <= '0;
                        st       <= S_EMIT;
                    end
                end

                S_EMIT: begin
                    if (scnt < len_r) begin
                        rd_v1 <= 1'b1;
                        scnt  <= scnt + 1'b1;
                    end else begin
                        rd_v1 <= 1'b0;
                    end

                    rd_v2 <= rd_v1;
                    if (rd_v1) u_r1 <= u_rd;

                    if (rd_v2) begin
                        logic signed [63:0] u_s;
                        u_s    = 64'(u_r1);
                        rv_vin <= 1'b1;
                        rv_num <= (u_s <<< 7) - u_s;  // exact 127 * u[i], 0 DSPs
                    end

                    if (rv_vout) begin
                        logic signed [7:0] q_cl;
                        logic [199:0]      next_pack;
                        logic              is_last;
                        q_cl = (rv_quot > 64'sd127)  ? 8'sd127  :
                               (rv_quot < -64'sd127) ? -8'sd127 : rv_quot[7:0];
                        next_pack = (slot_idx == 5'd0) ? 200'd0 : pack_buf;
                        next_pack[int'(slot_idx)*8 +: 8] = q_cl;
                        is_last = (rcnt == (len_r - 1'b1));

                        if (slot_idx == 5'd24 || is_last) begin
                            c_we     <= 1'b1;
                            c_addr   <= word_idx;
                            c_data   <= next_pack;
                            pack_buf <= '0;
                            slot_idx <= 5'd0;
                            if (is_last) begin
                                nwords_out <= word_idx + 1'b1;
                                done       <= 1'b1;
                                st         <= S_IDLE;
                            end else begin
                                word_idx <= word_idx + 1'b1;
                            end
                        end else begin
                            pack_buf <= next_pack;
                            slot_idx <= slot_idx + 5'd1;
                        end

                        if (!is_last) rcnt <= rcnt + 1'b1;
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
