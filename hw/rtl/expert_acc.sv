// expert_acc: Gated expert vector accumulator matching aa/intref.py::read bit for bit.
// Parameterized for both VAL_BITS=2 (ternary, {-1,0,+1}) and VAL_BITS=4 (symmetric int4, -7..+7).
// Pipelined for >=250 MHz on Stratix V with 0 DSPs on the LANES-wide datapath (two-mux signed
// digit decomposition for int4: 1 adder per lane).
`default_nettype none

module expert_acc #(
    parameter int D        = 768,            // model dimension (divisible by LANES)
    parameter int LANES    = 32,             // parallel lanes per cycle
    parameter int VAL_BITS = 2,              // 2 = ternary (2b signed), 4 = int4 (4b signed)
    parameter int DW       = $clog2(D),
    parameter int NGRP     = D / LANES,
    parameter int GRPW     = $clog2(NGRP)
) (
    input  wire                        clk,
    input  wire                        rst,
    // Token lifecycle
    input  wire                        tok_start,  // clear accumulators for a new token
    input  wire                        finish,     // emit final rsr(acc, 8) stream
    output logic                       busy,
    output logic                       done,       // pulses after clear, after each expert, or after finish
    // Per-expert header: coef = rsr(gate * mant, sh - 8)
    input  wire                        exp_start,
    input  wire        [31:0]          exp_gate,   // F16 (>= 0)
    input  wire        [12:0]          exp_mant,   // 13-bit scale mantissa
    input  wire        [5:0]           exp_sh,     // 6-bit scale shift
    // Streaming expert weights (NGRP words of LANES * VAL_BITS bits, 2's complement per lane)
    input  wire                        w_valid,
    output logic                       w_ready,
    input  wire [LANES*VAL_BITS-1:0]   w_data,
    // Output F16 stream (D elements)
    output logic                       out_valid,
    output logic       [DW-1:0]        out_addr,
    output logic signed [31:0]         out_data
);
    localparam int AW = 48;                  // per-lane signed accumulator width (F24)
    localparam int LW = $clog2(LANES);

    logic                  acc_we;
    logic [GRPW-1:0]       acc_wa, acc_ra;
    logic [LANES*AW-1:0]   acc_wd, acc_rd;
    sdp_ram #(.W(LANES * AW), .D(NGRP)) u_acc_ram (
        .clk, .we(acc_we), .wa(acc_wa), .wd(acc_wd), .ra(acc_ra), .rd(acc_rd)
    );

    typedef enum logic [3:0] {
        S_IDLE,
        S_CLR,
        S_COEF0,
        S_COEF1,
        S_COEF2,
        S_COEF3,
        S_COEF4,
        S_COEF5,
        S_ACC,
        S_EMIT_RD,
        S_EMIT
    } state_t;
    state_t st;

    // Pipelined coef = rsr(exp_gate * exp_mant, exp_sh - 8) (6 cycles, 2 DSPs, >350 MHz)
    logic [31:0]        gate_r;
    logic [12:0]        mant_r;
    logic [29:0]        cp_lo;
    logic [27:0]        cp_hi;
    logic [44:0]        coef_prod;
    logic signed [6:0]  coef_sh;
    logic [5:0]         sh_pos;
    logic [3:0]         sh_neg;
    logic signed [63:0] sh_rnd;
    logic signed [63:0] coef_s0, coef_s1;
    logic signed [39:0] coef_r;
    // Duplicated per-8-lane pre-computed multiples (cuts fanout 4x for >=250 MHz on 32 lanes)
    localparam int CF = (LANES + 7) / 8;
    (* preserve *) logic signed [43:0] c1_r  [CF];
    (* preserve *) logic signed [43:0] c2_r  [CF];
    (* preserve *) logic signed [43:0] c3_r  [CF];
    (* preserve *) logic signed [43:0] c4_r  [CF];
    (* preserve *) logic signed [43:0] nc4_r [CF];
    (* preserve *) logic signed [43:0] nc8_r [CF];

    // Accumulate pipeline (2 cycles: RAM read + 1-adder lane products -> add & writeback)
    logic [GRPW-1:0]           grp_g, p_g1, p_g2;
    logic                      w_accept;
    logic                      p_v1, p_v2;
    logic                      p_last1, p_last2;
    logic [LANES*VAL_BITS-1:0] w_d1;
    logic signed [43:0]        prod_d2 [LANES];
    logic signed [AW-1:0]      acc_d2  [LANES];

    // Emit unpack buffer (2-stage to keep 32:1 48b mux off output reg)
    logic [LANES*AW-1:0]       emit_buf;
    logic [LW:0]               lane_l;
    logic                      rd_v1, em_v1, em_last1;
    logic [DW-1:0]             emit_idx, em_idx1;
    logic signed [AW-1:0]      em_av1;

    assign busy    = (st != S_IDLE);
    assign w_ready = (st == S_ACC) && w_accept;
    assign acc_ra  = grp_g;

    // Combinational 0-DSP lane multiply from registered w_d1 and precomputed c1..nc8:
    //   VAL_BITS==2: 3-to-1 mux {0, +c1, -c1} (0 adders)
    //   VAL_BITS==4: lo_mux(w[1:0]) + hi_mux(w[3:2]) (1 adder, exact for all signed -8..+7)
    logic signed [43:0] lane_prod [LANES];
    always @* begin
        for (int l = 0; l < LANES; l++) begin
            int fi;
            fi = l / 8;
            if (VAL_BITS == 2) begin
                logic signed [1:0] w2;
                w2 = $signed(w_d1[l*2 +: 2]);
                if (w2 == 2'sd0)       lane_prod[l] = 44'sd0;
                else if (w2[1])        lane_prod[l] = -c1_r[fi];
                else                   lane_prod[l] =  c1_r[fi];
            end else begin
                logic [3:0]         w4;
                logic signed [43:0] lo_v, hi_v;
                w4 = w_d1[l*4 +: 4];
                case (w4[1:0])
                    2'b00: lo_v = 44'sd0;
                    2'b01: lo_v = c1_r[fi];
                    2'b10: lo_v = c2_r[fi];
                    2'b11: lo_v = c3_r[fi];
                endcase
                case (w4[3:2])
                    2'b00: hi_v = 44'sd0;
                    2'b01: hi_v = c4_r[fi];
                    2'b10: hi_v = nc8_r[fi];
                    2'b11: hi_v = nc4_r[fi];
                endcase
                lane_prod[l] = lo_v + hi_v;
            end
        end
    end

    always_ff @(posedge clk) begin
        acc_we    <= 1'b0;
        out_valid <= 1'b0;
        done      <= 1'b0;

        if (rst) begin
            st        <= S_IDLE;
            grp_g     <= '0;
            w_accept  <= 1'b0;
            p_v1      <= 1'b0;
            p_v2      <= 1'b0;
            p_last1   <= 1'b0;
            p_last2   <= 1'b0;
            p_g1      <= '0;
            p_g2      <= '0;
            w_d1      <= '0;
            gate_r    <= '0;
            mant_r    <= '0;
            cp_lo     <= '0;
            cp_hi     <= '0;
            coef_prod <= '0;
            coef_sh   <= '0;
            sh_pos    <= '0;
            sh_neg    <= '0;
            sh_rnd    <= '0;
            coef_s0   <= '0;
            coef_s1   <= '0;
            coef_r    <= '0;
            for (int f = 0; f < CF; f++) begin
                c1_r[f]  <= '0;
                c2_r[f]  <= '0;
                c3_r[f]  <= '0;
                c4_r[f]  <= '0;
                nc4_r[f] <= '0;
                nc8_r[f] <= '0;
            end
            emit_buf  <= '0;
            lane_l    <= '0;
            rd_v1     <= 1'b0;
            em_v1     <= 1'b0;
            em_last1  <= 1'b0;
            emit_idx  <= '0;
            em_idx1   <= '0;
            em_av1    <= '0;
            out_addr  <= '0;
            out_data  <= '0;
        end else begin
            case (st)
                S_IDLE: begin
                    if (tok_start) begin
                        grp_g <= '0;
                        st    <= S_CLR;
                    end else if (exp_start) begin
                        gate_r  <= exp_gate;
                        mant_r  <= exp_mant;
                        coef_sh <= $signed({1'b0, exp_sh}) - 7'sd8;
                        st      <= S_COEF0;
                    end else if (finish) begin
                        grp_g    <= '0;
                        rd_v1    <= 1'b0;
                        em_v1    <= 1'b0;
                        emit_idx <= '0;
                        st       <= S_EMIT_RD;
                    end
                end

                S_CLR: begin
                    acc_we <= 1'b1;
                    acc_wa <= grp_g;
                    acc_wd <= '0;
                    if (grp_g == GRPW'(NGRP - 1)) begin
                        done <= 1'b1;
                        st   <= S_IDLE;
                    end else begin
                        grp_g <= grp_g + 1'b1;
                    end
                end

                // Stage C0: DSP-split 32x13 multiply
                S_COEF0: begin
                    cp_lo  <= gate_r[16:0]  * mant_r;
                    cp_hi  <= gate_r[31:17] * mant_r;
                    sh_pos <= (coef_sh > 7'sd0) ? coef_sh[5:0] : 6'd0;
                    sh_neg <= (coef_sh < 7'sd0) ? 4'(-coef_sh) : 4'd0;
                    st     <= S_COEF1;
                end

                // Stage C1: combine product & precompute rounding half
                S_COEF1: begin
                    coef_prod <= {15'd0, cp_lo} + {cp_hi, 17'd0};
                    sh_rnd    <= (sh_pos == 6'd0) ? 64'sd0 : (64'sd1 <<< (sh_pos - 6'd1));
                    st        <= S_COEF2;
                end

                // Stage C2: add rounding half (or left shift for sh <= 0)
                S_COEF2: begin
                    logic signed [63:0] p64;
                    p64 = $signed({19'd0, coef_prod});
                    coef_s0 <= (sh_pos == 6'd0) ? (p64 <<< sh_neg) : (p64 + sh_rnd);
                    st      <= S_COEF3;
                end

                // Stage C3: coarse shift (multiples of 8)
                S_COEF3: begin
                    coef_s1 <= (sh_pos == 6'd0) ? coef_s0 : (coef_s0 >>> {sh_pos[5:3], 3'b0});
                    st      <= S_COEF4;
                end

                // Stage C4: fine shift (0..7) -> coef_r
                S_COEF4: begin
                    logic signed [63:0] cv;
                    cv     = (sh_pos == 6'd0) ? coef_s1 : (coef_s1 >>> sh_pos[2:0]);
                    coef_r <= cv[39:0];
                    st     <= S_COEF5;
                end

                // Stage C5: precompute duplicated multiples {c1, c2, c3, c4, -c4, -c8}
                S_COEF5: begin
                    logic signed [43:0] c1v, c2v, c3v, c4v, nc4v, nc8v;
                    c1v  =  44'(coef_r);
                    c2v  =  44'(coef_r) <<< 1;
                    c3v  = (44'(coef_r) <<< 1) + 44'(coef_r);
                    c4v  =  44'(coef_r) <<< 2;
                    nc4v = -(44'(coef_r) <<< 2);
                    nc8v = -(44'(coef_r) <<< 3);
                    for (int f = 0; f < CF; f++) begin
                        c1_r[f]  <= c1v;
                        c2_r[f]  <= c2v;
                        c3_r[f]  <= c3v;
                        c4_r[f]  <= c4v;
                        nc4_r[f] <= nc4v;
                        nc8_r[f] <= nc8v;
                    end
                    grp_g    <= '0;
                    w_accept <= 1'b1;
                    p_v1     <= 1'b0;
                    p_v2     <= 1'b0;
                    p_last1  <= 1'b0;
                    p_last2  <= 1'b0;
                    st       <= S_ACC;
                end

                S_ACC: begin
                    // Stage 0 -> 1: accept weight beat, issue u_acc_ram read at grp_g
                    if (w_valid && w_accept) begin
                        p_v1    <= 1'b1;
                        p_g1    <= grp_g;
                        w_d1    <= w_data;
                        p_last1 <= (grp_g == GRPW'(NGRP - 1));
                        if (grp_g == GRPW'(NGRP - 1)) begin
                            w_accept <= 1'b0;
                        end else begin
                            grp_g <= grp_g + 1'b1;
                        end
                    end else begin
                        p_v1    <= 1'b0;
                        p_last1 <= 1'b0;
                    end

                    // Stage 1 -> 2: register 0-DSP lane products & u_acc_ram read data
                    p_v2    <= p_v1;
                    p_g2    <= p_g1;
                    p_last2 <= p_last1;
                    if (p_v1) begin
                        for (int l = 0; l < LANES; l++) begin
                            prod_d2[l] <= lane_prod[l];
                            acc_d2[l]  <= $signed(acc_rd[l*AW +: AW]);
                        end
                    end

                    // Stage 2 -> 3: add and write back to u_acc_ram
                    if (p_v2) begin
                        logic [LANES*AW-1:0] wd_v;
                        for (int l = 0; l < LANES; l++)
                            wd_v[l*AW +: AW] = acc_d2[l] + AW'(prod_d2[l]);
                        acc_we <= 1'b1;
                        acc_wa <= p_g2;
                        acc_wd <= wd_v;
                        if (p_last2) begin
                            done <= 1'b1;
                            st   <= S_IDLE;
                        end
                    end
                end

                S_EMIT_RD: begin
                    if (!rd_v1) begin
                        rd_v1 <= 1'b1;
                    end else begin
                        rd_v1    <= 1'b0;
                        emit_buf <= acc_rd;
                        lane_l   <= '0;
                        em_v1    <= 1'b0;
                        st       <= S_EMIT;
                    end
                end

                S_EMIT: begin
                    // Shift-out emit_buf by AW bits/cycle (eliminates 32:1 48-bit mux!)
                    if (lane_l < (LW+1)'(LANES)) begin
                        em_v1    <= 1'b1;
                        em_av1   <= $signed(emit_buf[AW-1:0]);
                        emit_buf <= emit_buf >> AW;
                        em_idx1  <= emit_idx;
                        em_last1 <= (lane_l == (LW+1)'(LANES - 1));
                        lane_l   <= lane_l + 1'b1;
                        emit_idx <= emit_idx + 1'b1;
                    end else begin
                        em_v1 <= 1'b0;
                    end

                    if (em_v1) begin
                        out_valid <= 1'b1;
                        out_addr  <= em_idx1;
                        out_data  <= 32'((em_av1 + 48'sd128) >>> 8);
                        if (em_last1) begin
                            if (grp_g == GRPW'(NGRP - 1)) begin
                                done <= 1'b1;
                                st   <= S_IDLE;
                            end else begin
                                grp_g <= grp_g + 1'b1;
                                rd_v1 <= 1'b0;
                                st    <= S_EMIT_RD;
                            end
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
