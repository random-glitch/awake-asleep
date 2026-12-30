// pkm_router: Product-key router head matching aa/intref.py::pkm_route bit for bit.
// Pipelined 2-cycle/element insertion sorter + MLAB buffers for >=250 MHz on Stratix V.
//
// Consumes PK signed F16 sub-key scores for half 0, then PK scores for half 1 (in ascending
// key-index order 0..PK-1, valid/ready handshaking). Finds top-P per half (ties -> lower key
// index), evaluates all P*P pair sums in row-major order (ties -> lower pair index), selects
// top-P slots = i1 * PK + i2, and computes F16 softmax gates via T_EXP LUT + fx_rdiv_vec.
`default_nettype none
module pkm_router #(
    parameter int PK  = 1024,          // sub-keys per half (power of 2: 512 or 1024)
    parameter int P   = 28,            // top-P per half and output experts per head
    parameter int SW  = 32,            // signed F16 score width
    parameter int PKW = $clog2(PK)
) (
    input  wire                  clk,
    input  wire                  rst,
    // Load T_EXP table (2049 entries, 26-bit signed F16; indices > 1025 unused since z <= 0)
    input  wire                  exp_we,
    input  wire        [11:0]    exp_waddr,
    input  wire signed [25:0]    exp_wdata,
    // Stream PK scores for half 0, then PK scores for half 1 after start pulse
    input  wire                  start,
    input  wire                  sc_valid,
    input  wire signed [SW-1:0]  sc_data,
    output wire                  sc_ready,
    output logic                 busy,
    output logic                 done,
    // Output P (slot, gate) pairs in descending pair-score order
    output logic                 out_valid,
    output logic [$clog2(P)-1:0] out_k,
    output logic [2*PKW-1:0]     out_slot,
    output logic [31:0]          out_gate
);
    localparam int IW = 2 * PKW;
    localparam int PW = $clog2(P);

    typedef enum logic [3:0] {
        S_IDLE,
        S_HALF0, S_COPY0,
        S_HALF1, S_COPY1,
        S_PAIRS, S_COPYP,
        S_EXP, S_PREP, S_GATE
    } state_t;
    state_t st;

    // ---------------------------------------------------------------- 2-stage pipelined top-P sorter
    // Stage 1 (ins_p1): compare registered (ins_val1, ins_idx1) against s_val[0..P-1] -> gt_r[0..P-1]
    // Stage 2 (ins_p2): shift/insert (ins_val2, ins_idx2) using gt_r -> updates s_val/s_idx/s_fil
    // Overlap: a new element can load into Stage 1 on the SAME clock edge that Stage 2 commits,
    // giving 2 cycles/element throughput with zero comparator-to-mux critical path.
    logic signed [SW-1:0] s_val [P];
    logic        [IW-1:0] s_idx [P];
    logic        [P-1:0]  s_fil;

    logic                 ins_p1, ins_p2;
    logic signed [SW-1:0] ins_val1, ins_val2;
    logic        [IW-1:0] ins_idx1, ins_idx2;
    logic        [P-1:0]  gt_r;

    // Pop/shift-out mode during S_COPY0/S_COPY1/S_COPYP (always reads s_val[0]/s_idx[0] -> no 28:1 mux!)
    wire copy_pop = (st == S_COPY0) || (st == S_COPY1) || (st == S_COPYP);

    always_ff @(posedge clk) begin
        if (rst) begin
            s_fil  <= '0;
            ins_p2 <= 1'b0;
            gt_r   <= '0;
        end else begin
            // Stage 1 -> Stage 2: 32-bit signed comparisons ONLY
            ins_p2   <= ins_p1;
            ins_val2 <= ins_val1;
            ins_idx2 <= ins_idx1;
            if (ins_p1) begin
                for (int k = 0; k < P; k++)
                    gt_r[k] <= !s_fil[k] || ($signed(ins_val1) > $signed(s_val[k]));
            end

            // Stage 2: shift/insert using registered gt_r, OR shift-out during COPY, OR clear on start
            if ((st == S_IDLE && start) ||
                ((st == S_COPY0 || st == S_COPY1) && (cp_cnt == PW'(P - 1)))) begin
                s_fil <= '0;
            end else if (copy_pop) begin
                for (int k = 0; k < P - 1; k++) begin
                    s_val[k] <= s_val[k+1];
                    s_idx[k] <= s_idx[k+1];
                    s_fil[k] <= s_fil[k+1];
                end
                s_fil[P-1] <= 1'b0;
            end else if (ins_p2) begin
                if (gt_r[0]) begin
                    s_val[0] <= ins_val2;
                    s_idx[0] <= ins_idx2;
                    s_fil[0] <= 1'b1;
                end
                for (int k = 1; k < P; k++) begin
                    if (gt_r[k] && !gt_r[k-1]) begin
                        s_val[k] <= ins_val2;
                        s_idx[k] <= ins_idx2;
                        s_fil[k] <= 1'b1;
                    end else if (gt_r[k]) begin
                        s_val[k] <= s_val[k-1];
                        s_idx[k] <= s_idx[k-1];
                        s_fil[k] <= s_fil[k-1];
                    end
                end
            end
        end
    end

    // ---------------------------------------------------------------- MLAB buffers (replaces ~3.5k FFs)
    (* ramstyle = "MLAB, no_rw_check" *) logic [SW+PKW-1:0] v1i1_mem [32];
    (* ramstyle = "MLAB, no_rw_check" *) logic [SW+PKW-1:0] v2i2_mem [32];
    (* ramstyle = "MLAB, no_rw_check" *) logic [SW+IW-1:0]  top_mem  [32];
    (* ramstyle = "MLAB, no_rw_check" *) logic [23:0]       e_mem    [32];

    logic [SW+PKW-1:0] v1i1_rd, v2i2_rd;
    logic [SW+IW-1:0]  top_rd;
    logic [23:0]       e_rd;

    logic [PW-1:0] cp_cnt;
    logic [PW:0]   pa, pb, e_scnt, e_wcnt, out_cnt;
    logic [PKW:0]  sc_cnt;
    logic          sc_done_r;
    logic          pair_phase;
    logic          pair_done_r;
    logic signed [SW-1:0] val0_r;
    logic          rd_v1;

    wire [PW-1:0] top_ra = (st == S_EXP) ? e_scnt[PW-1:0] : out_cnt[PW-1:0];

    always_ff @(posedge clk) begin
        if (st == S_COPY0) v1i1_mem[cp_cnt] <= {s_idx[0][PKW-1:0], s_val[0]};
        v1i1_rd <= v1i1_mem[pa[PW-1:0]];

        if (st == S_COPY1) v2i2_mem[cp_cnt] <= {s_idx[0][PKW-1:0], s_val[0]};
        v2i2_rd <= v2i2_mem[pb[PW-1:0]];

        if (st == S_COPYP) top_mem[cp_cnt]  <= {s_idx[0], s_val[0]};
        top_rd  <= top_mem[top_ra];

        if (lut_vout) e_mem[e_wcnt[PW-1:0]] <= lut_y[23:0];
        e_rd    <= e_mem[e_scnt[PW-1:0]];
    end

    // ---------------------------------------------------------------- T_EXP LUT & fx_rdiv_vec
    logic               lut_vin, lut_vout;
    logic signed [31:0] lut_x, lut_y;
    fx_lut #(.FRAC(16), .TW(26), .XW(32)) u_exp_lut (
        .clk, .rst,
        .we(exp_we), .wbank(1'b0), .waddr(exp_waddr), .wdata(exp_wdata),
        .valid_in(lut_vin), .rbank(1'b0), .x(lut_x), .mode(2'd2),
        .valid_out(lut_vout), .y(lut_y)
    );

    logic [23:0]        e_sum;
    logic               div_prep, div_pbusy, div_pdone, div_vin, div_vout;
    logic signed [39:0] div_num, div_quot;
    fx_rdiv_vec #(.NW(40), .DW(24)) u_rdiv (
        .clk, .rst,
        .prep_start(div_prep), .den(e_sum), .prep_busy(div_pbusy), .prep_done(div_pdone),
        .valid_in(div_vin), .num(div_num), .valid_out(div_vout), .quot(div_quot)
    );

    // Output prefetch pipeline for S_GATE (matches div_vout 1-cycle later)
    logic        out_v_d1;
    logic [PW-1:0] out_k_d1;
    logic [31:0] out_g_d1;

    assign sc_ready = ((st == S_HALF0) || (st == S_HALF1)) && !sc_done_r && !ins_p1;
    assign busy     = (st != S_IDLE);

    always_ff @(posedge clk) begin
        ins_p1    <= 1'b0;
        done      <= 1'b0;
        lut_vin   <= 1'b0;
        div_prep  <= 1'b0;
        div_vin   <= 1'b0;
        out_valid <= 1'b0;
        out_v_d1  <= 1'b0;

        if (rst) begin
            st          <= S_IDLE;
            sc_cnt      <= '0;
            sc_done_r   <= 1'b0;
            cp_cnt      <= '0;
            pa          <= '0;
            pb          <= '0;
            pair_phase  <= 1'b0;
            pair_done_r <= 1'b0;
            val0_r      <= '0;
            rd_v1       <= 1'b0;
            e_sum       <= '0;
            e_wcnt      <= '0;
            e_scnt      <= '0;
            out_cnt     <= '0;
            out_k       <= '0;
            out_slot    <= '0;
            out_gate    <= '0;
            out_k_d1    <= '0;
            out_g_d1    <= '0;
            ins_val1    <= '0;
            ins_idx1    <= '0;
        end else begin
            // Capture LUT outputs during S_EXP
            if (lut_vout) begin
                e_sum  <= e_sum + lut_y[23:0];
                e_wcnt <= e_wcnt + 1'b1;
            end

            // Stage 1 of output emit during S_GATE: read top_mem[out_cnt] while registering gate
            if (div_vout) begin
                out_v_d1 <= 1'b1;
                out_k_d1 <= out_cnt[PW-1:0];
                out_g_d1 <= div_quot[31:0];
                out_cnt  <= out_cnt + 1'b1;
            end
            // Stage 2 of output emit: top_rd now holds slot_buf[out_k_d1]!
            if (out_v_d1) begin
                out_valid <= 1'b1;
                out_k     <= out_k_d1;
                out_slot  <= top_rd[SW +: IW];
                out_gate  <= out_g_d1;
                if (out_k_d1 == PW'(P - 1)) begin
                    st   <= S_IDLE;
                    done <= 1'b1;
                end
            end

            case (st)
                S_IDLE: begin
                    if (start) begin
                        st        <= S_HALF0;
                        sc_cnt    <= '0;
                        sc_done_r <= 1'b0;
                    end
                end

                S_HALF0: begin
                    if (!sc_done_r) begin
                        if (sc_valid && !ins_p1) begin
                            ins_p1   <= 1'b1;
                            ins_val1 <= sc_data;
                            ins_idx1 <= {{PKW{1'b0}}, sc_cnt[PKW-1:0]};
                            if (sc_cnt == PKW'(PK - 1)) sc_done_r <= 1'b1;
                            else sc_cnt <= sc_cnt + 1'b1;
                        end
                    end else if (!ins_p1 && !ins_p2) begin
                        cp_cnt <= '0;
                        st     <= S_COPY0;
                    end
                end

                S_COPY0: begin
                    if (cp_cnt == PW'(P - 1)) begin
                        st        <= S_HALF1;
                        sc_cnt    <= '0;
                        sc_done_r <= 1'b0;
                    end else begin
                        cp_cnt <= cp_cnt + 1'b1;
                    end
                end

                S_HALF1: begin
                    if (!sc_done_r) begin
                        if (sc_valid && !ins_p1) begin
                            ins_p1   <= 1'b1;
                            ins_val1 <= sc_data;
                            ins_idx1 <= {{PKW{1'b0}}, sc_cnt[PKW-1:0]};
                            if (sc_cnt == PKW'(PK - 1)) sc_done_r <= 1'b1;
                            else sc_cnt <= sc_cnt + 1'b1;
                        end
                    end else if (!ins_p1 && !ins_p2) begin
                        cp_cnt <= '0;
                        st     <= S_COPY1;
                    end
                end

                S_COPY1: begin
                    if (cp_cnt == PW'(P - 1)) begin
                        st          <= S_PAIRS;
                        pa          <= '0;
                        pb          <= '0;
                        pair_phase  <= 1'b0;
                        pair_done_r <= 1'b0;
                    end else begin
                        cp_cnt <= cp_cnt + 1'b1;
                    end
                end

                S_PAIRS: begin
                    // 2-cycle cadence matching the 2-stage sorter:
                    //   phase 0: MLAB reads v1i1_mem[pa] & v2i2_mem[pb] -> v1i1_rd, v2i2_rd
                    //   phase 1: add v1+v2, push into sorter Stage 1, advance (pa, pb)
                    if (!pair_done_r) begin
                        if (!pair_phase) begin
                            pair_phase <= 1'b1;
                        end else begin
                            pair_phase <= 1'b0;
                            ins_p1     <= 1'b1;
                            ins_val1   <= $signed(v1i1_rd[SW-1:0]) + $signed(v2i2_rd[SW-1:0]);
                            ins_idx1   <= {v1i1_rd[SW +: PKW], v2i2_rd[SW +: PKW]};
                            if (pb == PW'(P - 1)) begin
                                pb <= '0;
                                if (pa == PW'(P - 1)) pair_done_r <= 1'b1;
                                else pa <= pa + 1'b1;
                            end else begin
                                pb <= pb + 1'b1;
                            end
                        end
                    end else if (!ins_p1 && !ins_p2) begin
                        cp_cnt <= '0;
                        val0_r <= s_val[0];
                        st     <= S_COPYP;
                    end
                end

                S_COPYP: begin
                    if (cp_cnt == PW'(P - 1)) begin
                        st     <= S_EXP;
                        e_scnt <= '0;
                        e_wcnt <= '0;
                        e_sum  <= '0;
                        rd_v1  <= 1'b0;
                    end else begin
                        cp_cnt <= cp_cnt + 1'b1;
                    end
                end

                S_EXP: begin
                    if (e_scnt < (PW+1)'(P)) begin
                        rd_v1  <= 1'b1;
                        e_scnt <= e_scnt + 1'b1;
                    end else begin
                        rd_v1  <= 1'b0;
                    end
                    if (rd_v1) begin
                        lut_vin <= 1'b1;
                        lut_x   <= $signed(top_rd[SW-1:0]) - val0_r;
                    end
                    if (e_wcnt == (PW+1)'(P)) begin
                        st       <= S_PREP;
                        div_prep <= 1'b1;
                    end
                end

                S_PREP: begin
                    if (div_pdone) begin
                        st      <= S_GATE;
                        e_scnt  <= '0;
                        out_cnt <= '0;
                        rd_v1   <= 1'b0;
                    end
                end

                S_GATE: begin
                    if (e_scnt < (PW+1)'(P)) begin
                        rd_v1  <= 1'b1;
                        e_scnt <= e_scnt + 1'b1;
                    end else begin
                        rd_v1  <= 1'b0;
                    end
                    if (rd_v1) begin
                        div_vin <= 1'b1;
                        div_num <= {e_rd, 16'b0};
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
