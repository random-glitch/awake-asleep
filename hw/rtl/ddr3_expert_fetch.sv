// ddr3_expert_fetch: Pipelined 512-bit Avalon-MM DDR3 expert fetcher + unpacker driving expert_acc.
//
// DDR3 row layout (power-of-2 word stride = 1 << $clog2(1 + WBEATS) 64-byte beats):
//   Beat 0          : header {..., exp_sh[18:13], exp_mant[12:0]}
//   Beats 1..WBEATS : packed weights (D * VAL_BITS bits, LSB-first, 2's complement per lane)
//
// Credit-based beat reservation guarantees beat_fifo NEVER overflows on non-backpressurable
// Avalon-MM readdatavalid while keeping up to FIFO_DEPTH/BURST_BEATS bursts in flight.
`default_nettype none

module ddr3_expert_fetch #(
    parameter int D          = 768,
    parameter int LANES      = 32,
    parameter int VAL_BITS   = 2,            // 2 = ternary, 4 = int4
    parameter int AW_ADDR    = 26,           // 512-bit word address (2^26 * 64B = 4 GiB)
    parameter int SLOT_W     = 20,           // up to 1M slots/layer
    parameter int FIFO_DEPTH = 64,           // beat FIFO depth (power of 2, >= 2*BURST_BEATS)
    parameter int REQ_DEPTH  = 128,          // (slot, gate) FIFO depth (power of 2, >= 112)
    parameter int DW         = $clog2(D)
) (
    input  wire                   clk,
    input  wire                   rst,
    // Round control
    input  wire                   round_start,
    input  wire [AW_ADDR-1:0]     layer_base,   // base 512-bit word address of layer's expert table
    input  wire [7:0]             n_experts,    // experts in this round (e.g. 112)
    output logic                  busy,
    output logic                  done,
    // Input (slot, gate) stream from pkm_router
    input  wire                   req_valid,
    output logic                  req_ready,
    input  wire [SLOT_W-1:0]      req_slot,
    input  wire [31:0]            req_gate,
    // 512-bit Avalon-MM read master -> Stratix V DDR3 EMIF
    output logic                  avmm_read,
    output logic [AW_ADDR-1:0]    avmm_address,
    output logic [3:0]            avmm_burstcount,
    input  wire                   avmm_waitrequest,
    input  wire                   avmm_readdatavalid,
    input  wire [511:0]           avmm_readdata,
    // Output F16 vector (D elements from internal expert_acc)
    output logic                  out_valid,
    output logic [DW-1:0]         out_addr,
    output logic signed [31:0]    out_data
);
    localparam int WBEATS      = (D * VAL_BITS) / 512;
    localparam int BURST_BEATS = 1 + WBEATS;
    localparam int STRIDE_LOG2 = $clog2(BURST_BEATS);
    localparam int SLICE_W     = LANES * VAL_BITS;
    localparam int SUB_BEATS   = 512 / SLICE_W;
    localparam int FW          = $clog2(FIFO_DEPTH);
    localparam int RW          = $clog2(REQ_DEPTH);

    // ---------------------------------------------------------------- Internal expert_acc
    logic               acc_tok_start, acc_finish, acc_busy, acc_done;
    logic               acc_exp_start;
    logic [31:0]        acc_gate;
    logic [12:0]        acc_mant;
    logic [5:0]         acc_sh;
    logic               acc_w_valid, acc_w_ready;
    logic [SLICE_W-1:0] acc_w_data;

    expert_acc #(.D(D), .LANES(LANES), .VAL_BITS(VAL_BITS)) u_acc (
        .clk, .rst,
        .tok_start(acc_tok_start), .finish(acc_finish), .busy(acc_busy), .done(acc_done),
        .exp_start(acc_exp_start), .exp_gate(acc_gate), .exp_mant(acc_mant), .exp_sh(acc_sh),
        .w_valid(acc_w_valid), .w_ready(acc_w_ready), .w_data(acc_w_data),
        .out_valid, .out_addr, .out_data
    );

    // ---------------------------------------------------------------- Request FIFOs (slot & gate)
    logic [RW:0]       sf_wr, sf_rd, gf_wr, gf_rd;
    logic [SLOT_W-1:0] sf_q;
    logic [31:0]       gf_q;
    wire               sf_full  = (sf_wr - sf_rd) == (RW+1)'(REQ_DEPTH);
    wire               gf_full  = (gf_wr - gf_rd) == (RW+1)'(REQ_DEPTH);

    wire req_push = req_valid && req_ready;
    logic sf_pop, gf_pop;

    // Next read pointers for 1-cycle lookahead into sdp_ram (FWFT style via rd_ptr_next)
    wire [RW-1:0] sf_ra = sf_pop ? (sf_rd[RW-1:0] + 1'b1) : sf_rd[RW-1:0];
    wire [RW-1:0] gf_ra = gf_pop ? (gf_rd[RW-1:0] + 1'b1) : gf_rd[RW-1:0];

    (* ramstyle = "MLAB, no_rw_check" *) logic [SLOT_W-1:0] slot_mem [REQ_DEPTH];
    (* ramstyle = "MLAB, no_rw_check" *) logic [31:0]       gate_mem [REQ_DEPTH];
    always_ff @(posedge clk) begin
        if (req_push) begin
            slot_mem[sf_wr[RW-1:0]] <= req_slot;
            gate_mem[gf_wr[RW-1:0]] <= req_gate;
        end
        sf_q <= slot_mem[sf_ra];
        gf_q <= gate_mem[gf_ra];
    end

    // Note: MLAB read has 1-cycle latency from push when empty, so track 1-cycle valid delay
    logic sf_v, gf_v;
    always_ff @(posedge clk) begin
        if (rst) begin
            sf_wr <= '0; sf_rd <= '0; sf_v <= 1'b0;
            gf_wr <= '0; gf_rd <= '0; gf_v <= 1'b0;
        end else begin
            if (req_push) begin
                sf_wr <= sf_wr + 1'b1;
                gf_wr <= gf_wr + 1'b1;
            end
            if (sf_pop) sf_rd <= sf_rd + 1'b1;
            if (gf_pop) gf_rd <= gf_rd + 1'b1;
            // Data in sf_q/gf_q is valid on the next cycle whenever the FIFO isn't empty after pop
            sf_v <= (sf_wr != (sf_pop ? (sf_rd + 1'b1) : sf_rd));
            gf_v <= (gf_wr != (gf_pop ? (gf_rd + 1'b1) : gf_rd));
        end
    end

    // ---------------------------------------------------------------- 512-bit Beat FIFO (M20K)
    logic [FW:0]  bf_wr, bf_rd;
    logic [511:0] bf_q;
    logic         bf_pop;
    wire [FW-1:0] bf_ra = bf_pop ? (bf_rd[FW-1:0] + 1'b1) : bf_rd[FW-1:0];

    sdp_ram #(.W(512), .D(FIFO_DEPTH)) u_beat_fifo (
        .clk,
        .we(avmm_readdatavalid), .wa(bf_wr[FW-1:0]), .wd(avmm_readdata),
        .ra(bf_ra), .rd(bf_q)
    );

    logic bf_v;
    always_ff @(posedge clk) begin
        if (rst) begin
            bf_wr <= '0;
            bf_rd <= '0;
            bf_v  <= 1'b0;
        end else begin
            if (avmm_readdatavalid) bf_wr <= bf_wr + 1'b1;
            if (bf_pop)             bf_rd <= bf_rd + 1'b1;
            bf_v <= (bf_wr != (bf_pop ? (bf_rd + 1'b1) : bf_rd));
        end
    end

    // ---------------------------------------------------------------- Credit-based AVMM Issuer
    logic [AW_ADDR-1:0] layer_base_r;
    logic [7:0]         n_exp_r, exp_done_cnt;
    logic [FW:0]        beats_res;   // beats reserved in beat_fifo (in-flight + buffered)
    logic               round_active;

    wire [FW:0] free_beats = (FW+1)'(FIFO_DEPTH) - beats_res;
    wire        can_issue  = round_active && sf_v && (free_beats >= (FW+1)'(BURST_BEATS));
    wire        avmm_fire  = avmm_read && !avmm_waitrequest;
    wire        issue_new  = (!avmm_read || avmm_fire) && can_issue;
    assign sf_pop = issue_new;

    // Register AVMM command outputs for clean timing to EMIF
    always_ff @(posedge clk) begin
        if (rst) begin
            avmm_read       <= 1'b0;
            avmm_address    <= '0;
            avmm_burstcount <= 4'(BURST_BEATS);
            beats_res       <= '0;
        end else begin
            if (issue_new) begin
                avmm_read       <= 1'b1;
                avmm_address    <= layer_base_r + (AW_ADDR'(sf_q) << STRIDE_LOG2);
                avmm_burstcount <= 4'(BURST_BEATS);
            end else if (avmm_fire) begin
                avmm_read <= 1'b0;
            end

            beats_res <= beats_res + (issue_new ? (FW+1)'(BURST_BEATS) : '0)
                                   - (bf_pop    ? (FW+1)'(1)           : '0);
        end
    end

    // ---------------------------------------------------------------- Consumer FSM -> expert_acc
    typedef enum logic [2:0] {
        C_IDLE,
        C_CLR_WAIT,
        C_HDR_WAIT,
        C_BEAT_LOAD,
        C_SHIFT,
        C_EXP_WAIT,
        C_FINISH_WAIT
    } cst_t;
    cst_t cst;

    logic [511:0]              shift_reg;
    logic [3:0]                beat_cnt;
    logic [$clog2(SUB_BEATS):0] sub_cnt;

    assign busy      = (cst != C_IDLE);
    assign req_ready = round_active && !sf_full && !gf_full;

    // Clean combinational pop signals
    wire beat_need_hdr  = (cst == C_HDR_WAIT) && bf_v && gf_v;
    wire beat_need_data = (cst == C_BEAT_LOAD) && bf_v;
    assign bf_pop = beat_need_hdr || beat_need_data;
    assign gf_pop = beat_need_hdr;

    always_ff @(posedge clk) begin
        acc_tok_start <= 1'b0;
        acc_exp_start <= 1'b0;
        acc_finish    <= 1'b0;
        acc_w_valid   <= 1'b0;
        done          <= 1'b0;

        if (rst) begin
            cst          <= C_IDLE;
            round_active <= 1'b0;
            layer_base_r <= '0;
            n_exp_r      <= '0;
            exp_done_cnt <= '0;
            beat_cnt     <= '0;
            sub_cnt      <= '0;
            shift_reg    <= '0;
            acc_gate     <= '0;
            acc_mant     <= '0;
            acc_sh       <= '0;
            acc_w_data   <= '0;
        end else begin
            case (cst)
                C_IDLE: begin
                    if (round_start) begin
                        layer_base_r  <= layer_base;
                        n_exp_r       <= n_experts;
                        exp_done_cnt  <= '0;
                        round_active  <= 1'b1;
                        acc_tok_start <= 1'b1;
                        cst           <= C_CLR_WAIT;
                    end
                end

                C_CLR_WAIT: begin
                    if (acc_done) begin
                        if (n_exp_r == 8'd0) begin
                            acc_finish <= 1'b1;
                            cst        <= C_FINISH_WAIT;
                        end else begin
                            cst <= C_HDR_WAIT;
                        end
                    end
                end

                C_HDR_WAIT: begin
                    if (beat_need_hdr) begin
                        acc_exp_start <= 1'b1;
                        acc_gate      <= gf_q;
                        acc_mant      <= bf_q[12:0];
                        acc_sh        <= bf_q[18:13];
                        beat_cnt      <= '0;
                        cst           <= C_BEAT_LOAD;
                    end
                end

                C_BEAT_LOAD: begin
                    if (beat_need_data) begin
                        shift_reg <= bf_q;
                        sub_cnt   <= '0;
                        cst       <= C_SHIFT;
                    end
                end

                C_SHIFT: begin
                    // Drive current slice onto expert_acc when ready
                    if (acc_w_valid && !acc_w_ready) begin
                        // Hold valid & data until accepted
                        acc_w_valid <= 1'b1;
                    end else begin
                        if (sub_cnt < ($clog2(SUB_BEATS)+1)'(SUB_BEATS)) begin
                            acc_w_valid <= 1'b1;
                            acc_w_data  <= shift_reg[SLICE_W-1:0];
                            shift_reg   <= shift_reg >> SLICE_W;
                            sub_cnt     <= sub_cnt + 1'b1;
                        end else begin
                            // All slices of this 512-bit beat accepted
                            if (beat_cnt == 4'(WBEATS - 1)) begin
                                cst <= C_EXP_WAIT;
                            end else begin
                                beat_cnt <= beat_cnt + 1'b1;
                                cst      <= C_BEAT_LOAD;
                            end
                        end
                    end
                end

                C_EXP_WAIT: begin
                    if (acc_done) begin
                        if (exp_done_cnt == (n_exp_r - 8'd1)) begin
                            round_active <= 1'b0;
                            acc_finish   <= 1'b1;
                            cst          <= C_FINISH_WAIT;
                        end else begin
                            exp_done_cnt <= exp_done_cnt + 1'b1;
                            cst          <= C_HDR_WAIT;
                        end
                    end
                end

                C_FINISH_WAIT: begin
                    if (acc_done) begin
                        done <= 1'b1;
                        cst  <= C_IDLE;
                    end
                end

                default: cst <= C_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
