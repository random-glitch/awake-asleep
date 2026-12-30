// pcie_dma_mover: 128-bit PCIe Bus-Master DMA engine (in DDR3 afi_clk = 200 MHz domain).
//
// Supports two autonomous modes over the Stratix V PCIe Hard IP Txs slave (via txs_xbr):
//   1) Bulk Host RAM -> DDR3 write (`go_h2d`):
//      Streams `n_beats_in` x 512-bit (64 B) beats from Host RAM (`txs_addr_in`) straight
//      into on-card DDR3 (`ddr_addr_in++`), using 512 B (32 x 128b) aligned PCIe read bursts
//      and a 32-deep x 512-bit credit-gated FIFO (overflow-proof against DDR3 refreshes).
//   2) Autonomous DMA Token Cycle (`go_tok`):
//      a) Reads D x 32-bit `x_in` from Host RAM (`xin_addr_in`, 512 B aligned) -> `x_ram`
//      b) Pulses `dma_tok_start` and waits for `eng_done`
//      c) Writes D x 32-bit `x_out` from `x_ram` -> Host RAM (`xout_addr_in`, 128 B aligned)
//         in 128 B (8 x 128b = PCIe MPS) zero-bubble posted write bursts
//      d) Writes a 16-byte completion footer `{cold_rd_cnt, ddr_rd_cnt, cycles, dma_seq}`
//         to `xout_addr_in + 4*D` so the host polls local RAM with zero PCIe MMIO reads!
//   3) Bulk DDR3 -> Host RAM read (`go_d2h`):
//      Reads `n_beats_in` x 512-bit (64 B) beats from on-card DDR3 (`ddr_addr_in++`) and
//      writes them to Host RAM (`txs_addr_in++`) using 128 B (8 x 128b) aligned PCIe bursts
//      (or 64 B for unaligned/tail beats), reusing `obuf[0:7]` with zero extra RAM blocks.
`default_nettype none

module pcie_dma_mover #(
    parameter int D       = 512,
    parameter int AW_ADDR = 26,
    parameter int TXS_AW  = 36,
    parameter int DW      = $clog2(D)
) (
    input  wire                clk,
    input  wire                rst,
    // Control from aa_host
    input  wire                go_h2d,
    input  wire                go_d2h,
    input  wire                go_tok,
    input  wire [TXS_AW-1:0]   txs_addr_in,
    input  wire [AW_ADDR-1:0]  ddr_addr_in,
    input  wire [23:0]         n_beats_in,     // 512-bit beats for go_h2d
    input  wire [TXS_AW-1:0]   xin_addr_in,
    input  wire [TXS_AW-1:0]   xout_addr_in,
    input  wire                eng_busy,
    input  wire                eng_done,
    input  wire [31:0]         cycles_in,
    input  wire [31:0]         ddr_rd_cnt_in,
    input  wire [31:0]         cold_rd_cnt_in,
    output logic               busy,
    output logic [31:0]        dma_seq,
    output logic               dma_tok_start,
    output logic               ddr_ptr_inc,
    // x_ram interface (muxed by aa_host when busy && !eng_busy)
    output logic               x_in_we,
    output logic [DW-1:0]      x_in_addr,
    output logic signed [31:0] x_in_data,
    output logic [DW-1:0]      x_rd_addr,
    input  wire  signed [31:0] x_rd_data,
    // 512-bit DDR3 master (muxed by aa_host when busy && !eng_busy)
    output logic               ddr_read,
    output logic               ddr_write,
    output logic [AW_ADDR-1:0] ddr_address,
    output logic [511:0]       ddr_writedata,
    input  wire                ddr_waitrequest,
    input  wire                ddr_readdatavalid,
    input  wire [511:0]        ddr_readdata,
    // 128-bit PCIe Txs Avalon-MM master (muxed by aa_host when !eng_busy)
    output logic               dma_read,
    output logic               dma_write,
    output logic [TXS_AW-1:0]  dma_address,
    output logic [5:0]         dma_burstcount,
    output logic [127:0]       dma_writedata,
    output logic [15:0]        dma_byteenable,
    input  wire                dma_waitrequest,
    input  wire                dma_readdatavalid,
    input  wire [127:0]        dma_readdata
);
    localparam int X_BEATS512  = D / 16;   // 512 / 16 = 32 x 512-bit beats = 2048 B
    localparam int X_WR_BURSTS = D / 32;   // 512 / 32 = 16 x 128-byte bursts

    typedef enum logic [3:0] {
        S_IDLE,
        S_H2D,
        S_TOK_XIN,
        S_TOK_WAIT,
        S_XOUT_LOAD,
        S_XOUT_SEND,
        S_DONE_SEND,
        S_D2H_RD,
        S_D2H_SEND
    } st_t;
    st_t st;

    assign busy           = (st != S_IDLE);
    assign dma_byteenable = 16'hFFFF;

    // ---------------------------------------------------------------- 32 x 512-bit Credit FIFO
    logic [5:0]   f_wr, f_rd, f_res;
    logic         f_v, f_we_r;
    logic [511:0] f_q, f_wd_r;
    logic [383:0] pack_reg;
    logic [1:0]   pack_sub;

    wire          rd_stream_en = (st == S_H2D) || (st == S_TOK_XIN);

    logic         f_pop;
    wire [4:0]    f_ra         = f_pop ? (f_rd[4:0] + 5'd1) : f_rd[4:0];

    sdp_ram #(.W(512), .D(32)) u_fifo (
        .clk,
        .we(f_we_r), .wa(f_wr[4:0]), .wd(f_wd_r),
        .ra(f_ra), .rd(f_q)
    );

    // ---------------------------------------------------------------- Read Issuer (512B or 64B bursts)
    logic [TXS_AW-1:0]  rd_txs_addr;
    logic [23:0]        rd_rem512;
    wire [5:0]          free512   = 6'd32 - f_res;
    wire                use_big   = (rd_txs_addr[8:0] == 9'd0) && (rd_rem512 >= 24'd8);
    wire [5:0]          b512_next = use_big ? 6'd8 : 6'd1;
    wire                can_issue = rd_stream_en && (rd_rem512 != 24'd0) && (free512 >= b512_next);
    wire                rd_fire   = dma_read && !dma_waitrequest;
    wire                rd_issue  = (!dma_read || rd_fire) && can_issue;

    // ---------------------------------------------------------------- Consumer: H2D (DDR3) & TOK_XIN (x_ram)
    logic [AW_ADDR-1:0] cur_ddr;
    logic [23:0]        ddr_rem;

    logic [511:0]       xin_sr;
    logic [4:0]         xin_sub;       // 0 = need beat, 1..16 = emitting 32b words
    logic [DW:0]        xin_cnt;       // 0..D

    wire h2d_pop = (st == S_H2D)     && f_v && (ddr_rem != 24'd0) && (!ddr_write || !ddr_waitrequest);
    wire xin_pop = (st == S_TOK_XIN) && f_v && (xin_sub == 5'd0)  && (xin_cnt < (DW+1)'(D));
    assign f_pop = h2d_pop || xin_pop;

    assign ddr_ptr_inc = ddr_write && !ddr_waitrequest;

    // ---------------------------------------------------------------- XOUT / D2H shift buffer (8 x 128b)
    logic [127:0]               obuf [0:7];
    logic [DW-1:0]              xout_idx;
    (* maxfan = 16 *) logic [5:0] load_cnt;      // 0..32 (1-cycle sdp_ram read latency)
    logic [3:0]                 ob_i;            // 1..8 (counter only, never muxes dma_writedata)
    logic [7:0]                 xout_brem;       // remaining 128B bursts
    logic [TXS_AW-1:0]          xout_cur;
    logic [TXS_AW-1:0]          xout_base_r;

    // ---------------------------------------------------------------- D2H control (reuses obuf[0:7])
    logic [TXS_AW-1:0]  d2h_txs_cur;
    logic [23:0]        d2h_rem;
    logic [1:0]         d2h_want, d2h_got;
    logic               d2h_wait;
    logic [3:0]         d2h_bcnt;

    assign x_rd_addr = xout_idx;

    // Track burst write acceptance
    wire wr_fire = dma_write && !dma_waitrequest;

    always_ff @(posedge clk) begin
        dma_tok_start <= 1'b0;
        x_in_we       <= 1'b0;

        if (rst) begin
            st             <= S_IDLE;
            dma_seq        <= 32'd0;
            dma_read       <= 1'b0;
            dma_write      <= 1'b0;
            dma_address    <= '0;
            dma_burstcount <= 6'd1;
            dma_writedata  <= 128'd0;
            ddr_read       <= 1'b0;
            ddr_write      <= 1'b0;
            ddr_address    <= '0;
            ddr_writedata  <= 512'd0;
            d2h_txs_cur    <= '0;
            d2h_rem        <= 24'd0;
            d2h_want       <= 2'd0;
            d2h_got        <= 2'd0;
            d2h_wait       <= 1'b0;
            d2h_bcnt       <= 4'd0;
            f_wr           <= 6'd0;
            f_rd           <= 6'd0;
            f_res          <= 6'd0;
            f_v            <= 1'b0;
            f_we_r         <= 1'b0;
            f_wd_r         <= 512'd0;
            pack_reg       <= 384'd0;
            pack_sub       <= 2'd0;
            rd_txs_addr    <= '0;
            rd_rem512      <= 24'd0;
            cur_ddr        <= '0;
            ddr_rem        <= 24'd0;
            xin_sr         <= 512'd0;
            xin_sub        <= 5'd0;
            xin_cnt        <= '0;
            x_in_addr      <= '0;
            x_in_data      <= 32'sd0;
            xout_idx       <= '0;
            load_cnt       <= 6'd0;
            ob_i           <= 4'd0;
            xout_brem      <= 8'd0;
            xout_cur       <= '0;
            xout_base_r    <= '0;
        end else begin
            // ---- Incoming 128b PCIe read beats -> registered 512b FIFO write (breaks HIP -> M20K path)
            f_we_r <= 1'b0;
            if (f_we_r) f_wr <= f_wr + 6'd1;
            if (rd_stream_en && dma_readdatavalid) begin
                case (pack_sub)
                    2'd0: pack_reg[127:0]   <= dma_readdata;
                    2'd1: pack_reg[255:128] <= dma_readdata;
                    2'd2: pack_reg[383:256] <= dma_readdata;
                    2'd3: begin
                        f_wd_r <= {dma_readdata, pack_reg};
                        f_we_r <= 1'b1;
                    end
                endcase
                pack_sub <= pack_sub + 2'd1;
            end

            // ---- FIFO read pointer, valid flag & credit tracker (active during read streams)
            if (rd_stream_en) begin
                if (f_pop) f_rd <= f_rd + 6'd1;
                f_v   <= (f_wr != (f_pop ? (f_rd + 6'd1) : f_rd));
                f_res <= f_res + (rd_issue ? b512_next : 6'd0)
                               - (f_pop    ? 6'd1      : 6'd0);
            end

            // ---- PCIe Read Issuer
            if (rd_stream_en) begin
                if (rd_issue) begin
                    dma_read       <= 1'b1;
                    dma_address    <= rd_txs_addr;
                    dma_burstcount <= {b512_next[3:0], 2'b00}; // 32 (512B) or 4 (64B)
                    rd_txs_addr    <= rd_txs_addr + {{(TXS_AW-12){1'b0}}, b512_next, 6'b0};
                    rd_rem512      <= rd_rem512 - {18'd0, b512_next};
                end else if (rd_fire) begin
                    dma_read <= 1'b0;
                end
            end

            // ---- Main FSM
            case (st)
                S_IDLE: begin
                    dma_read  <= 1'b0;
                    dma_write <= 1'b0;
                    ddr_read  <= 1'b0;
                    ddr_write <= 1'b0;
                    d2h_wait  <= 1'b0;
                    if (go_h2d && !eng_busy) begin
                        if (n_beats_in == 24'd0) begin
                            dma_seq <= dma_seq + 32'd1;
                        end else begin
                            f_wr        <= 6'd0;
                            f_rd        <= 6'd0;
                            f_res       <= 6'd0;
                            f_v         <= 1'b0;
                            f_we_r      <= 1'b0;
                            pack_sub    <= 2'd0;
                            rd_txs_addr <= {txs_addr_in[TXS_AW-1:6], 6'b0};
                            rd_rem512   <= n_beats_in;
                            cur_ddr     <= ddr_addr_in;
                            ddr_rem     <= n_beats_in;
                            st          <= S_H2D;
                        end
                    end else if (go_d2h && !eng_busy) begin
                        if (n_beats_in == 24'd0) begin
                            dma_seq <= dma_seq + 32'd1;
                        end else begin
                            d2h_txs_cur <= {txs_addr_in[TXS_AW-1:6], 6'b0};
                            cur_ddr     <= ddr_addr_in;
                            d2h_rem     <= n_beats_in;
                            d2h_got     <= 2'd0;
                            d2h_want    <= (n_beats_in >= 24'd2 && !txs_addr_in[6]) ? 2'd2 : 2'd1;
                            ddr_read    <= 1'b1;
                            ddr_address <= ddr_addr_in;
                            d2h_wait    <= 1'b0;
                            st          <= S_D2H_RD;
                        end
                    end else if (go_tok && !eng_busy) begin
                        f_wr        <= 6'd0;
                        f_rd        <= 6'd0;
                        f_res       <= 6'd0;
                        f_v         <= 1'b0;
                        f_we_r      <= 1'b0;
                        pack_sub    <= 2'd0;
                        rd_txs_addr <= {xin_addr_in[TXS_AW-1:6], 6'b0};
                        rd_rem512   <= 24'(X_BEATS512);
                        xin_sub     <= 5'd0;
                        xin_cnt     <= '0;
                        xout_base_r <= {xout_addr_in[TXS_AW-1:7], 7'b0};
                        st          <= S_TOK_XIN;
                    end
                end

                S_H2D: begin
                    if (h2d_pop) begin
                        ddr_write     <= 1'b1;
                        ddr_address   <= cur_ddr;
                        ddr_writedata <= f_q;
                        cur_ddr       <= cur_ddr + 1'b1;
                        ddr_rem       <= ddr_rem - 24'd1;
                    end else if (ddr_write && !ddr_waitrequest) begin
                        ddr_write <= 1'b0;
                    end

                    // Finish once last DDR3 beat is accepted and no PCIe read is pending
                    if (ddr_rem == 24'd0 && (!ddr_write || !ddr_waitrequest) && !dma_read) begin
                        ddr_write <= 1'b0;
                        dma_seq   <= dma_seq + 32'd1;
                        st        <= S_IDLE;
                    end
                end

                S_TOK_XIN: begin
                    if (xin_pop) begin
                        xin_sr  <= f_q;
                        xin_sub <= 5'd16;
                    end else if (xin_sub != 5'd0) begin
                        x_in_we   <= 1'b1;
                        x_in_addr <= xin_cnt[DW-1:0];
                        x_in_data <= $signed(xin_sr[31:0]);
                        xin_sr    <= {32'd0, xin_sr[511:32]};
                        xin_cnt   <= xin_cnt + 1'b1;
                        xin_sub   <= xin_sub - 5'd1;
                    end else if (xin_cnt == (DW+1)'(D) && !dma_read) begin
                        dma_tok_start <= 1'b1;
                        st            <= S_TOK_WAIT;
                    end
                end

                S_TOK_WAIT: begin
                    if (eng_done) begin
                        xout_idx  <= '0;
                        load_cnt  <= 6'd0;
                        xout_brem <= 8'(X_WR_BURSTS);
                        xout_cur  <= xout_base_r;
                        st        <= S_XOUT_LOAD;
                    end
                end

                S_XOUT_LOAD: begin
                    // Cycle 0: issue x_rd_addr[0]; cycles 1..32: capture x_rd_data[0..31]
                    if (load_cnt != 6'd0) begin
                        logic [4:0] cap_i;
                        cap_i = load_cnt[4:0] - 5'd1;
                        obuf[cap_i[4:2]][cap_i[1:0]*32 +: 32] <= x_rd_data;
                    end
                    if (load_cnt < 6'd32) begin
                        xout_idx <= xout_idx + 1'b1;
                        load_cnt <= load_cnt + 6'd1;
                    end else begin
                        // All 32 words (8 x 128b beats) are now in obuf[0..7]; launch shift burst!
                        dma_write      <= 1'b1;
                        dma_address    <= xout_cur;
                        dma_burstcount <= 6'd8;
                        dma_writedata  <= obuf[0];
                        for (int k = 0; k < 6; k++) obuf[k] <= obuf[k + 1];
                        obuf[6]        <= {x_rd_data, obuf[7][95:0]};
                        ob_i           <= 4'd1;
                        st             <= S_XOUT_SEND;
                    end
                end

                S_XOUT_SEND: begin
                    if (wr_fire) begin
                        if (ob_i == 4'd8) begin
                            xout_cur <= xout_cur + TXS_AW'(128);
                            if (xout_brem == 8'd1) begin
                                // Send 16-byte completion footer right after x_out!
                                dma_write      <= 1'b1;
                                dma_address    <= xout_cur + TXS_AW'(128);
                                dma_burstcount <= 6'd1;
                                dma_writedata  <= {cold_rd_cnt_in, ddr_rd_cnt_in, cycles_in, dma_seq + 32'd1};
                                st             <= S_DONE_SEND;
                            end else begin
                                dma_write <= 1'b0;
                                xout_brem <= xout_brem - 8'd1;
                                load_cnt  <= 6'd0;
                                st        <= S_XOUT_LOAD;
                            end
                        end else begin
                            dma_writedata <= obuf[0];
                            for (int k = 0; k < 7; k++) obuf[k] <= obuf[k + 1];
                            ob_i          <= ob_i + 4'd1;
                        end
                    end
                end

                S_DONE_SEND: begin
                    if (wr_fire) begin
                        dma_write <= 1'b0;
                        dma_seq   <= dma_seq + 32'd1;
                        st        <= S_IDLE;
                    end
                end

                S_D2H_RD: begin
                    if (ddr_read && !ddr_waitrequest) begin
                        ddr_read <= 1'b0;
                        cur_ddr  <= cur_ddr + 1'b1;
                        d2h_rem  <= d2h_rem - 24'd1;
                        d2h_wait <= 1'b1;
                    end else if (d2h_wait && ddr_readdatavalid) begin
                        d2h_wait <= 1'b0;
                        if (d2h_got == 2'd0) begin
                            obuf[0] <= ddr_readdata[127:0];
                            obuf[1] <= ddr_readdata[255:128];
                            obuf[2] <= ddr_readdata[383:256];
                            obuf[3] <= ddr_readdata[511:384];
                        end else begin
                            obuf[4] <= ddr_readdata[127:0];
                            obuf[5] <= ddr_readdata[255:128];
                            obuf[6] <= ddr_readdata[383:256];
                            obuf[7] <= ddr_readdata[511:384];
                        end
                        if (d2h_got + 2'd1 == d2h_want) begin
                            dma_write      <= 1'b1;
                            dma_address    <= d2h_txs_cur;
                            dma_burstcount <= (d2h_want == 2'd2) ? 6'd8 : 6'd4;
                            if (d2h_got == 2'd0) begin
                                dma_writedata <= ddr_readdata[127:0];
                                obuf[0]       <= ddr_readdata[255:128];
                                obuf[1]       <= ddr_readdata[383:256];
                                obuf[2]       <= ddr_readdata[511:384];
                            end else begin
                                dma_writedata <= obuf[0];
                                obuf[0]       <= obuf[1];
                                obuf[1]       <= obuf[2];
                                obuf[2]       <= obuf[3];
                                obuf[3]       <= ddr_readdata[127:0];
                                obuf[4]       <= ddr_readdata[255:128];
                                obuf[5]       <= ddr_readdata[383:256];
                                obuf[6]       <= ddr_readdata[511:384];
                            end
                            d2h_bcnt       <= (d2h_want == 2'd2) ? 4'd8 : 4'd4;
                            ob_i           <= 4'd1;
                            st             <= S_D2H_SEND;
                        end else begin
                            d2h_got     <= d2h_got + 2'd1;
                            ddr_read    <= 1'b1;
                            ddr_address <= cur_ddr;
                        end
                    end
                end

                S_D2H_SEND: begin
                    if (wr_fire) begin
                        if (ob_i == d2h_bcnt) begin
                            logic [TXS_AW-1:0] next_txs;
                            next_txs = d2h_txs_cur + ((d2h_bcnt == 4'd8) ? TXS_AW'(128) : TXS_AW'(64));
                            dma_write   <= 1'b0;
                            d2h_txs_cur <= next_txs;
                            if (d2h_rem == 24'd0) begin
                                dma_seq <= dma_seq + 32'd1;
                                st      <= S_IDLE;
                            end else begin
                                d2h_got     <= 2'd0;
                                d2h_want    <= (d2h_rem >= 24'd2 && !next_txs[6]) ? 2'd2 : 2'd1;
                                ddr_read    <= 1'b1;
                                ddr_address <= cur_ddr;
                                d2h_wait    <= 1'b0;
                                st          <= S_D2H_RD;
                            end
                        end else begin
                            dma_writedata <= obuf[0];
                            for (int k = 0; k < 7; k++) obuf[k] <= obuf[k + 1];
                            ob_i          <= ob_i + 4'd1;
                        end
                    end
                end

                default: st <= S_IDLE;
            endcase
        end
    end
endmodule
`default_nettype wire
