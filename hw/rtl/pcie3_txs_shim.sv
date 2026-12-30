// pcie3_txs_shim: presents the old 128-bit Txs-style bursting DMA master port (what aa_host and
// pcie_dma_mover already speak) on top of the 256-bit V-Series AVMM DMA core's Read/Write Data
// Movers, so the Gen3 x8 card image keeps aa_host's datapath byte-for-byte.
//
// afi_clk side (200 MHz):
//   txs_*  : slave for aa_host. Reads: one command of N x 128b beats (N even, 64 B aligned) ->
//            one read descriptor into a 512 B reorder slot; data returns in command order.
//            Writes: a burst of N x 128b beats is buffered in a 512 B slot, then one write
//            descriptor sends it. Descriptors go out in order, so a later footer write always
//            lands after the data it follows (PCIe posted writes keep order).
//   rdm_*  : slave the Read Data Mover writes completions into (via a 256-bit clock-crossing
//            bridge). Completions can arrive out of order: placed by address, counted per slot.
//   wrm_*  : slave the Write Data Mover reads from (via a 256-bit clock-crossing bridge).
// core_clk side (coreclkout, 250 MHz at Gen3 x8): descriptor pushers for rd_ast_rx / wr_ast_rx
// (readyLatency 3). Descriptor: [63:0] src, [127:64] dst, [145:128] dwords, [153:146] id.
`default_nettype none
module pcie3_txs_shim #(
    parameter int PHYS_AW = 40,
    parameter int RS      = 16,   // read reorder slots (512 B each)
    parameter int WS      = 8     // write slots (512 B each)
) (
    input  wire                clk,
    input  wire                rst,
    // ---- Txs-style slave (from aa_host)
    input  wire                txs_read,
    input  wire                txs_write,
    input  wire [PHYS_AW-1:0]  txs_address,
    input  wire [5:0]          txs_burstcount,
    input  wire [127:0]        txs_writedata,
    output logic               txs_waitrequest,
    output logic               txs_readdatavalid,
    output logic [127:0]       txs_readdata,
    // ---- Read Data Mover write port (bridge m0, afi_clk)
    input  wire                rdm_write,
    input  wire [12:0]         rdm_address,
    input  wire [4:0]          rdm_burstcount,
    input  wire [255:0]        rdm_writedata,
    output logic               rdm_waitrequest,
    // ---- Write Data Mover read port (bridge m0, afi_clk)
    input  wire                wrm_read,
    input  wire [12:0]         wrm_address,
    input  wire [4:0]          wrm_burstcount,
    output logic               wrm_waitrequest,
    output wire                wrm_readdatavalid,
    output logic [255:0]       wrm_readdata,
    // ---- Descriptor streams (core_clk)
    input  wire                core_clk,
    input  wire                core_rst_n,
    input  wire                rd_desc_ready,
    output logic               rd_desc_valid,
    output logic [159:0]       rd_desc_data,
    input  wire                wr_desc_ready,
    output logic               wr_desc_valid,
    output logic [159:0]       wr_desc_data,
    // ---- debug (afi_clk)
    output logic [31:0]        dbg
);
    localparam int RSW = $clog2(RS);
    localparam int WSW = $clog2(WS);

    // ================================================================ descriptor FIFOs
    logic         rdq_we, wrq_we, rdq_full, wrq_full;
    logic [159:0] rdq_wd, wrq_wd;
    desc_cdc u_rdq (.wclk(clk), .wrst(rst), .we(rdq_we), .wd(rdq_wd), .full(rdq_full),
                    .rclk(core_clk), .rrst_n(core_rst_n), .ready(rd_desc_ready),
                    .valid(rd_desc_valid), .data(rd_desc_data));
    desc_cdc u_wrq (.wclk(clk), .wrst(rst), .we(wrq_we), .wd(wrq_wd), .full(wrq_full),
                    .rclk(core_clk), .rrst_n(core_rst_n), .ready(wr_desc_ready),
                    .valid(wr_desc_valid), .data(wr_desc_data));

    function automatic logic [159:0] mkdesc(input logic [63:0] src, input logic [63:0] dst,
                                            input logic [17:0] dw, input logic [7:0] id);
        return {6'd0, id, dw, dst, src};
    endfunction

    // ================================================================ read path
    // Reorder buffer: RS slots x 16 lines x 256b. Line address = {slot, line[3:0]}.
    logic [RSW-1:0] r_tail, r_head;
    logic [RSW:0]   r_used;
    logic [4:0]     r_len [RS];    // lines expected (1..16)
    logic [4:0]     r_cnt [RS];    // lines received
    logic [RS-1:0]  r_act;

    wire            rd_cmd_ok = (r_used != (RSW+1)'(RS)) && !rdq_full;

    // Read Data Mover burst writes: address latched on the first beat, then +32 B per beat
    logic [7:0]     rb_line;        // {slot, line} of the next beat in the current burst
    logic [4:0]     rb_rem;
    wire  [7:0]     rb_waddr = (rb_rem == 5'd0) ? rdm_address[12:5] : rb_line;
    assign rdm_waitrequest = 1'b0;

    logic [3:0]     d_line;
    logic           d_sub;          // 0 = low 128b, 1 = high 128b
    wire            d_ready = r_act[r_head] && (r_cnt[r_head] == r_len[r_head]);
    wire  [255:0]   rbuf_q;
    // read address: the line being emitted, or the next one while the high half goes out
    wire  [3:0]     d_ra_line = (d_ready && d_sub) ? (d_line + 4'd1) : d_line;
    sdp_ram #(.W(256), .D(RS*16)) u_rbuf (
        .clk, .we(rdm_write), .wa(rb_waddr[RSW+3:0]),
        .wd(rdm_writedata), .ra({r_head, d_ra_line}), .rd(rbuf_q));
    // Data for the current head line is valid once it has been addressed for one cycle.
    logic           d_primed;

    // ================================================================ write path
    logic [WSW-1:0] w_tail, w_head;
    logic [WSW:0]   w_used;
    logic [4:0]     w_len [WS];     // 256b lines the mover will read for this slot
    logic [5:0]     w_rem;          // 128b beats still to come in the current aa_host burst
    logic [4:0]     w_beat;         // beat index within the burst
    logic [PHYS_AW-1:0] w_dst;
    logic [5:0]     w_bcnt;
    wire  [PHYS_AW-1:0] w_dst_now = (w_rem == 6'd0) ? txs_address    : w_dst;
    wire  [5:0]         w_bc_now  = (w_rem == 6'd0) ? txs_burstcount : w_bcnt;
    wire            w_last    = (w_rem == 6'd0) ? (txs_burstcount == 6'd1) : (w_rem == 6'd1);
    wire            wr_first_ok  = (w_used != (WSW+1)'(WS)) && !wrq_full;
    // two 128b halves so single-beat (footer) writes need no byte enables
    wire  [WSW+3:0] wb_wa = {w_tail, w_beat[4:1]};
    wire            wb_we = txs_write && !txs_waitrequest;
    logic [WSW+3:0] wm_ra;
    wire  [127:0]   wq_lo, wq_hi;
    sdp_ram #(.W(128), .D(WS*16)) u_wlo (.clk, .we(wb_we && !w_beat[0]), .wa(wb_wa),
        .wd(txs_writedata), .ra(wm_ra), .rd(wq_lo));
    sdp_ram #(.W(128), .D(WS*16)) u_whi (.clk, .we(wb_we &&  w_beat[0]), .wa(wb_wa),
        .wd(txs_writedata), .ra(wm_ra), .rd(wq_hi));
    assign wrm_readdata = {wq_hi, wq_lo};
    assign wrm_readdatavalid = wm_v;    // RAM data for the line addressed last cycle

    // Write Data Mover reads: one burst at a time, one line per cycle, 1-cycle RAM latency
    logic [4:0]     wm_rem;
    logic           wm_v;
    logic [4:0]     w_served;       // lines served from the head slot
    assign wrm_waitrequest = (wm_rem != 5'd0);
    wire            wm_issue = (wm_rem != 5'd0);

    // ================================================================ txs handshake
    always_comb begin
        if (w_rem != 6'd0)       txs_waitrequest = 1'b0;           // mid-burst write beats
        else if (txs_write)      txs_waitrequest = !wr_first_ok;
        else if (txs_read)       txs_waitrequest = !rd_cmd_ok;
        else                     txs_waitrequest = 1'b1;
    end
    wire rd_cmd = txs_read && !txs_write && (w_rem == 6'd0) && rd_cmd_ok;


    integer i;
    always_ff @(posedge clk) begin
        rdq_we            <= 1'b0;
        wrq_we            <= 1'b0;
        txs_readdatavalid <= 1'b0;
        if (rst) begin
            r_tail <= '0; r_head <= '0; r_used <= '0; r_act <= '0;
            for (i = 0; i < RS; i++) begin r_len[i] <= '0; r_cnt[i] <= '0; end
            rb_rem <= '0; rb_line <= '0;
            d_line <= '0; d_sub <= 1'b0; d_primed <= 1'b0;
            w_tail <= '0; w_head <= '0; w_used <= '0; w_rem <= '0; w_beat <= '0;
            w_dst <= '0; w_bcnt <= '0; w_served <= '0;
            for (i = 0; i < WS; i++) w_len[i] <= '0;
            wm_rem <= '0; wm_ra <= '0; wm_v <= 1'b0; txs_readdata <= '0;
            dbg <= '0;
        end else begin
            // ---------------- read command -> descriptor
            if (rd_cmd) begin
                r_len[r_tail] <= txs_burstcount[5:1];
                r_cnt[r_tail] <= 5'd0;
                r_act[r_tail] <= 1'b1;
                rdq_we <= 1'b1;
                rdq_wd <= mkdesc(64'(txs_address), 64'({r_tail, 9'd0}),
                                 18'({txs_burstcount, 2'b00}), 8'(r_tail));
                r_tail <= r_tail + 1'b1;
                dbg[15:0] <= dbg[15:0] + 1'b1;
            end
            // ---------------- Read Data Mover beats
            if (rdm_write) begin
                if (rb_rem == 5'd0) rb_rem <= rdm_burstcount - 5'd1;
                else                rb_rem <= rb_rem - 5'd1;
                rb_line <= rb_waddr + 8'd1;
                r_cnt[rb_waddr[RSW+3:4]] <= r_cnt[rb_waddr[RSW+3:4]] + 5'd1;
            end
            // ---------------- in-order drain to aa_host
            if (d_ready) begin
                if (!d_primed) begin
                    d_primed <= 1'b1;                       // RAM now addressed at {head, d_line}
                end else begin
                    txs_readdatavalid <= 1'b1;
                    txs_readdata      <= d_sub ? rbuf_q[255:128] : rbuf_q[127:0];
                    d_sub <= ~d_sub;
                    if (d_sub) begin
                        if ({1'b0, d_line} + 5'd1 == r_len[r_head]) begin
                            d_line   <= 4'd0;
                            d_primed <= 1'b0;
                            r_act[r_head] <= 1'b0;
                            r_head   <= r_head + 1'b1;
                        end else begin
                            d_line <= d_line + 4'd1;
                        end
                    end
                end
            end
            r_used <= r_used + (rd_cmd ? 1'b1 : 1'b0)
                             - ((d_ready && d_primed && d_sub && ({1'b0, d_line} + 5'd1 == r_len[r_head])) ? 1'b1 : 1'b0);

            // ---------------- aa_host write bursts -> slot -> descriptor
            if (wb_we) begin
                if (w_rem == 6'd0) begin
                    w_dst  <= txs_address;
                    w_bcnt <= txs_burstcount;
                    w_rem  <= txs_burstcount - 6'd1;
                    w_beat <= 5'd1;
                end else begin
                    w_rem  <= w_rem - 6'd1;
                    w_beat <= w_beat + 5'd1;
                end
                if (w_last) begin
                    // last beat: queue the descriptor (src = this slot in the wrm window)
                    wrq_we <= 1'b1;
                    wrq_wd <= mkdesc(64'({1'b0, w_tail, 9'd0}), 64'(w_dst_now), 18'({w_bc_now, 2'b00}), 8'(w_tail));
                    w_len[w_tail] <= w_bc_now[5:1] + 5'(w_bc_now[0]);
                    w_tail <= w_tail + 1'b1;
                    w_beat <= 5'd0;
                    w_rem  <= 6'd0;
                    dbg[31:16] <= dbg[31:16] + 1'b1;
                end
            end
            // ---------------- Write Data Mover reads
            wm_v <= 1'b0;
            if (wm_issue) begin
                wm_v   <= 1'b1;
                wm_rem <= wm_rem - 5'd1;
                wm_ra  <= wm_ra + 1'b1;
            end else if (wrm_read) begin
                wm_rem <= wrm_burstcount;
                wm_ra  <= wrm_address[WSW+8:5];
            end
            // served-line count frees slots in order
            if (wm_v) begin
                if (w_served + 5'd1 == w_len[w_head]) begin
                    w_served <= 5'd0;
                    w_head   <= w_head + 1'b1;
                end else begin
                    w_served <= w_served + 5'd1;
                end
            end
            w_used <= w_used + ((wb_we && w_last) ? 1'b1 : 1'b0)
                             - ((wm_v && (w_served + 5'd1 == w_len[w_head])) ? 1'b1 : 1'b0);
        end
    end
endmodule

// ---------------------------------------------------------------- 160-bit descriptor CDC
// afi_clk write side -> core_clk read side. The DMA core's descriptor sinks have readyLatency 3
// (valid at n only if ready at n-3) and write their FIFO on valid alone; we also space pushes
// 4 cycles apart, so at most one descriptor is ever in flight past a ready sample.
module desc_cdc (
    input  wire          wclk,
    input  wire          wrst,
    input  wire          we,
    input  wire  [159:0] wd,
    output logic         full,
    input  wire          rclk,
    input  wire          rrst_n,
    input  wire          ready,
    output logic         valid,
    output logic [159:0] data
);
    wire         empty;
    wire [159:0] q;
    wire         wfull;
    wire [3:0]   wused;
    logic        rdreq;
    dcfifo #(
        .intended_device_family("Stratix V"), .lpm_type("dcfifo"),
        .lpm_width(160), .lpm_numwords(16), .lpm_widthu(4),
        .lpm_showahead("ON"), .overflow_checking("ON"), .underflow_checking("ON"),
        .use_eab("ON"), .write_aclr_synch("ON"), .read_aclr_synch("ON"),
        .rdsync_delaypipe(4), .wrsync_delaypipe(4)
    ) u_fifo (
        .aclr(wrst), .wrclk(wclk), .wrreq(we), .data(wd), .wrfull(wfull), .wrusedw(wused),
        .rdclk(rclk), .rdreq(rdreq), .q(q), .rdempty(empty),
        .rdfull(), .rdusedw(), .wrempty()
    );
    // keep two entries of slack: wrfull/wrusedw lag the write by a cycle
    assign full = wfull || (wused >= 4'd13);

    logic [2:0] rdy_sr;
    logic [2:0] cool;
    // The descriptor sink accepts valid using its readyLatency-3 history.
    // The delayed ready sample is sufficient; including the live ready here
    // adds a core-clock combinational path into the CDC RAM address stall.
    assign rdreq = rdy_sr[1] && !empty && (cool == 3'd0);
    always_ff @(posedge rclk or negedge rrst_n) begin
        if (!rrst_n) begin
            rdy_sr <= '0;
            cool   <= '0;
            valid  <= 1'b0;
            data   <= '0;
        end else begin
            rdy_sr <= {rdy_sr[1:0], ready};
            valid  <= rdreq;
            if (rdreq) begin
                data <= q;
                cool <= 3'd4;
            end else if (cool != 3'd0) begin
                cool <= cool - 3'd1;
            end
        end
    end
endmodule
`default_nettype wire
