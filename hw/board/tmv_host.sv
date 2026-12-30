// tmv_host: Avalon-MM register slave around tmv, for testing the engine on the card over JTAG.
// Runs in the engine clock. Writes are taken in one cycle (and dropped if no byte is enabled:
// a 64-bit PCIe master's 32-bit writes reach here as two beats, one of them empty); reads take a few (waitrequest held)
// so the wide result mux can be pipelined.
//
// Word map (byte address = 4 * word):
//   0x0000 R  ID 0xAA7E0001            0x0001 R  status: bit0 busy
//   0x0002 R  cycles of the last run   0x0003 R  passes (y_valid) of the last run
//   0x0004 R  UNITS                    0x0005 R  DEPTH
//   0x0006 R  ext_status (the board's link state; resynchronised here)
//   0x0010 W  ctrl: bit0 start (pulse), bit1 engine reset (level), bit2 PCIe npor assert (level)
//   0x0011 W  base   0x0012 nwords   0x0013 nrows   0x0014 ka   0x0015 adj   0x0016 cap_row
//   0x0018 W  w_unit 0x0019 w_addr   0x001A s_unit  0x001B s_row  0x001C c_addr
//   0x1000-0x1FFF W  weight stream: even word = w_data[31:0], odd = w_data[39:32] + write, w_addr++
//   0x2000-0x27FF W  scale stream: each word = s_data + write, s_row++
//   0x2800-0x2FFF W  code stream: word & 7 in 0..6 = c_data[32i+:32], 7 = write, c_addr++
//   0x4000-0x4FFF R  per unit u = 9g + k: 0x4000 + 128g + 8k + f,
//                    f: 0 captured acc (sign-extended), 1 captured y[31:0], 2 y[47:32] (s-e),
//                       3 hash[31:0], 4 hash[63:32]
// Capture: the pass whose local row == cap_row. Hash (cleared at start), per unit, each pass:
//   h = rotl64(h, 7) ^ (acc18 << 46) ^ y48   (all as unsigned bit patterns)
`default_nettype none
module tmv_host #(
    parameter int UNITS = 82, DEPTH = 9216, RDEPTH = 512, MAXW = 32,
    parameter int UB = (UNITS > 1) ? $clog2(UNITS) : 1,
    parameter int AW = $clog2(DEPTH), RW = $clog2(RDEPTH), WW = $clog2(MAXW)
) (
    input  wire         clk,
    input  wire         rst,           // from the PLL lock
    input  wire  [17:0] av_address,    // byte address
    input  wire         av_read,
    input  wire         av_write,
    input  wire  [31:0] av_writedata,
    input  wire  [3:0]  av_byteenable,
    output logic        av_waitrequest,
    output logic [31:0] av_readdata,
    output logic        av_readdatavalid,
    output logic        led_busy,
    output logic        pcie_rst,      // ctrl bit 2: soft assert PCIe npor
    input  wire  [31:0] ext_status     // quasi-static, any clock
);
    localparam int GS = 9, G = (UNITS + GS - 1) / GS;

    // ---------------------------------------------------------------- engine
    logic          e_rst, soft_rst, start;
    logic          w_we, s_we, c_we;
    logic [UB-1:0] w_unit, s_unit;
    logic [AW-1:0] w_addr, wptr, base;
    logic [39:0]   w_data;
    logic [31:0]   wlo;
    logic [RW-1:0] s_row, sptr, cap_row;
    logic [18:0]   s_data;
    logic [WW-1:0] c_addr, cptr;
    logic [223:0]  cstage;
    logic [199:0]  c_data;
    logic [WW:0]   nwords;
    logic [RW:0]   nrows;
    logic [31:0]   ka;
    logic [5:0]    adj;
    logic          busy, y_valid;
    logic [RW-1:0] y_row;
    logic [UNITS*18-1:0] y_acc;
    logic [UNITS*48-1:0] y_out;

    always_ff @(posedge clk) e_rst <= rst | soft_rst;

    tmv #(.UNITS(UNITS), .DEPTH(DEPTH), .RDEPTH(RDEPTH), .MAXW(MAXW)) eng (
        .clk, .rst(e_rst), .w_we, .w_unit, .w_addr, .w_data, .s_we, .s_unit, .s_row, .s_data,
        .c_we, .c_addr, .c_data, .start, .base, .sbase('0), .nwords, .nrows, .ka, .adj,
        .busy, .y_valid, .y_row, .y_acc, .y_out);
    assign led_busy = busy;

    // ---------------------------------------------------------------- bus
    typedef enum logic [1:0] {IDLE, RD, ACK} st_t;
    st_t st;
    logic [2:0]  rcnt;
    logic [15:0] wa, ar;
    assign wa = av_address[17:2];
    assign av_waitrequest = !((st == IDLE && av_write && !av_read) || st == ACK);
    wire wr = st == IDLE && av_write && !av_read && |av_byteenable;
    (* preserve *) logic [31:0] xs1, xs2;
    always_ff @(posedge clk) begin xs1 <= ext_status; xs2 <= xs1; end

    logic [31:0] cycles, passes, rdata, regq;
    always_ff @(posedge clk) begin
        start <= 0; w_we <= 0; s_we <= 0; c_we <= 0;
        av_readdatavalid <= 0;
        if (rst) begin
            st <= IDLE; soft_rst <= 0; pcie_rst <= 0;
        end else begin
            case (st)
                IDLE: if (av_read) begin st <= RD; rcnt <= 4; ar <= wa; end
                RD:   begin rcnt <= rcnt - 1'b1; if (rcnt == 0) st <= ACK; end
                ACK:  begin st <= IDLE; av_readdatavalid <= 1; av_readdata <= rdata; end
                default: st <= IDLE;
            endcase
        end
        if (wr) begin
            if (wa[15:12] == 4'h1) begin                         // weights
                if (!wa[0]) wlo <= av_writedata;
                else begin
                    w_we <= 1; w_addr <= wptr; wptr <= wptr + 1'b1;
                    w_data <= {av_writedata[7:0], wlo};
                end
            end else if (wa[15:11] == 5'b00100) begin            // scales
                s_we <= 1; s_row <= sptr; sptr <= sptr + 1'b1; s_data <= av_writedata[18:0];
            end else if (wa[15:11] == 5'b00101) begin            // codes
                if (wa[2:0] != 3'd7) cstage[32*wa[2:0]+:32] <= av_writedata;
                else begin c_we <= 1; c_addr <= cptr; cptr <= cptr + 1'b1; c_data <= cstage[199:0]; end
            end else case (wa)
                16'h0010: begin start <= av_writedata[0]; soft_rst <= av_writedata[1]; pcie_rst <= av_writedata[2]; end
                16'h0011: base    <= av_writedata[AW-1:0];
                16'h0012: nwords  <= av_writedata[WW:0];
                16'h0013: nrows   <= av_writedata[RW:0];
                16'h0014: ka      <= av_writedata;
                16'h0015: adj     <= av_writedata[5:0];
                16'h0016: cap_row <= av_writedata[RW-1:0];
                16'h0018: w_unit  <= av_writedata[UB-1:0];
                16'h0019: wptr    <= av_writedata[AW-1:0];
                16'h001A: s_unit  <= av_writedata[UB-1:0];
                16'h001B: sptr    <= av_writedata[RW-1:0];
                16'h001C: cptr    <= av_writedata[WW-1:0];
                default: ;
            endcase
        end
    end

    // run counters
    always_ff @(posedge clk) begin
        if (start) begin cycles <= 0; passes <= 0; end
        else begin
            if (busy) cycles <= cycles + 1'b1;
            if (y_valid) passes <= passes + 1'b1;
        end
    end

    // ---------------------------------------------------------------- capture + hash
    // y_valid / match / clear reach the units through a shared, a group and a unit stage;
    // the data take three local stages to line up.
    logic e1, h1, c1;
    (* preserve *) logic e2 [G], h2 [G], c2 [G];
    always_ff @(posedge clk) begin
        e1 <= y_valid; h1 <= y_valid && y_row == cap_row; c1 <= start;
        for (int g = 0; g < G; g++) begin e2[g] <= e1; h2[g] <= h1; c2[g] <= c1; end
    end

    logic [129:0] ud [UNITS];                // {hash 64, cap y 48, cap acc 18}
    genvar u;
    generate for (u = 0; u < UNITS; u++) begin : unit
        localparam int GI = u / GS;
        (* preserve *) logic e3, h3, c3;
        logic [65:0] d1, d2, d3;
        logic [17:0] cacc;
        logic [47:0] cy;
        logic [63:0] h;
        always_ff @(posedge clk) begin
            e3 <= e2[GI]; h3 <= h2[GI]; c3 <= c2[GI];
            d1 <= {y_out[48*u+:48], y_acc[18*u+:18]}; d2 <= d1; d3 <= d2;
            if (h3) {cy, cacc} <= d3;
            if (c3) h <= '0;
            else if (e3) h <= {h[56:0], h[63:57]} ^ {d3[17:0], 46'b0} ^ {16'b0, d3[65:18]};
        end
        assign ud[u] = {h, cy, cacc};
    end endgenerate

    // read mux: unit within group, group, field (address held stable through RD)
    logic [129:0] gm [G];
    logic [129:0] sel;
    always_ff @(posedge clk) begin
        for (int g = 0; g < G; g++) begin
            gm[g] <= '0;
            for (int k = 0; k < GS; k++)
                if (g * GS + k < UNITS && ar[6:3] == k) gm[g] <= ud[g * GS + k];
        end
        sel <= (ar[10:7] < G) ? gm[ar[10:7]] : '0;
        case (ar[7:0])
            8'h00: regq <= 32'hAA7E0001;
            8'h01: regq <= {31'b0, busy};
            8'h02: regq <= cycles;
            8'h03: regq <= passes;
            8'h04: regq <= UNITS;
            8'h05: regq <= DEPTH;
            8'h06: regq <= xs2;
            default: regq <= 32'h0;
        endcase
        if (ar[15:12] == 4'h4)
            case (ar[2:0])
                3'd0: rdata <= 32'(signed'(sel[17:0]));
                3'd1: rdata <= sel[49:18];
                3'd2: rdata <= 32'(signed'(sel[65:50]));
                3'd3: rdata <= sel[97:66];
                3'd4: rdata <= sel[129:98];
                default: rdata <= 32'h0;
            endcase
        else if (ar[15:8] == 8'h00) rdata <= regq;
        else rdata <= 32'h0;
    end
endmodule
`default_nettype wire
