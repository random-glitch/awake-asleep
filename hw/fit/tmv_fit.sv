// Fit/timing wrapper: tmv at full design-A size behind a serial port, so nothing is optimised
// away but no real I/O is needed. 82 units x 9,216 words = 30.2 Mbit of trits (design A's
// mixer, router query and sub-keys).
`default_nettype none
module tmv_fit #(parameter int U = 82) (
    input  wire clk, rst, sdi, ld,
    output logic sdo
);
    localparam int DEPTH = 9216, RDEPTH = 512, MAXW = 32;
    localparam int UB = 7, AW = 14, RW = 9, WW = 5;
    localparam int N = 1 + UB + AW + 40 + 1 + UB + RW + 19 + 1 + WW + 200 + 1 + AW + (WW+1) + (RW+1) + 32 + 6;
    logic [N-1:0] sh, c;
    always_ff @(posedge clk) begin
        sh <= {sh[N-2:0], sdi};
        c  <= ld ? sh : {c[N-1:3], 3'b0};          // strobes last one cycle
    end
    logic busy, y_valid;
    logic [RW-1:0] y_row;
    logic [U*18-1:0] y_acc;
    logic [U*48-1:0] y_out;
    tmv #(.UNITS(U), .DEPTH(DEPTH), .RDEPTH(RDEPTH), .MAXW(MAXW)) dut (
        .clk, .rst,
        .w_we(c[0]), .s_we(c[1]), .start(c[2]), .c_we(c[3]),
        .w_unit(c[4+:UB]), .w_addr(c[11+:AW]), .w_data(c[25+:40]),
        .s_unit(c[65+:UB]), .s_row(c[72+:RW]), .s_data(c[81+:19]),
        .c_addr(c[100+:WW]), .c_data(c[105+:200]),
        .base(c[305+:AW]), .sbase('0), .nwords(c[319+:WW+1]), .nrows(c[325+:RW+1]),
        .ka(c[335+:32]), .adj(c[367+:6]),
        .busy, .y_valid, .y_row, .y_acc, .y_out);
    // fold every unit's outputs locally (no enable: a broadcast y_valid would add its own long
    // nets); the strobe and row go in one extra bit
    logic [U-1:0] fold, osh;
    logic         fv;
    always_ff @(posedge clk) begin
        for (int u = 0; u < U; u++) fold[u] <= fold[u] ^ (^{y_acc[18*u+:18], y_out[48*u+:48]});
        fv <= fv ^ (y_valid & ^y_row);
        osh <= ld ? fold : {osh[U-2:0], busy ^ fv};
        sdo <= osh[U-1];
    end
endmodule
`default_nettype wire
