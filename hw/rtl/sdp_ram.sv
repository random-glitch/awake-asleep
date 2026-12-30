// Simple dual-port RAM, one write and one registered read port: infers M20K in Quartus.
`default_nettype none
module sdp_ram #(parameter int W = 40, D = 9216, AW = $clog2(D)) (
    input  wire          clk,
    input  wire          we,
    input  wire [AW-1:0] wa,
    input  wire [W-1:0]  wd,
    input  wire [AW-1:0] ra,
    output logic [W-1:0] rd
);
    // max_depth 512: M20K as 512 x 40, so 9216 x 40 is 18 blocks (Quartus otherwise picks deep,
    // narrow slices and rounds the depth up: 40 blocks).
    (* ramstyle = "M20K, no_rw_check", max_depth = 512 *) logic [W-1:0] mem [D];
    always_ff @(posedge clk) begin
        if (we) mem[wa] <= wd;
        rd <= mem[ra];
    end
endmodule
`default_nettype wire
