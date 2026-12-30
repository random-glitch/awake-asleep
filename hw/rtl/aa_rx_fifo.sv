// PCIe receive FIFO with a registered head and an MLAB-backed tail.
// The interface and count behaviour match altpcie_fifo; q is valid whenever
// fifo_count is nonzero.  Writes at full are legal only with a simultaneous
// read, and reads are legal only when an entry is present (or with a write).
module aa_rx_fifo
#(
   parameter FIFO_DEPTH = 5,
   parameter DATA_WIDTH = 304,
   parameter FIFO_COUNT_WIDTH = clogb2(FIFO_DEPTH)
)
(
    input                         clk,
    input                         rstn,
    input                         srst,
    input                         wrreq,
    input                         rdreq,
    input  [DATA_WIDTH-1:0]       data,
    output reg [DATA_WIDTH-1:0]   q,
    output reg [FIFO_COUNT_WIDTH:0] fifo_count
);

   function integer clogb2;
      input [31:0] depth;
      begin
         depth = depth - 1;
         for (clogb2 = 0; depth > 0; clogb2 = clogb2 + 1)
           depth = depth >> 1;
      end
   endfunction

   localparam integer PTR_W = (FIFO_DEPTH > 1) ? $clog2(FIFO_DEPTH) : 1;

   // q holds the oldest entry.  mem holds the entries behind it in FIFO
   // order; rptr and wptr delimit the valid tail and the next free slot.
   (* ramstyle = "MLAB, no_rw_check" *)
   reg [DATA_WIDTH-1:0] mem [0:FIFO_DEPTH-1];
   reg [PTR_W-1:0] rptr;
   reg [PTR_W-1:0] wptr;

   // A write replaces q only when it is the first entry, or when the sole
   // existing entry is being read in the same cycle.
   wire to_q = wrreq && ((fifo_count == 0) ||
                         ((fifo_count == 1) && rdreq));
   wire write_mem = wrreq && !to_q && !srst;

   // The tail memory has no reset, which keeps it inferable as MLAB.  The
   // count and pointers are the only state needed to invalidate its contents.
   always @(posedge clk) begin
      if (write_mem)
        mem[wptr] <= data;
   end

   always @(posedge clk or negedge rstn) begin
      if (!rstn) begin
         q         <= {DATA_WIDTH{1'b0}};
         rptr      <= {PTR_W{1'b0}};
         wptr      <= {PTR_W{1'b0}};
         fifo_count <= {(FIFO_COUNT_WIDTH+1){1'b0}};
      end else if (srst) begin
         q         <= {DATA_WIDTH{1'b0}};
         rptr      <= {PTR_W{1'b0}};
         wptr      <= {PTR_W{1'b0}};
         fifo_count <= {(FIFO_COUNT_WIDTH+1){1'b0}};
      end else begin
         // Keep the vendor counter's exact update rules, including simultaneous
         // read/write leaving the count unchanged.
         if (rdreq && !wrreq)
           fifo_count <= fifo_count - 1'b1;
         else if (!rdreq && wrreq)
           fifo_count <= fifo_count + 1'b1;

         if (to_q)
           q <= data;
         else if (rdreq && (fifo_count > 1))
           q <= mem[rptr];

         if (rdreq && (fifo_count > 1)) begin
            if (rptr == FIFO_DEPTH-1)
              rptr <= {PTR_W{1'b0}};
            else
              rptr <= rptr + 1'b1;
         end

         if (write_mem) begin
            if (wptr == FIFO_DEPTH-1)
              wptr <= {PTR_W{1'b0}};
            else
              wptr <= wptr + 1'b1;
         end
      end
   end

endmodule
