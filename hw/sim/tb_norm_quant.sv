`timescale 1ns/1ps
`default_nettype none

module tb;
    `include "cfg.svh"

    logic clk = 0;
    always #2 clk = ~clk;

    logic               rst;
    logic               start, use_norm;
    logic [10:0]        vec_len;
    logic               in_valid, in_ready;
    logic signed [31:0] in_x;
    logic signed [15:0] in_w12;
    logic               c_we;
    logic [5:0]         c_addr;
    logic [199:0]       c_data;
    logic               busy, done;
    logic [31:0]        ka_out;
    logic [6:0]         nwords_out;

    fx_norm_quant #(.MAXN(1024)) dut (
        .clk, .rst,
        .start, .use_norm, .vec_len,
        .in_valid, .in_ready, .in_x, .in_w12,
        .c_we, .c_addr, .c_data,
        .busy, .done, .ka_out, .nwords_out
    );

    logic [31:0]  in_x_mem   [TOT_IN];
    logic [15:0]  in_w_mem   [TOT_IN];
    logic [199:0] exp_w_mem  [TOT_W];
    logic [199:0] got_cram   [64];
    int           got_wcnt;

    always @(posedge clk) begin
        if (c_we) begin
            got_cram[c_addr] <= c_data;
            got_wcnt <= got_wcnt + 1;
        end
    end

    integer fd, rc;
    int c_norm, c_len, c_inoff, c_woff, c_nw, c_ka;
    int errs, tot_cyc;

    initial begin
        // Read inputs.hex
        fd = $fopen("inputs.hex", "r");
        if (fd == 0) $fatal(1, "cannot open inputs.hex");
        for (int i = 0; i < TOT_IN; i++) begin
            rc = $fscanf(fd, "%h %h\n", in_x_mem[i], in_w_mem[i]);
            if (rc != 2) $fatal(1, "short read in inputs.hex at %0d", i);
        end
        $fclose(fd);
        $readmemh("exp_words.hex", exp_w_mem);

        rst      = 1;
        start    = 0;
        use_norm = 0;
        vec_len  = 0;
        in_valid = 0;
        in_x     = 0;
        in_w12   = 0;
        errs     = 0;
        tot_cyc  = 0;
        repeat (4) @(posedge clk);
        rst = 0;
        @(posedge clk);

        fd = $fopen("meta.txt", "r");
        if (fd == 0) $fatal(1, "cannot open meta.txt");

        for (int c = 0; c < NCASES; c++) begin
            int cyc, idx;
            rc = $fscanf(fd, "%d %d %d %d %d %d\n", c_norm, c_len, c_inoff, c_woff, c_nw, c_ka);
            if (rc != 6) $fatal(1, "short read in meta.txt at %0d", c);

            got_wcnt = 0;
            for (int w = 0; w < 64; w++) got_cram[w] = '0;

            start    <= 1'b1;
            use_norm <= c_norm[0];
            vec_len  <= c_len[10:0];
            @(posedge clk);
            start    <= 1'b0;

            cyc = 0;
            idx = 0;
            // Stream inputs with occasional bubbles on odd cases to test in_valid stalling
            while (idx < c_len) begin
                if ((c[0] == 1'b1) && ((cyc % 5) == 2)) begin
                    in_valid <= 1'b0;
                end else begin
                    in_valid <= 1'b1;
                    in_x     <= $signed(in_x_mem[c_inoff + idx]);
                    in_w12   <= $signed(in_w_mem[c_inoff + idx]);
                end
                @(posedge clk);
                cyc++;
                if (in_valid && in_ready) idx++;
            end
            in_valid <= 1'b0;

            while (!done) begin
                @(posedge clk);
                cyc++;
                if (cyc > 20000) $fatal(1, "timeout on case %0d", c);
            end
            @(posedge clk);
            tot_cyc += cyc;

            if (ka_out !== c_ka[31:0]) begin
                $display("FAIL case %0d (norm=%0d len=%0d): ka got %0d exp %0d",
                         c, c_norm, c_len, ka_out, c_ka);
                errs++;
            end
            if (int'(nwords_out) !== c_nw || got_wcnt !== c_nw) begin
                $display("FAIL case %0d: nwords got %0d (writes=%0d) exp %0d",
                         c, nwords_out, got_wcnt, c_nw);
                errs++;
            end
            for (int w = 0; w < c_nw; w++) begin
                if (got_cram[w] !== exp_w_mem[c_woff + w]) begin
                    $display("FAIL case %0d word %0d:\n  got %050x\n  exp %050x",
                             c, w, got_cram[w], exp_w_mem[c_woff + w]);
                    errs++;
                end
            end
        end
        $fclose(fd);

        if (errs != 0) $fatal(1, "FAIL: fx_norm_quant had %0d mismatches", errs);
        $display("PASS: fx_norm_quant (%0d cases, %0d elems, %0d words), 0 mismatches; avg %0d cycles/vec",
                 NCASES, TOT_IN, TOT_W, tot_cyc / NCASES);
        $finish;
    end
endmodule
`default_nettype wire
