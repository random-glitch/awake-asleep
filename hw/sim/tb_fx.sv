// Testbench for hw/rtl/fx_ops.sv against golden vectors from hw/sim/gen_fx.py (aa/intref.py).
// iverilog -g2012 -I hw/rtl -o tb_fx hw/sim/tb_fx.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
`timescale 1ns/1ps
`default_nettype none
module tb;
    logic clk = 0, rst = 1;
    always #2 clk = ~clk;

    // 1. fx_isqrt
    logic        sq_start = 0, sq_busy, sq_done;
    logic [63:0] sq_rad = 0;
    logic [31:0] sq_root;
    fx_isqrt #(.W(64)) u_isqrt (
        .clk, .rst, .start(sq_start), .rad(sq_rad), .busy(sq_busy), .done(sq_done), .root(sq_root)
    );

    // 2. fx_rdiv
    logic               rd_start = 0, rd_busy, rd_done;
    logic signed [63:0] rd_num = 0, rd_quot;
    logic        [47:0] rd_den = 1;
    fx_rdiv #(.NW(64), .DW(48)) u_rdiv (
        .clk, .rst, .start(rd_start), .num(rd_num), .den(rd_den),
        .busy(rd_busy), .done(rd_done), .quot(rd_quot)
    );

    // 3. fx_rdiv_vec
    logic               rv_prep = 0, rv_pbusy, rv_pdone, rv_vin = 0, rv_vout;
    logic        [47:0] rv_den = 1;
    logic signed [63:0] rv_num = 0, rv_quot;
    fx_rdiv_vec #(.NW(64), .DW(48)) u_rdiv_vec (
        .clk, .rst, .prep_start(rv_prep), .den(rv_den), .prep_busy(rv_pbusy), .prep_done(rv_pdone),
        .valid_in(rv_vin), .num(rv_num), .valid_out(rv_vout), .quot(rv_quot)
    );

    // 4a. fx_lut (FRAC=16, TW=26, XW=32)
    logic               l16_we = 0, l16_vin = 0, l16_vout;
    logic        [11:0] l16_wa = 0;
    logic signed [25:0] l16_wd = 0;
    logic signed [31:0] l16_x = 0, l16_y;
    logic        [1:0]  l16_mode = 0;
    fx_lut #(.FRAC(16), .TW(26), .XW(32)) u_lut16 (
        .clk, .rst, .we(l16_we), .wbank(1'b0), .waddr(l16_wa), .wdata(l16_wd),
        .valid_in(l16_vin), .rbank(1'b0), .x(l16_x), .mode(l16_mode), .valid_out(l16_vout), .y(l16_y)
    );

    // 4b. fx_lut (FRAC=20, TW=26, XW=32)
    logic               l20_we = 0, l20_vin = 0, l20_vout;
    logic        [11:0] l20_wa = 0;
    logic signed [25:0] l20_wd = 0;
    logic signed [31:0] l20_x = 0, l20_y;
    logic        [1:0]  l20_mode = 1;
    fx_lut #(.FRAC(20), .TW(26), .XW(32)) u_lut20 (
        .clk, .rst, .we(l20_we), .wbank(1'b0), .waddr(l20_wa), .wdata(l20_wd),
        .valid_in(l20_vin), .rbank(1'b0), .x(l20_x), .mode(l20_mode), .valid_out(l20_vout), .y(l20_y)
    );

    int errs = 0;
    int n_sq = 0, n_rd = 0, n_rv = 0, n_l16 = 0, n_l20 = 0;

    // Queues for streaming checkers
    logic signed [63:0] rv_exp_q [100];
    int rv_wr, rv_rd;
    always @(posedge clk) if (!rst && rv_vout) begin
        if (rv_quot !== rv_exp_q[rv_rd]) begin
            $display("FAIL fx_rdiv_vec[%0d]: got %0d exp %0d", rv_rd, rv_quot, rv_exp_q[rv_rd]);
            errs++;
        end
        rv_rd <= rv_rd + 1;
        n_rv  <= n_rv + 1;
    end

    logic signed [31:0] l16_exp_q [500];
    int l16_rd;
    always @(posedge clk) if (!rst && l16_vout) begin
        if (l16_y !== l16_exp_q[l16_rd]) begin
            $display("FAIL fx_lut16[%0d] mode %0d: got %0d exp %0d", l16_rd, l16_mode, l16_y, l16_exp_q[l16_rd]);
            errs++;
        end
        l16_rd <= l16_rd + 1;
        n_l16  <= n_l16 + 1;
    end

    logic signed [31:0] l20_exp_q [500];
    int l20_rd;
    always @(posedge clk) if (!rst && l20_vout) begin
        if (l20_y !== l20_exp_q[l20_rd]) begin
            $display("FAIL fx_lut20[%0d]: got %0d exp %0d", l20_rd, l20_y, l20_exp_q[l20_rd]);
            errs++;
        end
        l20_rd <= l20_rd + 1;
        n_l20  <= n_l20 + 1;
    end

    task automatic load_lut16(input string path);
        int fd, i;
        logic [25:0] v;
        fd = $fopen(path, "r");
        if (!fd) $fatal(1, "cannot open %s", path);
        for (i = 0; i < 2049; i++) begin
            if ($fscanf(fd, "%h", v) != 1) $fatal(1, "short table %s", path);
            @(posedge clk); l16_we <= 1; l16_wa <= i[11:0]; l16_wd <= $signed(v);
        end
        @(posedge clk); l16_we <= 0;
        $fclose(fd);
    endtask

    task automatic run_lut16_file(input string tpath, input string vpath, input logic [1:0] m);
        int fd, i;
        logic [31:0] vx, vy;
        load_lut16(tpath);
        fd = $fopen(vpath, "r");
        if (!fd) $fatal(1, "cannot open %s", vpath);
        l16_rd = 0;
        l16_mode <= m;
        for (i = 0; i < 500; i++) begin
            if ($fscanf(fd, "%h %h", vx, vy) != 2) $fatal(1, "short vec %s", vpath);
            l16_exp_q[i] = $signed(vy);
            @(posedge clk); l16_vin <= 1; l16_x <= $signed(vx);
        end
        @(posedge clk); l16_vin <= 0;
        $fclose(fd);
        repeat (10) @(posedge clk);
        if (l16_rd != 500) begin $display("FAIL fx_lut16 count %0d != 500", l16_rd); errs++; end
    endtask

    initial begin
        repeat (4) @(posedge clk);
        rst <= 0;
        @(posedge clk);

        // ---- 1. fx_isqrt
        begin
            int fd; logic [63:0] r; logic [31:0] er;
            fd = $fopen("isqrt.hex", "r");
            if (!fd) $fatal(1, "cannot open isqrt.hex");
            while ($fscanf(fd, "%h %h", r, er) == 2) begin
                @(posedge clk); sq_start <= 1; sq_rad <= r;
                @(posedge clk); sq_start <= 0;
                do @(posedge clk); while (!sq_done);
                if (sq_root !== er) begin
                    $display("FAIL fx_isqrt(%0h): got %0h exp %0h", r, sq_root, er);
                    errs++;
                end
                n_sq++;
            end
            $fclose(fd);
        end

        // ---- 2. fx_rdiv
        begin
            int fd; logic [63:0] vn, vq; logic [47:0] vd;
            fd = $fopen("rdiv.hex", "r");
            if (!fd) $fatal(1, "cannot open rdiv.hex");
            while ($fscanf(fd, "%h %h %h", vn, vd, vq) == 3) begin
                @(posedge clk); rd_start <= 1; rd_num <= $signed(vn); rd_den <= vd;
                @(posedge clk); rd_start <= 0;
                do @(posedge clk); while (!rd_done);
                if (rd_quot !== $signed(vq)) begin
                    $display("FAIL fx_rdiv(%0d, %0d): got %0d exp %0d", $signed(vn), vd, rd_quot, $signed(vq));
                    errs++;
                end
                n_rd++;
            end
            $fclose(fd);
        end

        // ---- 3. fx_rdiv_vec (back-to-back streaming, 10 batches x 100 elements)
        begin
            int fd, is_first, cnt_in;
            logic [47:0] vd; logic [63:0] vn, vq;
            fd = $fopen("rdiv_vec.hex", "r");
            if (!fd) $fatal(1, "cannot open rdiv_vec.hex");
            cnt_in = 0;
            while ($fscanf(fd, "%d %h %h %h", is_first, vd, vn, vq) == 4) begin
                if (is_first) begin
                    if (cnt_in > 0) begin
                        @(posedge clk); rv_vin <= 0;
                        repeat (20) @(posedge clk);
                        if (rv_rd != cnt_in) begin $display("FAIL rdiv_vec count %0d != %0d", rv_rd, cnt_in); errs++; end
                    end
                    @(posedge clk); rv_prep <= 1; rv_den <= vd;
                    @(posedge clk); rv_prep <= 0;
                    do @(posedge clk); while (!rv_pdone);
                    rv_rd = 0; cnt_in = 0;
                end
                rv_exp_q[cnt_in] = $signed(vq);
                cnt_in++;
                @(posedge clk); rv_vin <= 1; rv_num <= $signed(vn);
            end
            @(posedge clk); rv_vin <= 0;
            repeat (20) @(posedge clk);
            if (rv_rd != cnt_in) begin $display("FAIL rdiv_vec last count %0d != %0d", rv_rd, cnt_in); errs++; end
            $fclose(fd);
        end

        // ---- 4a. fx_lut FRAC=16: sigmoid, silu16, exp, decay24
        run_lut16_file("t_sigmoid.hex", "lut_sig.hex",     2'd0);
        run_lut16_file("t_silu16.hex",  "lut_silu16.hex",  2'd1);
        run_lut16_file("t_exp.hex",     "lut_exp.hex",     2'd2);
        run_lut16_file("t_decay24.hex", "lut_decay24.hex", 2'd0);

        // ---- 4b. fx_lut FRAC=20: silu20
        begin
            int fd, i; logic [25:0] tv; logic [31:0] vx, vy;
            fd = $fopen("t_silu20.hex", "r");
            if (!fd) $fatal(1, "cannot open t_silu20.hex");
            for (i = 0; i < 2049; i++) begin
                if ($fscanf(fd, "%h", tv) != 1) $fatal(1, "short t_silu20");
                @(posedge clk); l20_we <= 1; l20_wa <= i[11:0]; l20_wd <= $signed(tv);
            end
            @(posedge clk); l20_we <= 0;
            $fclose(fd);
            fd = $fopen("lut_silu20.hex", "r");
            if (!fd) $fatal(1, "cannot open lut_silu20.hex");
            l20_rd = 0;
            for (i = 0; i < 500; i++) begin
                if ($fscanf(fd, "%h %h", vx, vy) != 2) $fatal(1, "short lut_silu20");
                l20_exp_q[i] = $signed(vy);
                @(posedge clk); l20_vin <= 1; l20_x <= $signed(vx);
            end
            @(posedge clk); l20_vin <= 0;
            $fclose(fd);
            repeat (10) @(posedge clk);
            if (l20_rd != 500) begin $display("FAIL fx_lut20 count %0d != 500", l20_rd); errs++; end
        end

        if (errs == 0)
            $display("PASS: fx_ops (isqrt=%0d, rdiv=%0d, rdiv_vec=%0d, lut16=%0d, lut20=%0d), 0 mismatches",
                     n_sq, n_rd, n_rv, n_l16, n_l20);
        else
            $fatal(1, "FAIL: fx_ops had %0d mismatches", errs);
        $finish;
    end
endmodule
`default_nettype wire
