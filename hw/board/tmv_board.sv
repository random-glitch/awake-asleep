// Card image for testing tmv: 125 MHz board clock -> PLL -> 250 MHz engine clock.
// System Console's JTAG master reaches tmv_host's registers through a clock-crossing bridge.
// With TMV_PCIE defined (tmv_pcie revision) the slot-facing PCIe hard IP (pcie1, Gen2 x8) is
// included too, and BAR0 maps to the same register slave; word 6 reads link state.
// LEDS: 0 engine-clock heartbeat, 1 PLL locked, 2 engine busy, 3 PCIe link in L0.
`default_nettype none
module tmv_board (
    input  wire        CLK_125M,
`ifdef TMV_PCIE
    input  wire        CLK_PCIE1,                // 100 MHz from the slot
    input  wire        PCIE1_PERSTN,
    input  wire  [7:0] PCIE1_SERIAL_RX,
    output wire  [7:0] PCIE1_SERIAL_TX,
`endif
    output logic [7:0] LEDS
);
    logic clk, clk_r, locked;
    altera_pll #(
        .fractional_vco_multiplier("false"),
        .reference_clock_frequency("125.0 MHz"),
        .operation_mode("direct"),
        .number_of_clocks(2),
        .output_clock_frequency0("250.000000 MHz"),
        .phase_shift0("0 ps"),
        .duty_cycle0(50),
        .output_clock_frequency1("100.000000 MHz"),  // transceiver reconfig (PCIe image only)
        .phase_shift1("0 ps"),
        .duty_cycle1(50),
        .pll_type("General"),
        .pll_subtype("General")
    ) pll (.refclk(CLK_125M), .rst(1'b0), .outclk({clk_r, clk}), .locked(locked), .fboutclk(), .fbclk(1'b0));

    logic [7:0] por = 0;                         // board-clock reset for the JTAG side
    always_ff @(posedge CLK_125M) if (!por[7]) por <= por + 1'b1;
    logic [2:0] lk;                              // PLL lock into the engine clock
    always_ff @(posedge clk or negedge locked)
        if (!locked) lk <= 0; else lk <= {lk[1:0], 1'b1};
    wire rst_e = !lk[2];
    logic [2:0] lkr;                             // and into the reconfig clock
    always_ff @(posedge clk_r or negedge locked)
        if (!locked) lkr <= 0; else lkr <= {lkr[1:0], 1'b1};

    logic [17:0] address; logic read, write, waitrequest, readdatavalid, busy, pcie_rst;
    logic [3:0]  byteenable;
    logic [31:0] writedata, readdata;
`ifdef TMV_PCIE
    // Intel Stratix V hardware test_in (top_hw.v): [7]=1 disable low-power, [5]=1 disable
    // polling.compliance, [3]=1 FPGA mode (force Rx detect on all lanes), [4]=0, [0]=0.
    localparam logic [31:0] TEST_IN = 32'h0000_00a8;
    logic [1:0] sp1; logic [3:0] la1; logic [4:0] lt1; logic rcfg_busy;
    // Hold PCIe npor low until PLL locks, xcvr_reconfig finishes power-up calibration, and
    // ~42 ms settle time elapses; also allow software reset via tmv_host ctrl bit 2.
    logic [22:0] pcie_por;
    (* preserve *) logic [1:0] prst_s;
    (* preserve *) logic pcie_npor_r;
    always_ff @(posedge clk_r or negedge lkr[2]) begin
        if (!lkr[2]) begin
            pcie_por    <= 0;
            prst_s      <= 0;
            pcie_npor_r <= 1'b0;
        end else begin
            prst_s <= {prst_s[0], pcie_rst};
            if (!pcie_por[22]) begin
                if (rcfg_busy) pcie_por <= 0;
                else pcie_por <= pcie_por + 1'b1;
            end
            pcie_npor_r <= pcie_por[22] & ~prst_s[1];
        end
    end
`ifdef TMV_PCIE3
    // Gen3 x8 probe (tmv_pcie3): 256-bit V-Series AVMM DMA core. Its HIP status also feeds the
    // reconfig driver (which retunes RX at Gen3), so the conduits are joined here.
    logic dlup1, dlx1, e128, e1us, hrx1, l2x1, rxp1, cfgp1, dcr1, dcp1, drp1;
    logic [3:0] ist1; logic [1:0] txp1; logic [7:0] koh1; logic [11:0] kod1;
    pcie3_sys sys (
        .clk_j_clk(CLK_125M), .rst_j_reset_n(por[7]),
        .clk_e_clk(clk), .rst_e_reset_n(!rst_e),
        .clk_r_clk(clk_r), .rst_r_reset_n(lkr[2]),
        .host_address(address), .host_read(read), .host_write(write), .host_writedata(writedata),
        .host_waitrequest(waitrequest), .host_readdata(readdata), .host_readdatavalid(readdatavalid),
        .host_burstcount(), .host_byteenable(byteenable), .host_debugaccess(),
        .pcie1_refclk_clk(CLK_PCIE1), .pcie1_npor_npor(pcie_npor_r), .pcie1_npor_pin_perst(PCIE1_PERSTN),
        .pcie1_reconfig_busy_reconfig_busy(rcfg_busy), .drv_reconfig_busy_reconfig_busy(rcfg_busy),
        .pcie1_hip_ctrl_test_in(TEST_IN), .pcie1_hip_ctrl_simu_mode_pipe(1'b0),
        .pcie1_hip_serial_rx_in0(PCIE1_SERIAL_RX[0]), .pcie1_hip_serial_rx_in1(PCIE1_SERIAL_RX[1]),
        .pcie1_hip_serial_rx_in2(PCIE1_SERIAL_RX[2]), .pcie1_hip_serial_rx_in3(PCIE1_SERIAL_RX[3]),
        .pcie1_hip_serial_rx_in4(PCIE1_SERIAL_RX[4]), .pcie1_hip_serial_rx_in5(PCIE1_SERIAL_RX[5]),
        .pcie1_hip_serial_rx_in6(PCIE1_SERIAL_RX[6]), .pcie1_hip_serial_rx_in7(PCIE1_SERIAL_RX[7]),
        .pcie1_hip_serial_tx_out0(PCIE1_SERIAL_TX[0]), .pcie1_hip_serial_tx_out1(PCIE1_SERIAL_TX[1]),
        .pcie1_hip_serial_tx_out2(PCIE1_SERIAL_TX[2]), .pcie1_hip_serial_tx_out3(PCIE1_SERIAL_TX[3]),
        .pcie1_hip_serial_tx_out4(PCIE1_SERIAL_TX[4]), .pcie1_hip_serial_tx_out5(PCIE1_SERIAL_TX[5]),
        .pcie1_hip_serial_tx_out6(PCIE1_SERIAL_TX[6]), .pcie1_hip_serial_tx_out7(PCIE1_SERIAL_TX[7]),
        .pcie1_hip_currentspeed_currentspeed(sp1), .drv_hip_currentspeed_currentspeed(sp1),
        .pcie1_hip_status_lane_act(la1), .pcie1_hip_status_dlup(dlup1), .pcie1_hip_status_ltssmstate(lt1),
        .pcie1_hip_status_derr_cor_ext_rcv(dcr1), .pcie1_hip_status_derr_cor_ext_rpl(dcp1),
        .pcie1_hip_status_derr_rpl(drp1), .pcie1_hip_status_dlup_exit(dlx1), .pcie1_hip_status_ev128ns(e128),
        .pcie1_hip_status_ev1us(e1us), .pcie1_hip_status_hotrst_exit(hrx1), .pcie1_hip_status_int_status(ist1),
        .pcie1_hip_status_l2_exit(l2x1), .pcie1_hip_status_rx_par_err(rxp1), .pcie1_hip_status_tx_par_err(txp1),
        .pcie1_hip_status_cfg_par_err(cfgp1), .pcie1_hip_status_ko_cpl_spc_header(koh1),
        .pcie1_hip_status_ko_cpl_spc_data(kod1),
        .drv_hip_status_drv_lane_act(la1), .drv_hip_status_drv_dlup(dlup1), .drv_hip_status_drv_ltssmstate(lt1),
        .drv_hip_status_drv_derr_cor_ext_rcv(dcr1), .drv_hip_status_drv_derr_cor_ext_rpl(dcp1),
        .drv_hip_status_drv_derr_rpl(drp1), .drv_hip_status_drv_dlup_exit(dlx1), .drv_hip_status_drv_ev128ns(e128),
        .drv_hip_status_drv_ev1us(e1us), .drv_hip_status_drv_hotrst_exit(hrx1), .drv_hip_status_drv_int_status(ist1),
        .drv_hip_status_drv_l2_exit(l2x1), .drv_hip_status_drv_rx_par_err(rxp1), .drv_hip_status_drv_tx_par_err(txp1),
        .drv_hip_status_drv_cfg_par_err(cfgp1), .drv_hip_status_drv_ko_cpl_spc_header(koh1),
        .drv_hip_status_drv_ko_cpl_spc_data(kod1));
`else
    pcie_sys sys (
        .clk_j_clk(CLK_125M), .rst_j_reset_n(por[7]),
        .clk_e_clk(clk), .rst_e_reset_n(!rst_e),
        .clk_r_clk(clk_r), .rst_r_reset_n(lkr[2]),
        .host_address(address), .host_read(read), .host_write(write), .host_writedata(writedata),
        .host_waitrequest(waitrequest), .host_readdata(readdata), .host_readdatavalid(readdatavalid),
        .host_burstcount(), .host_byteenable(byteenable), .host_debugaccess(),
        .pcie1_refclk_clk(CLK_PCIE1), .pcie1_npor_npor(pcie_npor_r), .pcie1_npor_pin_perst(PCIE1_PERSTN),
        .pcie1_reconfig_busy_reconfig_busy(rcfg_busy),
        .pcie1_hip_ctrl_test_in(TEST_IN), .pcie1_hip_ctrl_simu_mode_pipe(1'b0),
        .pcie1_hip_serial_rx_in0(PCIE1_SERIAL_RX[0]), .pcie1_hip_serial_rx_in1(PCIE1_SERIAL_RX[1]),
        .pcie1_hip_serial_rx_in2(PCIE1_SERIAL_RX[2]), .pcie1_hip_serial_rx_in3(PCIE1_SERIAL_RX[3]),
        .pcie1_hip_serial_rx_in4(PCIE1_SERIAL_RX[4]), .pcie1_hip_serial_rx_in5(PCIE1_SERIAL_RX[5]),
        .pcie1_hip_serial_rx_in6(PCIE1_SERIAL_RX[6]), .pcie1_hip_serial_rx_in7(PCIE1_SERIAL_RX[7]),
        .pcie1_hip_serial_tx_out0(PCIE1_SERIAL_TX[0]), .pcie1_hip_serial_tx_out1(PCIE1_SERIAL_TX[1]),
        .pcie1_hip_serial_tx_out2(PCIE1_SERIAL_TX[2]), .pcie1_hip_serial_tx_out3(PCIE1_SERIAL_TX[3]),
        .pcie1_hip_serial_tx_out4(PCIE1_SERIAL_TX[4]), .pcie1_hip_serial_tx_out5(PCIE1_SERIAL_TX[5]),
        .pcie1_hip_serial_tx_out6(PCIE1_SERIAL_TX[6]), .pcie1_hip_serial_tx_out7(PCIE1_SERIAL_TX[7]),
        .pcie1_hip_currentspeed_currentspeed(sp1), .pcie1_hip_status_lane_act(la1),
        .pcie1_hip_status_dlup(), .pcie1_hip_status_ltssmstate(lt1),
        .pcie1_hip_status_derr_cor_ext_rcv(), .pcie1_hip_status_derr_cor_ext_rpl(),
        .pcie1_hip_status_derr_rpl(), .pcie1_hip_status_dlup_exit(), .pcie1_hip_status_ev128ns(),
        .pcie1_hip_status_ev1us(), .pcie1_hip_status_hotrst_exit(), .pcie1_hip_status_int_status(),
        .pcie1_hip_status_l2_exit(), .pcie1_hip_status_rx_par_err(), .pcie1_hip_status_tx_par_err(),
        .pcie1_hip_status_cfg_par_err(), .pcie1_hip_status_ko_cpl_spc_header(),
        .pcie1_hip_status_ko_cpl_spc_data());
`endif
    // Note: altpcie_sv_hip_avmm_hwtcl hardwires dlup=0; L0 (5'h0F) is the actual link-up state.
    wire up1 = (lt1 == 5'h0f);
    // [17] npor released, [16] reconfig_busy; [15:14] speed (1 Gen1, 2 Gen2), [11:8] lanes, [7] L0, [4:0] LTSSM
    wire [31:0] ext_status = {14'b0, pcie_npor_r, rcfg_busy, sp1, 2'b0, la1, up1, 2'b0, lt1};
    wire dl_up = up1;
`else
    jtag_sys sys (
        .clk_j_clk(CLK_125M), .rst_j_reset_n(por[7]),
        .clk_e_clk(clk), .rst_e_reset_n(!rst_e),
        .host_address(address), .host_read(read), .host_write(write), .host_writedata(writedata),
        .host_waitrequest(waitrequest), .host_readdata(readdata), .host_readdatavalid(readdatavalid),
        .host_burstcount(), .host_byteenable(byteenable), .host_debugaccess());
    wire [31:0] ext_status = 32'h0;
    wire dl_up = 1'b0;
`endif

    tmv_host host (
        .clk, .rst(rst_e), .av_address(address), .av_read(read), .av_write(write),
        .av_writedata(writedata), .av_byteenable(byteenable), .av_waitrequest(waitrequest), .av_readdata(readdata),
        .av_readdatavalid(readdatavalid), .led_busy(busy), .pcie_rst, .ext_status);

    logic [27:0] hb;
    always_ff @(posedge clk) hb <= hb + 1'b1;
    (* preserve *) logic up_s1, up_s2;
    always_ff @(posedge clk) begin up_s1 <= dl_up; up_s2 <= up_s1; end
    always_ff @(posedge clk) LEDS <= {4'b0, up_s2, busy, lk[2], hb[27]};
endmodule
`default_nettype wire
