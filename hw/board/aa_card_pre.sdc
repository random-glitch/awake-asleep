# Pre-QIP SDC: create base clocks & derive PLL clocks BEFORE alt_xcvr_reconfig.sdc
# and altera_pci_express.sdc run inside aa_sys.qip.
# Note: CLK_125M matches UniPHY's $pll_ref_clock name so *_p0.sdc cleanly updates it.
create_clock -name CLK_125M  -period 8.000  [get_ports CLK_125M]
create_clock -name clk_pcie1 -period 10.000 [get_ports CLK_PCIE1]
derive_pll_clocks
if {[get_collection_size [get_registers -nowarn {clk_r_reg}]] > 0} {
    create_generated_clock -name clk_r -source [get_pins {sys|ddr3_mem|pll0|pll1~PLL_OUTPUT_COUNTER|divclk}] -divide_by 2 [get_registers {clk_r_reg}]
}
derive_clock_uncertainty
