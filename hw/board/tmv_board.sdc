create_clock -name clk125 -period 8.000 [get_ports CLK_125M]
derive_pll_clocks
derive_clock_uncertainty
# the JTAG side and the engine meet only in the bridge's dual-clock FIFOs
set_clock_groups -asynchronous -group [get_clocks clk125] -group [get_clocks {pll|*}]
set_false_path -to [get_ports {LEDS[*]}]
