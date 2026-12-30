create_clock -name clk -period 4.000 [get_ports clk]
derive_clock_uncertainty
set_false_path -from [get_ports {rst sdi ld}]
set_false_path -to [get_ports sdo]
