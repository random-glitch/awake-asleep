create_clock -name clk125 -period 8.000 [get_ports CLK_125M]
create_clock -name clk_pcie1 -period 10.000 [get_ports CLK_PCIE1]
derive_pll_clocks
derive_clock_uncertainty
# JTAG side, engine/reconfig PLL outputs, and PCIe hard IP meet only in clock-crossing logic
set_clock_groups -asynchronous -group [get_clocks clk125] -group [get_clocks {pll|*}] \
    -group [get_clocks {clk_pcie1 *pcie1*}]
set_false_path -to [get_ports {LEDS[*]}]
set_false_path -from [get_ports {PCIE1_PERSTN}]
# npor is an asynchronous reset into the PCIe hard IP; soft reset crosses clk -> clk_r
set_false_path -from [get_registers {pcie_npor_r}] -to [get_keepers {*pcie*}]
set_false_path -to [get_registers {prst_s[0]}]
# link state into tmv_host and LEDs: quasi-static, resynchronised there
set_false_path -to [get_registers {*host|xs1[*]}]
set_false_path -to [get_registers {up_s1}]
# HIP tl_cfg_ctl -> bridge: altpciexpav128_app samples cfgctl_data_reg only 3 clocks after the
# address changes (cfgctl_addr_strobe), so 2 cycles is safe. Fails at slow -40 C otherwise.
set_multicycle_path -setup 2 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*avalon_bridge|cfgctl_data_reg[*]}]
set_multicycle_path -hold 1 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*avalon_bridge|cfgctl_data_reg[*]}]
