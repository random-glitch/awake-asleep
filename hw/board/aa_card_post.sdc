# Post-QIP SDC: asynchronous clock groups, false paths & HIP multicycle after aa_sys.qip
# has created all UniPHY DDR3 and PCIe HIP clocks.
create_generated_clock -name tsd_clk -source [get_ports CLK_125M] -divide_by 128 [get_registers {cntr[6]}]

set _clk_r_grp [get_clocks -nowarn clk_r]
if {[get_collection_size $_clk_r_grp] > 0} {
    set_clock_groups -asynchronous \
        -group [get_clocks CLK_125M] \
        -group [get_clocks {*ddr3_mem*}] \
        -group $_clk_r_grp \
        -group [get_clocks {clk_pcie1 *pcie1*}] \
        -group [get_clocks tsd_clk]
} else {
    set_clock_groups -asynchronous \
        -group [get_clocks CLK_125M] \
        -group [get_clocks {*ddr3_mem*}] \
        -group [get_clocks {clk_pcie1 *pcie1*}] \
        -group [get_clocks tsd_clk]
}

set_false_path -to   [get_ports {LEDS[*]}]
set_false_path -from [get_ports {PCIE1_PERSTN}]
# PCIe npor is async into HIP; soft reset crosses afi_clk -> afi_half_clk (sync'd in prst_s)
set_false_path -from [get_registers {pcie_npor_r}] -to [get_keepers {*pcie*}]
set_false_path -to   [get_registers {prst_s[0]}]
# Quasi-static status flags resynchronized in aa_host / LEDs
set_false_path -to   [get_registers {*host|xs1[*]}]
set_false_path -to   [get_registers {*host|bs1[*]}]
set_false_path -to   [get_registers {up_s1}]
# The shim's write-address registers are enabled only by txs_write.  aa_host
# forces pcie_dma_write low while eng_busy selects cold_dma_addr, so the cold
# address/ptab cone cannot reach w_dst or wrq_wd on their capturing cycle.
# Keep rdq_wd (the read descriptor) fully timed: cold reads do use that path.
set_false_path -from [get_keepers -nowarn {*ddr3_expert_fetch*u_ddr3*avmm_address*}] -to [get_keepers -nowarn {*pcie3_txs_shim*shim*w_dst*}]
set_false_path -from [get_keepers -nowarn {*ddr3_expert_fetch*u_ddr3*avmm_address*}] -to [get_keepers -nowarn {*pcie3_txs_shim*shim*wrq_wd*}]
set_false_path -from [get_keepers -nowarn {*host|ddr_hot_limit*}] -to [get_keepers -nowarn {*pcie3_txs_shim*shim*w_dst*}]
set_false_path -from [get_keepers -nowarn {*host|ddr_hot_limit*}] -to [get_keepers -nowarn {*pcie3_txs_shim*shim*wrq_wd*}]
# e_rst is a registered level, and every engine consumer samples it synchronously.
# A focused AA_RESET_ONLY tb_aa_host run verified that a one-transaction soft_rst
# pulse clears aa_layer state, so the two-cycle setup relationship is safe here.
set_multicycle_path -setup 2 -from [get_keepers {aa_host:host|e_rst}] -to [get_keepers {*}]
set_multicycle_path -hold  1 -from [get_keepers {aa_host:host|e_rst}] -to [get_keepers {*}]
# HIP tl_cfg_ctl is quasi-static configuration data.  The app and bridge capture
# it into configuration registers; use the same two-cycle relationship as the
# existing HIP configuration capture rather than leaving this constraint ignored.
set_multicycle_path -setup 2 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*HipCfgCtl_i_r[*]}]
set_multicycle_path -hold  1 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*HipCfgCtl_i_r[*]}]
set_multicycle_path -setup 2 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*captured_cfg_data_reg[*]}]
set_multicycle_path -hold  1 -from [get_keepers {*stratixv_hssi_gen3_pcie_hip~SYNC_DATA_REG*}] -to [get_keepers {*captured_cfg_data_reg[*]}]
# State save holds each state/shift/history RAM address for the two RAM-latency
# cycles and until sv_ack.  aa_layer captures sv_wd only after sv_ovalid is high,
# so every RAM-output -> sv_wd path has a full two-cycle setup relationship.
set_multicycle_path -setup 2 -from [get_registers -nowarn {*u_sh_ram*PORT_B_WRITE_ENABLE_REG*}] -to [get_registers -nowarn {*sv_wd*}]
set_multicycle_path -hold  1 -from [get_registers -nowarn {*u_sh_ram*PORT_B_WRITE_ENABLE_REG*}] -to [get_registers -nowarn {*sv_wd*}]
set_multicycle_path -setup 2 -from [get_registers -nowarn {*u_state_ram*}] -to [get_registers -nowarn {*sv_wd*}]
set_multicycle_path -hold  1 -from [get_registers -nowarn {*u_state_ram*}] -to [get_registers -nowarn {*sv_wd*}]
set_multicycle_path -setup 2 -from [get_registers -nowarn {*u_hist_ram*}] -to [get_registers -nowarn {*sv_wd*}]
set_multicycle_path -hold  1 -from [get_registers -nowarn {*u_hist_ram*}] -to [get_registers -nowarn {*sv_wd*}]
