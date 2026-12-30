# Build the full Awake-Asleep Catapult v2 Platform Designer system (aa_sys):
#   - Board-tuned 72-bit ECC 4 GiB DDR3-1600 EMIF (ddr3_mem, afi_clk = 200 MHz, afi_half_clk = 100 MHz)
#     copied verbatim from qsys/system_ref.qsys.
#   - Single pipelined 512-bit Avalon-MM bridge (ddr_br) exporting ddr_s0 straight to ddr3_mem.avl
#     (1 master -> 1 slave, zero arbiter overhead!).
#   - PCIe Gen2 x8 hard IP (pcie1, Requester+Completer: BAR0 -> xbr + Cra, Txs -> 128b DMA)
#     + xcvr_reconfig_1 (clocked at 100 MHz clk_r)
#     + JTAG-to-Avalon master (125 MHz) -> 32-bit clock-crossing bridge (xbr, 128 KiB) -> exported
#     `host` master in afi_clk (200 MHz) driving aa_host, plus pcie1.Cra at 0x20000 (16 KiB)
#     inside the same 256 KiB BAR0 window, and 128-bit `pcie_dma` slave (512 x 2 MiB = 1 GiB
#     A2P dynamic address translation) bridging afi_clk -> pcie1.Txs.
#
# Run with: qsys-script --search-path="$SP" --cmd="set here <hw/board>; set ref <system_ref.qsys>; set out <dir>" --script=make_aa_qsys.tcl
package require -exact qsys 16.1
if {![info exists here]} { set here [file dirname [info script]] }
if {![info exists ref]}  { set ref qsys/system_ref.qsys }
if {![info exists out]}  { set out . }
if {![info exists clk_r_freq]} { set clk_r_freq 100000000 }

load_system $ref
set_project_property DEVICE_FAMILY "Stratix V"
set_project_property DEVICE 5SGSMD5K2F40I3L

# Strip everything except clk_125 and ddr3_mem
foreach i {address_span_extender_0 alt_xcvr_reconfig_0 alt_xcvr_reconfig_1
           clk_125_out clock_counter_0 i2c_idt_osc i2c_mon i2c_qsfp_0 i2c_qsfp_1
           jtag_uart_0 mem_checker_0 mm_clock_crossing_bridge_0 nios2_gen2_0
           pcie1 pcie1_status_amm pcie2 pcie2_status_amm pio_led pio_pcie
           pio_pcie2 pio_pcie_npor prog_mem sysid_qsys_0 sysid_qsys_1
           sysid_qsys_2 timer_0} {
    catch {remove_instance $i}
}
foreach e {clk_125 clk_cntr cpu_pcie_npor i2c_idt_osc i2c_mon i2c_qsfp_0 i2c_qsfp_1
           led_dbg pcie1_hip_ctrl pcie1_hip_serial pcie1_led_dbg pcie1_npor pcie1_refclk
           pcie2_hip_ctrl pcie2_hip_serial pcie2_led_dbg pcie2_npor pcie2_refclk} {
    catch {remove_interface $e}
}

# Optional DDR3 clock / CAS latency overrides (default: system_ref.qsys DDR3-1600 CL11/CWL8)
if {[info exists mem_clk_freq]} {
    set_instance_parameter_value ddr3_mem MEM_CLK_FREQ $mem_clk_freq
}
if {[info exists mem_tcl]} {
    set_instance_parameter_value ddr3_mem MEM_TCL $mem_tcl
}
if {[info exists mem_wtcl]} {
    set_instance_parameter_value ddr3_mem MEM_WTCL $mem_wtcl
}

# Export DDR3 AFI clock & reset via bridges (note: UniPHY quarter-rate hardwires afi_half_clk=0!)
add_instance afi_clk_out altera_clock_bridge
add_connection ddr3_mem.afi_clk afi_clk_out.in_clk
add_interface afi_clk clock start
set_interface_property afi_clk EXPORT_OF afi_clk_out.out_clk

add_instance afi_rst_out altera_reset_bridge
set_instance_parameter_value afi_rst_out ACTIVE_LOW_RESET 1
set_instance_parameter_value afi_rst_out SYNCHRONOUS_EDGES deassert
add_connection ddr3_mem.afi_clk afi_rst_out.clk
add_connection ddr3_mem.afi_reset afi_rst_out.in_reset
add_interface afi_reset reset start
set_interface_property afi_reset EXPORT_OF afi_rst_out.out_reset

# External clock sink for xcvr_reconfig_1 (100 MHz afi_clk/2 at DDR3-1600, or 125 MHz CLK_125M)
add_instance clk_r clock_source
set_instance_parameter_value clk_r clockFrequency $clk_r_freq
set_instance_parameter_value clk_r resetSynchronousEdges DEASSERT
add_interface clk_r clock sink
set_interface_property clk_r EXPORT_OF clk_r.clk_in
add_interface rst_r reset sink
set_interface_property rst_r EXPORT_OF clk_r.clk_in_reset

# 1-to-1 pipelined 512-bit Avalon-MM bridge from external aa_host/aa_layer straight to ddr3_mem.avl
add_instance ddr_br altera_avalon_mm_bridge
set_instance_parameter_value ddr_br DATA_WIDTH 512
set_instance_parameter_value ddr_br SYMBOL_WIDTH 8
set_instance_parameter_value ddr_br ADDRESS_WIDTH 32
set_instance_parameter_value ddr_br ADDRESS_UNITS SYMBOLS
set_instance_parameter_value ddr_br USE_AUTO_ADDRESS_WIDTH 0
set_instance_parameter_value ddr_br MAX_BURST_SIZE 8
set_instance_parameter_value ddr_br MAX_PENDING_RESPONSES 64
set_instance_parameter_value ddr_br PIPELINE_COMMAND 1
set_instance_parameter_value ddr_br PIPELINE_RESPONSE 1
add_connection ddr3_mem.afi_clk ddr_br.clk
add_connection ddr3_mem.afi_reset ddr_br.reset
add_connection ddr_br.m0 ddr3_mem.avl
set_connection_parameter_value ddr_br.m0/ddr3_mem.avl baseAddress 0x00000000
add_interface ddr_s0 avalon slave
set_interface_property ddr_s0 EXPORT_OF ddr_br.s0

# JTAG-to-Avalon master (125 MHz) + 32-bit clock-crossing bridge into afi_clk (200 MHz)
add_instance jtag_master altera_jtag_avalon_master
add_connection clk_125.clk jtag_master.clk
add_connection clk_125.clk_reset jtag_master.clk_reset

add_instance xbr altera_avalon_mm_clock_crossing_bridge
set_instance_parameter_value xbr DATA_WIDTH 32
set_instance_parameter_value xbr SYMBOL_WIDTH 8
set_instance_parameter_value xbr ADDRESS_WIDTH 17
set_instance_parameter_value xbr ADDRESS_UNITS SYMBOLS
set_instance_parameter_value xbr MAX_BURST_SIZE 1
set_instance_parameter_value xbr COMMAND_FIFO_DEPTH 16
set_instance_parameter_value xbr RESPONSE_FIFO_DEPTH 16
add_connection clk_125.clk xbr.s0_clk
add_connection clk_125.clk_reset xbr.s0_reset
add_connection ddr3_mem.afi_clk xbr.m0_clk
add_connection ddr3_mem.afi_reset xbr.m0_reset
add_connection jtag_master.master xbr.s0
set_connection_parameter_value jtag_master.master/xbr.s0 baseAddress 0x00000000
add_interface host avalon master
set_interface_property host EXPORT_OF xbr.m0

# Helper to load TSV IP parameters
proc load_params {inst file} {
    set f [open $file]
    while {[gets $f line] >= 0} {
        if {[string length $line] == 0 || [string equal [string index $line 0] "#"]} continue
        set kv [split $line "\t"]
        set p [lindex $kv 0]
        set v [lindex $kv 1]
        if {[lsearch -exact [get_instance_parameters $inst] $p] < 0} continue
        if {[get_instance_parameter_property $inst $p DERIVED]} continue
        set_instance_parameter_value $inst $p $v
    }
    close $f
}

if {[info exists gen3] && $gen3} {
# Gen3 x8 variant (set gen3 1): the 256-bit "V-Series Avalon-MM DMA" core. BAR0 -> xbr only
# (128 KiB, no Cra). Its Read/Write Data Movers reach the card through two 256-bit clock-crossing
# bridges into afi_clk, exported as pcie_rdm / pcie_wrm for pcie3_txs_shim, which also feeds the
# descriptor streams (rd_ast_rx / wr_ast_rx, exported in the core clock domain).
set p pcie1
set r xcvr_reconfig_1
add_instance $p altera_pcie_256_hip_avmm
foreach {k v} {lane_mask_hwtcl x8  gen123_lane_rate_mode_hwtcl {Gen3 (8.0 Gbps)}
               app_interface_width_hwtcl 256  pll_refclk_freq_hwtcl {100 MHz}
               bar0_type_hwtcl 32  class_code_hwtcl 1179648  vendor_id_hwtcl 4466
               device_id_hwtcl 167  subsystem_vendor_id_hwtcl 418  subsystem_device_id_hwtcl 3} {
    set_instance_parameter_value $p $k $v
}
add_instance $r alt_xcvr_reconfig
load_params $r $here/xcvr_reconfig.tsv
foreach {k v} {number_of_reconfig_interfaces 11 enable_analog 1 enable_adce 1} {
    set_instance_parameter_value $r $k $v
}
set d pcie_reconfig_driver_1
add_instance $d altera_pcie_reconfig_driver
foreach {k v} {gen123_lane_rate_mode_hwtcl {Gen3 (8.0 Gbps)} number_of_reconfig_interfaces 11} {
    set_instance_parameter_value $d $k $v
}
add_connection clk_r.clk $d.reconfig_xcvr_clk
add_connection clk_r.clk_reset $d.reconfig_xcvr_rst
add_connection $p.coreclkout $d.pld_clk
add_connection $d.reconfig_mgmt $r.reconfig_mgmt
add_interface ${p}_reconfig_busy conduit end
set_interface_property ${p}_reconfig_busy EXPORT_OF $r.reconfig_busy
add_interface drv_reconfig_busy conduit end
set_interface_property drv_reconfig_busy EXPORT_OF $d.reconfig_busy
foreach ifc {hip_currentspeed hip_status_drv} {
    add_interface drv_$ifc conduit end
    set_interface_property drv_$ifc EXPORT_OF $d.$ifc
}
add_connection clk_r.clk $r.mgmt_clk_clk
add_connection clk_r.clk_reset $r.mgmt_rst_reset
add_connection $p.reconfig_to_xcvr $r.reconfig_to_xcvr
add_connection $r.reconfig_from_xcvr $p.reconfig_from_xcvr

add_connection $p.Rxm_BAR0 xbr.s0
set_connection_parameter_value $p.Rxm_BAR0/xbr.s0 baseAddress 0x00000000

# Data movers -> afi_clk. Read mover writes completions into the shim's 8 KiB reorder buffer;
# write mover reads the shim's 4 KiB (8 x 512 B) staging slots. Both at Avalon address 0.
foreach {br m sz} {rdx dma_rd_master 13  wrx dma_wr_master 13} {
    add_instance $br altera_avalon_mm_clock_crossing_bridge
    foreach {k v} [list DATA_WIDTH 256 SYMBOL_WIDTH 8 ADDRESS_WIDTH $sz ADDRESS_UNITS SYMBOLS \
                        MAX_BURST_SIZE 16 COMMAND_FIFO_DEPTH 32 RESPONSE_FIFO_DEPTH 64] {
        set_instance_parameter_value $br $k $v
    }
    add_connection $p.coreclkout $br.s0_clk
    add_connection $p.nreset_status $br.s0_reset
    add_connection ddr3_mem.afi_clk $br.m0_clk
    add_connection ddr3_mem.afi_reset $br.m0_reset
    add_connection $p.$m $br.s0
    set_connection_parameter_value $p.$m/$br.s0 baseAddress 0x00000000
}
add_interface pcie_rdm avalon master
set_interface_property pcie_rdm EXPORT_OF rdx.m0
add_interface pcie_wrm avalon master
set_interface_property pcie_wrm EXPORT_OF wrx.m0

# Descriptor/status streams, the core clock and its reset, for the shim's core-side pushers
foreach ifc {rd_ast_rx rd_ast_tx wr_ast_rx wr_ast_tx MSI_Interface} {
    add_interface ${p}_$ifc conduit end
    set_interface_property ${p}_$ifc EXPORT_OF $p.$ifc
}
add_instance core_clk_out altera_clock_bridge
add_connection $p.coreclkout core_clk_out.in_clk
add_interface pcie_core_clk clock start
set_interface_property pcie_core_clk EXPORT_OF core_clk_out.out_clk
add_instance core_rst_out altera_reset_bridge
set_instance_parameter_value core_rst_out ACTIVE_LOW_RESET 1
set_instance_parameter_value core_rst_out SYNCHRONOUS_EDGES deassert
add_connection $p.coreclkout core_rst_out.clk
add_connection $p.nreset_status core_rst_out.in_reset
add_interface pcie_core_rst reset start
set_interface_property pcie_core_rst EXPORT_OF core_rst_out.out_reset

} else {
# PCIe Gen2 x8 Hard IP (pcie1, Requester+Completer) + xcvr_reconfig_1 clocked by 100 MHz clk_r
set p pcie1
set r xcvr_reconfig_1
add_instance $p altera_pcie_sv_hip_avmm
load_params $p $here/pcie_hip.tsv
set_instance_parameter_value $p port_link_number_hwtcl 1
set_instance_parameter_value $p subsystem_device_id_hwtcl 1
set_instance_parameter_value $p CG_ENABLE_HIP_STATUS 1
set_instance_parameter_value $p CB_PCIE_MODE 0
set_instance_parameter_value $p CG_IMPL_CRA_AV_SLAVE_PORT 1
set_instance_parameter_value $p AVALON_ADDR_WIDTH 64
set_instance_parameter_value $p TX_S_ADDR_WIDTH 40
set_instance_parameter_value $p CB_A2P_ADDR_MAP_IS_FIXED 0
set_instance_parameter_value $p CB_A2P_ADDR_MAP_NUM_ENTRIES 2
set_instance_parameter_value $p CB_A2P_ADDR_MAP_PASS_THRU_BITS 20

add_instance $r alt_xcvr_reconfig
load_params $r $here/xcvr_reconfig.tsv
add_connection clk_r.clk $r.mgmt_clk_clk
add_connection clk_r.clk_reset $r.mgmt_rst_reset
add_connection $p.reconfig_to_xcvr $r.reconfig_to_xcvr
add_connection $r.reconfig_from_xcvr $p.reconfig_from_xcvr
add_interface ${p}_reconfig_busy conduit end
set_interface_property ${p}_reconfig_busy EXPORT_OF $r.reconfig_busy

# PCIe BAR0 + JTAG -> xbr.s0 (0x00000..0x1FFFF) and pcie1.Cra (0x20000..0x23FFF, 256 KiB total BAR0)
add_connection $p.Rxm_BAR0 xbr.s0
set_connection_parameter_value $p.Rxm_BAR0/xbr.s0 baseAddress 0x00000000
add_connection $p.Rxm_BAR0 $p.Cra
set_connection_parameter_value $p.Rxm_BAR0/$p.Cra baseAddress 0x00020000
add_connection jtag_master.master $p.Cra
set_connection_parameter_value jtag_master.master/$p.Cra baseAddress 0x00020000

# 128-bit PCIe Bus-Master DMA bridge: afi_clk -> pcie1.coreclkout -> pcie1.Txs (40-bit direct physical = 1 TiB)
add_instance txs_xbr altera_avalon_mm_clock_crossing_bridge
set_instance_parameter_value txs_xbr DATA_WIDTH 128
set_instance_parameter_value txs_xbr SYMBOL_WIDTH 8
set_instance_parameter_value txs_xbr ADDRESS_WIDTH 40
set_instance_parameter_value txs_xbr ADDRESS_UNITS SYMBOLS
set_instance_parameter_value txs_xbr MAX_BURST_SIZE 32
set_instance_parameter_value txs_xbr COMMAND_FIFO_DEPTH 32
set_instance_parameter_value txs_xbr RESPONSE_FIFO_DEPTH 64
add_connection ddr3_mem.afi_clk txs_xbr.s0_clk
add_connection ddr3_mem.afi_reset txs_xbr.s0_reset
add_connection $p.coreclkout txs_xbr.m0_clk
add_connection $p.nreset_status txs_xbr.m0_reset
add_connection txs_xbr.m0 $p.Txs
set_connection_parameter_value txs_xbr.m0/$p.Txs baseAddress 0x00000000
add_interface pcie_dma avalon slave
set_interface_property pcie_dma EXPORT_OF txs_xbr.s0

}

foreach {ifc pin} {hip_ctrl hip_ctrl hip_serial hip_serial npor npor refclk refclk
                   hip_status hip_status hip_currentspeed hip_currentspeed} {
    add_interface ${p}_$ifc conduit end
    set_interface_property ${p}_$ifc EXPORT_OF $p.$pin
}

save_system $out/aa_sys.qsys
