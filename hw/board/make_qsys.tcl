# Card-test Platform Designer systems for tmv. Both end in an exported Avalon master `host` in the
# 250 MHz engine clock, where tmv_host's register slave sits.
#   jtag_sys  JTAG-to-Avalon master (125 MHz board clock) -> clock-crossing bridge -> host
#   pcie_sys  the same, plus pcie1 (the edge-facing Stratix V hard IP, Gen2 x8, completer-only,
#             BAR0 = tmv_host's map) and its transceiver reconfig controller, set up as in the
#             board's reference design (pcie_hip.tsv, xcvr_reconfig.tsv).
# Pick with qsys-script --cmd="set sys pcie_sys; set here <this dir>" (default jtag_sys; env
# is not seen, and [info script] is empty under --cmd). qsys-script is Jacl: no `eq`, no `lassign`.
package require -exact qsys 16.1
if {![info exists sys]} { set sys jtag_sys }
if {![info exists here]} { set here [file dirname [info script]] }
create_system $sys
set_project_property DEVICE_FAMILY "Stratix V"
set_project_property DEVICE 5SGSMD5K2F40I3L

proc clk_src {name hz} {
    add_instance $name clock_source
    set_instance_parameter_value $name clockFrequency $hz
    set_instance_parameter_value $name resetSynchronousEdges DEASSERT
    add_interface $name clock sink
    set_interface_property $name EXPORT_OF $name.clk_in
    set rst [string map {clk_ rst_} $name]
    add_interface $rst reset sink
    set_interface_property $rst EXPORT_OF $name.clk_in_reset
}
clk_src clk_j 125000000
clk_src clk_e 250000000

add_instance jtag_master altera_jtag_avalon_master
add_connection clk_j.clk jtag_master.clk
add_connection clk_j.clk_reset jtag_master.clk_reset

add_instance xbr altera_avalon_mm_clock_crossing_bridge
set_instance_parameter_value xbr DATA_WIDTH 32
set_instance_parameter_value xbr SYMBOL_WIDTH 8
set_instance_parameter_value xbr ADDRESS_WIDTH 18
set_instance_parameter_value xbr ADDRESS_UNITS SYMBOLS
set_instance_parameter_value xbr MAX_BURST_SIZE 1
set_instance_parameter_value xbr COMMAND_FIFO_DEPTH 16
set_instance_parameter_value xbr RESPONSE_FIFO_DEPTH 16
add_connection clk_j.clk xbr.s0_clk
add_connection clk_j.clk_reset xbr.s0_reset
add_connection clk_e.clk xbr.m0_clk
add_connection clk_e.clk_reset xbr.m0_reset
add_connection jtag_master.master xbr.s0
set_connection_parameter_value jtag_master.master/xbr.s0 baseAddress 0x00000000
add_interface host avalon master
set_interface_property host EXPORT_OF xbr.m0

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

if {[string equal $sys "pcie_sys"]} {
    clk_src clk_r 100000000                     ;# transceiver reconfig: 125 MHz misses at slow -40 C
    set p pcie1
    set r xcvr_reconfig_1
    # 25.1 dropped this from the catalog; mk_sv_hip.sh puts it back (needs --search-path).
    add_instance $p altera_pcie_sv_hip_avmm
    load_params $p $here/pcie_hip.tsv
    set_instance_parameter_value $p port_link_number_hwtcl 1
    set_instance_parameter_value $p subsystem_device_id_hwtcl 1
    set_instance_parameter_value $p CG_ENABLE_HIP_STATUS 1
    add_instance $r alt_xcvr_reconfig
    load_params $r $here/xcvr_reconfig.tsv
    add_connection clk_r.clk $r.mgmt_clk_clk
    add_connection clk_r.clk_reset $r.mgmt_rst_reset
    add_connection $p.reconfig_to_xcvr $r.reconfig_to_xcvr
    add_connection $r.reconfig_from_xcvr $p.reconfig_from_xcvr
    add_interface ${p}_reconfig_busy conduit end
    set_interface_property ${p}_reconfig_busy EXPORT_OF $r.reconfig_busy
    # BAR0 lands on the same bridge as JTAG; the interconnect adds the clock crossing.
    add_connection $p.Rxm_BAR0 xbr.s0
    set_connection_parameter_value $p.Rxm_BAR0/xbr.s0 baseAddress 0x00000000
    foreach {ifc pin} {hip_ctrl hip_ctrl hip_serial hip_serial npor npor refclk refclk
                       hip_status hip_status hip_currentspeed hip_currentspeed} {
        add_interface ${p}_$ifc conduit end
        set_interface_property ${p}_$ifc EXPORT_OF $p.$pin
    }
}

# pcie3_sys: link-training probe for Gen3 x8. The Gen2 core above stops at Gen3 x4 (128-bit);
# Gen3 x8 needs the 256-bit "V-Series Avalon-MM DMA" core, which 25.1 still catalogs for
# Stratix V. Same BAR0 -> tmv_host map; its DMA movers and Txs are left unconnected here.
if {[string equal $sys "pcie3_sys"]} {
    clk_src clk_r 100000000
    set p pcie1
    set r xcvr_reconfig_1
    add_instance $p altera_pcie_256_hip_avmm
    foreach {k v} {lane_mask_hwtcl x8  gen123_lane_rate_mode_hwtcl {Gen3 (8.0 Gbps)}
                   app_interface_width_hwtcl 256  pll_refclk_freq_hwtcl {100 MHz}
                   bar0_type_hwtcl 32  bar2_type_hwtcl 32  bar4_type_hwtcl 32  class_code_hwtcl 1179648  vendor_id_hwtcl 4466
                   device_id_hwtcl 167  subsystem_vendor_id_hwtcl 418  subsystem_device_id_hwtcl 3} {
        set_instance_parameter_value $p $k $v
    }
    # Reconfig controller + driver as in Intel's pcie_de_ep_dma_g3x8 example: 11 interfaces
    # (8 lanes + 3 PLLs), analog + ADCE on; the driver retunes RX when the rate steps to Gen3.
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
    # busy feeds both the driver and our npor hold-off: export both ends, joined in tmv_board.sv
    add_interface ${p}_reconfig_busy conduit end
    set_interface_property ${p}_reconfig_busy EXPORT_OF $r.reconfig_busy
    add_interface drv_reconfig_busy conduit end
    set_interface_property drv_reconfig_busy EXPORT_OF $d.reconfig_busy
    add_connection clk_r.clk $r.mgmt_clk_clk
    add_connection clk_r.clk_reset $r.mgmt_rst_reset
    add_connection $p.reconfig_to_xcvr $r.reconfig_to_xcvr
    add_connection $r.reconfig_from_xcvr $p.reconfig_from_xcvr
    add_connection $p.Rxm_BAR0 xbr.s0
    # Intel's DMA layout (pcie_de_ep_dma_g3x8): BAR2 = descriptor controller, BAR4 = 32 KB
    # 256-bit RAM that the Read/Write Data Movers fill and drain, for a host<->card DMA speed test.
    add_instance m3 altera_avalon_onchip_memory2
    foreach {k v} {dataWidth 256 dualPort true memorySize 32768 singleClockOperation false
                   initMemContent false slave1Latency 1 slave2Latency 1} {
        set_instance_parameter_value m3 $k $v
    }
    add_instance dc3 dma_control
    set_instance_parameter_value dc3 DMA_WIDTH 256
    foreach i {m3.clk1 m3.clk2 dc3.clock} { add_connection $p.coreclkout $i }
    foreach i {m3.reset1 m3.reset2 dc3.Resetn} { add_connection $p.nreset_status $i }
    foreach {src dst base} {Rxm_BAR4 m3.s1 0x0  dma_rd_master m3.s1 0x0  dma_wr_master m3.s2 0x0
                            Rxm_BAR2 dc3.RdDCS_slave 0x0  Rxm_BAR2 dc3.WrDCS_slave 0x100
                            dma_rd_master dc3.RdDTS_slave 0x01000000  dma_rd_master dc3.WrDTS_slave 0x01002000} {
        add_connection $p.$src $dst
        set_connection_parameter_value $p.$src/$dst baseAddress $base
    }
    add_connection dc3.RdDMA_Tx $p.rd_ast_rx
    add_connection $p.rd_ast_tx dc3.RdDMA_Rx
    add_connection dc3.WrDMA_Tx $p.wr_ast_rx
    add_connection $p.wr_ast_tx dc3.WrDMA_Rx
    foreach m {WrDCM_Master RdDCM_Master} {
        add_connection dc3.$m $p.Txs
        set_connection_parameter_value dc3.$m/$p.Txs baseAddress 0x0
    }
    add_connection dc3.MsiInterface $p.MSI_Interface
    set_connection_parameter_value $p.Rxm_BAR0/xbr.s0 baseAddress 0x00000000
    foreach {ifc pin} {hip_ctrl hip_ctrl hip_serial hip_serial npor npor refclk refclk
                       hip_status hip_status hip_currentspeed hip_currentspeed} {
        add_interface ${p}_$ifc conduit end
        set_interface_property ${p}_$ifc EXPORT_OF $p.$pin
    }
    foreach ifc {hip_currentspeed hip_status_drv} {
        add_interface drv_$ifc conduit end
        set_interface_property drv_$ifc EXPORT_OF $d.$ifc
    }
}
save_system $sys.qsys
