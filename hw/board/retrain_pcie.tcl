# Retrain Catapult v2 PCIe link to full slot width (Gen2 x4/x8) after hot JTAG .sof reload
# by pulsing CTRL[3] (pcie_rst) over the on-chip JTAG-to-Avalon master.
# Usage on the FPGA host:
#   Q=$HOME/opt/quartus-25.1/quartus
#   export QUARTUS_ROOTDIR=$Q PATH=$Q/bin:$Q/sopc_builder/bin:$PATH LC_ALL=C
#   system-console -cli -disable_readline --script=$PWD/retrain_pcie.tcl </dev/null   (absolute path;
#     without -disable_readline and no tty it silently runs nothing)
#   echo 1 | sudo tee /sys/bus/pci/devices/0000:00:10.0/reset >/dev/null
#   sudo setpci -s 00:10.0 COMMAND=0x0006
foreach mp [get_service_paths master] {
    if {[string match "*phy_*/master" $mp]} {
        open_service master $mp
        set id [master_read_32 $mp 0x0 1]
        if {[string match "0xaa0600*" $id]} {
            puts "Found aa_host ($id) at $mp"
            puts "  EXT before: [master_read_32 $mp 0x18 1]"
            master_write_32 $mp 0x40 0x8
            after 200
            master_write_32 $mp 0x40 0x0
            after 1000
            puts "  EXT after : [master_read_32 $mp 0x18 1]"
        }
        close_service master $mp
    }
}
