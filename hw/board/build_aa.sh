#!/bin/bash
# Build the full Catapult v2 Awake-Asleep 6-layer e2-t4 card image on the build workstation (Quartus 25.1std).
# Output: ${AA_BUILD_DIR:-./build/hw}/aa_card/aa_card.sof
#   ./build_aa.sh gen3      Gen3 x8 DDR3-1600 (200 MHz) -> .../hw/aa_card3/aa_card3.sof
#   ./build_aa.sh gen3_1333 Gen3 x8 DDR3-1333 (166.7 MHz, clk_r=125 MHz) -> .../hw/aa_card3_1333/aa_card3.sof
set -euo pipefail
cd "$(dirname "$0")"
B=$PWD
export PATH="${QUARTUS_ROOTDIR:+${QUARTUS_ROOTDIR}/bin:${QUARTUS_ROOTDIR}/sopc_builder/bin:}$PATH"
export PATH=$QUARTUS_ROOTDIR/sopc_builder/bin:$PATH

P=${AA_BUILD_DIR:-./build/hw}
REV=aa_card G=$P/aa_gen W=$P/aa_build OUT=$P/aa_card GEN3=0
QSYS_EXTRA=""
CLK_R_125=0
case "${1:-}" in
    gen3)
        REV=aa_card3 G=$P/aa_gen3 W=$P/aa_build3 OUT=$P/aa_card3 GEN3=1
        ;;
    gen3_1333)
        REV=aa_card3 G=$P/aa_gen3_1333 W=$P/aa_build3_1333 OUT=$P/aa_card3_1333 GEN3=1
        QSYS_EXTRA="; set mem_clk_freq 666.667; set mem_tcl 10; set mem_wtcl 7; set clk_r_freq 125000000"
        CLK_R_125=1
        ;;
esac
mkdir -p "$G" "$W" "$OUT"

# 1. Restore Stratix V PCIe HIP IP shadow + preload shim for right-side HIP (pcie1)
./mk_sv_hip.sh "$G/ipshadow"
SP="$G/ipshadow/altera_pcie/sv_hip/*,\$"
[ $GEN3 = 1 ] && SP="$G/ipshadow/altera_pcie/sv_hip/*,$QUARTUS_ROOTDIR/../ip/altera/altera_pcie/altera_pcie_hip_256_avmm/dynamic_controller/*,\$"
gcc -shared -fPIC -o "$P/sv_hip2_preload.so" sv_hip2_preload.c -ldl
export LD_PRELOAD="$P/sv_hip2_preload.so"

# 2. Generate aa_sys Qsys (DDR3 EMIF + PCIe + xcvr_reconfig + JTAG + 512b bridge)
if [ "${SKIP_QSYS:-0}" != 1 ] || [ ! -f "$G/aa_sys/synthesis/aa_sys.qip" ]; then
    (cd "$G" && rm -rf aa_sys aa_sys.qsys \
        && qsys-script --search-path="$SP" \
            --cmd="set here $B; set ref ${REF_QSYS:-qsys/system_ref.qsys}; set out $G; set gen3 $GEN3$QSYS_EXTRA" \
            --script="$B/make_aa_qsys.tcl" \
        && qsys-generate aa_sys.qsys --search-path="$SP" --synthesis=VERILOG --part=5SGSMD5K2F40I3L)
fi

# 3. Copy QPF/QSF into scratch build dir (UniPHY pin_assignments.tcl appends to QSF)
cp -f "$B/$REV.qpf" "$B/$REV.qsf" "$W/"
if [ "$OUT" != "$P/$REV" ]; then
    sed -i "s|PROJECT_OUTPUT_DIRECTORY .*|PROJECT_OUTPUT_DIRECTORY $OUT|" "$W/$REV.qsf"
    sed -i "s|$P/aa_gen3/aa_sys/synthesis/aa_sys.qip|$G/aa_sys/synthesis/aa_sys.qip|" "$W/$REV.qsf"
fi
if [ "$CLK_R_125" = 1 ]; then
    sed -i '/GLOBAL_SIGNAL "GLOBAL CLOCK" -to clk_r_reg/d' "$W/$REV.qsf"
    sed -i '/VERILOG_MACRO "AA_PCIE3=1"/a set_global_assignment -name VERILOG_MACRO "AA_CLK_R_125=1"' "$W/$REV.qsf"
fi
[ "${QSYS_ONLY:-0}" = 1 ] && exit 0
cd "$W"

# 4. Analysis & Synthesis -> UniPHY DDR3 pin/IO/OCT assignments -> Fit -> Assemble -> STA
quartus_map $REV -c $REV
PIN_TCL="$G/aa_sys/synthesis/submodules/aa_sys_ddr3_mem_p0_pin_assignments.tcl"
quartus_sta -t "$PIN_TCL" $REV
quartus_fit $REV -c $REV
quartus_asm $REV -c $REV
quartus_sta $REV -c $REV

ls -lh "$OUT/$REV.sof"
