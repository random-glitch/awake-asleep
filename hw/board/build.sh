#!/bin/bash
# Build a tmv card-test image on the dev desktop (Quartus 25.1std, licensed there), ~40 min.
#   ./build.sh        JTAG only   -> ${AA_BUILD_DIR:-./build/hw}/board/tmv_board.sof
#   ./build.sh pcie   JTAG + PCIe -> ${AA_BUILD_DIR:-./build/hw}/pcie/tmv_pcie.sof
#   ./build.sh pcie3  Gen3 x8 probe (256-bit DMA core) -> .../hw/pcie3/tmv_pcie3.sof
set -euo pipefail
cd "$(dirname "$0")"
B=$PWD
export PATH="${QUARTUS_ROOTDIR:+${QUARTUS_ROOTDIR}/bin:${QUARTUS_ROOTDIR}/sopc_builder/bin:}$PATH"
export PATH=$QUARTUS_ROOTDIR/sopc_builder/bin:$PATH
P=${AA_BUILD_DIR:-./build/hw}
if [ "${1:-}" = pcie ] || [ "${1:-}" = pcie3 ]; then
    if [ "$1" = pcie3 ]; then sys=pcie3_sys rev=tmv_pcie3 G=$P/pcie3_gen
    else sys=pcie_sys rev=tmv_pcie G=$P/pcie_gen; fi
    ./mk_sv_hip.sh $G/ipshadow
    SP="$G/ipshadow/altera_pcie/sv_hip/*,$QUARTUS_ROOTDIR/../ip/altera/altera_pcie/altera_pcie_hip_256_avmm/dynamic_controller/*,\$"
    # Quartus's database fuses off the right-side HIP (pcie1, X202_Y12, which faces lanes 0..7
    # of the x16 slot on Storey Peak / 5SGSKF40I3LNAC). The shim re-enables it
    # (github ruurdk/azure-fpga storey-peak/sv_second_pcie_hip).
    gcc -shared -fPIC -o $P/sv_hip2_preload.so sv_hip2_preload.c -ldl
    export LD_PRELOAD=$P/sv_hip2_preload.so
else
    sys=jtag_sys rev=tmv_board G=$P/board_gen SP='$'
fi
mkdir -p $G
(cd $G && rm -rf $sys $sys.qsys \
   && qsys-script --search-path="$SP" --cmd="set sys $sys; set here $B" --script=$B/make_qsys.tcl \
   && qsys-generate $sys.qsys --search-path="$SP" --synthesis=VERILOG --part=5SGSMD5K2F40I3L)
quartus_sh --flow compile $rev -c $rev
