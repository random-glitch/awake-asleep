#!/bin/bash
# Run ON the build server (card + FT232H JTAG passed through): load the tmv test image over
# JTAG (volatile: a power cycle restores the factory image) and run command files from
# cardtest.py make. Usage: [SKIP_PGM=1] bs_tmv.sh SOF CMD OUT [CMD OUT ...]
# Same JTAG recipe as storey-ddr3's bs_run.sh; the host's catapult-mask-aer unit (see storey-ddr3) masks the
# root port's PCIe errors (an image without PCIe drops the host link).
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
Q=$HOME/opt/quartus-25.1/quartus
export QUARTUS_ROOTDIR=$Q PATH=$Q/bin:$Q/sopc_builder/bin:$PATH LC_ALL=C
SOF=$1; shift
cp -u ~/src/jtag-quartus-ft232h/build/libjtag_hw_otma.so $Q/linux64/
/usr/bin/openocd -f interface/ftdi/um232h.cfg -c "adapter speed 6000; transport select jtag; \
  jtag newtap auto0 tap -irlen 10 -expected-id 0x029070dd; init; exit" 2>&1 | grep -E "tap/device found|Error" || true
jtagconfig
[ "${SKIP_PGM:-0}" = 1 ] || quartus_pgm -c 1 -m jtag -o "p;$SOF@1"
while [ $# -ge 2 ]; do
  system-console -cli -disable_readline --script="$D/tmv_card.tcl" "$(realpath $1)" "$(realpath -m $2)" \
    </dev/null 2>&1 | grep -E "(tmv_host|done|ERROR)" || true
  shift 2
done
