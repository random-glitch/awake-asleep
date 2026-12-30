#!/bin/bash
# Bring up ONE Catapult v2 (Storey Peak) card on the FPGA host and prove it before it joins a chain.
# Volatile JTAG .sof load only: the card's flash (factory image) is never written.
#
#   ~/aa_card/bringup_card.sh <pci_bdf> <jtag_cable> [bundle_dir]
#   e.g. ~/aa_card/bringup_card.sh 0000:00:10.0 1 ~/aa_card/e3-t4-2b-sft_fpga
#
# <pci_bdf>    the card's address on the FPGA host (lspci -D); ensure the PCIe slot is passed through if running in a VM.
# <jtag_cable> the jtagconfig index of THIS card's on-board FT232H (micro-USB on the bracket);
#              with several cards, unplug all but one to learn which index is which card.
# Steps, stopping at the first failure:
#   1 JTAG chain shows the Stratix V (0x029070DD)   2 program aa_card_v6.sof
#   3 vfio config restore + Mem/BusMaster          4 BAR0 ID = 0xAA060004 or 0xAA060005 (state save/load), DDR3 calibrated
#   5 link width/speed (retrain if downgraded)     6 test-ddr3   7 test-dma
#   8 bit-exact 16-token x 6-layer verify against the bundle (0 mismatches)
set -uo pipefail
BDF=${1:?pci bdf, e.g. 0000:00:10.0}; CABLE=${2:?jtag cable index}
BUNDLE=${3:-$HOME/aa_card/e3-t4-2b-sft_fpga}
DIR=$HOME/aa_card; SOF=${SOF:-$DIR/aa_card_v6.sof}; RES=/sys/bus/pci/devices/$BDF/resource0
Q=$HOME/opt/quartus-25.1/quartus
export QUARTUS_ROOTDIR=$Q PATH=$Q/bin:$Q/sopc_builder/bin:$PATH LC_ALL=C
LOG=$DIR/bringup-${BDF//:/_}-$(date +%Y%m%d-%H%M%S).log
exec > >(tee "$LOG") 2>&1
fail() { echo "FAIL [$1]: $2"; echo "log: $LOG"; exit 1; }
ok() { echo "ok   [$1] $2"; }

[ -e "/sys/bus/pci/devices/$BDF" ] || fail 0 "no PCI device $BDF in this VM (verify PCIe passthrough/slot visibility)"
echo "card $BDF  cable $CABLE  bundle $BUNDLE  $(date -Is)"

# 1. JTAG
jc=$(jtagconfig 2>/dev/null | awk -v c="$CABLE" '$1==c")"{p=1;next} /^[0-9]+\)/{p=0} p')
grep -q 029070DD <<<"$jc" || fail 1 "cable $CABLE has no 029070DD Stratix V: $(jtagconfig 2>&1 | tr '\n' ' ')"
ok 1 "cable $CABLE: $(head -n1 <<<"$jc" | xargs)"

# 2. program (SRAM only)
quartus_pgm -c "$CABLE" -m jtag -o "p;$SOF@1" >/dev/null 2>&1 || fail 2 "quartus_pgm failed"
ok 2 "programmed $(basename "$SOF")"

# 3. PCIe config restore after the hot reload (reset leaves Mem- disabled)
echo 1 | sudo tee "/sys/bus/pci/devices/$BDF/reset" >/dev/null
sudo setpci -s "$BDF" COMMAND=0x0006
ok 3 "config restored, Mem+BusMaster on"

# 4. identity + DDR3 calibration
st=$(sudo "$DIR/aa_pcie" status "$RES" 2>&1); echo "$st"
grep -qE 'ID=0xaa06000[4567]' <<<"$st" || fail 4 "BAR0 ID is not 0xaa060004..7"
grep -q 'cal_ok=1 cal_fail=0' <<<"$st" || fail 4 "DDR3 not calibrated"
ok 4 "aa_card v5b, DDR3 calibrated"

# 5. link: the slot is x8-capable. 2026-12-15 the first card only trains x1 (Gen2 x1 = ~246 MB/s DMA)
#    after a hot JTAG load; a cold power-up may train wider, so record what each card gets.
lnk() { sudo "$DIR/aa_pcie" status "$RES" | grep -o 'Gen[0-9] x[0-9]*'; }  # the card's own LTSSM view
l=$(lnk)
if [ "${l%% *}" = "Gen1" ]; then
    echo "link downgraded ($l): retraining via JTAG pcie_rst pulse"
    # retrain_pcie.tcl pulses every aa_host it finds; harmless on already-trained cards.
    # -disable_readline + </dev/null: without a tty, system-console otherwise skips the script
    # silently. Each pulse lands on Gen1 or Gen2 at random, so pulse until Gen2.
    for _ in 1 2 3 4; do
        system-console -cli -disable_readline --script="$DIR/retrain_pcie.tcl" </dev/null >/dev/null 2>&1
        echo 1 | sudo tee "/sys/bus/pci/devices/$BDF/reset" >/dev/null
        sudo setpci -s "$BDF" COMMAND=0x0006
        sudo "$DIR/aa_pcie" status "$RES" | grep -q 'Gen2' && break
    done
    l=$(lnk)
fi
echo "link: $l"; ok 5 "link $l (warn only: Gen1 x1 still works, just slower to load)"

# 6-8. memory, DMA, bit-exact inference
sudo "$DIR/aa_pcie" test-ddr3 "$RES" | tail -n 3 || fail 6 "DDR3 test"
ok 6 "DDR3 random 512-bit beats"
sudo "$DIR/aa_pcie" test-dma "$RES" | tail -n 3 || fail 7 "DMA test"
ok 7 "bus-master DMA"
v=$(sudo "$DIR/aa_pcie" verify "$BUNDLE" "$RES" 2>&1); rc=$?; tail -n 5 <<<"$v"
[ $rc -eq 0 ] && grep -q ' 0 total mismatches' <<<"$v" || fail 8 "verify rc=$rc, not 0 total mismatches"
ok 8 "bit-exact vs $(basename "$BUNDLE")"
echo "PASS: card $BDF (cable $CABLE) ready for the chain. log: $LOG"
