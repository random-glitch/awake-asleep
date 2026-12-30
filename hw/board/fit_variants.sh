#!/bin/bash
# A: fit-only with denser register packing; B: full re-synthesis in BALANCED mode. Separate dirs/outputs.
set -uo pipefail
export PATH="${QUARTUS_ROOTDIR:+${QUARTUS_ROOTDIR}/bin:${QUARTUS_ROOTDIR}/sopc_builder/bin:}$PATH"
P=${AA_BUILD_DIR:-./build/hw}
export LD_PRELOAD="$P/sv_hip2_preload.so"
mk() { W=$P/aa_build3_$1 O=$P/aa_card3_$1; rm -rf "$W" "$O"; cp -a $P/aa_build3 "$W"; mkdir -p "$O"
       sed -i "s|^set_global_assignment -name PROJECT_OUTPUT_DIRECTORY .*|set_global_assignment -name PROJECT_OUTPUT_DIRECTORY $O|" "$W/aa_card3.qsf"; }
mk pk; printf "\n" >> $P/aa_build3_pk/aa_card3.qsf; echo 'set_global_assignment -name ALM_REGISTER_PACKING_EFFORT HIGH' >> $P/aa_build3_pk/aa_card3.qsf  # qsf has no final newline: see printf
mk bal; sed -i 's|OPTIMIZATION_MODE "HIGH PERFORMANCE EFFORT"|OPTIMIZATION_MODE BALANCED|' $P/aa_build3_bal/aa_card3.qsf
( cd $P/aa_build3_pk; O=$P/aa_card3_pk
  nice quartus_fit aa_card3 -c aa_card3 > $O/fit.log 2>&1 && nice quartus_asm aa_card3 -c aa_card3 > $O/asm.log 2>&1 \
   && nice quartus_sta aa_card3 -c aa_card3 > $O/sta.log 2>&1; echo "pk exit $?" ) &
( cd $P/aa_build3_bal; O=$P/aa_card3_bal
  nice quartus_map aa_card3 -c aa_card3 > $O/map.log 2>&1 \
   && nice quartus_sta -t $P/aa_gen3/aa_sys/synthesis/submodules/aa_sys_ddr3_mem_p0_pin_assignments.tcl aa_card3 > $O/pin.log 2>&1 \
   && nice quartus_fit aa_card3 -c aa_card3 > $O/fit.log 2>&1 && nice quartus_asm aa_card3 -c aa_card3 > $O/asm.log 2>&1 \
   && nice quartus_sta aa_card3 -c aa_card3 > $O/sta.log 2>&1; echo "bal exit $?" ) &
wait
