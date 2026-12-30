#!/bin/bash
# Re-fit the already-synthesised Gen3 card build with other fitter seeds, in parallel copies.
#   ./seed_sweep.sh 2 3 4 5   -> .../hw/aa_card3_s<N>/aa_card3.sof + .sta.summary each
set -uo pipefail
export PATH="${QUARTUS_ROOTDIR:+${QUARTUS_ROOTDIR}/bin:${QUARTUS_ROOTDIR}/sopc_builder/bin:}$PATH"
P=${AA_BUILD_DIR:-./build/hw}
export LD_PRELOAD="$P/sv_hip2_preload.so"
for s in "$@"; do
  (
    W=$P/aa_build3_s$s O=$P/aa_card3_s$s
    rm -rf "$W" "$O"; cp -a $P/aa_build3 "$W"; mkdir -p "$O"
    sed -i "s|^set_global_assignment -name PROJECT_OUTPUT_DIRECTORY .*|set_global_assignment -name PROJECT_OUTPUT_DIRECTORY $O|" "$W/aa_card3.qsf"
    cd "$W" && nice quartus_fit aa_card3 -c aa_card3 --seed=$s > $O/fit.log 2>&1 \
      && nice quartus_asm aa_card3 -c aa_card3 > $O/asm.log 2>&1 \
      && nice quartus_sta aa_card3 -c aa_card3 > $O/sta.log 2>&1
    echo "seed $s exit $?"
  ) &
done
wait
for s in "$@"; do
  f=$P/aa_card3_s$s/aa_card3.sta.summary
  [ -f $f ] && echo "seed $s worst: $(grep -A1 "Setup" $f | grep Slack | sort -t: -k2 -g | head -1)"
done
