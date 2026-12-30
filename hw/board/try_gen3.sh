#!/bin/bash
# Bring up aa_card3 (Gen3 x8, 256-bit DMA core), reload the model and restart :8090.
# Falls back to v6 (Gen2 x8) on any bring-up failure. Volatile JTAG load only, never flash.
D=$HOME/aa_card; BDF=0000:00:10.0; SOF3=${SOF3:-$D/aa_card3.sof}
systemctl --user stop aa-fpga-server 2>/dev/null; sleep 2; sudo pkill -f "aa_pcie daemon"; sleep 1
cd $D
if SOF=$SOF3 ./bringup_card.sh $BDF 1 > $D/bringup-gen3.log 2>&1; then echo "GEN3 PASS"; G=1
else echo "GEN3 FAIL -> back to v6"; G=0; ./bringup_card.sh $BDF 1 > $D/bringup-v6-restore.log 2>&1; fi
grep -E "^(ok|FAIL)|MB/s|GB/s" $D/bringup-gen3.log | cut -c1-170
sudo lspci -s ${BDF#0000:} -vv | grep -oE "LnkSta:\s+Speed [0-9.]+GT/s[^,]*, Width x[0-9]+"
t0=$(date +%s.%N); sudo -n $D/aa_pcie load-full $D/e3-t4-2b-sft_fpga 2>&1 | tail -2; echo "load-full $(echo "$(date +%s.%N) - $t0" | bc) s"
systemctl --user start aa-fpga-server; sleep 25
curl -s -m60 localhost:8090/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":12,"temperature":0}' | head -c 300; echo
