#!/bin/bash
# Program an image N times, record the trained link each time, then restore the live aa_card + :8090.
set -u
SOF=${1:?sof}; N=${2:-5}
D=$HOME/aa_card; BDF=0000:00:10.0
Q=$HOME/opt/quartus-25.1/quartus
export QUARTUS_ROOTDIR=$Q PATH=$Q/bin:$Q/sopc_builder/bin:$PATH LC_ALL=C
lnk() { sudo lspci -s 00:10.0 -vv | grep -oE "LnkSta:\s+Speed [0-9.]+GT/s, Width x[0-9]+" | sed 's/LnkSta:\s*//'; }
rst() { echo 1 | sudo tee /sys/bus/pci/devices/$BDF/reset >/dev/null; sudo setpci -s 00:10.0 COMMAND=0x0006; }
systemctl --user stop aa-fpga-server 2>/dev/null; pkill -f "aa_card/aa_server.py"; sleep 2; sudo pkill -f "aa_pcie daemon"; sleep 1
for i in $(seq 1 $N); do
  quartus_pgm -c 1 -m jtag -o "p;$SOF@1" >/dev/null 2>&1 || { echo "load $i: pgm FAILED"; continue; }
  sleep 2; rst; sleep 1; a=$(lnk); rst; sleep 1; b=$(lnk)
  echo "load $i: $a | after reset: $b"
done
cd $D && unset SOF && ./bringup_card.sh $BDF 1 2>&1 | grep -E "^ok   \[5\]|^FAIL|PASS:"
# bringup runs test-ddr3, which overwrites the model in DDR3: reload it before serving
sudo -n $D/aa_pcie load-full $D/e3-t4-2b-sft_fpga | tail -2
systemctl --user start aa-fpga-server
sleep 25; curl -s -m5 localhost:8090/v1/models | grep -q awake && echo ":8090 back up" || echo ":8090 NOT up"
