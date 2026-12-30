#!/bin/bash
# One-card dry run of the 3-card e4 chain: load e4 L0-6, serve it as 3 stages on :8091, then restore :8090.
D=$HOME/aa_card; cd $D
R=/sys/bus/pci/devices/0000:00:10.0/resource0
B=$D/e4-t4-2b-sft_fpga-L0-6
systemctl --user stop aa-fpga-server; sleep 2; sudo pkill -f "aa_pcie daemon"; sleep 1
sudo -n ./aa_pcie load-full $B 2>&1 | tail -1
for n in 1 3; do
  RS=$R; [ $n = 3 ] && RS=$R,$R,$R
  python3 -u aa_server.py --bundle $B --bin $D/aa_pcie --port 8091 --resources $RS > dry_$n.log 2>&1 &
  P=$!; for i in $(seq 30); do grep -q "server ready" dry_$n.log && break; sleep 1; done
  head -3 dry_$n.log | cut -c1-220
  curl -s -m60 localhost:8091/v1/completions -H "Content-Type: application/json" \
    -d "{\"prompt\":\"The capital of France is\",\"max_tokens\":200,\"temperature\":0}" | python3 -c "import sys,json; r=json.load(sys.stdin); print(\"stages=$n\", repr(r[\"choices\"][0][\"text\"][:60]), r.get(\"fpga\"))"
  curl -s -m5 localhost:8091/health 2>/dev/null | head -c 300; echo
  kill $P; sleep 2; sudo pkill -f "aa_pcie daemon"; sleep 1
done
echo "== restore e3-sft"; ./reload_serve.sh
