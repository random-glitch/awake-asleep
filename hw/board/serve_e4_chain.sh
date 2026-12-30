#!/bin/bash
# Serve e4 (18 layers) across three cards on :8090, in place of e3-sft.
#
#   serve_e4_chain.sh <res0>,<res1>,<res2>     (resource0 paths in chain order; card k gets L6k-6k+6)
#   serve_e4_chain.sh --back                   (stop it and put e3-sft back on one card)
#
# Each card is verified bit-exact on its slice before loading (aa_chain_load.sh); the slices'
# hand-off vectors are identical by construction, so the chain reproduces the PC int reference.
# Dry run on one card: list the same resource three times (wrong text, real path and timing).
set -euo pipefail
D=$HOME/aa_card; cd $D
R=${AA_RUN:-e4-t4-2b-sft}   # which packed run to serve: $D/${R}_fpga-L0-6 etc.
stop_all() { systemctl --user stop aa-fpga-server aa-fpga-e4 2>/dev/null || true; sleep 2
             sudo -n pkill -f "aa_pcie daemon" 2>/dev/null || true; sleep 1; }
if [ "${1:-}" = "--back" ]; then stop_all; exec ./reload_serve.sh; fi
[ $# -eq 1 ] || { sed -n 2,10p "$0"; exit 2; }
stop_all
# aa_pack leaves out the tokenizer; it is shared by every e4 run, and only slice 0 (the server's) needs it
[ -e $D/${R}_fpga-L0-6/vocab.json ] || cp $D/e4-t4-2b-sft_fpga-L0-6/{vocab.json,tokenizer.json} $D/${R}_fpga-L0-6/
./aa_chain_load.sh "$1" $D/${R}_fpga-L0-6 $D/${R}_fpga-L6-12 $D/${R}_fpga-L12-18
systemd-run --user --unit aa-fpga-e4 --collect /usr/bin/python3 -u $D/aa_server.py \
    --bundle $D/${R}_fpga-L0-6 --bin $D/aa_pcie --host 0.0.0.0 --port 8090 --resources "$1"
sleep 10; systemctl --user is-active aa-fpga-e4
curl -s -m60 localhost:8090/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt":"The capital of France is","max_tokens":12,"temperature":0}' | head -c 400; echo
