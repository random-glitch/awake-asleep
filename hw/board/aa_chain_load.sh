#!/usr/bin/env bash
# Load one model split across a chain of cards, checking each card's slice bit-exact first.
#
#   aa_chain_load.sh <res0,res1,...> <bundle0> <bundle1> ...
#
# bundle k is `aa_pack --full --layers A:B` output for card k; the slices must run 0..N in
# order (checked from each meta.json's layer_range). For each card: `aa_pcie verify` (which
# leaves only the sparse verify slots in DDR3), then `aa_pcie load-full`. Then serve with
#   aa_server.py --bundle <bundle0> --resources <res0,res1,...>
# Bundle 0 also needs vocab.json + tokenizer.json for the server.
#
# This overwrites the model on every listed card: stop aa-fpga-server first.
set -euo pipefail
DIR=$(cd "$(dirname "$0")" && pwd)
[ $# -ge 2 ] || { sed -n 2,12p "$0"; exit 2; }
IFS=, read -r -a RES <<<"$1"; shift
BUN=("$@")
[ ${#RES[@]} -eq ${#BUN[@]} ] || { echo "ERROR: ${#RES[@]} cards but ${#BUN[@]} bundles"; exit 2; }

python3 - "${BUN[@]}" <<'EOF'
import json, sys
prev, total = 0, None
for k, b in enumerate(sys.argv[1:]):
    m = json.load(open(f"{b}/meta.json"))
    la, lb = m.get("layer_range", [0, m["nlayers"]])
    total = m.get("model_layers", m["nlayers"])
    if la != prev:
        sys.exit(f"ERROR: card {k} ({b}) holds layers {la}:{lb}, expected to start at {prev}")
    prev = lb
if prev != total:
    sys.exit(f"ERROR: slices end at layer {prev} but the model has {total}")
print(f"slices cover layers 0:{total} in order")
EOF

for k in "${!RES[@]}"; do
    r=${RES[$k]} b=${BUN[$k]}
    for f in static.bin verify_toks.bin verify_slots.bin experts_full.bin; do
        [ -f "$b/$f" ] || { echo "ERROR: $b/$f missing (pack with --full)"; exit 1; }
    done
    echo "== card $k: $r <- $b"
    out=$(sudo "$DIR/aa_pcie" verify "$b" "$r" 2>&1) || true
    grep -E "PASS|FAIL|ERROR|FPGA engine" <<<"$out"
    grep -q ' 0 total mismatches' <<<"$out" || { echo "ERROR: card $k failed verify"; exit 1; }
    sudo "$DIR/aa_pcie" load-full "$b" "$r" | tail -n 1
done
echo "chain loaded: ${#RES[@]} cards"
