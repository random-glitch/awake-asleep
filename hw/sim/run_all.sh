#!/usr/bin/env bash
# Run all bit-exact Design A RTL unit & integration simulations against aa/intref.py.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-python3}"
OUT="${OUT:-/tmp/aa_sim}"
RUN="${RUN:-e2-t2}"
RUN4="${RUN4:-e2-t4}"
mkdir -p "$OUT"

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$ROOT"

echo "=== 1. fx_ops (isqrt, rdiv, rdiv_vec, lut16, lut20) ==="
"$PY" hw/sim/gen_fx.py --out "$OUT/fx"
iverilog -g2012 -I "$OUT/fx" -I hw/rtl -o "$OUT/tb_fx" hw/sim/tb_fx.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
(cd "$OUT/fx" && vvp "$OUT/tb_fx")

echo "=== 2. pkm_router (36 heads from $RUN + tie/edge cases) ==="
"$PY" hw/sim/gen_pkm.py --run "$RUN" --out "$OUT/pkm"
iverilog -g2012 -I "$OUT/pkm" -I hw/rtl -o "$OUT/tb_pkm" hw/sim/tb_pkm.sv hw/rtl/pkm_router.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
(cd "$OUT/pkm" && vvp "$OUT/tb_pkm")

echo "=== 3. gdr_head (SB=10 L2 H1 & SB=8 L5 H3 from $RUN) ==="
"$PY" hw/sim/gen_mixer.py --run "$RUN" --layer 2 --head 1 --ntok 8 --sb 10 --out "$OUT/mix10"
iverilog -g2012 -I "$OUT/mix10" -I hw/rtl -o "$OUT/tb_mix10" hw/sim/tb_mixer.sv hw/rtl/gdr_mixer.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
(cd "$OUT/mix10" && vvp "$OUT/tb_mix10")

"$PY" hw/sim/gen_mixer.py --run "$RUN" --layer 5 --head 3 --ntok 8 --sb 8 --out "$OUT/mix8"
iverilog -g2012 -I "$OUT/mix8" -I hw/rtl -o "$OUT/tb_mix8" hw/sim/tb_mixer.sv hw/rtl/gdr_mixer.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
(cd "$OUT/mix8" && vvp "$OUT/tb_mix8")

echo "=== 4. fx_norm_quant (norm_codes & plain_codes, N=1..768) ==="
"$PY" hw/sim/gen_norm_quant.py --run "$RUN" --out "$OUT/nq"
iverilog -g2012 -I "$OUT/nq" -I hw/rtl -o "$OUT/tb_nq" hw/sim/tb_norm_quant.sv hw/rtl/fx_norm_quant.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
(cd "$OUT/nq" && vvp "$OUT/tb_nq")

echo "=== 5. expert_acc + ddr3_expert_fetch (VB=2 $RUN, VB=4 D=768, VB=4 $RUN4) ==="
"$PY" hw/sim/gen_expert_acc.py --run "$RUN" --val-bits 2 --d 512 --lanes 32 --out "$OUT/exp2"
iverilog -g2012 -I "$OUT/exp2" -I hw/rtl -o "$OUT/tb_exp2" hw/sim/tb_expert_acc.sv hw/rtl/expert_acc.sv hw/rtl/sdp_ram.sv
(cd "$OUT/exp2" && vvp "$OUT/tb_exp2")
iverilog -g2012 -I "$OUT/exp2" -I hw/rtl -o "$OUT/tb_ddr2" hw/sim/tb_ddr3_fetch.sv hw/rtl/ddr3_expert_fetch.sv hw/rtl/expert_acc.sv hw/rtl/sdp_ram.sv
(cd "$OUT/exp2" && vvp "$OUT/tb_ddr2")

"$PY" hw/sim/gen_expert_acc.py --val-bits 4 --d 768 --lanes 32 --out "$OUT/exp4_768"
iverilog -g2012 -I "$OUT/exp4_768" -I hw/rtl -o "$OUT/tb_exp4_768" hw/sim/tb_expert_acc.sv hw/rtl/expert_acc.sv hw/rtl/sdp_ram.sv
(cd "$OUT/exp4_768" && vvp "$OUT/tb_exp4_768")
iverilog -g2012 -I "$OUT/exp4_768" -I hw/rtl -o "$OUT/tb_ddr4_768" hw/sim/tb_ddr3_fetch.sv hw/rtl/ddr3_expert_fetch.sv hw/rtl/expert_acc.sv hw/rtl/sdp_ram.sv
(cd "$OUT/exp4_768" && vvp "$OUT/tb_ddr4_768")

if [ -f "${AA_DATA_DIR:-./data}/runs/$RUN4/ckpt.pt" ]; then
    "$PY" hw/sim/gen_expert_acc.py --run "$RUN4" --val-bits 4 --d 512 --lanes 32 --out "$OUT/exp4_real"
    iverilog -g2012 -I "$OUT/exp4_real" -I hw/rtl -o "$OUT/tb_exp4_real" hw/sim/tb_expert_acc.sv hw/rtl/expert_acc.sv hw/rtl/sdp_ram.sv
    (cd "$OUT/exp4_real" && vvp "$OUT/tb_exp4_real")
    iverilog -g2012 -I "$OUT/exp4_real" -I hw/rtl -o "$OUT/tb_ddr4_real" hw/sim/tb_ddr3_fetch.sv hw/rtl/ddr3_expert_fetch.sv hw/rtl/expert_acc.sv hw/rtl/sdp_ram.sv
    (cd "$OUT/exp4_real" && vvp "$OUT/tb_ddr4_real")
fi

if [ "${1:-}" = "--layer" ] && [ -f "${AA_DATA_DIR:-./data}/runs/$RUN4/ckpt.pt" ]; then
    echo "=== 6. aa_layer (full end-to-end 4 tokens on real $RUN4 L2) ==="
    "$PY" hw/sim/gen_layer.py --run "$RUN4" --layer 2 --ntok 4 --units 16 --sb 10 --out "$OUT/layer_e2t4"
    iverilog -g2012 -I "$OUT/layer_e2t4" -I hw/rtl -o "$OUT/tb_layer" \
        hw/sim/tb_layer.sv hw/rtl/aa_layer.sv hw/rtl/young_match.sv hw/rtl/tmv.sv hw/rtl/fx_norm_quant.sv \
        hw/rtl/gdr_mixer.sv hw/rtl/pkm_router.sv hw/rtl/ddr3_expert_fetch.sv \
        hw/rtl/expert_acc.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
    (cd "$OUT/layer_e2t4" && vvp "$OUT/tb_layer")
fi

if [ "${1:-}" = "--young" ] && [ -f "${AA_DATA_DIR:-./data}/runs/$RUN4/ckpt.pt" ]; then
    echo "=== 6. aa_layer + young neurons (4 tokens on real $RUN4 L2, young lookup + fetch round + trace) ==="
    "$PY" hw/sim/gen_layer.py --run "$RUN4" --layer 2 --ntok 4 --units 16 --sb 10 --young 48 --out "$OUT/layer_young"
    iverilog -g2012 -I "$OUT/layer_young" -I hw/rtl -o "$OUT/tb_layer_young" \
        hw/sim/tb_layer.sv hw/rtl/aa_layer.sv hw/rtl/young_match.sv hw/rtl/tmv.sv hw/rtl/fx_norm_quant.sv \
        hw/rtl/gdr_mixer.sv hw/rtl/pkm_router.sv hw/rtl/ddr3_expert_fetch.sv \
        hw/rtl/expert_acc.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
    (cd "$OUT/layer_young" && vvp "$OUT/tb_layer_young")
fi

if [ "${1:-}" = "--full" ] && [ -f "${AA_DATA_DIR:-./data}/runs/$RUN4/ckpt.pt" ]; then
    echo "=== 6. aa_layer multi-layer (full 6-layer end-to-end 3 tokens on real $RUN4) ==="
    "$PY" hw/sim/gen_layer.py --run "$RUN4" --layer 0 --nlayers 6 --ntok 3 --units 16 --sb 10 --out "$OUT/full_e2t4"
    iverilog -g2012 -I "$OUT/full_e2t4" -I hw/rtl -o "$OUT/tb_full" \
        hw/sim/tb_layer.sv hw/rtl/aa_layer.sv hw/rtl/young_match.sv hw/rtl/tmv.sv hw/rtl/fx_norm_quant.sv \
        hw/rtl/gdr_mixer.sv hw/rtl/pkm_router.sv hw/rtl/ddr3_expert_fetch.sv \
        hw/rtl/expert_acc.sv hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
    (cd "$OUT/full_e2t4" && vvp "$OUT/tb_full")
fi

echo "=== 7. young_match (young-neuron lookup vs aa/young_card.py, 3 seeds) ==="
mkdir -p "$OUT/young"
"$PY" hw/sim/gen_young.py --out "$OUT/young" --seed 7
iverilog -g2012 -I "$OUT/young" -I hw/rtl -o "$OUT/tb_young" hw/sim/tb_young.sv hw/rtl/young_match.sv \
    hw/rtl/fx_ops.sv hw/rtl/sdp_ram.sv
for s in 7 1 2; do
    "$PY" hw/sim/gen_young.py --out "$OUT/young" --seed $s
    (cd "$OUT/young" && vvp "$OUT/tb_young" | tee /dev/stderr | grep -q PASS)
done

echo "ALL DESIGN-A RTL SIMULATIONS PASSED!"
