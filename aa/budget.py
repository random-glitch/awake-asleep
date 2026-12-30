"""On-chip RAM budget of a preset against the Catapult v2's Stratix V (5SGSMD5K2F40I3L).

    python -m aa.budget --preset a --state-bits 8

Counts what design A keeps in M20K, from the model's own parameter shapes, in the formats the
card uses: trits 5 to a byte in 40-bit words (25 a word), one 16-bit scale per row, 16-bit
small vectors, 25-bit tables of 2,049 entries. The state is block floating point: b-bit words
plus a 5-bit shift per row of dv (aa/statebits.py measures what b costs in loss).
"""
import argparse
import math

import torch

from aa.model import PRESETS, AwakeAsleep

M20K_BITS = 2014 * 20480           # 41,246,720, from the Quartus fit report
LUT_N, LUT_W = 2049, 26            # 26-bit signed: decay F24 reaches exact 2^24 = 16,777,216


def tern(rows, cols):
    return rows * math.ceil(cols / 25) * 40 + rows * 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="a")
    ap.add_argument("--state-bits", type=int, default=8)
    ap.add_argument("--buffers-mbit", type=float, default=1.0,
                    help="EMIF FIFOs, expert-read buffer, activations (assumed)")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. dv=128 pk=724")
    ap.add_argument("--computed-decay", action="store_true",
                    help="decay = exp table of A * softplus(z + dt_bias): shared tables, no per-head table")
    a = ap.parse_args()
    from dataclasses import replace
    c = replace(PRESETS[a.preset], **{k: int(v) for k, v in (kv.split("=") for kv in a.set)})
    with torch.device("meta"):            # shapes only: the expert table would be ~19 GB
        m = AwakeAsleep(c)
    rows = {}

    def add(k, bits):
        rows[k] = rows.get(k, 0) + bits

    for n, p in m.named_parameters():
        part = n.split(".")
        if part[0] == "emb" or n.endswith("mem.values"):
            continue                                       # DDR3
        if n.endswith("mem.subkeys"):
            add("router sub-keys", tern(p.shape[0] * p.shape[1] * p.shape[2], p.shape[3]))
        elif n.endswith("mem.query.weight"):
            add("router query", tern(*p.shape))
        elif ".mix." in n and n.endswith(".weight") and p.dim() == 2:
            add("mixer matrices (q k v a b g o)", tern(*p.shape))
        elif n.endswith(("A_log", "dt_bias")):
            if n.endswith("A_log") and not a.computed_decay:
                add("decay tables (one per head)", p.numel() * LUT_N * LUT_W)
        else:
            add("conv taps, norms", p.numel() * 16)
    add("shared tables (sigmoid, exp, silu x2)", 4 * LUT_N * LUT_W)
    if a.computed_decay:
        add("softplus table (computed decay)", LUT_N * LUT_W)
    add("output cluster head (128 x d int8)", 128 * c.d * 8 + 128 * 16)
    chan = 2 * c.n_head * c.dk + c.n_head * c.dv
    add("conv history (3 taps, 27 bit)", c.n_layer * 3 * chan * 27)
    nstate = c.n_layer * c.n_head * c.dk * c.dv
    add(f"recurrent state ({a.state_bits}-bit + row shift)",
        nstate * a.state_bits + c.n_layer * c.n_head * c.dk * 5)
    add("buffers (assumed)", a.buffers_mbit * 1e6)

    tot = sum(rows.values())
    print(f"preset {a.preset} {' '.join(a.set)}: d={c.d}, {c.n_layer} layers, {c.n_head} heads {c.dk}x{c.dv}, "
          f"pk={c.pk}; state {nstate:,} values")
    print(f"{'item':42s} {'Mbit':>7} {'share':>6}")
    for k, v in sorted(rows.items(), key=lambda kv: -kv[1]):
        print(f"{k:42s} {v / 1e6:7.2f} {v / M20K_BITS:6.1%}")
    print(f"{'total':42s} {tot / 1e6:7.2f} {tot / M20K_BITS:6.1%}  of {M20K_BITS / 1e6:.2f} Mbit M20K")
    print(f"headroom {(M20K_BITS - tot) / 1e6:+.2f} Mbit")


if __name__ == "__main__":
    main()
