"""Test vectors for hw/rtl/tmv.sv from aa/intref.py's own ILin, so the RTL is checked against
the integer reference itself.

    python hw/sim/gen_tmv.py --run toy-pk-ternary --out /tmp/tmv   # real layer + real activations
    python hw/sim/gen_tmv.py --random --cols 768 --rows 203 --out /tmp/tmv

Writes params.svh (for the testbench), weights/scales/codes/expect .hex.
"""
import argparse
import math
import os

import numpy as np

import aa.intref as I


def pack_word(trits):
    """25 trits -> 40-bit int: byte b = sum_i (t[5b+i] + 1) * 3^i."""
    t = np.zeros(25, dtype=np.int64)
    t[:len(trits)] = trits
    w = 0
    for b in range(5):
        byte = sum(int(t[5 * b + i] + 1) * 3 ** i for i in range(5))
        w |= byte << (8 * b)
    return w


def from_run(run, layer, mat, ntok):
    import torch
    from aa.model import AwakeAsleep, Config
    from aa.train import ROOT
    ck = torch.load(f"{ROOT}/runs/{run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    im = I.IntModel(model)
    lin, L = im.layers[layer][mat], im.layers[layer]
    import json
    args = json.load(open(f"{ROOT}/runs/{run}/meta.json"))["args"]
    val = np.memmap(args.get("val", f"{ROOT}/data/val.bin"), dtype=np.uint16, mode="r")
    idx = np.asarray(val[1000:1000 + ntok], dtype=np.int64)[None]
    e = im.emb
    x = I.rsr(e.w[idx] * e.mant[idx][..., None], e.sh[idx][..., None] - I.FX)   # embedding, F16
    for Lp in im.layers[:layer]:                                                # real activations
        x = x + im.mixer(Lp, x)
        x = x + im.memory(Lp, x)[0]
    codes, ka = I.norm_codes(x[0], L["n1"])
    frac = I.MX if mat in "qkv" else I.FX
    return lin, codes, ka[:, 0], frac


def from_random(rows, cols, ntok, seed):
    import torch
    g = np.random.default_rng(seed)
    w = torch.from_numpy(g.standard_normal((rows, cols)) * g.uniform(0.01, 0.3, (rows, 1)))
    lin = I.ILin(w)
    codes = g.integers(-127, 128, (ntok, cols))
    codes[0, :] = 127                                   # extremes
    codes[1, :] = -127
    lin.w[0, :] = 1
    lin.w[1, :] = -1
    ka = g.integers(1, 1 << 31, ntok)
    return lin, codes, ka, I.FX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--mat", default="q")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--rows", type=int, default=203)
    ap.add_argument("--cols", type=int, default=768)
    ap.add_argument("--ntok", type=int, default=8)
    ap.add_argument("--units", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lin, codes, ka, frac = (from_random(a.rows, a.cols, a.ntok, 5) if a.random
                            else from_run(a.run, a.layer, a.mat, a.ntok))
    rows, cols = lin.w.shape
    ntok = len(codes)
    nw = math.ceil(cols / 25)
    nl = math.ceil(rows / a.units)
    adj = 24 - frac
    assert (lin.sh >= 0).all() and (lin.sh < 64).all() and (lin.sh + adj >= 1).all()
    assert (ka > 0).all() and (ka < 1 << 32).all(), "ka must fit 32 bits"
    acc = I.imatmul(codes, lin.w.T)                       # [ntok, rows]
    y = np.stack([lin(codes[t:t + 1], ka[t:t + 1, None], frac)[0] for t in range(ntok)])
    assert (np.abs(acc) < 1 << 17).all() and (np.abs(y) < 1 << 47).all()
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/params.svh", "w") as f:
        f.write(f"`define UNITS {a.units}\n`define NW {nw}\n`define NL {nl}\n`define ROWS {rows}\n"
                f"`define NTOK {ntok}\n`define ADJ {adj}\n`define DEPTH {max(nl * nw, 2)}\n"
                f"`define RDEPTH {max(nl, 2)}\n")
    with open(f"{a.out}/weights.hex", "w") as f:          # unit-major, then local address
        for u in range(a.units):
            for lr in range(nl):
                r = u + a.units * lr
                tr = lin.w[r] if r < rows else np.zeros(cols, dtype=np.int64)
                for j in range(nw):
                    f.write(f"{pack_word(tr[25 * j:25 * j + 25]):010x}\n")
    with open(f"{a.out}/scales.hex", "w") as f:
        for u in range(a.units):
            for lr in range(nl):
                r = u + a.units * lr
                m, s = (lin.mant[r], lin.sh[r]) if r < rows else (0, 0)
                f.write(f"{(int(s) << 13) | int(m):05x}\n")
    with open(f"{a.out}/codes.hex", "w") as f:
        for t in range(ntok):
            for j in range(nw):
                word = 0
                for i, cv in enumerate(codes[t, 25 * j:25 * j + 25]):
                    word |= (int(cv) & 0xff) << (8 * i)
                f.write(f"{word:050x}\n")
    with open(f"{a.out}/ka.hex", "w") as f:
        f.writelines(f"{int(k):08x}\n" for k in ka)
    with open(f"{a.out}/expect.hex", "w") as f:           # per token, per row: acc (18 b), y (48 b)
        for t in range(ntok):
            for r in range(rows):
                f.write(f"{int(acc[t, r]) & 0x3ffff:05x} {int(y[t, r]) & (2**48 - 1):012x}\n")
    print(f"{rows}x{cols} ternary, {ntok} tokens, {a.units} units: {nl} passes of {nw} words; "
          f"frac {frac}, |acc| max {np.abs(acc).max()}, |y| max {np.abs(y).max()}")


if __name__ == "__main__":
    main()
