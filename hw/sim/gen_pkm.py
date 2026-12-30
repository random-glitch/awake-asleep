"""Generate bit-exact golden test vectors for hw/rtl/pkm_router.sv from aa/intref.py.

Uses real e2-t2 sub-key scores (PK=512, P=28) across tokens/layers/heads PLUS synthetic
tie-breaking and extreme-difference cases (exact ties in half0, half1, and pair sums;
z < -16 clamping; all-equal scores).
"""
import argparse
import json
import os
import numpy as np
import torch

import aa.intref as I
from aa.model import AwakeAsleep, Config
from aa.train import ROOT


def u32(v):
    return int(v) & ((1 << 32) - 1)


def u26(v):
    return int(v) & ((1 << 26) - 1)


def route_one_head(s0, s1, pk, P):
    """Exact replica of aa/intref.py::pkm_route for a single head from precomputed scores."""
    i1 = np.argsort(-s0, kind="stable")[:P]
    v1 = s0[i1]
    i2 = np.argsort(-s1, kind="stable")[:P]
    v2 = s1[i2]
    cand = (v1[:, None] + v2[None, :]).reshape(P * P)
    j = np.argsort(-cand, kind="stable")[:P]
    val = cand[j]
    slots = i1[j // P] * pk + i2[j % P]
    z = val - val[0]
    e = np.where(z < (I.LUT_LO << I.FX), 0, I.lut(z, I.T_EXP))
    gates = I.rdiv(e << I.FX, e.sum())
    return slots, gates


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2-t2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    im = I.IntModel(model)
    c = model.c
    pk, P, half = c.pk, c.per_head, c.dq // 2

    args = json.load(open(f"{ROOT}/runs/{a.run}/meta.json"))["args"]
    val = np.memmap(args.get("val", f"{ROOT}/data/val.bin"), dtype=np.uint16, mode="r")
    ntok = 4
    idx = np.asarray(val[1000:1000 + ntok], dtype=np.int64)[None]
    e = im.emb
    x = I.rsr(e.w[idx] * e.mant[idx][..., None], e.sh[idx][..., None] - I.FX)

    cases = []  # list of (s0[pk], s1[pk], slots[P], gates[P])

    # Collect real sub-key scores from layer 0 & layer 2, all 4 heads x 4 tokens = 32 real heads!
    for li, L in enumerate(im.layers[:3]):
        x = x + im.mixer(L, x)
        codes, ka = I.norm_codes(x.reshape(-1, c.d), L["n2"])
        q = L["query"](codes, ka).reshape(-1, c.r_heads, c.dq)
        # Verify route_one_head matches im.pkm_route bit-for-bit
        ref_slots, ref_gates = im.pkm_route(L, q)
        if li in (0, 2):
            for h in range(c.r_heads):
                c0, k0 = I.plain_codes(q[:, h, :half])
                s0_all = L["sk"][0][h](c0, k0, I.FX)
                c1, k1 = I.plain_codes(q[:, h, half:])
                s1_all = L["sk"][1][h](c1, k1, I.FX)
                for t in range(ntok):
                    sl, gt = route_one_head(s0_all[t], s1_all[t], pk, P)
                    assert np.array_equal(sl, ref_slots[t, h * P:(h + 1) * P])
                    assert np.array_equal(gt, ref_gates[t, h * P:(h + 1) * P])
                    cases.append((s0_all[t], s1_all[t], sl, gt))
        x = x + im.memory(L, x)[0]

    # Synthetic edge cases (ties in half0, half1, pair sums, all-equal, huge dynamic range)
    g = np.random.default_rng(77)
    # 1. All-equal scores (every index ties -> must pick 0..P-1 and row-major pairs 0..P-1)
    s0 = np.full(pk, 123456, dtype=np.int64)
    s1 = np.full(pk, -54321, dtype=np.int64)
    cases.append((s0, s1, *route_one_head(s0, s1, pk, P)))

    # 2. Many exact ties in both halves + pair sums
    s0 = g.integers(-4, 5, pk, dtype=np.int64) * (1 << 14)
    s1 = g.integers(-4, 5, pk, dtype=np.int64) * (1 << 14)
    cases.append((s0, s1, *route_one_head(s0, s1, pk, P)))

    # 3. Extreme range (triggers z < -16<<16 exp_zero clamp on all non-top pairs)
    s0 = g.integers(-30 << 16, 30 << 16, pk, dtype=np.int64)
    s1 = g.integers(-30 << 16, 30 << 16, pk, dtype=np.int64)
    cases.append((s0, s1, *route_one_head(s0, s1, pk, P)))

    # 4. Strictly increasing scores (worst-case insertion sorter shifting on every element)
    s0 = np.arange(pk, dtype=np.int64) * 512
    s1 = np.arange(pk, dtype=np.int64) * 512
    cases.append((s0, s1, *route_one_head(s0, s1, pk, P)))

    # Write params, T_EXP table, scores, and expected outputs
    t_exp_hw = np.where(np.arange(I.N_LUT + 1) <= 1025, I.T_EXP, 0)
    with open(f"{a.out}/pkm_params.svh", "w") as f:
        f.write(f"`define PK {pk}\n`define P {P}\n`define NCASES {len(cases)}\n")
    with open(f"{a.out}/t_exp.hex", "w") as f:
        for v in t_exp_hw:
            f.write(f"{u26(v):07x}\n")
    with open(f"{a.out}/scores.hex", "w") as f:
        for s0, s1, _, _ in cases:
            assert np.abs(s0).max() < (1 << 30) and np.abs(s1).max() < (1 << 30)
            for v in s0:
                f.write(f"{u32(v):08x}\n")
            for v in s1:
                f.write(f"{u32(v):08x}\n")
    with open(f"{a.out}/expect.hex", "w") as f:
        for _, _, sl, gt in cases:
            for s_v, g_v in zip(sl, gt):
                f.write(f"{int(s_v):06x} {u32(g_v):08x}\n")

    print(f"wrote {len(cases)} pkm_router cases (PK={pk}, P={P}) from {a.run} + edge cases to {a.out}")


if __name__ == "__main__":
    main()
