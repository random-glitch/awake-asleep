"""Generate bit-exact golden test vectors for hw/rtl/gdr_mixer.sv (gdr_head) from
aa/intref.py + aa/statebits.py (--rows block-float state), using real e2-t2 sequences!
"""
import argparse
import json
import os
import numpy as np
import torch

import aa.intref as I
import aa.statebits as SB_MOD
from aa.model import AwakeAsleep, Config
from aa.train import ROOT


def u64(v):
    return int(v) & ((1 << 64) - 1)


def u32(v):
    return int(v) & ((1 << 32) - 1)


def u26(v):
    return int(v) & ((1 << 26) - 1)


def u16(v):
    return int(v) & ((1 << 16) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2-t2")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--head", type=int, default=1)
    ap.add_argument("--ntok", type=int, default=8)
    ap.add_argument("--sb", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    c = model.c

    # Use Probe with block-float rows=True and bits=a.sb (exact aa/statebits.py --rows!)
    im = SB_MOD.Probe(model)
    im.rows = True
    im.bits = a.sb
    im.clipped = 0
    im.peak = [np.zeros(c.n_head, dtype=np.int64) for _ in im.layers]

    args = json.load(open(f"{ROOT}/runs/{a.run}/meta.json"))["args"]
    val = np.memmap(args.get("val", f"{ROOT}/data/val.bin"), dtype=np.uint16, mode="r")
    idx = np.asarray(val[1000:1000 + a.ntok], dtype=np.int64)[None]
    e = im.emb
    x = I.rsr(e.w[idx] * e.mant[idx][..., None], e.sh[idx][..., None] - I.FX)
    for Lp in im.layers[:a.layer]:
        x = x + im.mixer(Lp, x)
        x = x + im.memory(Lp, x)[0]

    L = im.layers[a.layer]
    h, dk, dv = a.head, c.dk, c.dv
    codes, ka = I.norm_codes(x, L["n1"])
    q_all = L["q"](codes, ka, I.MX)
    k_all = L["k"](codes, ka, I.MX)
    v_all = L["v"](codes, ka, I.MX)
    a_all = L["a"](codes, ka)
    b_all = L["b"](codes, ka)
    g_all = L["g"](codes, ka)

    # Run reference mixer step-by-step for this head and check it matches full mixer pre-o!
    q_c = im.conv(q_all, L["cq"])
    k_c = im.conv(k_all, L["ck"])
    v_c = im.conv(v_all, L["cv"])
    q_n = I.rsr(im.l2norm(q_c.reshape(1, a.ntok, c.n_head, dk)) * im.qscale, 16)
    k_n = im.l2norm(k_c.reshape(1, a.ntok, c.n_head, dk))
    v_r = v_c.reshape(1, a.ntok, c.n_head, dv)
    beta = I.lut(b_all, I.T_SIGMOID)
    dec = np.stack([I.lut(a_all[..., hh], L["decay"][hh]) for hh in range(c.n_head)], -1)

    S = np.zeros((1, c.n_head, dk, dv), dtype=np.int64)
    out = np.empty((1, a.ntok, c.n_head, dv), dtype=np.int64)
    for t in range(a.ntok):
        S = I.rsr(S * dec[:, t, :, None, None], 24)
        kS = I.rsr(np.einsum("bhk,bhkv->bhv", k_n[:, t], S), 20)
        u = I.rsr((v_r[:, t] - kS) * beta[:, t, :, None], 16)
        S = im.store(L, S + I.rsr(k_n[:, t, :, :, None] * u[:, :, None, :], 12))
        out[:, t] = I.rsr(np.einsum("bhk,bhkv->bhv", q_n[:, t], S), 20)
    o = I.rms_norm(out, L["onorm"], I.MX)
    o = I.rsr(o * I.silu(g_all.reshape(1, a.ntok, c.n_head, dv)), 16)
    # Cross-check against im.mixer(L, x) final output
    ref_y = L["o"](*I.plain_codes(o.reshape(1, a.ntok, c.n_head * dv)))
    assert np.array_equal(ref_y, im.mixer(L, x)), "step-by-step mismatch with IntModel.mixer"

    # Write params, LUT tables, conv taps, onorm, per-token inputs, and golden outputs for head h
    with open(f"{a.out}/mixer_params.svh", "w") as f:
        f.write(f"`define DK {dk}\n`define DV {dv}\n`define SB {a.sb}\n"
                f"`define NTOK {a.ntok}\n`define QSCALE {im.qscale}\n")

    def write_tbl(path, tbl):
        with open(path, "w") as f:
            for v in tbl:
                f.write(f"{u26(v):07x}\n")

    write_tbl(f"{a.out}/t_silu20.hex", I.T_SILU[20])
    write_tbl(f"{a.out}/t_silu16.hex", I.T_SILU[16])
    write_tbl(f"{a.out}/t_sigmoid.hex", I.T_SIGMOID)
    write_tbl(f"{a.out}/t_decay.hex", L["decay"][h])

    def write_taps(path, arr):
        with open(path, "w") as f:
            for row in arr:
                w = u16(row[0]) | (u16(row[1]) << 16) | (u16(row[2]) << 32) | (u16(row[3]) << 48)
                f.write(f"{w:016x}\n")

    write_taps(f"{a.out}/cq.hex", L["cq"][h * dk:(h + 1) * dk])
    write_taps(f"{a.out}/ck.hex", L["ck"][h * dk:(h + 1) * dk])
    write_taps(f"{a.out}/cv.hex", L["cv"][h * dv:(h + 1) * dv])
    with open(f"{a.out}/onorm.hex", "w") as f:
        for v in L["onorm"]:
            f.write(f"{u16(v):04x}\n")

    with open(f"{a.out}/in_q.hex", "w") as f:
        for t in range(a.ntok):
            for v in q_all[0, t, h * dk:(h + 1) * dk]:
                f.write(f"{u32(v):08x}\n")
    with open(f"{a.out}/in_k.hex", "w") as f:
        for t in range(a.ntok):
            for v in k_all[0, t, h * dk:(h + 1) * dk]:
                f.write(f"{u32(v):08x}\n")
    with open(f"{a.out}/in_v.hex", "w") as f:
        for t in range(a.ntok):
            for v in v_all[0, t, h * dv:(h + 1) * dv]:
                f.write(f"{u32(v):08x}\n")
    with open(f"{a.out}/in_g.hex", "w") as f:
        for t in range(a.ntok):
            for v in g_all[0, t, h * dv:(h + 1) * dv]:
                f.write(f"{u32(v):08x}\n")
    with open(f"{a.out}/in_ab.hex", "w") as f:
        for t in range(a.ntok):
            f.write(f"{u32(a_all[0, t, h]):08x} {u32(b_all[0, t, h]):08x}\n")
    with open(f"{a.out}/expect.hex", "w") as f:
        for t in range(a.ntok):
            for v in o[0, t, h]:
                f.write(f"{u32(v):08x}\n")

    print(f"wrote gdr_head vectors ({a.run} L{a.layer} H{h}, {a.ntok} tokens, SB={a.sb}) to {a.out}")


if __name__ == "__main__":
    main()
