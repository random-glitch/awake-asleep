"""Generate bit-exact test vectors for hw/rtl/fx_norm_quant.sv from aa/intref.py.

Tests both norm_codes (N=512 real e2-t2 layers, N=768 Design-A non-power-of-2, N=25 exact
multiple, N=1 single element, all-zeros) and plain_codes (N=64 PKM q-half, N=512 mixer o,
N=768, all-zeros, extreme values).
"""
import argparse
import os
import numpy as np
import torch

from aa.model import AwakeAsleep, Config
import aa.intref as ir
from aa.train import ROOT


def pack_words(codes):
    """Pack 1D int8 codes into 25-code 200-bit words (50 hex chars each, zero-padded tail)."""
    n = len(codes)
    nwords = (n + 24) // 25
    out = []
    for w in range(nwords):
        val = 0
        for i in range(25):
            idx = w * 25 + i
            c = int(codes[idx]) & 0xFF if idx < n else 0
            val |= c << (8 * i)
        out.append(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2-t2")
    ap.add_argument("--out", default="/tmp/nq_vec")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    im = ir.IntModel(model)

    val = np.memmap(f"{ROOT}/data/val.bin", dtype=np.uint16, mode="r")
    toks = val[1234:1234 + 6].astype(np.int64)[None, :]

    # Run a few real tokens through layer 0 & layer 1 to collect authentic x, o, q-half vectors
    e = im.emb
    x = ir.rsr(e.w[toks] * e.mant[toks][..., None], e.sh[toks][..., None] - ir.FX)

    cases = []  # list of (use_norm, x_arr, w12_arr)

    for li in (0, 2):
        L = im.layers[li]
        # 1. norm_codes(x, L["n1"]) (N=512)
        for t in range(3):
            cases.append((1, x[0, t].copy(), L["n1"].copy()))
        # Advance through mixer & collect plain_codes on q-half (N=64)
        mx = im.mixer(L, x)
        x2 = x + mx
        for t in range(2):
            cases.append((1, x2[0, t].copy(), L["n2"].copy()))
        codes_n2, ka_n2 = ir.norm_codes(x2.reshape(-1, im.c.d), L["n2"])
        q = L["query"](codes_n2, ka_n2).reshape(-1, im.c.r_heads, im.c.dq)
        half = im.c.dq // 2
        for h in range(4):
            cases.append((0, q[0, h, :half].copy(), np.zeros(half, dtype=np.int64)))
            cases.append((0, q[1, h, half:].copy(), np.zeros(half, dtype=np.int64)))
        x = x2

    # Synthetic edge cases including Design-A N=768 (non-power-of-2!), N=25, N=1, zeros, negatives
    rng = np.random.default_rng(42)
    # N=768 norm_codes (Design A d=768!)
    x768 = rng.integers(-300000, 300000, size=768, dtype=np.int64)
    w768 = rng.integers(-8000, 12000, size=768, dtype=np.int64)
    cases.append((1, x768, w768))
    cases.append((0, x768, np.zeros(768, dtype=np.int64)))
    # N=768 all-zeros (both modes)
    cases.append((1, np.zeros(768, dtype=np.int64), w768))
    cases.append((0, np.zeros(768, dtype=np.int64), np.zeros(768, dtype=np.int64)))
    # N=25 exact multiple of 25 (tests no extra zero word)
    x25 = rng.integers(-500000, 500000, size=25, dtype=np.int64)
    w25 = rng.integers(1000, 8000, size=25, dtype=np.int64)
    cases.append((1, x25, w25))
    cases.append((0, x25, np.zeros(25, dtype=np.int64)))
    # N=50 exact 2 words with exact half-tie values (u = +/- amax * (2k+1)/254)
    x50 = np.array([(-1) ** i * (i * 1000) for i in range(50)], dtype=np.int64)
    cases.append((0, x50, np.zeros(50, dtype=np.int64)))
    # N=1 single element (positive & negative)
    cases.append((1, np.array([-123456], dtype=np.int64), np.array([4096], dtype=np.int64)))
    cases.append((0, np.array([98765], dtype=np.int64), np.array([0], dtype=np.int64)))
    # Huge F16 values near 2^24 with negative w12
    xbig = rng.integers(-(1 << 24), 1 << 24, size=768, dtype=np.int64)
    wneg = rng.integers(-16384, 16384, size=768, dtype=np.int64)
    cases.append((1, xbig, wneg))

    # Write flat vector files
    meta_lines = []
    in_lines = []
    exp_word_lines = []
    in_off = 0
    w_off = 0
    for use_norm, xv, wv in cases:
        n = len(xv)
        if use_norm:
            codes, ka = ir.norm_codes(xv[None, :], wv)
        else:
            codes, ka = ir.plain_codes(xv[None, :])
        codes = codes[0]
        ka_val = int(ka[0, 0])
        words = pack_words(codes)
        meta_lines.append(f"{use_norm} {n} {in_off} {w_off} {len(words)} {ka_val}\n")
        for i in range(n):
            in_lines.append(f"{int(xv[i]) & 0xFFFFFFFF:08x} {int(wv[i]) & 0xFFFF:04x}\n")
        for wd in words:
            exp_word_lines.append(f"{wd:050x}\n")
        in_off += n
        w_off += len(words)

    with open(f"{a.out}/cfg.svh", "w") as f:
        f.write(f"localparam int NCASES = {len(cases)};\n")
        f.write(f"localparam int TOT_IN = {in_off};\n")
        f.write(f"localparam int TOT_W  = {w_off};\n")
    with open(f"{a.out}/meta.txt", "w") as f:
        f.writelines(meta_lines)
    with open(f"{a.out}/inputs.hex", "w") as f:
        f.writelines(in_lines)
    with open(f"{a.out}/exp_words.hex", "w") as f:
        f.writelines(exp_word_lines)

    print(f"wrote {len(cases)} fx_norm_quant cases ({in_off} elems, {w_off} words) to {a.out}")


if __name__ == "__main__":
    main()
