"""Generate bit-exact test vectors for hw/rtl/expert_acc.sv matching aa/intref.py::read.

Supports both --val-bits 2 (real e2-t2 ternary experts, D=512, plus Design-A D=768 synthetic)
and --val-bits 4 (symmetric int4 -7..+7 experts, D=768, including sh<8 edge cases).
"""
import argparse
import os
import numpy as np
import torch

from aa.model import AwakeAsleep, Config
import aa.intref as ir
from aa.train import ROOT


def pack_row_words(row, val_bits, lanes):
    """Pack 1D signed int array [D] into D/lanes words of (lanes * val_bits) bits (2's complement)."""
    d = len(row)
    assert d % lanes == 0
    mask = (1 << val_bits) - 1
    words = []
    for g in range(d // lanes):
        wd = 0
        for l in range(lanes):
            v = int(row[g * lanes + l]) & mask
            wd |= v << (l * val_bits)
        words.append(wd)
    return words


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2-t2")
    ap.add_argument("--val-bits", type=int, choices=(2, 4), default=2)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--lanes", type=int, default=32)
    ap.add_argument("--out", default="/tmp/exp_vec")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = a.d
    lanes = a.lanes
    vb = a.val_bits
    ngrp = d // lanes
    hex_w = (lanes * vb) // 4

    tokens = []  # list of (experts_list[(gate, mant, sh, row_int)], exp_out[D])

    if a.run and d == 512:
        # Authentic routed tokens from trained checkpoint (e2-t2 ternary or e2-t4 int4)!
        ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
        model = AwakeAsleep(Config(**ck["config"]))
        assert model.c.val_bits == vb, f"checkpoint {a.run} has val_bits={model.c.val_bits}, expected {vb}"
        model.load_state_dict(ck["model"])
        model.eval()
        im = ir.IntModel(model)

        val = np.memmap(f"{ROOT}/data/val.bin", dtype=np.uint16, mode="r")
        toks = val[500:504].astype(np.int64)[None, :]
        e = im.emb
        x = ir.rsr(e.w[toks] * e.mant[toks][..., None], e.sh[toks][..., None] - ir.FX)

        for li in (0, 2):
            L = im.layers[li]
            mx = im.mixer(L, x)
            x2 = x + mx
            codes, ka = ir.norm_codes(x2.reshape(-1, im.c.d), L["n2"])
            q = L["query"](codes, ka).reshape(-1, im.c.r_heads, im.c.dq)
            slot, gate = im.pkm_route(L, q)
            out_ref, _ = im.read(L, slot, gate, 1, toks.shape[1], im.c.d, 512)
            V = L["values"]
            for t in range(2):
                exps = []
                for k in range(slot.shape[1]):
                    s = int(slot[t, k])
                    exps.append((int(gate[t, k]), int(V.mant[s]), int(V.sh[s]), V.w[s]))
                tokens.append((exps, out_ref[0, t].copy()))
            x = x2 + out_ref

    # Add synthetic tokens covering full range, sh < 8 (negative shift!), zero gates, max sum
    rng = np.random.default_rng(100 + vb * 17 + d)
    max_w = 1 if vb == 2 else 7
    for tc in range(3):
        n_exp = 112 if tc < 2 else 16
        gates = rng.integers(0, 65537, size=n_exp, dtype=np.int64)
        if tc == 2:
            gates[0] = 0
            gates[1] = 65536
        # Scales spanning tiny (1e-4) to huge (32.0 -> sh < 8 on tc==2!)
        scales = rng.uniform(1e-3, 1.5, size=n_exp)
        if tc == 2:
            scales[1] = 24.0   # e=5 -> sh=7 -> sh-8 = -1 (left shift!)
            scales[2] = 64.0   # e=7 -> sh=5 -> sh-8 = -3 (left shift!)
        mants, shs = ir.fscale(scales)
        rows = rng.integers(-max_w, max_w + 1, size=(n_exp, d), dtype=np.int64)
        # Reference math exact match to aa/intref.py::read
        coef = ir.rsr(gates * mants, shs - 8)
        y = (coef[:, None] * rows).sum(axis=0)
        out_ref = ir.rsr(y, 8)
        exps = [(int(gates[k]), int(mants[k]), int(shs[k]), rows[k]) for k in range(n_exp)]
        tokens.append((exps, out_ref))

    # Write files
    tok_lines = []
    hdr_lines = []
    w_lines = []
    out_lines = []
    exp_off = 0
    for ti, (exps, out_ref) in enumerate(tokens):
        tok_lines.append(f"{len(exps)} {exp_off}\n")
        for g, m, sh, row in exps:
            hdr_lines.append(f"{g:08x} {m:04x} {sh:02x}\n")
            for wd in pack_row_words(row, vb, lanes):
                w_lines.append(f"{wd:0{hex_w}x}\n")
        for j in range(d):
            out_lines.append(f"{int(out_ref[j]) & 0xFFFFFFFF:08x}\n")
        exp_off += len(exps)

    with open(f"{a.out}/cfg.svh", "w") as f:
        f.write(f"localparam int D_CFG    = {d};\n")
        f.write(f"localparam int LANES    = {lanes};\n")
        f.write(f"localparam int VAL_BITS = {vb};\n")
        f.write(f"localparam int NGRP     = {ngrp};\n")
        f.write(f"localparam int NTOK     = {len(tokens)};\n")
        f.write(f"localparam int TOT_EXP  = {exp_off};\n")
    with open(f"{a.out}/toks.txt", "w") as f:
        f.writelines(tok_lines)
    with open(f"{a.out}/hdrs.hex", "w") as f:
        f.writelines(hdr_lines)
    with open(f"{a.out}/weights.hex", "w") as f:
        f.writelines(w_lines)
    with open(f"{a.out}/exp_out.hex", "w") as f:
        f.writelines(out_lines)

    print(f"wrote {len(tokens)} expert_acc tokens ({exp_off} experts, D={d}, LANES={lanes}, VB={vb}) to {a.out}")


if __name__ == "__main__":
    main()
