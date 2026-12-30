"""Generate full-layer end-to-end bit-exact vectors for hw/rtl/aa_layer.sv from aa/intref.py
+ aa/statebits.py --rows using a real trained checkpoint (e.g. e2-t4 int4 or e2-t2 ternary).

Exports all layer weights packed into tmv's unit-major layout, RMSNorm weights, LUT tables,
conv taps/onorm, sparse DDR3 expert table (all active slots touched by the sequence), input x,
and expected output x after mixer + residual + memory + residual for every token.
"""
import argparse
import json
import math
import os
import numpy as np
import random

import torch

import aa.intref as I
import aa.statebits as SB_MOD
from aa import young_card as YC
from aa.model import AwakeAsleep, Config
from aa.train import ROOT


def pack_trits_word(trits):
    t = np.zeros(25, dtype=np.int64)
    t[:len(trits)] = trits
    w = 0
    for b in range(5):
        byte = sum(int(t[5 * b + i] + 1) * (3 ** i) for i in range(5))
        w |= byte << (8 * b)
    return w


def pack_expert_beats(row, mant, sh, val_bits):
    """Return list of (1 + WBEATS) 512-bit ints: beat 0 = header, beats 1..WBEATS = packed weights."""
    d = len(row)
    wbeats = (d * val_bits) // 512
    elems_per_beat = 512 // val_bits
    mask = (1 << val_bits) - 1
    beats = [((int(sh) & 0x3F) << 13) | (int(mant) & 0x1FFF)]
    for b in range(wbeats):
        v = 0
        for i in range(elems_per_beat):
            e = int(row[b * elems_per_beat + i]) & mask
            v |= e << (i * val_bits)
        beats.append(v)
    return beats


YBCAP, YKEY_OFF, YSLOT0 = 13, 1 << 20, 1 << 18
Y_BASE, Y_STRIDE, YTR_BASE = 0x1980000, 0x110000, 0x2010000
Y_THETA = 0.85


def young_layer(a, im, L, x, slots, g, rnd, yl):
    """Young neurons for one layer, born on this layer's real router queries. Returns the young read [1,T,D]."""
    c = im.c
    T = x.shape[1]
    codes, ka = I.norm_codes(x.reshape(-1, c.d), L["n2"])
    q = L["query"](codes, ka).reshape(-1, c.r_heads * c.dq)                    # F16 ints [T, D]
    qt = torch.from_numpy(np.asarray(q, dtype=np.int64))
    mu = (qt.double().mean(0) + torch.randn(c.d, generator=g, dtype=torch.float64) * 4096).round().long()
    qc, inv = YC.prep_query(qt.double() / 65536, mu.double() / 65536)
    P = c.per_head
    bk = [[h * (1 << 18) + int(slots[t, h * P]) for h in range(c.r_heads)] for t in range(T)]
    M = a.young
    keys, born = [], []
    for t in range(T):                                     # 3 neurons per token: near, nearer, far
        for j, s in enumerate((0.05, 0.3, 1.2)):
            keys.append(qc[t].double() + torch.randn(c.d, generator=g, dtype=torch.float64) * qc[t].double().std() * s)
            born.append(t)
    while len(keys) < M:
        keys.append(torch.randn(c.d, generator=g, dtype=torch.float64) * 1000)
        born.append(-1)
    K8, KS = YC.make_key(torch.stack(keys).round().long())
    table = {}
    for i, t in enumerate(born):
        hs = [rnd.randrange(c.r_heads)] if t >= 0 else []
        if t >= 0 and i % 3 == 0:
            hs.append((hs[0] + 1) % c.r_heads)             # filed twice
        for h in hs:
            table.setdefault(bk[t][h], []).append(i)
    for t in range(T):                                     # random strangers into the token's buckets
        for h in range(c.r_heads):
            b = bk[t][h]
            ents = table.setdefault(b, [])
            ents += [i for i in rnd.sample(range(3 * T, M), min(rnd.randint(0, 5), max(M - 3 * T, 0))) if i not in ents]
            table[b] = ents[:YBCAP]
    cand = torch.zeros(T, M, dtype=torch.bool)
    ncand = []
    for t in range(T):
        n = 0
        for h in range(c.r_heads):
            for i in table.get(bk[t][h], []):
                cand[t, i] = True
            n += len(table.get(bk[t][h], []))
        ncand.append(n)
    th, i1 = YC.theta_q(Y_THETA), YC.inv1mt_q(Y_THETA)
    idx, w, cmax = YC.match(qc, inv, K8, KS, cand, th, i1)
    src = [rnd.randrange(c.pk * c.pk) for _ in range(M)]       # young value row i = copy of expert row src[i]
    sl = np.zeros((T, 4), dtype=np.int64)
    gt = np.zeros((T, 4), dtype=np.int64)
    for t in range(T):
        for k in range(4):
            if int(idx[t, k]) >= 0:
                sl[t, k] = src[int(idx[t, k])]
                gt[t, k] = int(w[t, k])
    y, _ = im.read(L, sl, gt, 1, T, c.d, 512)
    yl.append(dict(mu=mu, K8=K8, KS=KS, src=src, table=table, bk=bk, idx=idx, w=w, cmax=cmax,
                   ncand=ncand, qc=qc, th=th, i1=i1))
    print(f"young L{len(yl) - 1}: {M} neurons, cand/tok {sum(ncand) / T:.1f}, "
          f"hits {int((idx >= 0).sum())}/{4 * T}, w {gt[gt > 0].min(initial=1 << 17)}..{gt.max()}")
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2-t4")
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--nlayers", type=int, default=1)
    ap.add_argument("--ntok", type=int, default=4)
    ap.add_argument("--units", type=int, default=16)
    ap.add_argument("--sb", type=int, default=10)
    ap.add_argument("--out", default="/tmp/layer_vec")
    ap.add_argument("--young", type=int, default=0, help="young neurons per layer (0: young off)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    c = model.c
    assert a.layer + a.nlayers <= c.n_layer, f"layer {a.layer} + nlayers {a.nlayers} > {c.n_layer}"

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

    # Advance through prior layers so input x to first target layer is 100% authentic
    for li in range(a.layer):
        Lp = im.layers[li]
        x = x + im.mixer(Lp, x)
        m_out, _ = im.memory(Lp, x)
        x = x + m_out

    x_in = x[0].copy()  # [ntok, D]
    layer_slots = []
    yl = []          # per layer: dict(mu, K8, KS, src, table, buckets, idx, w, cmax, ncand, qc)
    g = torch.Generator().manual_seed(a.seed)
    rnd = random.Random(a.seed)
    for loff in range(a.nlayers):
        L = im.layers[a.layer + loff]
        x = x + im.mixer(L, x)
        m_out, slots = im.memory(L, x)
        x = x + m_out
        layer_slots.append(slots)
        if a.young:
            x = x + young_layer(a, im, L, x - m_out, slots, g, rnd, yl)
    x_out = x[0].copy()  # [ntok, D]

    # Pack all 16 matrices x nlayers into tmv's unit-major layout matching aa_layer.sv localparams!
    U = a.units
    D, H, DK, DV = c.d, c.n_head, c.dk, c.dv
    RH, DQ, PK, P = c.r_heads, c.dq, c.pk, c.per_head
    VB = c.val_bits

    nw_d = math.ceil(D / 25)
    nw_o = math.ceil((H * DV) / 25)
    nw_h = math.ceil((DQ // 2) / 25)

    w_entries = []  # (unit, addr, word40)
    s_entries = []  # (unit, srow, scale19)
    w_base = 0
    s_base = 0
    for loff in range(a.nlayers):
        L = im.layers[a.layer + loff]
        mats = [
            ("q", L["q"], nw_d),
            ("k", L["k"], nw_d),
            ("v", L["v"], nw_d),
            ("g", L["g"], nw_d),
            ("a", L["a"], nw_d),
            ("b", L["b"], nw_d),
            ("o", L["o"], nw_o),
            ("query", L["query"], nw_d),
        ]
        for half in (0, 1):
            for rh in range(RH):
                mats.append((f"sk_{half}_{rh}", L["sk"][half][rh], nw_h))

        for name, lin, nw in mats:
            rows, cols = lin.w.shape
            nl = math.ceil(rows / U)
            for u in range(U):
                for lr in range(nl):
                    r = u + U * lr
                    tr = lin.w[r] if r < rows else np.zeros(cols, dtype=np.int64)
                    m, s = (int(lin.mant[r]), int(lin.sh[r])) if r < rows else (0, 0)
                    s_entries.append((u, s_base + lr, (s << 13) | m))
                    for j in range(nw):
                        w_entries.append((u, w_base + lr * nw + j, pack_trits_word(tr[25 * j:25 * j + 25])))
            w_base += nl * nw
            s_base += nl

    tmv_depth = 1 << math.ceil(math.log2(max(w_base, 2)))
    tmv_rdepth = 1 << math.ceil(math.log2(max(s_base, 2)))

    # Write tmv weights & scales
    with open(f"{a.out}/tmv_w.hex", "w") as f:
        for u, addr, wd in w_entries:
            f.write(f"{u:x} {addr:x} {wd:010x}\n")
    with open(f"{a.out}/tmv_s.hex", "w") as f:
        for u, sr, sd in s_entries:
            f.write(f"{u:x} {sr:x} {sd:05x}\n")

    # Norms (n1, n2) per layer
    with open(f"{a.out}/norms.hex", "w") as f:
        for loff in range(a.nlayers):
            L = im.layers[a.layer + loff]
            for j in range(D):
                f.write(f"{loff} {j:x} {int(L['n1'][j]) & 0xFFFF:04x} {int(L['n2'][j]) & 0xFFFF:04x}\n")

    # Shared LUTs: 0=silu20, 1=silu16, 2=sigmoid, 3=exp (zero >1025); per-layer 4=decay[loff][0..H-1]
    t_exp = I.T_EXP.copy()
    t_exp[1026:] = 0
    nlut_load = 0
    with open(f"{a.out}/luts.hex", "w") as f:
        for sel, tbl in ((0, I.T_SILU[I.MX]), (1, I.T_SILU[I.FX]), (2, I.T_SIGMOID), (3, t_exp)):
            for i in range(2049):
                f.write(f"0 {sel} 0 {i:x} {int(tbl[i]) & 0x3FFFFFF:07x}\n")
                nlut_load += 1
        for loff in range(a.nlayers):
            L = im.layers[a.layer + loff]
            for h in range(H):
                for i in range(2049):
                    f.write(f"{loff} 4 {h} {i:x} {int(L['decay'][h, i]) & 0x3FFFFFF:07x}\n")
                    nlut_load += 1

    # Conv taps & onorm per layer
    ntap_load = 0
    with open(f"{a.out}/taps.hex", "w") as f:
        for loff in range(a.nlayers):
            L = im.layers[a.layer + loff]
            for sel, key in ((0, "cq"), (1, "ck"), (2, "cv")):
                for h in range(H):
                    for j in range(DV):
                        ch = h * DV + j
                        w = L[key][ch]
                        wd = 0
                        for k in range(4):
                            wd |= (int(w[k]) & 0xFFFF) << (16 * k)
                        f.write(f"{loff} {sel} {h} {j:x} {wd:016x}\n")
                        ntap_load += 1
            for j in range(DV):
                f.write(f"{loff} 3 0 {j:x} {int(L['onorm'][j]) & 0xFFFF:016x}\n")
                ntap_load += 1

    # Sparse DDR3 expert table (unique active (layer, slot) pairs -> exact word offset)
    wbeats = (D * VB) // 512
    burst_beats = 1 + wbeats
    stride_log2 = math.ceil(math.log2(burst_beats))
    ddr_layer_stride = (PK * PK) << stride_log2
    if a.young:
        ddr_layer_stride *= 2                                  # young value rows at slot YSLOT0 + idx
    nddr_slots = 0
    with open(f"{a.out}/ddr3_slots.hex", "w") as f:
        for loff in range(a.nlayers):
            V = im.layers[a.layer + loff]["values"]
            uniq_slots = sorted(set(int(s) for s in layer_slots[loff].reshape(-1)))
            for s in uniq_slots:
                off = loff * ddr_layer_stride + (s << stride_log2)
                beats = pack_expert_beats(V.w[s], V.mant[s], V.sh[s], VB)
                f.write(f"{off:x}\n")
                for b in beats:
                    f.write(f"{b:0128x}\n")
                nddr_slots += 1
            if a.young:
                Y = yl[loff]
                for i in sorted(set(int(v) for v in Y["idx"].flatten().tolist() if v >= 0)):
                    s = Y["src"][i]
                    f.write(f"{loff * ddr_layer_stride + ((YSLOT0 + i) << stride_log2):x}\n")
                    for b in pack_expert_beats(V.w[s], V.mant[s], V.sh[s], VB):
                        f.write(f"{b:0128x}\n")
                    nddr_slots += 1

    nymem = 0
    if a.young:
        hx = lambda v: format(v & ((1 << 512) - 1), "0128x")
        with open(f"{a.out}/ymem.hex", "w") as f:              # addr, beat (absolute word address)
            for loff, Y in enumerate(yl):
                lb = Y_BASE + loff * Y_STRIDE
                bks = set(b for bs in Y["bk"] for b in bs) | set(Y["table"])
                for b in sorted(bks):
                    ents = Y["table"].get(b, [])
                    v = len(ents)
                    for j, i in enumerate(ents):
                        v |= ((int(Y["KS"][i]) << 20) | i) << (32 + 36 * j)
                    f.write(f"{lb + b:x} {hx(v)}\n"); nymem += 1
                for i in range(Y["K8"].shape[0]):
                    for r in range(D // 64):
                        v = 0
                        for l in range(64):
                            v |= (int(Y["K8"][i, 64 * r + l]) & 0xFF) << (8 * l)
                        f.write(f"{lb + YKEY_OFF + 8 * i + r:x} {hx(v)}\n"); nymem += 1
        with open(f"{a.out}/ymu.hex", "w") as f:
            for Y in yl:
                for v in Y["mu"].tolist():
                    f.write(f"{v & 0xFFFFFFFF:08x}\n")
        with open(f"{a.out}/ytrace.hex", "w") as f:            # per token, per layer: 16 qc beats + meta
            for t in range(a.ntok):
                for Y in yl:
                    tq = YC.trace_qc(Y["qc"])
                    for r in range(D // 64):
                        for h in range(2):
                            v = 0
                            for l in range(32):
                                v |= (int(tq[t, 64 * r + 32 * h + l]) & 0xFFFF) << (16 * l)
                            f.write(hx(v) + "\n")
                    v = 0
                    for h, b in enumerate(Y["bk"][t]):
                        v |= b << (20 * h)
                    nh = int((Y["idx"][t] >= 0).sum())
                    v |= Y["ncand"][t] << 80 | nh << 88 | (int(Y["cmax"][t]) & 0xFFFFFFFF) << 96
                    for k in range(4):
                        v |= max(int(Y["idx"][t, k]), 0) << (128 + 20 * k)
                        v |= int(Y["w"][t, k]) << (208 + 20 * k)
                    f.write(hx(v) + "\n")

    # Token input x_in and golden expected x_out
    with open(f"{a.out}/x_in.hex", "w") as f:
        for t in range(a.ntok):
            for j in range(D):
                f.write(f"{int(x_in[t, j]) & 0xFFFFFFFF:08x}\n")
    with open(f"{a.out}/x_out.hex", "w") as f:
        for t in range(a.ntok):
            for j in range(D):
                f.write(f"{int(x_out[t, j]) & 0xFFFFFFFF:08x}\n")

    with open(f"{a.out}/cfg.svh", "w") as f:
        f.write(f"localparam int NLAY_CFG   = {a.nlayers};\n")
        f.write(f"localparam int D_CFG      = {D};\n")
        f.write(f"localparam int H_CFG      = {H};\n")
        f.write(f"localparam int DK_CFG     = {DK};\n")
        f.write(f"localparam int DV_CFG     = {DV};\n")
        f.write(f"localparam int RH_CFG     = {RH};\n")
        f.write(f"localparam int DQ_CFG     = {DQ};\n")
        f.write(f"localparam int PK_CFG     = {PK};\n")
        f.write(f"localparam int P_CFG      = {P};\n")
        f.write(f"localparam int UNITS_CFG  = {U};\n")
        f.write(f"localparam int SB_CFG     = {a.sb};\n")
        f.write(f"localparam int VB_CFG     = {VB};\n")
        f.write(f"localparam int QSCALE_CFG = {im.qscale};\n")
        f.write(f"localparam int TMV_D_CFG  = {tmv_depth};\n")
        f.write(f"localparam int TMV_R_CFG  = {tmv_rdepth};\n")
        f.write(f"localparam int DDR_LSTR   = {ddr_layer_stride};\n")
        f.write(f"localparam int NTOK       = {a.ntok};\n")
        f.write(f"localparam int NW_LOAD    = {len(w_entries)};\n")
        f.write(f"localparam int NS_LOAD    = {len(s_entries)};\n")
        f.write(f"localparam int NLUT_LOAD  = {nlut_load};\n")
        f.write(f"localparam int NTAP_LOAD  = {ntap_load};\n")
        f.write(f"localparam int NDDR_SLOTS = {nddr_slots};\n")
        f.write(f"localparam int BURST_B    = {burst_beats};\n")
        f.write(f"localparam int YOUNG      = {1 if a.young else 0};\n")
        f.write(f"localparam int NYMEM      = {max(nymem, 1)};\n")
        f.write(f"localparam int Y_BASE     = {Y_BASE};\n")
        f.write(f"localparam int Y_STRIDE   = {Y_STRIDE};\n")
        f.write(f"localparam int YTR_BASE   = {YTR_BASE};\n")
        f.write(f"localparam int Y_TH       = {yl[0]['th'] if a.young else 0};\n")
        f.write(f"localparam int Y_I1       = {yl[0]['i1'] if a.young else 0};\n")

    print(f"wrote {a.nlayers} layer(s) ({a.run} L{a.layer}..L{a.layer + a.nlayers - 1}, {a.ntok} toks, "
          f"D={D}, PK={PK}, VB={VB}, SB={a.sb}, U={U}, tmv_w={w_base}/{tmv_depth}, "
          f"tmv_s={s_base}/{tmv_rdepth}, active_slots={nddr_slots}) to {a.out}")


if __name__ == "__main__":
    main()
