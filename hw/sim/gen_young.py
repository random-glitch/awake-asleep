"""Test vectors for tb_young.sv: young_match against the card-exact reference aa/young_card.py.

Synthetic but shaped like e4-p3 (|q - mu| a few units, keys born on nearby queries). Covers: hits and
misses around theta, a neuron filed in two of a token's buckets, identical keys (tie -> lower index),
empty buckets, a full 13-entry bucket, a token with no candidates, q == mu (qn floor) and qc saturation.
"""
from __future__ import annotations

import argparse
import os
import random

import torch

from aa import young_card as YC

D, NL, NB, BCAP = 512, 6, 4, 13
M = 320                      # young neurons
NT = 24                      # tokens
BKT_BASE, KEY_BASE, TR_BASE = 0x1000, 0x4000, 0x8000
THETA = 0.85


def hexw(v: int, bits: int) -> str:
    return format(v & ((1 << bits) - 1), "0%dx" % ((bits + 3) // 4))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = torch.Generator().manual_seed(a.seed)
    rnd = random.Random(a.seed)

    mu = (torch.randn(NL, D, generator=g) * 3).mul(65536).round().long()          # F16
    tok_layer = [t % NL for t in range(NT)]
    dq = (torch.randn(NT, D, generator=g) * 2.0)
    dq[3] = 0                                                                     # q == mu
    dq[5, :40] = 40.0                                                             # saturates qc
    q = mu[tok_layer] + dq.mul(65536).round().long()

    qc, inv = YC.prep_query(q.double() / 65536, mu[tok_layer].double() / 65536)

    # neurons: 6 born near each of the first 16 tokens' queries, the rest random; 2 exact key copies
    keys = []
    for t in range(16):
        for j in range(6):
            keys.append(qc[t].double() + torch.randn(D, generator=g, dtype=torch.float64) * qc[t].double().std() * (0.15 + 0.25 * j))
    while len(keys) < M:
        keys.append(torch.randn(D, generator=g, dtype=torch.float64) * 1000)
    K8, KS = YC.make_key(torch.stack(keys).round().long())
    K8[201], KS[201] = K8[2], KS[2]                                                # identical to neuron 2
    K8[250], KS[250] = K8[7], KS[7]

    # buckets
    table: dict[int, list[int]] = {}
    tok_b = []
    nxt = 1
    for t in range(NT):
        bs = []
        for h in range(NB):
            b = (h << 11) + nxt                                                  # real tables use h << 18
            nxt += 1
            bs.append(b)
            if t == 20:                                                           # no candidates
                ents = []
            elif h == 3 and t % 4 == 1:
                ents = []
            elif h == 2 and t % 5 == 0:
                ents = rnd.sample(range(96, M), BCAP)
            else:
                ents = rnd.sample(range(96, M), rnd.randint(0, 6))
            if t < 16 and h == 0:
                ents = list(range(6 * t, 6 * t + 3)) + ents
            if t < 16 and h == 1:
                ents = [6 * t + 1, 6 * t + 3, 6 * t + 4, 6 * t + 5] + ents           # 6t+1 filed twice
            if t in (0, 1):
                ents = ents + [201, 250]
            table[b] = ents[:BCAP]
        tok_b.append(bs)

    # reference
    th_q, i1 = YC.theta_q(THETA), YC.inv1mt_q(THETA)
    cand = torch.zeros(NT, M, dtype=torch.bool)
    ncand = []
    for t in range(NT):
        n = 0
        for b in tok_b[t]:
            for i in table[b]:
                cand[t, i] = True
            n += len(table[b])
        ncand.append(n)
    idx, wq, cmax = YC.match(qc, inv, K8, KS, cand, th_q, i1)

    # DDR3 image (sparse $readmemh)
    mem = {}
    for b, ents in table.items():
        v = len(ents)
        for j, i in enumerate(ents):
            v |= ((int(KS[i]) << 20) | i) << (32 + 36 * j)
        mem[BKT_BASE + b] = v
    for i in range(M):
        for r in range(D // 64):
            v = 0
            for l in range(64):
                v |= (int(K8[i, 64 * r + l]) & 0xFF) << (8 * l)
            mem[KEY_BASE + 8 * i + r] = v
    with open(f"{a.out}/mem.hex", "w") as f:
        for ad in sorted(mem):
            f.write("@%x\n%s\n" % (ad, hexw(mem[ad], 512)))

    with open(f"{a.out}/mu.hex", "w") as f:
        for v in mu.flatten().tolist():
            f.write(hexw(v, 32) + "\n")
    with open(f"{a.out}/q.hex", "w") as f:
        for v in q.flatten().tolist():
            f.write(hexw(v, 32) + "\n")
    with open(f"{a.out}/tok.hex", "w") as f:                                    # {layer 4b, buckets 4x20}
        for t in range(NT):
            v = tok_layer[t] << 80
            for h, b in enumerate(tok_b[t]):
                v |= b << (20 * h)
            f.write(hexw(v, 84) + "\n")
    tq = YC.trace_qc(qc)
    hits = 0
    with open(f"{a.out}/exp_trace.hex", "w") as f:
        for t in range(NT):
            for r in range(D // 64):
                for h in range(2):
                    v = 0
                    for l in range(32):
                        v |= (int(tq[t, 64 * r + 32 * h + l]) & 0xFFFF) << (16 * l)
                    f.write(hexw(v, 512) + "\n")
            v = 0
            for h, b in enumerate(tok_b[t]):
                v |= b << (20 * h)
            nh = int((idx[t] >= 0).sum())
            hits += nh
            v |= ncand[t] << 80 | nh << 88 | (int(cmax[t]) & 0xFFFFFFFF) << 96
            for k in range(4):
                v |= max(int(idx[t, k]), 0) << (128 + 20 * k)
                v |= int(wq[t, k]) << (208 + 20 * k)
            f.write(hexw(v, 512) + "\n")
    with open(f"{a.out}/params.svh", "w") as f:
        f.write(f"localparam int NT = {NT};\nlocalparam int TH_Q = {th_q};\nlocalparam int INV1MT = {i1};\n"
                f"localparam int BKT_BASE = {BKT_BASE};\nlocalparam int KEY_BASE = {KEY_BASE};\n"
                f"localparam int TR_BASE = {TR_BASE};\n")
    sat = int((qc.abs() == YC.QC_MAX).sum() + (qc == -YC.QC_MAX - 1).sum())
    print(f"young: {NT} tokens, {M} neurons, {sum(ncand)} candidates, {hits} hits, "
          f"{int((cmax < 0).sum())} tokens without candidates, {sat} saturated qc, "
          f"w range {int(wq[idx >= 0].min())}..{int(wq.max())}")


if __name__ == "__main__":
    main()
