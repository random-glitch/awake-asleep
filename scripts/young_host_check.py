"""Check aa/young_host.py against the reference learner (scripts/local_learn.py, card mode).

Runs Learner(rule young, card, bmode slot, bcap 13) on real facts. Before each grow it encodes every
learning layer's per-token state into the card's 17-beat trace, parses it back with young_host, and
steps a YoungHost on the same records with the same random stream. After each sequence:
  * the host's tables (keys, key scales, buckets, values) must equal the reference's exactly;
  * the DDR3 writes, applied to an empty memory and decoded, must give the same tables back;
  * head_err (numpy, from the final hidden state) must match torch's gradient on one sequence.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import aa.young_card as YC                       # noqa: E402
import aa.young_host as YH                       # noqa: E402
import local_learn as LL                         # noqa: E402


def encode_trace(q16, bkt, cnt, nh, cmax, idx, w):
    """Card trace layout (hw/sim/gen_young.py exp_trace.hex) -> 17 x 16 u32."""
    words = []
    for r in range(len(q16) // 64):
        for h in range(2):
            v = 0
            for l in range(32):
                v |= (int(q16[64 * r + 32 * h + l]) & 0xFFFF) << (16 * l)
            words += YH.beat_words(v)
    v = 0
    for h, b in enumerate(bkt):
        v |= int(b) << (20 * h)
    v |= (cnt & 0xFF) << 80 | nh << 88 | (int(cmax) & 0xFFFFFFFF) << 96
    for k in range(4):
        v |= max(int(idx[k]), 0) << (128 + 20 * k)
        v |= int(w[k]) << (208 + 20 * k)
    return words + YH.beat_words(v)


def decode(mem, host, li, n, d):
    """Read layer li's tables back out of the DDR3 dict."""
    L = host.L[li]
    k8 = np.zeros((n, d), np.int64)
    V = np.zeros((n, d), np.int64)
    for i in range(n):
        for r in range(d // 64):
            v = YH.words_beat(mem[host.a_key(li, i) + r])
            for l in range(64):
                k8[i, 64 * r + l] = YH.sfield(v, 8 * l, 8)
        hdr = mem[host.a_value(li, i)][0]
        assert hdr == (((L.sh & 0x3F) << 13) | (L.mant & 0x1FFF)), "value row scale word"
        for b in range(d * 4 // 512):
            v = YH.words_beat(mem[host.a_value(li, i) + 1 + b])
            for e in range(128):
                V[i, 128 * b + (e % 16) * 8 + e // 16] = YH.sfield(v, 32 * (e % 16) + 4 * (e // 16), 4)
    ents = {}
    for b in L.fill:
        v = YH.words_beat(mem[host.a_bucket(li, b)])
        nn = v & 0xF
        ents[b] = [((v >> (32 + 36 * j + 20)) & 0xFFFF, (v >> (32 + 36 * j)) & 0xFFFFF) for j in range(nn)]
    return k8, V, ents


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e4-p3")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    LL.patch_memory()
    model, *_ = LL.load_run(a.run, torch.device("cpu"))
    for p in model.parameters():
        p.requires_grad_(False)
    tok = LL.Tokenizer.from_file(f"{LL.ROOT}/tok/bpe16k-v2.json")
    eps = LL.EP[:a.n]
    layers = set(range(6, 17))
    mu = LL.mean_query(model)
    L = LL.Learner(model, "young", "sr", 0.1, 0, layers=layers, theta=0.85, theta_new=0.85, mu=mu,
                   bmode="slot", card=True, bcap=13)
    mems = L.mems
    d = mems[6].q_values.shape[1]
    g = torch.Generator().manual_seed(0)       # same seed as Learner(seed=0): the shared random stream

    def sr(u):
        t = torch.from_numpy(np.ascontiguousarray(u, dtype=np.float32))
        fl = t.floor()
        return (fl + (torch.rand(t.shape, generator=g) < (t - fl)).float()).numpy()

    # global layer ids here (the card uses 0-5), so the young tables sit clear of every value row
    lay = YH.Layout(young_base=0x10000000, young_stride=0x200000, ddr_layer_stride=0x400000)
    host = YH.YoungHost(lay, {li: mems[li].young.scale for li in layers}, d=d, lr=0.1, theta_new=0.85, sr=sr)
    mem = {}
    stats = dict(steps=0, writes=0, tokens=0)
    orig = L.grow

    def grow(err, wrong):
        recs = []
        for t in range(err.shape[0]):
            trs = {}
            for li in layers:
                mm = mems[li]
                q16 = YC.trace_qc(mm.last_qc[t]).numpy()
                bkt = mm.last_b[t].numpy()
                if mm.last_yi is None:
                    idx, w, cm, nh = [0] * 4, [0] * 4, -1, 0
                else:
                    idx = mm.last_yi[t].tolist()
                    w = [int(round(float(x) * YC.ONE)) for x in mm.last_yw[t]]
                    cm = int(round(float(mm.last_ymax[t]) * YC.ONE))
                    nh = sum(1 for x in w if x > 0)
                tr = YH.parse_trace(encode_trace(q16, bkt, 0, nh, cm, idx, w), d)
                assert (tr.q16 == q16).all() and (tr.buckets == bkt).all() and tr.cmax == cm
                trs[li] = tr
            recs.append(dict(traces=trs, err=err[t].numpy(), wrong=bool(wrong[t])))
        ws = host.step(recs)
        for ad, w in ws:
            mem[ad] = w
        orig(err, wrong)
        stats["steps"] += 1
        stats["writes"] += len(ws)
        stats["tokens"] += err.shape[0]
        for li in layers:
            yg, H = mems[li].young, host.L[li]
            n = yg.K8.shape[0]
            assert H.V.shape[0] == n, (li, H.V.shape, n)
            assert (H.K8 == yg.K8.numpy()).all() and (H.KS == yg.KS.numpy()).all(), f"keys L{li}"
            assert (H.B == yg.B.view(-1, 4).numpy()).all(), f"buckets L{li}"
            assert (H.V == yg.V.numpy().astype(np.int64)).all(), f"values L{li} step {stats['steps']}"
            if n:
                k8, V, ents = decode(mem, host, li, n, d)
                assert (k8 == H.K8).all(), f"DDR keys L{li}"
                assert (V == H.V).all(), f"DDR values L{li}"
                for b, e in ents.items():
                    assert sorted(e) == sorted(H.fill[b]), f"DDR bucket {b} L{li}"
                for i in range(n):
                    for b in H.B[i]:
                        if b >= 0:
                            assert (int(H.KS[i]), i) in ents[int(b)]

    L.grow = grow
    # head_err against torch autograd on one sequence (final residual -> RMSNorm -> tied lm_head -> CE)
    ids = torch.tensor(tok.encode(eps[0]["doc"]).ids)[None]
    x = model.emb(ids[:, :-1])
    for b in model.blocks:
        x = b(x, ids[:, :-1])
    x = x.detach().float().requires_grad_()
    logits = F.linear(model.norm(x), model.emb.weight.float()).float()
    F.cross_entropy(logits[0], ids[0, 1:], reduction="sum").backward()
    E = model.emb.weight.float().numpy().astype(np.float64)
    nw = model.norm.w.float().numpy().astype(np.float64)
    worst = 0.0
    for t in range(x.shape[1]):
        e, wr = YH.head_err(x[0, t].detach().numpy(), nw, E, int(ids[0, t + 1]), model.norm.eps)
        ref = x.grad[0, t].numpy()
        worst = max(worst, float(np.abs(e - ref).max() / (np.abs(ref).max() + 1e-12)))
        assert wr == bool(logits[0, t].argmax() != ids[0, t + 1])
    print(f"head_err: worst relative error {worst:.2e} over {x.shape[1]} tokens", flush=True)
    assert worst < 1e-3

    rng = np.random.default_rng(0)
    for _ in range(a.passes):
        seqs = [e["doc"] for e in eps]
        for i in rng.permutation(len(seqs)):
            L.step(tok.encode(seqs[i]).ids)
    print(f"PASS young_host: {stats['steps']} sequences, {stats['tokens']} tokens, {host.n_rows()} neurons "
          f"over {len(layers)} layers, {stats['writes']} DDR3 beats written; tables identical to "
          f"local_learn and to the decoded card memory", flush=True)


if __name__ == "__main__":
    main()
