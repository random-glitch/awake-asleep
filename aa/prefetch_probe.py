"""Can expert reads be predicted ahead of time? (prefetch / cache feasibility)

Two questions, measured on held-out text, gate-weighted per layer:
  1. reuse:  share of token t's expert reads that were already read in the last W tokens
             (= hit rate of a cache holding everything touched in that window), and how many
             distinct rows that window holds (= cache size needed).
  2. ahead:  run layer l's router on layer l-k's memory input (available k layers early, e.g.
             on the upstream card) with an over-fetch of F x the normal picks per head; share
             of layer l's true reads the prefetched set covers.

    python -m aa.prefetch_probe [run] [n_seqs] [seq_len]
"""
import os, sys, torch, numpy as np
from aa.model import AwakeAsleep, Config, ternary

ROOT = os.environ.get("AA_DATA_DIR", "./work")
run = sys.argv[1] if len(sys.argv) > 1 else "e3-t4-2b"
NS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
T = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
dev = torch.device(os.environ.get("DEVICE", "cuda:0"))
ck = torch.load(f"{ROOT}/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False)
c = Config(**ck["config"])
m = AwakeAsleep(c).to(dev); m.load_state_dict(ck["model"]); del ck; m.eval()
assert c.router == "pkm", "probe written for product-key routing"
L, H, P = len(m.blocks), c.r_heads, c.per_head
val = np.memmap(f"{ROOT}/data/v2/val.bin", dtype=np.uint16, mode="r")

xin = {}
for li, b in enumerate(m.blocks):
    orig = b.mem.route
    def r(x, idx=None, _o=orig, _l=li):
        xin[_l] = x.detach(); return _o(x, idx)
    b.mem.route = r


def route_wide(mem, x, F):
    """Product-key route keeping F*P picks per head (no softmax needed: a set)."""
    q = mem.query(x).float().view(-1, H, c.dq); half = c.dq // 2
    sk = ternary(mem.subkeys) if c.pk_keys == "ternary" else mem.subkeys
    s1 = torch.einsum("nhq,hcq->nhc", q[..., :half], sk[0].float())
    s2 = torch.einsum("nhq,hcq->nhc", q[..., half:], sk[1].float())
    Q = F * P
    v1, i1 = s1.topk(Q, -1); v2, i2 = s2.topk(Q, -1)
    val_, j = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2).topk(Q, -1)
    return (i1.gather(-1, j // Q) * c.pk + i2.gather(-1, j % Q))  # [N, H, Q]


WINDOWS, FS, KS = (1, 8, 64, 512), (1, 2, 4, 8), (1, 2)
reuse = {w: [] for w in WINDOWS}; rows = {w: [] for w in WINDOWS}
ahead = {(k, f): [] for k in KS for f in FS}
rng = np.random.default_rng(0)
with torch.no_grad():
    for s in range(NS):
        o = int(rng.integers(0, len(val) - T - 1))
        ids = torch.tensor(val[o:o + T].astype(np.int64), device=dev)[None]
        m(ids)
        for l in range(L):
            slot, gate = m.blocks[l].mem.route(xin[l])       # [T, H*P]
            slot = slot.view(T, H, P); gate = gate.view(T, H, P)
            gs = gate.sum((1, 2))                            # mass per token (= H)
            # 1. reuse within the last W tokens, per head (a cache keyed by head and slot)
            key = (slot + torch.arange(H, device=dev).view(1, H, 1) * c.n_slots).view(T, -1).cpu().numpy()
            g = gate.view(T, -1).cpu().numpy()
            last = {}
            hits = {w: 0.0 for w in WINDOWS}; tot = 0.0
            for t in range(T):
                for kk, gg in zip(key[t], g[t]):
                    p = last.get(kk)
                    if p is not None:
                        for w in WINDOWS:
                            if t - p <= w: hits[w] += gg
                    tot += gg
                for kk in key[t]: last[kk] = t
            for w in WINDOWS:
                reuse[w].append(hits[w] / tot)
                rows[w].append(np.mean([len(np.unique(key[max(0, t - w):t + 1])) for t in range(w, T, max(1, T // 32))]))
            # 2. predict layer l's reads from layer l-k's memory input
            for k in KS:
                if l - k < 0: continue
                for F in FS:
                    pred = route_wide(m.blocks[l].mem, xin[l - k], F)       # [T, H, F*P]
                    hit = (slot.unsqueeze(-1) == pred.unsqueeze(-2)).any(-1)  # [T, H, P]
                    ahead[(k, F)].append(((gate * hit).sum() / gate.sum()).item())
        print(f"seq {s + 1}/{NS}", flush=True)

print(f"\n{run}: {L} layers, {H} heads x {P} reads = {H * P} rows/layer/token, {c.n_slots:,} slots/head")
print("reuse (gate-weighted share already read in the last W tokens; distinct rows held per layer):")
for w in WINDOWS:
    print(f"  W={w:4d}: hit {100 * np.mean(reuse[w]):5.1f}%   rows {np.mean(rows[w]):8.0f}")
print("predict layer l from layer l-k input, over-fetch F x picks per head (share of true reads covered):")
for k in KS:
    print(f"  k={k}: " + "  ".join(f"F={F}: {100 * np.mean(ahead[(k, F)]):5.1f}%" for F in FS))
