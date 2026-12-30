"""Routing overlap probe for the sleep loop.

At the position that predicts a recall query's answer, what share of the expert reads
(gate-weighted, per layer) land on slots that were read at the answer-predicting position of
the day doc (and of the dreams)? Sleep only teaches those slots the answer, so this bounds
what sleep can recall. e3-t4-2b-sft, 100 facts: verbatim ~100%, paraphrase 3% (doc only) /
22% (16 mixed dreams) -- the paraphrase failure is mostly a routing miss.

    python -m aa.route_probe [run] [dream_cache.json]
"""
import json, os, sys, torch, numpy as np
from tokenizers import Tokenizer
from aa.model import AwakeAsleep, Config
ROOT = os.environ.get("AA_DATA_DIR", "./work")
run = sys.argv[1] if len(sys.argv) > 1 else "e3-t4-2b-sft"
dev = torch.device(os.environ.get("DEVICE", "cuda:0")); torch.cuda.set_device(dev)
tok = Tokenizer.from_file(f"{ROOT}/tok/bpe16k-v2.json")
ck = torch.load(f"{ROOT}/runs/{run}/ckpt.pt", map_location="cpu", weights_only=False)
m = AwakeAsleep(Config(**ck["config"])).to(dev); m.load_state_dict(ck["model"]); del ck; m.eval()
eps = json.load(open(os.path.join(os.path.dirname(__file__), "sleep_episodes_100.json")))
dreams = json.load(open(sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/scratch/sleep_dreams_100_n16.json"))
L = len(m.blocks)
cap = {}
for li, b in enumerate(m.blocks):
    orig = b.mem.route
    def r(x, idx=None, _o=orig, _l=li):
        s, g = _o(x, idx); cap[_l] = (s, g); return s, g
    b.mem.route = r

@torch.no_grad()
def routes(ids):
    m(torch.tensor(ids, device=dev)[None]); return {l: (cap[l][0], cap[l][1]) for l in range(L)}

def find(ids, sub):
    for i in range(1, len(ids) - len(sub) + 1):
        if ids[i:i + len(sub)] == sub: return i
    return -1

NF = [0, 0]
def written(ep, use_dreams, kind):
    # slots read at the position that predicts the answer's first token
    S = [set() for _ in range(L)]
    ans = tok.encode(ep[kind][1]).ids
    seqs = [ep["doc"]] + (dreams.get(ep["id"], []) if use_dreams else [])
    for s in seqs:
        ids = tok.encode(s).ids; i = find(ids, ans)
        NF[i < 0] += 1
        if i < 0: continue
        rt = routes(ids)
        for l in range(L): S[l].update(rt[l][0][i - 1].tolist())
    return S

res = {k: np.zeros((2, L)) for k in ("verbatim", "paraphrase")}  # [doc-only, +dreams] x layer
for ep in eps:
    for kind in res:
        Ws = [written(ep, False, kind), written(ep, True, kind)]
        p, t = ep[kind]; pi, ti = tok.encode(p).ids, tok.encode(t).ids
        ids = pi + ti; rt = routes(ids[:-1])
        pos = [len(pi) - 1]   # positions predicting the answer
        for w, W in enumerate(Ws):
            for l in range(L):
                s, g = rt[l][0][pos].cpu(), rt[l][1][pos].cpu()
                hit = torch.tensor([[x in W[l] for x in row] for row in s.tolist()])
                res[kind][w, l] += float((g * hit).sum() / g.sum())
for kind in res:
    r = res[kind] / len(eps)
    print(f"{kind:10s} doc-only  " + " ".join(f"L{l}:{v:5.1%}" for l, v in enumerate(r[0])))
    print(f"{kind:10s} +dreams   " + " ".join(f"L{l}:{v:5.1%}" for l, v in enumerate(r[1])))
print("answer found / not found in written seqs:", NF)
