"""End-to-end check of hw/board/young_learn.py without a card: a stand-in daemon speaks the card daemon's
protocol (YMU, YZERO, YCFG, YWR, LEARN) on top of the PyTorch model. Its young tables are decoded from a
DDR3 dict that only YWR/YZERO change, its lookup is the card-exact one (aa/young_card.py, which the RTL
matches bit for bit), and LEARN returns the final residual and the 17-beat traces as the card would.

CardYoung learns the facts through that protocol; recall is then measured on the decoded card memory and
set against the reference learner (scripts/local_learn.run, card mode) on the same facts.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import threading

import numpy as np
import torch

ROOTDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOTDIR)
sys.path.insert(0, os.path.join(ROOTDIR, "scripts"))
sys.path.insert(0, os.path.join(ROOTDIR, "hw", "board"))
import aa.young_card as YC                       # noqa: E402
import aa.young_host as YH                       # noqa: E402
import local_learn as LL                         # noqa: E402
import young_learn as YLN                        # noqa: E402
from young_host_check import encode_trace        # noqa: E402
from aa_server import parse_kv                    # noqa: E402

PER = 6


class Card:
    def __init__(self):
        self.mem = {}
        self.mu = None
        self.cfg = None


class FakeDaemon:
    def __init__(self, model, tok, bundle, meta, layers, theta):
        self.model, self.tok, self.bundle, self.meta = model, tok, bundle, meta
        self.mems = model.memories()
        self.layers, self.theta = sorted(layers), theta
        self.lock = threading.Lock()
        self.ready_info = {"cards": 3}
        self.cards = [Card() for _ in range(3)]
        self.out = collections.deque()
        self.proc = self
        self.stdin = self
        self.stdout = self
        self.stride = int(meta["ddr_layer_stride"])
        self.learn_calls = 0

    # file-like plumbing for CardYoung.run
    def write(self, s):
        self.out.extend(self.handle(s.strip()))

    def flush(self):
        pass

    def readline(self):
        return self.out.popleft() + "\n"

    def encode(self, text):
        return self.tok.encode(text).ids

    def _cmd_line(self, line):
        return parse_kv(self.handle(line)[0])

    # card memory -> young tables of the PyTorch model
    def sync(self):
        for li in self.layers:
            k, loc = li // PER, li % PER
            c = self.cards[k]
            base, ys = c.cfg["base"], c.cfg["stride"]
            yg = self.mems[li].young
            lo = base + loc * ys
            ents = collections.defaultdict(list)
            ks_of = {}
            for a in [a for a in c.mem if lo <= a < lo + YH.YKEY_OFF]:
                v = YH.words_beat(c.mem[a])
                for j in range(v & 0xF):
                    e = v >> (32 + 36 * j)
                    i, ks = e & 0xFFFFF, (e >> 20) & 0xFFFF
                    ents[i].append(a - lo)
                    ks_of[i] = ks
            n = max(ents) + 1 if ents else 0
            K8 = np.zeros((n, 512), np.int64)
            V = np.zeros((n, 512), np.int64)
            B = -np.ones((n, 4), np.int64)
            KS = np.zeros(n, np.int64)
            for i in range(n):
                for r in range(8):
                    v = YH.words_beat(c.mem[lo + YH.YKEY_OFF + 8 * i + r])
                    for l in range(64):
                        K8[i, 64 * r + l] = YH.sfield(v, 8 * l, 8)
                va = loc * self.stride + ((YH.YSLOT0 + i) << 3)
                hdr = c.mem[va][0]
                sc = (hdr & 0x1FFF) / 2.0 ** ((hdr >> 13) & 0x3F)
                for b in range(4):
                    v = YH.words_beat(c.mem[va + 1 + b])
                    for e in range(128):
                        V[i, 128 * b + (e % 16) * 8 + e // 16] = YH.sfield(v, 32 * (e % 16) + 4 * (e // 16), 4)
                bs = ents[i]
                B[i, :len(bs)] = bs
                KS[i] = ks_of[i]
            yg.K8, yg.KS, yg.B = torch.from_numpy(K8), torch.from_numpy(KS), torch.from_numpy(B)
            yg.V = torch.from_numpy(V).float()
            if n:
                yg.scale = sc     # the card applies the row's own scale word
            yg.theta = c.cfg["theta_q"] / YC.ONE

    def handle(self, line):
        f = line.split()
        cmd = f[0]
        if cmd == "YMU":
            k = int(f[1])
            mu = np.fromfile(f[2], dtype="<i4").reshape(PER, 512)
            for loc in range(PER):
                li = k * PER + loc
                if li in self.layers:   # the card uses what it is sent (another run of mean_query differs slightly)
                    dmax = int(np.abs(mu[loc] - YC.f16(self.mems[li].young.mu).numpy()).max())
                    assert dmax <= 2000, f"YMU L{li} differs by {dmax}"  # bf16 mean differs by thread count
                    self.mems[li].young.mu = torch.from_numpy(mu[loc].astype(np.float64) / YC.ONE).float()
            self.cards[k].mu = mu
            return [f"OK card={k} n={mu.size}"]
        if cmd == "YZERO":
            k, a0, n = int(f[1]), int(f[2], 0), int(f[3], 0)
            m = self.cards[k].mem
            for a in [a for a in m if a0 <= a < a0 + n]:
                del m[a]
            return [f"OK card={k} n={n}"]
        if cmd == "YCFG":
            k = int(f[1])
            self.cards[k].cfg = dict(mask=int(f[2], 0), trace=int(f[3]), base=int(f[4], 0), stride=int(f[5], 0),
                                     tbase=int(f[6], 0), theta_q=int(f[7]), inv1mt=int(f[8]))
            assert self.cards[k].cfg["inv1mt"] == YC.inv1mt_q(self.theta)
            return [f"OK card={k} mask={f[2]} trace={f[3]}"]
        if cmd == "YWR":
            k = int(f[1])
            r = np.fromfile(f[2], dtype="<u4").reshape(-1, 17)
            for row in r:
                self.cards[k].mem[int(row[0])] = [int(x) for x in row[1:]]
            return [f"OK card={k} n={len(r)}"]
        if cmd == "LEARN":
            self.learn_calls += 1
            ids = [int(x) for x in f[3].split(",")]
            self.sync()
            hs = []
            hk = self.model.norm.register_forward_hook(lambda m, i, o: hs.append(i[0].detach()))
            with torch.no_grad():
                self.model(torch.tensor(ids)[None])
            hk.remove()
            h = hs[-1][0].float()
            out = []
            for t in range(len(ids)):
                out.append("LH %d " % t + " ".join("%08x" % (int(v) & 0xFFFFFFFF)
                                                    for v in (h[t].double() * YC.ONE).round().long()))
                for k in (1, 2):
                    words = []
                    for loc in range(PER):
                        li = k * PER + loc
                        mm = self.mems[li]
                        if li not in self.layers or mm.last_yi is None:
                            idx, w, cm, nh = [0] * 4, [0] * 4, -1, 0
                        else:
                            idx = mm.last_yi[t].tolist()
                            w = [int(round(float(x) * YC.ONE)) for x in mm.last_yw[t]]
                            cm = int(round(float(mm.last_ymax[t]) * YC.ONE))
                            nh = sum(1 for x in w if x > 0)
                        if li in self.layers:
                            words += encode_trace(YC.trace_qc(mm.last_qc[t]).numpy(), mm.last_b[t].numpy(), 0, nh,
                                                  cm, idx, w)
                        else:
                            words += [0] * (17 * 16)
                    out.append(f"LT {t} {k} " + " ".join("%08x" % x for x in words))
            return out + [f"LEARN_DONE {len(ids)} cyc=0"]
        return [f"ERR unknown {cmd}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e4-p3")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--bundle", required=True, help="dir with emb_head.npz and meta.json")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--ref", action="store_true", help="also run the reference learner on the same facts")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    LL.patch_memory()
    model, *_ = LL.load_run(a.run, torch.device("cpu"))
    for p in model.parameters():
        p.requires_grad_(False)
    tok = LL.Tokenizer.from_file(f"{LL.ROOT}/tok/bpe16k-v2.json")
    eps = LL.EP[:20] if a.split == "dev" else LL.EP[20:]
    web = np.memmap(f"{LL.ROOT}/data/v2/val.bin", dtype=np.uint16, mode="r")
    layers = set(range(6, 17))
    mu = LL.mean_query(model)
    meta = json.load(open(os.path.join(a.bundle, "meta.json")))
    meta["ddr_layer_stride"] = 0x400000      # a --young bundle
    res = {}
    if a.ref:
        r = LL.run(model, tok, web, eps, "young", "sr", 0.1, a.passes, layers=layers, theta=0.85, theta_new=0.85,
                   mu=mu, bmode="slot", card=True, bcap=13)
        res["reference"] = {k: r[k] for k in ("verbatim", "paraphrase", "web", "rows")}
        print("reference", res["reference"], flush=True)
    # card-mode young tables on the model; the stand-in daemon fills them from its DDR3 only
    L = LL.Learner(model, "young", "sr", 0.1, 0, layers=layers, theta=0.85, theta_new=0.85, mu=mu, bmode="slot",
                   card=True, bcap=13)
    dm = FakeDaemon(model, tok, a.bundle, meta, layers, 0.85)
    yl = YLN.CardYoung(dm, a.cfg, layers=layers)
    yl.setup(zero=False)
    rng = np.random.default_rng(0)
    for p in range(a.passes):
        for i in rng.permutation(len(eps)):
            st = yl.learn(eps[i]["doc"])
        print(f"pass {p + 1}: {st}", flush=True)
    dm.sync()
    for li in layers:
        assert dm.mems[li].young.K8.shape[0] == yl.cards[li // PER].L[li % PER].V.shape[0]
    L.reset_cand()
    res["card_protocol"] = dict(verbatim=LL.recall(model, tok, eps, "verbatim"),
                                paraphrase=LL.recall(model, tok, eps, "paraphrase"),
                                web=round(LL.web_loss(model, web), 4), rows=st["neurons"], n=len(eps))
    print("card protocol", res["card_protocol"], flush=True)
    yl.clear()
    dm.sync()
    assert all(dm.mems[li].young.K8.shape[0] == 0 for li in layers)
    res["after_clear"] = dict(verbatim=LL.recall(model, tok, eps, "verbatim"), web=round(LL.web_loss(model, web), 4))
    print("after clear", res["after_clear"], flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
