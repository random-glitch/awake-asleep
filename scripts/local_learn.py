"""Can the card teach itself? Simulates on-card learning rules on e4's expert memory.

Each rule reads the facts in aa/sleep_episodes_100.json once (or a few times) as plain text and
changes only the expert-table rows the model just used. The core is never touched.

Error source (what each layer's used rows are moved against):
  bp     true gradient at that layer's memory output (needs a backward pass: GPU-only today)
  local  the final error dL/dx_out, broadcast to every layer (the card can compute this from
         the output layer it already runs; exact for a pure residual stack)
Storage (how a row change lands):
  master fp32 master copy, int4 re-quantised per row (row scale may change)
  sr     int4 in place with the row's scale fixed, stochastic rounding (card-exact)
  rn     int4 in place, round to nearest (most small updates vanish)

Dev set: the 20 built-in episodes (tune lr). Test: episodes 20..99, run once per setting.
  python scripts/local_learn.py --rule local --store sr --lrs 0.3,1,3 --passes 1,3
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from aa.eval_suite import load_run
from aa import young_card as YC
from aa.model import Memory, SparseRowRead, GatedRead

ROOT = os.environ.get("AA_DATA_DIR", "./work")
DREAMS = {}
EP = json.load(open(os.path.join(os.path.dirname(__file__), "..", "aa", "sleep_episodes_100.json")))


def patch_memory():
    """Memory.forward that stores gate and slots, and lets the read become a grad leaf."""
    def fwd(self, x, idx=None, rx=None):
        B, T, d = x.shape
        slot, gate = self.route((x if rx is None else rx).reshape(-1, d), idx)
        self.last_slots, self.last_gate = slot.detach(), gate.detach()
        with torch.no_grad():
            y = F.embedding_bag(slot, self.q_values, per_sample_weights=gate.to(self.q_values.dtype),
                                mode="sum").float()
            yg = self.young
            if yg is not None:  # young neurons: fire when the router query matches the pattern they were born on
                qn = F.normalize(self.query((x if rx is None else rx).reshape(-1, d)).float() - yg.mu, dim=-1)
                self.last_q, self.last_yi, self.last_yw = qn, None, None
                self.last_b = buckets(self, (x if rx is None else rx).reshape(-1, d), yg.bmode) if yg.bmode else None
                if yg.card:  # card-exact integer lookup (aa/young_card.py, the RTL reference)
                    qc, inv = YC.prep_query(self.query((x if rx is None else rx).reshape(-1, d)).float(), yg.mu)
                    self.last_qc = qc
                    if yg.K8.shape[0]:
                        cand = (self.last_b[:, None, :] == yg.B[None, :, :]).any(-1)
                        yg.n_cand += float(cand.sum()); yg.n_tok += cand.shape[0]
                        i, wq, cm = YC.match(qc, inv, yg.K8, yg.KS, cand, YC.theta_q(yg.theta), YC.inv1mt_q(yg.theta), yg.k)
                        i, w = i.clamp(min=0), wq.float() / YC.ONE
                        self.last_yi, self.last_yw, self.last_ymax = i, w, cm.float() / YC.ONE
                        y = y + F.embedding_bag(i, yg.V.float() * yg.scale, per_sample_weights=w, mode="sum")
                elif yg.K.shape[0]:
                    sim = qn @ yg.K.T
                    if yg.bmode:  # filed lookup: only neurons sharing a router bucket with this token are checked
                        cand = (self.last_b[:, None, :] == yg.B[None, :, :]).any(-1)
                        yg.n_cand += float(cand.sum()); yg.n_tok += cand.shape[0]
                        sim = sim.masked_fill(~cand, -1.0)
                    v, i = sim.topk(min(yg.k, yg.K.shape[0]), -1)
                    w = ((v - yg.theta) / (1 - yg.theta)).clamp(0, 1)
                    self.last_yi, self.last_yw, self.last_ymax = i, w, v[:, 0]
                    y = y + F.embedding_bag(i, yg.V.float() * yg.scale, per_sample_weights=w, mode="sum")
        if self.leaf:
            y = y.requires_grad_()
            self.y_leaf = y
        return y.view(B, T, d).to(x.dtype)
    Memory.forward = fwd
    Memory.leaf = False
    Memory.young = None


class Young:
    """A layer's young table: keys are unit router queries, values int4 at one fixed scale."""
    def __init__(self, D, d, scale, theta, k):
        self.K, self.V = torch.empty(0, D), torch.empty(0, d)
        self.scale, self.theta, self.k = scale, theta, k
        self.mu = torch.zeros(D)  # mean router query on general text (subtracted when centring)
        self.kbits = 0
        self.bmode, self.B, self.n_cand, self.n_tok = None, torch.empty(0, 0, dtype=torch.long), 0.0, 0
        self.card = False
        self.bcap, self.fill = 0, {}
        self.K8, self.KS = torch.empty(0, D, dtype=torch.long), torch.empty(0, dtype=torch.long)


def buckets(mem, x, mode):
    """Router buckets a token falls in, free from the PKM router: per head, the top sub-key of each half
    ('half': 8 ids), the top-2 of each half ('half2': 16), or the top slot ('slot': 4)."""
    c = mem.c
    q = mem.query(x).float().view(-1, c.r_heads, c.dq)
    half = c.dq // 2
    s1 = torch.einsum("nhq,hcq->nhc", q[..., :half], mem.subkeys[0].float())
    s2 = torch.einsum("nhq,hcq->nhc", q[..., half:], mem.subkeys[1].float())
    h = torch.arange(c.r_heads)[None, :, None]
    if mode == "slot":
        return ((h[..., 0] * c.pk + s1.argmax(-1)) * c.pk + s2.argmax(-1))
    k = 2 if mode == "half2" else 1
    a = (h * 2 + 0) * c.pk + s1.topk(k, -1).indices
    b = (h * 2 + 1) * c.pk + s2.topk(k, -1).indices
    return torch.cat([a, b], -1).flatten(1)


class Learner:
    def __init__(self, model, rule, store, lr, seed=0, surprise=False, use=None, tau=0.0, layers=None,
                 theta=0.9, theta_new=0.95, ytop=4, mu=None, bmode=None, kbits=0, card=False, bcap=0):
        self.m, self.rule, self.store, self.lr = model, rule, store, lr
        self.surprise, self.use, self.tau = surprise, use, tau
        self.layers = layers
        self.mems = model.memories()
        self.g = torch.Generator().manual_seed(seed)
        self.rows_touched = set()
        if rule == "young":
            for li, mm in enumerate(self.mems):
                if layers is not None and li not in layers:
                    continue
                sc = float((mm.q_values[::64].float().abs().amax(-1) / 7).median())  # a typical row scale
                mm.young = Young(mm.query.weight.shape[0], mm.q_values.shape[1], sc, theta, ytop)
                if mu is not None:
                    mm.young.mu = mu[li]
                mm.young.bmode = bmode
                mm.young.kbits = kbits
                mm.young.card = card
                mm.young.bcap = bcap
        self.theta_new = theta_new
        # fixed per-row int4 scale for the in-place stores, read from the live table
        self.saved = {}  # layer -> {row: original bf16 row}, to undo after a run

    def remember(self, li, rows):
        d = self.saved.setdefault(li, {})
        m = self.mems[li]
        for r in rows.tolist():
            if r not in d:
                d[r] = (m.q_values[r].clone(), m.values.data[r].clone())

    def young_cand(self):
        ys = [mm.young for mm in self.mems if mm.young is not None and mm.young.n_tok]
        return round(sum(y.n_cand / y.n_tok for y in ys) / len(ys), 1) if ys else None

    def reset_cand(self):
        for mm in self.mems:
            if mm.young is not None:
                mm.young.n_cand, mm.young.n_tok = 0.0, 0

    def young_rows(self):
        return sum(max(mm.young.K.shape[0], mm.young.K8.shape[0]) for mm in self.mems if mm.young is not None)

    def undo(self):
        for mm in self.mems:
            mm.young = None
        for li, d in self.saved.items():
            m = self.mems[li]
            for r, (q, v) in d.items():
                m.q_values[r] = q
                m.values.data[r] = v
        self.saved = {}

    def step(self, ids):
        m = self.m
        idx = torch.tensor(ids, dtype=torch.long)[None]
        x_in, y_t = idx[:, :-1], idx[:, 1:]
        for mm in self.mems:
            mm.leaf = self.rule == "bp"
        x = m.emb(x_in)
        for b in m.blocks:
            x = b(x, x_in)
        if self.rule in ("local", "young"):
            x = x.detach().requires_grad_()
        logits = F.linear(m.norm(x), m.emb.weight.to(x.dtype)).float()
        tl = F.cross_entropy(logits[0], y_t[0], reduction="none")
        if self.surprise:  # learn only where the model's own pick was wrong (one compare per token)
            tl = tl * (logits[0].argmax(-1) != y_t[0]).float()
        loss = tl.sum()
        if loss.requires_grad:
            loss.backward()
        if self.rule == "young":
            self.grow(x.grad.reshape(-1, x.shape[-1]).float(), logits[0].argmax(-1) != y_t[0])
            return float(tl.detach().sum()) / y_t.numel()
        for li, mm in enumerate(self.mems):
            if self.layers is not None and li not in self.layers or x.grad is None and self.rule == "local":
                mm.y_leaf = None
                continue
            if self.rule == "bp" and mm.y_leaf.grad is None:
                mm.y_leaf = None
                continue
            err = (mm.y_leaf.grad if self.rule == "bp" else x.grad.reshape(-1, x.shape[-1])).float()
            slot, gate = mm.last_slots, mm.last_gate.float()           # [N, HP]
            upd = -self.lr * gate[..., None] * err[:, None, :]          # [N, HP, d]
            rows, inv = slot.flatten().unique(return_inverse=True)
            delta = torch.zeros(rows.numel(), err.shape[-1]).index_add_(0, inv, upd.reshape(-1, err.shape[-1]))
            if self.tau > 0:  # protect rows that general text uses a lot (busy neurons change slowly)
                delta = delta / (1 + self.use[li][rows] / self.tau)[:, None]
            self.remember(li, rows)
            self.apply(mm, rows, delta)
            mm.y_leaf = None
        for mm in self.mems:
            mm.leaf = False
        return float(tl.detach().sum()) / y_t.numel()

    def sr(self, u):
        fl = u.floor()
        return fl + (torch.rand(u.shape, generator=self.g) < (u - fl)).float()

    @torch.no_grad()
    def grow(self, err, wrong):
        """Old table frozen. Young rows that fired move against the error; a surprising token that
        no young row already covers gives birth to one, keyed on its own router query."""
        for li, mm in enumerate(self.mems):
            yg = mm.young
            if yg is None:
                continue
            covered = torch.zeros_like(wrong)
            if mm.last_yi is not None:
                M = yg.K8.shape[0] if yg.card else yg.K.shape[0]
                delta = torch.zeros(M, err.shape[1]).index_add_(
                    0, mm.last_yi.flatten(), (-self.lr * mm.last_yw[..., None] * err[:, None, :]).reshape(-1, err.shape[1]))
                hit = delta.abs().sum(-1) > 0
                yg.V[hit] = (yg.V[hit] + self.sr(delta[hit] / yg.scale)).clamp(-7, 7)
                covered = mm.last_ymax >= self.theta_new
            born = (wrong & ~covered).nonzero().flatten()
            nb = None
            if born.numel() and yg.bcap:  # card bucket beat holds bcap neurons: file only where there is room
                nb = mm.last_b[born].clone()
                keep = []
                for r in range(nb.shape[0]):
                    for c in range(nb.shape[1]):
                        b = int(nb[r, c])
                        if yg.fill.get(b, 0) >= yg.bcap:
                            nb[r, c] = -1
                        else:
                            yg.fill[b] = yg.fill.get(b, 0) + 1
                    keep.append(bool((nb[r] >= 0).any()))
                keep = torch.tensor(keep)
                born, nb = born[keep], nb[keep]
            if born.numel():
                k = mm.last_q[born]
                if yg.card:
                    k8, ks = YC.make_key(mm.last_qc[born])
                    yg.K8, yg.KS = torch.cat([yg.K8, k8]), torch.cat([yg.KS, ks])
                    k = k[:, :0]
                elif yg.kbits == 8:      # card key: int8 per dim, renormalised
                    k = F.normalize((k / k.abs().amax(-1, keepdim=True) * 127).round(), dim=-1)
                elif yg.kbits == 2:    # ternary key: sign of the larger dims, 128 B
                    k = F.normalize(torch.where(k.abs() > k.abs().mean(-1, keepdim=True), k.sign(), 0 * k), dim=-1)
                elif yg.kbits == 1:    # sign key: 64 B
                    k = F.normalize(k.sign(), dim=-1)
                yg.K = yg.K if yg.card else torch.cat([yg.K, k])
                if yg.bmode:
                    yg.B = torch.cat([yg.B.view(-1, mm.last_b.shape[1]), mm.last_b[born] if nb is None else nb])
                yg.V = torch.cat([yg.V, self.sr(-self.lr * err[born] / yg.scale).clamp(-7, 7)])

    @torch.no_grad()
    def apply(self, mm, rows, delta):
        q = mm.q_values[rows].float()
        if self.store == "master":
            v = mm.values.data[rows] + delta
            mm.values.data[rows] = v
            s = v.abs().amax(-1, keepdim=True).clamp(min=1e-5) / 7
            mm.q_values[rows] = ((v / s).round().clamp(-7, 7) * s).to(mm.q_values.dtype)
            return
        s = q.abs().amax(-1, keepdim=True).clamp(min=1e-5) / 7        # the row's card scale
        n = (q / s).round()
        u = delta / s
        if self.store == "sr":
            fl = u.floor()
            u = fl + (torch.rand(u.shape, generator=self.g) < (u - fl)).float()
        else:
            u = u.round()
        mm.q_values[rows] = ((n + u).clamp(-7, 7) * s).to(mm.q_values.dtype)


@torch.no_grad()
def recall(model, tok, eps, kind):
    hit = 0
    for e in eps:
        p, t = e[kind]
        pi, ti = tok.encode(p).ids, tok.encode(t).ids
        gen = list(pi)
        for _ in range(len(ti)):
            gen.append(int(model(torch.tensor(gen)[None])[0, -1].argmax()))
        hit += gen[len(pi):] == ti
    return hit


@torch.no_grad()
def web_loss(model, mm, n=6, T=512):
    rng = np.random.default_rng(0)
    tot = 0.0
    for i in rng.integers(0, len(mm) - T - 1, size=n):
        x = torch.from_numpy(mm[i:i + T + 1].astype(np.int64))[None]
        tot += float(F.cross_entropy(model(x[:, :-1])[0], x[0, 1:]))
    return tot / n


@torch.no_grad()
def usage(model, n=32, T=512):
    """Slot hits per layer on general training text (fw-000), for the busy-row guard."""
    mm = np.memmap(f"{ROOT}/data/v2/fw-000.bin", dtype=np.uint16, mode="r")
    use = [torch.zeros(m.values.shape[0]) for m in model.memories()]
    for i in np.random.default_rng(7).integers(0, len(mm) - T, size=n):
        model(torch.from_numpy(mm[i:i + T].astype(np.int64))[None])
        for u, m in zip(use, model.memories()):
            u.index_add_(0, m.last_slots.flatten(), m.last_gate.flatten().float())
    return use


@torch.no_grad()
def mean_query(model, n=8, T=512):
    mm = np.memmap(f"{ROOT}/data/v2/fw-000.bin", dtype=np.uint16, mode="r")
    acc = [0.0] * len(model.memories())
    hs = [m.query.register_forward_hook(lambda mod, i, o, li=li: acc.__setitem__(li, acc[li] + o.float().reshape(-1, o.shape[-1]).mean(0)))
          for li, m in enumerate(model.memories())]
    for i in np.random.default_rng(11).integers(0, len(mm) - T, size=n):
        model(torch.from_numpy(mm[i:i + T].astype(np.int64))[None])
    for h in hs:
        h.remove()
    return [a / n for a in acc]


def run(model, tok, web, eps, rule, store, lr, passes, seed=0, **kw):
    dn = kw.pop("dream_n", 0)
    L = Learner(model, rule, store, lr, seed, **kw)
    kw["dream_n"] = dn
    t0 = time.time()
    losses = []
    rng = np.random.default_rng(seed)
    for p in range(passes):
        seqs = [t for e in eps for t in [e["doc"]] + DREAMS.get(e["id"], [])[:kw.get("dream_n", 0)]]
        for i in rng.permutation(len(seqs)):
            losses.append(L.step(tok.encode(seqs[i]).ids))
    L.reset_cand()
    w = round(web_loss(model, web), 4)
    cand_web = L.young_cand()
    out = dict(rule=rule, store=store, lr=lr, passes=passes, n=len(eps), surprise=kw.get("surprise"),
               tau=kw.get("tau"), layers=a_layers(kw.get("layers")),
               verbatim=recall(model, tok, eps, "verbatim"), paraphrase=recall(model, tok, eps, "paraphrase"),
               web=w, cand_web=cand_web, bmode=kw.get("bmode"), kbits=kw.get("kbits"), card=kw.get("card"), bcap=kw.get("bcap"), first_loss=round(float(np.mean(losses[:len(eps)])), 3),
               last_loss=round(float(np.mean(losses[-len(eps):])), 3), dream_n=kw.get("dream_n", 0),
               rows=sum(len(d) for d in L.saved.values()) + L.young_rows(), sec=round(time.time() - t0),
               theta=kw.get("theta"), theta_new=kw.get("theta_new"), center=kw.get("mu") is not None)
    L.undo()
    return out


def a_layers(l):
    return None if l is None else sorted(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e4-p3")
    ap.add_argument("--rule", default="local")
    ap.add_argument("--store", default="sr")
    ap.add_argument("--lrs", default="0.1,0.3,1")
    ap.add_argument("--passes", default="1,3")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--surprise", action="store_true")
    ap.add_argument("--taus", default="0", help="busy-row guard: row step / (1 + hits/tau); 0 = off")
    ap.add_argument("--dreams", default="", help="teacher restatements per fact id (JSON dict)")
    ap.add_argument("--dream-n", type=int, default=0)
    ap.add_argument("--theta", type=float, default=0.9, help="young: firing threshold (cosine)")
    ap.add_argument("--theta-new", type=float, default=0.95, help="young: no birth if a row already matches this well")
    ap.add_argument("--bmode", default="", choices=["", "half", "half2", "slot"], help="young: filed lookup by router bucket")
    ap.add_argument("--kbits", type=int, default=0, help="young: key precision (0 fp32, 8, 2 ternary, 1 sign)")
    ap.add_argument("--card", action="store_true", help="young: card-exact integer lookup (needs --bmode slot)")
    ap.add_argument("--bcap", type=int, default=0, help="young: neurons per bucket (card beat capacity), 0 = no limit")
    ap.add_argument("--center", action="store_true", help="young: subtract the mean router query")
    ap.add_argument("--layers", default="", help="comma list of layers that learn (default all)")
    ap.add_argument("--out", default=f"{ROOT}/scratch/local_learn.jsonl")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    patch_memory()
    model, *_ = load_run(a.run, torch.device("cpu"))
    for p in model.parameters():
        p.requires_grad_(False)
    tok = Tokenizer.from_file(f"{ROOT}/tok/bpe16k-v2.json")
    web = np.memmap(f"{ROOT}/data/v2/val.bin", dtype=np.uint16, mode="r")
    eps = EP[:20] if a.split == "dev" else EP[20:]
    taus = list(map(float, a.taus.split(",")))
    if a.dreams:
        DREAMS.update(json.load(open(a.dreams)))
    use = usage(model) if any(taus) else None
    layers = set(map(int, a.layers.split(","))) if a.layers and "-" not in a.layers else None
    if a.layers and "-" in a.layers:
        lo, hi = map(int, a.layers.split("-"))
        layers = set(range(lo, hi + 1))
    mu = mean_query(model) if a.center else None
    base = dict(rule="none", split=a.split, verbatim=recall(model, tok, eps, "verbatim"),
                paraphrase=recall(model, tok, eps, "paraphrase"), web=round(web_loss(model, web), 4))
    print(json.dumps(base), flush=True)
    with open(a.out, "a") as f:
        f.write(json.dumps(base) + "\n")
        for passes in map(int, a.passes.split(",")):
            for tau in taus:
                for lr in map(float, a.lrs.split(",")):
                    r = dict(run(model, tok, web, eps, a.rule, a.store, lr, passes, surprise=a.surprise,
                                 use=use, tau=tau, layers=layers, dream_n=a.dream_n,
                                 theta=a.theta, theta_new=a.theta_new, mu=mu,
                                 bmode=a.bmode or None, kbits=a.kbits, card=a.card, bcap=a.bcap), split=a.split)
                    print(json.dumps(r), flush=True)
                    f.write(json.dumps(r) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
