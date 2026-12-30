"""Live learning on the real cards: grow young neurons for facts the model has never seen, then check recall.

    python3 young_card_test.py --bin ./aa_pcie_young --bundle e4-p3_young-L0-6 \
        --resources r0,r1,r2 --cfg young_cfg_e4-p3.npz --facts facts20.json [--passes 3]

All three cards must run the young image (AA06_0006) and hold a --young packed slice. Recall is greedy
generation on the cards, the same measure as scripts/local_learn.recall: the continuation must match token
for token. Order: base recall, young on with empty tables (must equal base), learn, recall, clear, recall.
The PC reference for the 20 dev facts is 18-19/20 verbatim, 1/20 reworded (scripts/young_learn_check.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aa_server import FPGADaemon          # noqa: E402
import young_learn as YLN                 # noqa: E402


def greedy(dm, ids, n):
    out = []
    for kind, x in dm.generate_stream(list(ids), max_tokens=n, temperature=0.0, use_day_memory=False):
        if kind == "tok":
            out.append(x["id"])
        elif kind == "error":
            raise RuntimeError(x)
    return out[:n]


def recall(dm, eps, kind):
    hit = 0
    for e in eps:
        p, t = e[kind]
        pi, ti = dm.encode(p), dm.encode(t)
        hit += greedy(dm, pi, len(ti)) == ti
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--resources", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--facts", required=True, help="JSON list of {doc, verbatim:[p,t], paraphrase:[p,t]}")
    ap.add_argument("--passes", type=int, default=3)
    a = ap.parse_args()
    eps = json.load(open(a.facts))
    dm = FPGADaemon(a.bin, a.bundle, resources=a.resources, restore_episodes=False)
    print("daemon", dm.ready_info, flush=True)
    res = dict(n=len(eps))
    res["base"] = dict(verbatim=recall(dm, eps, "verbatim"), paraphrase=recall(dm, eps, "paraphrase"))
    print("base", res["base"], flush=True)
    yl = YLN.CardYoung(dm, a.cfg)
    t0 = time.time()
    yl.setup(zero=True)
    res["setup_s"] = round(time.time() - t0, 1)
    res["young_empty"] = dict(verbatim=recall(dm, eps, "verbatim"))
    print("young on, empty", res["young_empty"], res["setup_s"], "s", flush=True)
    rng = np.random.default_rng(0)
    t0, ntok = time.time(), 0
    for p in range(a.passes):
        for i in rng.permutation(len(eps)):
            st = yl.learn(eps[i]["doc"])
            ntok += st["tokens"]
        print(f"pass {p + 1}: {st}", flush=True)
    dt = time.time() - t0
    res["learn"] = dict(seconds=round(dt, 1), tokens=ntok, tok_per_s=round(ntok / dt, 1), neurons=st["neurons"])
    res["learned"] = dict(verbatim=recall(dm, eps, "verbatim"), paraphrase=recall(dm, eps, "paraphrase"))
    print("learned", res["learned"], res["learn"], flush=True)
    yl.clear()
    res["after_clear"] = dict(verbatim=recall(dm, eps, "verbatim"))
    print("after clear", res["after_clear"], flush=True)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
