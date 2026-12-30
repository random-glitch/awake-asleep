"""Can the expert slots a question fires identify which stored fact it asks about? (suggestion 3)

    python -m aa.slot_vote --episodes data/facts/skyports.json [--reworded ...] [--n 100]

Store: run each fact's doc through the base model, record the (layer, slot) set it fires.
Ask: run the question (cut at '?'), score every fact by IDF-weighted overlap with its slot set.
Reports top-1/top-5 retrieval and how many fact ids a slot would have to hold (the bits the
unused 493 header bits of beat 0 would need).
"""
import argparse
import json
import math
from collections import defaultdict

import torch
from tokenizers import Tokenizer

from aa.model import AwakeAsleep, Config
from aa.sleep import ROOT, forward_with_hidden
from aa.recall_probe import cut_q


@torch.no_grad()
def slots(model, tok, text, skip_first=0):
    ids = tok.encode(text).ids
    forward_with_hidden(model, torch.tensor(ids, dtype=torch.long)[None])
    s = set()
    for li, b in enumerate(model.blocks):
        ls = b.mem.last_slots[skip_first:]
        s.update((li, int(x)) for x in ls.flatten().tolist())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e4-t4-2b-sft")
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--reworded", default=None)
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tok = Tokenizer.from_file(a.tok)
    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu", weights_only=False)
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    del ck
    model.eval()
    eps = json.load(open(a.episodes))
    rew = json.load(open(a.reworded)) if a.reworded else {}
    store = [slots(model, tok, ep["doc"]) for ep in eps]
    qsets = {"qmark": [slots(model, tok, cut_q(ep["paraphrase"][0])) for ep in eps]}
    if rew:
        qsets["reworded"] = [slots(model, tok, cut_q(rew[ep["id"]])) for ep in eps]
    for n in (100, len(eps)):
        df = defaultdict(int)
        for s in store[:n]:
            for k in s:
                df[k] += 1
        idf = {k: math.log(n / v) for k, v in df.items()}
        per_slot = sorted(df.values())
        line = [f"{n} facts: slots/fact {sum(map(len, store[:n])) / n:.0f}, facts per used slot "
                f"median {per_slot[len(per_slot) // 2]} max {per_slot[-1]}"]
        for name, qs in qsets.items():
            t1 = t5 = 0
            for i, q in enumerate(qs[:n]):
                sc = [sum(idf.get(k, 0) for k in q & store[f]) for f in range(n)]
                order = sorted(range(n), key=lambda f: -sc[f])
                t1 += order[0] == i
                t5 += i in order[:5]
            line.append(f"{name}: top1 {100 * t1 / n:.0f}% top5 {100 * t5 / n:.0f}%")
        print("  ".join(line), flush=True)


if __name__ == "__main__":
    main()
