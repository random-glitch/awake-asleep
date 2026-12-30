"""Score recall of a slept model under different question formats, offline.

    python -m aa.recall_probe --run e4-t4-2b-sft --rows scratch/sleep_e4/e4_sky.rows.pt \
        --episodes data/facts/skyports.json [--reworded data/facts/skyports_reworded.json]

Loads the base checkpoint, applies the fp32 expert rows saved by `aa.sleep --save-rows` (exactly the
slept model), and scores each fact's answer under:
  verbatim   the doc completion the night trained on
  bench      the paraphrase prompt as the sleep benchmark asks it (question + answer cue)
  qmark      the same question cut at its '?' (no answer cue)
  reworded   a fresh rewording of the question (cut at '?'), if --reworded is given
Two scores: exact = the greedy tokens straight after the prompt are the answer (the benchmark's
rule); within = the answer appears in the first --gen greedy tokens.
`--rows none` scores the base model (what it knows without the night).
"""
import argparse
import json
import os
import time

import torch
from tokenizers import Tokenizer

from aa.model import AwakeAsleep, Config
from aa.sleep import ROOT, forward_with_hidden


def cut_q(q):
    return q[:q.rfind("?") + 1] if "?" in q else q


@torch.no_grad()
def greedy(model, ids, n):
    out = list(ids)
    for _ in range(n):
        lg, _ = forward_with_hidden(model, torch.tensor(out, dtype=torch.long)[None])
        out.append(int(lg[0, -1].argmax()))
    return out[len(ids):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e4-t4-2b-sft")
    ap.add_argument("--rows", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--reworded", default=None)
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)

    tok = Tokenizer.from_file(a.tok)
    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu", weights_only=False)
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    del ck
    if a.rows != "none":
        saved = torch.load(a.rows, map_location="cpu", weights_only=False)
        for li, (idx, v) in saved["rows"].items():
            model.blocks[li].mem.values.data[idx] = v
        print(f"applied {sum(len(r[0]) for r in saved['rows'].values()):,} rows from {a.rows}")
    model.refresh()
    model.eval()

    eps = json.load(open(a.episodes))
    if a.limit:
        eps = eps[:a.limit]
    rew = json.load(open(a.reworded)) if a.reworded else {}
    fmts = ["verbatim", "bench", "qmark"] + (["reworded"] if rew else [])
    score = {f: {"exact": 0, "within": 0} for f in fmts}
    samples = []
    t0 = time.time()
    for k, ep in enumerate(eps):
        q, tgt = ep["paraphrase"]
        prompts = {"verbatim": ep["verbatim"][0], "bench": q, "qmark": cut_q(q)}
        if rew:
            prompts["reworded"] = cut_q(rew[ep["id"]])
        t_ids = tok.encode(tgt).ids
        for f in fmts:
            g = greedy(model, tok.encode(prompts[f]).ids, a.gen)
            score[f]["exact"] += g[:len(t_ids)] == t_ids
            text = tok.decode(g)
            score[f]["within"] += tgt.strip() in text
            if k < 3:
                samples.append((f, prompts[f], tgt, text))
        if k % 50 == 49:
            print(f"  {k + 1}/{len(eps)} ({time.time() - t0:.0f}s)", flush=True)
    n = len(eps)
    res = {f: {m: round(100 * v / n, 1) for m, v in s.items()} for f, s in score.items()}
    print(f"\n{a.rows}: {n} facts")
    for f in fmts:
        print(f"  {f:9s} exact {res[f]['exact']:5.1f}%   within {a.gen} tokens {res[f]['within']:5.1f}%")
    for f, p, t, g in samples[:8]:
        print(f"    [{f}] {p!r} -> {g[:70]!r}  (want {t!r})")
    if a.out:
        json.dump({"rows": a.rows, "n": n, "results": res, "samples": samples}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
