"""Several days of the full awake/asleep cycle on e4.

Day n: 20 new facts are learnt instantly into young neurons (card rule, filed lookup, old table
frozen) on top of last night's model; recall is measured with the young table live.
Night n: the GPU sleep loop consolidates that day's facts into the main memory, then the young
table is thrown away. After each night every fact seen so far is re-tested with no young table,
so forgetting of earlier days shows up directly.

    PYTHONPATH=~/awake-asleep python scripts/days_cycle.py --days 4 --per-day 20
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
import local_learn as LL  # noqa: E402

ROOT = LL.ROOT
REPO = os.path.join(os.path.dirname(__file__), "..")


def load(run):
    model, *_ = LL.load_run(run, torch.device("cpu"))
    return model.eval()


def test(model, tok, web, eps):
    return dict(verbatim=LL.recall(model, tok, eps, "verbatim"),
                paraphrase=LL.recall(model, tok, eps, "paraphrase"),
                web=round(LL.web_loss(model, web), 4), n=len(eps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="e4-p3")
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--per-day", type=int, default=20)
    ap.add_argument("--steps", type=int, default=400, help="sleep steps per night")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--tag", default="cycle")
    ap.add_argument("--replay", type=int, default=0,
                    help="facts from earlier days replayed each night (0 = none, -1 = all)")
    ap.add_argument("--anchor-base", action="store_true", help="anchor every night to the original model")
    ap.add_argument("--anchor-lam", default="0.005")
    ap.add_argument("--no-young", action="store_true", help="skip the awake young-table stage")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    LL.patch_memory()
    tok = LL.Tokenizer.from_file(f"{ROOT}/tok/bpe16k-v2.json")
    web = np.memmap(f"{ROOT}/data/v2/val.bin", dtype=np.uint16, mode="r")
    out_dir = f"{ROOT}/scratch/{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    log = open(f"{out_dir}/results.jsonl", "a")
    eps_all = LL.EP[20:]  # the 80 held-out facts; the first 20 were used for tuning
    seen, prev = [], a.base

    def emit(r):
        r["t"] = time.strftime("%H:%M:%S")
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()

    model = load(prev)
    emit(dict(stage="start", **test(model, tok, web, eps_all[:a.days * a.per_day])))
    for day in range(1, a.days + 1):
        today = eps_all[(day - 1) * a.per_day: day * a.per_day]
        if not a.no_young:
            mu = LL.mean_query(model)
            r = LL.run(model, tok, web, today, "young", "sr", 0.1, 3, seed=day, layers=set(range(6, 18)),
                       theta=0.85, theta_new=0.85, mu=mu, bmode="slot", kbits=8, dream_n=0)
            emit(dict(stage="awake", day=day, verbatim=r["verbatim"], paraphrase=r["paraphrase"],
                      web=r["web"], young_neurons=r["rows"], n=len(today)))
        del model
        # night: consolidate today's facts into the main memory on the GPU; young table discarded
        ep_file = f"{out_dir}/day{day}.json"
        old = seen if a.replay < 0 else (
            [seen[i] for i in np.random.default_rng(day).permutation(len(seen))[:a.replay]] if a.replay else [])
        json.dump(today + old, open(ep_file, "w"))
        run = f"{a.tag}-n{day}"
        rdir = f"{ROOT}/runs/{run}"
        os.makedirs(rdir, exist_ok=True)
        shutil.copy(f"{ROOT}/runs/{a.base}/meta.json", f"{rdir}/meta.json")
        cmd = [sys.executable, "-m", "aa.sleep", "--run", prev, "--device", a.device,
               "--episodes", ep_file, "--dream", "--dream-style", "qa", "--dream-n", "16",
               "--dream-cache", f"{ROOT}/scratch/sleep_dreams_100_qa16.json", "--doc-repeat", "4",
               "--sleep-layers", "all", "--rehearsal-weight", "2.0", "--expert-lr", "0.0175",
               "--host-experts", "--steps", str(a.steps), "--skip-intref", "--anchor-lam", a.anchor_lam,
               *(["--anchor-base", a.base] if a.anchor_base else []),
               "--delta-out", f"{out_dir}/n{day}.bin", "--ckpt-out", f"{rdir}/ckpt.pt"]
        t0 = time.time()
        with open(f"{out_dir}/n{day}.out", "w") as f:
            subprocess.run(cmd, cwd=REPO, check=True, stdout=f, stderr=subprocess.STDOUT)
        if prev != a.base:  # keep only the latest night's checkpoint (9 GB each)
            os.remove(f"{ROOT}/runs/{prev}/ckpt.pt")
        prev = run
        seen += today
        model = load(prev)
        r = dict(stage="night", day=day, sleep_s=round(time.time() - t0), today=test(model, tok, web, today))
        r["all_seen"] = test(model, tok, web, seen) if day > 1 else r["today"]
        r["first_day"] = test(model, tok, web, eps_all[:a.per_day]) if day > 1 else r["today"]
        emit(r)


if __name__ == "__main__":
    main()
