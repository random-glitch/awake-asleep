"""Train Awake-Asleep on packed uint16 token files.

    python -m aa.train --preset toy --name p0-toy --steps 24000

Writes runs/<name>/{log.jsonl, ckpt.pt, samples.txt} under ./work.
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from dataclasses import replace

from aa.model import PRESETS, AwakeAsleep, Config


def save_atomic(obj, path):
    """Write to a temp file, fsync, then rename: a crash mid-write (12-11 power-off lost
    e1-pkm's final ckpt.pt) leaves the old file or the new one, never a torn one."""
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    d = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(d)
    finally:
        os.close(d)

ROOT = os.environ.get("AA_DATA_DIR", "./work")
PROMPTS = ["The heart pumps blood", "In 1905, Albert Einstein", "The best way to learn programming is",
           "Interest rates rise when"]


def batches(files, B, T, seed, extra_files=None, extra_prob=0.0):
    data = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
    sizes = np.array([len(d) for d in data], dtype=np.float64)
    p_base = sizes / sizes.sum()
    ex_data = [np.memmap(f, dtype=np.uint16, mode="r") for f in (extra_files or [])]
    if ex_data:
        ex_sizes = np.array([len(d) for d in ex_data], dtype=np.float64)
        p_ex = ex_sizes / ex_sizes.sum()
    rng = np.random.default_rng(seed)
    while True:
        if ex_data and extra_prob > 0.0:
            use_ex = rng.random(B) < extra_prob
            x = np.stack([
                _window(ex_data[rng.choice(len(ex_data), p=p_ex)], T + 1, rng) if flag
                else _window(data[rng.choice(len(data), p=p_base)], T + 1, rng)
                for flag in use_ex
            ]).astype(np.int64)
        else:
            which = rng.choice(len(data), size=B, p=p_base)
            x = np.stack([_window(data[w], T + 1, rng) for w in which]).astype(np.int64)
        x = torch.from_numpy(x).pin_memory().cuda(non_blocking=True)
        yield x[:, :-1], x[:, 1:]


def carry_batches(files, B, T, seed, n_win):
    """Each row walks n_win consecutive windows of one stream, then jumps elsewhere; rows jump at
    staggered times. Yields x, y and the rows whose state must start from zero this window."""
    data = [np.memmap(f, dtype=np.uint16, mode="r") for f in files]
    sizes = np.array([len(d) for d in data], dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos, left = [None] * B, list(rng.integers(1, n_win + 1, B))   # staggered first resets
    while True:
        reset = np.zeros(B, dtype=bool)
        for r in range(B):
            if pos[r] is None or left[r] == 0 or pos[r][1] + T + 1 > len(data[pos[r][0]]):
                w = rng.choice(len(data), p=sizes / sizes.sum())
                pos[r], left[r], reset[r] = [w, int(rng.integers(0, len(data[w]) - n_win * T - 1))], n_win, True
        x = np.stack([data[w][i:i + T + 1] for w, i in pos]).astype(np.int64)
        for r in range(B):
            pos[r][1] += T
            left[r] -= 1
        x = torch.from_numpy(x).pin_memory().cuda(non_blocking=True)
        yield x[:, :-1], x[:, 1:], torch.from_numpy(reset).cuda()


@torch.no_grad()
def evaluate_carry(model, val, B, T, n_win=8, n=4):
    """Loss on windows 2..n_win of runs of consecutive windows, state carried vs reset each window.
    Works for any model, so arms trained without carry can be scored too."""
    model.eval()
    rng = np.random.default_rng(1)
    out = {}
    for carry in (False, True):
        rng = np.random.default_rng(1)
        tot = 0.0
        for _ in range(n):
            st = [int(rng.integers(0, len(val) - n_win * T - 1)) for _ in range(B)]
            model.carry_on, model.carry_state = carry, None
            for k in range(n_win):
                x = torch.from_numpy(np.stack([val[i + k * T:i + k * T + T + 1] for i in st]).astype(np.int64)).cuda()
                model(x[:, :-1], x[:, 1:])
                if k:
                    tot += model.loss_main.item() / (n * (n_win - 1))
        out["carry" if carry else "reset"] = round(tot, 4)
    model.carry_on, model.carry_state = False, None
    model.train()
    return out


def _window(d, n, rng):
    i = rng.integers(0, len(d) - n)
    return d[i:i + n]


@torch.no_grad()
def evaluate(model, val, B, T, n=20):
    model.eval()
    rng = np.random.default_rng(0)  # same windows every time
    tot, acc = 0.0, 0.0
    for _ in range(n):
        x = torch.from_numpy(np.stack([_window(val, T + 1, rng) for _ in range(B)]).astype(np.int64)).cuda()
        model(x[:, :-1], x[:, 1:])
        tot += model.loss_main.item()          # next-token loss only, so arms with MTP compare fairly
        acc += model.accept or 0.0
    model.train()
    return (tot / n, acc / n) if model.c.n_mtp else tot / n


def expert_use(model):
    """Per layer, over the lookups since the last call: share of slots used, usage balance
    (exp(entropy) / n_slots, 1.0 = perfectly even) and the busiest slot's share."""
    out = []
    for m in model.memories():
        u = m.use
        p = u / u.sum()
        ent = -(p[p > 0] * p[p > 0].log()).sum()
        out.append((round((u > 0).float().mean().item(), 3), round(ent.exp().item() / u.numel(), 3),
                    round(p.max().item(), 5)))
        u.zero_()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="toy")
    ap.add_argument("--name", required=True)
    ap.add_argument("--steps", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step (each of --batch)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--expert-lr", type=float, default=1e-2, help="row-wise Adagrad on the expert table")
    ap.add_argument("--router", default=None, help="fly | pkm | hash (default: the preset's)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--homeo", type=float, default=0.0, help="fly: homeostatic threshold rate")
    ap.add_argument("--pk-keys", default=None, help="pkm sub-keys: ternary | float (default: the preset's)")
    ap.add_argument("--val-bits", type=int, default=None, help="expert values: 2 ternary | 4 int4 | 16 bf16")
    ap.add_argument("--pk", type=int, default=None, help="pkm sub-keys per half (table = pk^2)")
    ap.add_argument("--route-from", default=None, help="E5: self | prev (pre-gated routing)")
    ap.add_argument("--n-mtp", type=int, default=None, help="E5: extra next-token guess heads")
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--ckpt-every", type=int, default=10000, help="resumable checkpoint (state.pt)")
    ap.add_argument("--data", default=f"{ROOT}/data/[0-9]*.bin", help="glob of packed training files")
    ap.add_argument("--extra-data", default=None, help="optional glob of upsampled distillation/anneal files")
    ap.add_argument("--extra-prob", type=float, default=0.0, help="per-sequence probability of sampling --extra-data")
    ap.add_argument("--val", default=f"{ROOT}/data/val.bin")
    ap.add_argument("--val-code", default=None, help="optional second val file (e.g. val-code.bin)")
    ap.add_argument("--init-from", default=None, help="warm-start weights from an existing ckpt.pt")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k.json", help="must match the packed files")
    a = ap.parse_args()

    out = f"{ROOT}/runs/{a.name}"
    os.makedirs(out, exist_ok=True)
    torch.cuda.set_device(a.device)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    c: Config = PRESETS[a.preset]
    if a.router:
        c = replace(c, router=a.router)
    if a.homeo:
        c = replace(c, homeo=a.homeo)
    if a.pk_keys:
        c = replace(c, pk_keys=a.pk_keys)
    if a.val_bits:
        c = replace(c, val_bits=a.val_bits)
    if a.pk:
        c = replace(c, pk=a.pk)
    if a.route_from:
        c = replace(c, route_from=a.route_from)
    if a.n_mtp is not None:
        c = replace(c, n_mtp=a.n_mtp)
    model = AwakeAsleep(c).cuda()
    core, experts = model.param_groups()
    decay = [p for p in core if p.dim() >= 2]
    no_decay = [p for p in core if p.dim() < 2]
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": 0.1, "lr": a.lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": a.lr},
    ], betas=(0.9, 0.95), fused=True)
    base = [g["lr"] for g in opt.param_groups]
    for m in model.memories():
        m.attach_optimizer(a.expert_lr)

    start = 1
    if os.path.exists(f"{out}/state.pt"):                     # resume after a crash
        st = torch.load(f"{out}/state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        for m, acc in zip(model.memories(), st["acc"]):
            m.opt.acc.copy_(acc)
        for m, acc in zip([m for m in model.memories() if m.opt_in], st.get("acc_in", [])):
            m.opt_in.acc.copy_(acc)
        start = st["step"] + 1
        del st
        torch.cuda.empty_cache()
        print(f"resumed at step {start}", flush=True)
    elif a.init_from:
        st = torch.load(a.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        del st
        torch.cuda.empty_cache()
        print(f"warm-started weights from {a.init_from}", flush=True)
    files = sorted(glob.glob(a.data))
    extra_files = sorted(glob.glob(a.extra_data)) if a.extra_data else []
    val = np.memmap(a.val, dtype=np.uint16, mode="r")
    val_code = np.memmap(a.val_code, dtype=np.uint16, mode="r") if a.val_code else None
    if c.carry:
        assert a.accum == 1, "carry keeps one state per batch row: use --accum 1"
        it = carry_batches(files, a.batch, a.seq, seed=start, n_win=c.carry)
    else:
        it = batches(files, a.batch, a.seq, seed=start, extra_files=extra_files, extra_prob=a.extra_prob)
    ncore, nexp = model.counts()
    meta = {"args": vars(a), "config": model.config_dict(), "core_params": ncore, "expert_params": nexp,
            "files": files}
    json.dump(meta, open(f"{out}/meta.json", "w"), indent=1)
    print(f"core {ncore/1e6:.2f}M, experts {nexp/1e6:.1f}M, {len(files)} data files", flush=True)

    log = open(f"{out}/log.jsonl", "a")
    t0 = time.time()
    n_skip = 0
    for step in range(start, a.steps + 1):
        f = min(1.0, step / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps)))
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * max(f, 0.02)
        for m in model.memories():
            m.opt.lr = a.expert_lr * max(f, 0.02)
            if m.opt_in:
                m.opt_in.lr = m.opt.lr
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            if c.carry:
                x, y, reset = next(it)
                model.carry_on = True
                if model.carry_state:
                    keep = (~reset).float()[:, None, None, None]
                    model.carry_state = [s * keep for s in model.carry_state]
            else:
                x, y = next(it)
            _, loss = model(x, y)
            if not torch.isfinite(loss):     # skip the step; backward would push NaN into experts
                bad = True
                break
            (loss / a.accum).backward()      # sparse RowAdagrad + q_values refresh inside backward
        else:
            bad = False
        gn = torch.nn.utils.clip_grad_norm_(core, 1.0) if not bad else torch.tensor(float("nan"))
        if bad or not torch.isfinite(gn):
            n_skip += 1
            print(f"step {step}: non-finite loss/grad, skipped ({n_skip} so far)", flush=True)
            if n_skip > 50:
                raise SystemExit("too many non-finite steps")
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        if step % 100 == 0:
            rec = {"step": step, "loss": round(loss.item(), 4), "gnorm": round(gn.item(), 3),
                   "tok_s": round(100 * a.accum * a.batch * a.seq / (time.time() - t0)),
                   "tokens_M": round(step * a.accum * a.batch * a.seq / 1e6, 1),
                   "mem_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
            t0 = time.time()
            if step % a.eval_every == 0 or step == a.steps:
                saved = model.carry_on, model.carry_state   # evals start from zero state
                model.carry_on, model.carry_state = False, None
                v = evaluate(model, val, a.batch, a.seq)
                if model.c.n_mtp:
                    v, rec["mtp_accept"] = v[0], round(v[1], 3)
                rec["val"] = round(v, 4)
                if val_code is not None:
                    vc = evaluate(model, val_code, a.batch, a.seq)
                    rec["val_code"] = round(vc[0] if model.c.n_mtp else vc, 4)
                if model.memories():
                    rec["expert_use"] = expert_use(model)
                if c.carry:
                    rec["val_win2_8"] = evaluate_carry(model, val, a.batch, a.seq)
                model.carry_on, model.carry_state = saved
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step % a.ckpt_every == 0 and step < a.steps:
            save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                         "acc": [m.opt.acc for m in model.memories()],
                         "acc_in": [m.opt_in.acc for m in model.memories() if m.opt_in]}, f"{out}/state.pt")
    save_atomic({"model": model.state_dict(), "config": model.config_dict()}, f"{out}/ckpt.pt")
    if os.path.exists(f"{out}/state.pt"):
        os.remove(f"{out}/state.pt")                          # finished: nothing to resume

    tok = Tokenizer.from_file(a.tok)
    model.eval()
    with open(f"{out}/samples.txt", "w") as fh:
        for p in PROMPTS:
            ids = torch.tensor([tok.encode(p).ids], device="cuda")
            text = tok.decode(model.generate(ids, 60)[0].tolist())
            fh.write(text.replace("\n", " ") + "\n\n")
            print("SAMPLE:", text.replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
