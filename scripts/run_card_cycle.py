"""Full live multi-day awake/asleep cycle on the three physical Catapult cards.

Day n (on silicon):
  - Export young query means & row scales from the current model (prev).
  - Setup young tables on the 3 cards (DMA YZERO, ~0.45 s).
  - Learn today's unseen facts x 3 passes directly on the cards via LEARN_BIN (~122 tok/s).
  - Measure awake recall directly on the cards (young neurons LIVE).
Night n (on desktop GPU):
  - Consolidate today's facts (+ replay) into the frozen-core model via aa.sleep (--host-experts).
  - Split delta.bin into 3 --young slice deltas (stride 0x400000), scp to the FPGA host.
  - Clear young neurons & disable YCFG, PATCHC the slept deltas onto the 3 cards (<1 s).
  - Measure asleep recall directly on the cards (young neurons OFF) for today, all_seen, first_day,
    plus PC reference recall & general-text web loss to catch any hardware/patch drift.

    PYTHONPATH=. python3 scripts/run_card_cycle.py \
        --days 4 --per-day 20 --replay -1 --anchor-base e4-p3 --device cuda:1 --tag cycle-card
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import aa.young_card as YC                 # noqa: E402
import local_learn as LL                   # noqa: E402
from split_sleep_delta import split_delta  # noqa: E402

ROOT = LL.ROOT
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VM = "user@fpga-host"
RES = ",".join([
    "/sys/bus/pci/devices/0000:00:10.0/resource0",
    "/sys/bus/pci/devices/0000:00:11.0/resource0",
    "/sys/bus/pci/devices/0000:00:1b.0/resource0",
])


class RemoteWorker:
    def __init__(self, bundle="./aa_card/e4-p3_young-L0-6"):
        self.proc = subprocess.Popen(
            ["ssh", "-o", "ConnectTimeout=10", VM,
             f"cd ~/aa_card && python3 -u young_card_worker.py --bin ./aa_pcie --bundle {bundle} --resources {RES}"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        r = json.loads(self.proc.stdout.readline())
        assert r.get("ok"), r
        self.ready = r["ready"]

    def call(self, **kw) -> dict:
        self.proc.stdin.write(json.dumps(kw) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"remote worker died (rc={self.proc.poll()})")
        r = json.loads(line)
        if not r.get("ok"):
            raise RuntimeError(f"remote worker error: {r}")
        return r

    def close(self) -> None:
        try:
            self.call(cmd="quit")
        except Exception:
            pass
        self.proc.wait(timeout=10)


def export_young_cfg(model, out_path: str) -> None:
    with torch.no_grad():
        mu = LL.mean_query(model)
    mems = model.memories()
    mu16 = np.stack([YC.f16(m.float()).numpy() for m in mu]).astype(np.int32)
    scale = np.array([float((m.q_values[::64].float().abs().amax(-1) / 7).median()) for m in mems])
    np.savez(out_path, mu_f16=mu16, scale=scale)


def load_model(run: str):
    model, *_ = LL.load_run(run, torch.device("cpu"))
    return model.eval()


def pc_test(model, tok, web, eps):
    return dict(verbatim=LL.recall(model, tok, eps, "verbatim"),
                paraphrase=LL.recall(model, tok, eps, "paraphrase"),
                web=round(LL.web_loss(model, web), 4), n=len(eps))


def scp(local_paths: list[str], remote_dir: str) -> None:
    subprocess.run(["ssh", "-o", "ConnectTimeout=10", VM, f"mkdir -p {remote_dir}"], check=True)
    subprocess.run(["scp", "-o", "ConnectTimeout=10", *local_paths, f"{VM}:{remote_dir}/"], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="e4-p3")
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--per-day", type=int, default=20)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--tag", default="cycle-card")
    ap.add_argument("--replay", type=int, default=-1)
    ap.add_argument("--anchor-base", default="e4-p3")
    ap.add_argument("--anchor-lam", default="0.005")
    ap.add_argument("--skip-reload", action="store_true",
                    help="Assume FPGA host cards already hold clean e4-p3_young-L*")
    ap.add_argument("--resume-night", type=int, default=0,
                    help="Resume after already-completed night K (patches n1..nK onto clean base and runs day K+1..days)")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    LL.patch_memory()
    tok = LL.Tokenizer.from_file(f"{ROOT}/tok/bpe16k-v2.json")
    web = np.memmap(f"{ROOT}/data/v2/val.bin", dtype=np.uint16, mode="r")
    out_dir = f"{ROOT}/scratch/{a.tag}"
    os.makedirs(out_dir, exist_ok=True)
    log = open(f"{out_dir}/results.jsonl", "a")
    eps_all = LL.EP[20:]  # same 80 held-out facts as scripts/days_cycle.py
    seen, prev = [], a.base

    def emit(r):
        r["t"] = time.strftime("%H:%M:%S")
        print(json.dumps(r), flush=True)
        log.write(json.dumps(r) + "\n")
        log.flush()

    if not a.skip_reload:
        print("Loading clean e4-p3_young slices onto all 3 cards...", flush=True)
        subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", VM,
             "systemctl --user stop aa-fpga-e4 2>/dev/null || true; sleep 1; "
             "cd ~/aa_card && for k in 0 1 2; do "
             "  case $k in 0) r=0000:00:10.0; s=L0-6;; 1) r=0000:00:11.0; s=L6-12;; 2) r=0000:00:1b.0; s=L12-18;; esac; "
             "  sudo ./aa_pcie load-full e4-p3_young-$s /sys/bus/pci/devices/$r/resource0 | tail -n 1; "
             "done"],
            check=True,
        )

    rw = RemoteWorker()
    try:
        emit(dict(stage="ready", ready=rw.ready))
        model = load_model(prev)
        base_eps = eps_all[:a.days * a.per_day]
        card_start = rw.call(cmd="recall", eps=base_eps)
        emit(dict(stage="start", card=card_start, web=round(LL.web_loss(model, web), 4)))

        start_day = 1
        if a.resume_night > 0:
            for k in range(1, a.resume_night + 1):
                today_k = eps_all[(k - 1) * a.per_day: k * a.per_day]
                parts = split_delta(f"{out_dir}/n{k}.bin", f"{out_dir}/deltas", f"n{k}", young=True)
                scp([p["path"] for p in parts], "~/aa_card/cycle_tmp")
                clr = rw.call(cmd="clear")
                ptc = rw.call(cmd="patch", files=[f"./aa_card/cycle_tmp/{os.path.basename(p['path'])}" for p in parts])
                prev = f"{a.tag}-n{k}"
                seen += today_k
                if k == a.resume_night:
                    del model
                    c_today = rw.call(cmd="recall", eps=today_k)
                    c_all = rw.call(cmd="recall", eps=seen) if k > 1 else c_today
                    c_first = rw.call(cmd="recall", eps=eps_all[:a.per_day]) if k > 1 else c_today
                    model = load_model(prev)
                    pc_all = pc_test(model, tok, web, seen)
                    emit(dict(stage="night", day=k, resumed=True, clear_s=clr["clear_s"], patch_s=ptc["patch_s"],
                              delta_slots=[p["slots"] for p in parts],
                              delta_mb=round(sum(p["bytes"] for p in parts) / 1e6, 2),
                              card_today=c_today, card_all_seen=c_all, card_first_day=c_first,
                              pc_all_seen=pc_all))
            start_day = a.resume_night + 1

        for day in range(start_day, a.days + 1):
            today = eps_all[(day - 1) * a.per_day: day * a.per_day]
            # 1) Awake on the physical cards
            cfg_local = f"{out_dir}/cfg_day{day}.npz"
            export_young_cfg(model, cfg_local)
            del model
            scp([cfg_local], "~/aa_card/cycle_tmp")
            sup = rw.call(cmd="setup", cfg=f"./aa_card/cycle_tmp/cfg_day{day}.npz",
                          layers=list(range(6, 17)), zero=True, seed=day)
            lrn = rw.call(cmd="learn", docs=[e["doc"] for e in today], passes=a.passes, seed=day)
            awk = rw.call(cmd="recall", eps=today)
            emit(dict(stage="awake", day=day, setup_s=sup["setup_s"],
                      learn={k: lrn[k] for k in ("seconds", "tokens", "tok_per_s", "neurons", "writes", "timings")},
                      card_today=awk))

            # 2) Night sleep on desktop GPU
            ep_file = f"{out_dir}/day{day}.json"
            old = seen if a.replay < 0 else (
                [seen[i] for i in np.random.default_rng(day).permutation(len(seen))[:a.replay]] if a.replay else [])
            json.dump(today + old, open(ep_file, "w"))
            run = f"{a.tag}-n{day}"
            rdir = f"{ROOT}/runs/{run}"
            os.makedirs(rdir, exist_ok=True)
            shutil.copy(f"{ROOT}/runs/{a.base}/meta.json", f"{rdir}/meta.json")
            delta_full = f"{out_dir}/n{day}.bin"
            cmd = [sys.executable, "-m", "aa.sleep", "--run", prev, "--device", a.device,
                   "--episodes", ep_file, "--dream", "--dream-style", "qa", "--dream-n", "16",
                   "--dream-cache", f"{ROOT}/scratch/sleep_dreams_100_qa16.json", "--doc-repeat", "4",
                   "--sleep-layers", "all", "--rehearsal-weight", "2.0", "--expert-lr", "0.0175",
                   "--host-experts", "--steps", str(a.steps), "--skip-intref", "--anchor-lam", a.anchor_lam,
                   *(["--anchor-base", a.anchor_base] if a.anchor_base else []),
                   "--delta-out", delta_full, "--ckpt-out", f"{rdir}/ckpt.pt"]
            t0 = time.time()
            env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
            with open(f"{out_dir}/n{day}.out", "w") as f:
                subprocess.run(cmd, cwd=REPO, env=env, check=True, stdout=f, stderr=subprocess.STDOUT)
            sleep_s = round(time.time() - t0)
            if prev != a.base:
                os.remove(f"{ROOT}/runs/{prev}/ckpt.pt")
            prev = run
            seen += today

            # 3) Split delta for --young stride, clear young tables, PATCHC the 3 physical cards
            parts = split_delta(delta_full, f"{out_dir}/deltas", f"n{day}", young=True)
            scp([p["path"] for p in parts], "~/aa_card/cycle_tmp")
            clr = rw.call(cmd="clear")
            ptc = rw.call(cmd="patch", files=[f"./aa_card/cycle_tmp/{os.path.basename(p['path'])}" for p in parts])

            # 4) Asleep recall on the physical cards (young tables cleared + disabled) vs PC reference
            c_today = rw.call(cmd="recall", eps=today)
            c_all = rw.call(cmd="recall", eps=seen) if day > 1 else c_today
            c_first = rw.call(cmd="recall", eps=eps_all[:a.per_day]) if day > 1 else c_today

            model = load_model(prev)
            pc_all = pc_test(model, tok, web, seen)
            emit(dict(
                stage="night", day=day, sleep_s=sleep_s,
                clear_s=clr["clear_s"], patch_s=ptc["patch_s"],
                delta_slots=[p["slots"] for p in parts],
                delta_mb=round(sum(p["bytes"] for p in parts) / 1e6, 2),
                card_today=c_today, card_all_seen=c_all, card_first_day=c_first,
                pc_all_seen=pc_all,
            ))
    finally:
        rw.close()


if __name__ == "__main__":
    main()
