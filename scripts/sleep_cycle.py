#!/usr/bin/env python3
"""Autonomous Awake -> Asleep -> Live Stratix V FPGA hot-patch cycle.

Completes the full Awake-Asleep continual learning loop:
  1. Pulls today's episodic notes from the live FPGA server (`GET /v1/episodes`),
     or reads custom `--text` / `--episodes-file`.
  2. Optionally runs REM dreaming via `.71:8087` Flash-Next (`--dream`) to generate
     varied restatements & Q&A notes from each episode.
  3. Freezes the entire ternary core (M20K untouched) and runs masked sparse int4 PKM
     consolidation on layers 3,4,5 with corpus rehearsal (`aa.sleep.consolidate_sleep`).
  4. Exports ONLY the changed int4 expert slots (`0xAA455850` sparse delta, ~1-10 MB),
     rsyncs to the FPGA host, hot-patches the live Stratix V DDR3 via `POST /v1/patch-experts`
     in ~0.35 s with zero downtime, and clears DayMemory (`DELETE /v1/day-memory`).

Usage:
    # Consolidate whatever has been taught to the live FPGA server today:
    python3 scripts/sleep_cycle.py --run e2-t4 --device cuda:1 --dream

    # Consolidate a specific note directly & hot-patch the live Stratix V:
    python3 scripts/sleep_cycle.py --run e2-t4 --device cuda:1 \
        --text "Lab note: telemetry server kestrel-04 runs at 198.51.100.19 port 9412."
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
import urllib.request

import torch
from tokenizers import Tokenizer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from aa.model import AwakeAsleep, Config  # noqa: E402
from aa.sleep import (  # noqa: E402
    consolidate_sleep,
    export_delta,
    generate_dreams,
    snapshot_int4,
)
from aa.train import ROOT  # noqa: E402


def http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: int = 30) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090", help="Live FPGA server base URL")
    ap.add_argument("--remote-host", default="user@fpga-host", help="SSH target for rsyncing delta")
    ap.add_argument("--remote-delta", default="./aa_card/sleep_delta.bin")
    ap.add_argument("--run", default="e2-t4", help="Run name under ROOT/runs/<run>")
    ap.add_argument("--ckpt", default="", help="Optional explicit checkpoint path (overrides --run)")
    ap.add_argument("--save-ckpt", default="", help="Optional path to persist updated slept checkpoint")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--text", action="append", default=[], help="Explicit episode text (repeatable)")
    ap.add_argument("--episodes-file", default="", help="Optional JSONL/txt file of episodes")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--expert-lr", type=float, default=0.03)
    ap.add_argument("--rehearsal-weight", type=float, default=0.3)
    ap.add_argument("--anchor-lam", type=float, default=0.005)
    ap.add_argument("--sleep-layers", default="3,4,5")
    ap.add_argument("--dream", action="store_true", help="Run REM dreaming via .71 Flash-Next")
    ap.add_argument("--dream-n", type=int, default=4)
    ap.add_argument("--delta-out", default=f"{ROOT}/scratch/sleep_cycle_delta.bin")
    ap.add_argument("--keep-day-memory", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="Consolidate & export delta, skip FPGA patch")
    a = ap.parse_args()

    t0 = time.time()
    base = a.url.rstrip("/")

    # 1. Gather awake day episodes
    raw_texts: list[str] = list(a.text)
    if a.episodes_file:
        with open(a.episodes_file, encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                if ln.startswith("{"):
                    raw_texts.append(json.loads(ln).get("text", "").strip())
                else:
                    raw_texts.append(ln)
    if not raw_texts:
        ep_resp = http_json(f"{base}/v1/episodes")
        raw_texts = [t.strip() for t in ep_resp.get("episodes", []) if t.strip()]
    if not raw_texts:
        print("No DayMemory episodes to consolidate — FPGA stays awake as-is.")
        return

    episodes = [{"id": f"ep_{i:03d}", "doc": txt} for i, txt in enumerate(raw_texts)]
    print(f"[1/5] Collected {len(episodes)} awake episode(s) for sleep consolidation:", flush=True)
    for ep in episodes[:5]:
        print(f"      - {ep['id']}: {ep['doc'][:90]}", flush=True)

    # 2. Optional REM dreaming via local .71 Flash-Next
    dreams = None
    if a.dream:
        print(f"[2/5] REM dreaming ({a.dream_n} restatements/episode via .71 Flash-Next)...", flush=True)
        dreams = generate_dreams(episodes, cache_path="", n_per_ep=a.dream_n)
    else:
        print("[2/5] REM dreaming skipped (--dream not set).", flush=True)

    # 3. Load checkpoint & run sparse int4 PKM consolidation on idle GPU
    ckpt_path = a.ckpt or os.path.join(ROOT, "runs", a.run, "ckpt.pt")
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    print(f"[3/5] Loading {ckpt_path} on {dev}...", flush=True)
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = Config(**st["config"])
    model = AwakeAsleep(cfg).to(dev)
    model.load_state_dict(st["model"])
    del st
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    before_snap = snapshot_int4(model)
    tok = Tokenizer.from_file(a.tok)
    rehearsal_files = sorted(glob.glob(f"{ROOT}/data/v2/[fc]*.bin"))[:4]
    sleep_layers = (list(range(cfg.n_layer)) if a.sleep_layers == "all"
                    else [int(x) for x in a.sleep_layers.split(",") if x.strip()])

    sleep_s = consolidate_sleep(
        model, tok, rehearsal_files, dev,
        steps=a.steps, expert_lr=a.expert_lr,
        rehearsal_weight=a.rehearsal_weight, anchor_lam=a.anchor_lam,
        sleep_layers=sleep_layers, dreams=dreams, episodes=episodes,
    )
    after_snap = snapshot_int4(model)
    delta_info = export_delta(before_snap, after_snap, cfg, a.delta_out)
    print(f"[4/5] Sleep consolidated in {sleep_s:.1f}s -> {delta_info['changed_slots']:,} changed slots "
          f"({delta_info['pct_changed']}% of DDR3, {delta_info['delta_bytes']/1e6:.2f} MB) -> {a.delta_out}", flush=True)

    if a.save_ckpt:
        os.makedirs(os.path.dirname(a.save_ckpt) or ".", exist_ok=True)
        tmp = a.save_ckpt + ".tmp"
        torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                    "config": model.config_dict()}, tmp)
        os.replace(tmp, a.save_ckpt)
        print(f"      Saved slept checkpoint -> {a.save_ckpt}", flush=True)

    if a.dry_run:
        print("[5/5] Dry run complete (skipped FPGA hot-patch & DayMemory clear).")
        return

    # 5. Rsync delta -> live Stratix V DDR3 hot-patch -> clear DayMemory
    print(f"[5/5] Rsyncing delta to {a.remote_host}:{a.remote_delta} & hot-patching live FPGA...", flush=True)
    subprocess.run(["rsync", "-a", a.delta_out, f"{a.remote_host}:{a.remote_delta}"], check=True)
    patch_resp = http_json(f"{base}/v1/patch-experts", method="POST",
                           payload={"path": a.remote_delta}, timeout=60)
    print(f"      FPGA hot-patch response: {patch_resp}", flush=True)
    if patch_resp.get("_cmd") != "OK":
        raise RuntimeError(f"FPGA hot-patch failed: {patch_resp}")

    if not a.keep_day_memory:
        clr = http_json(f"{base}/v1/day-memory", method="DELETE", timeout=15)
        print(f"      DayMemory cleared (waking up fresh): {clr}", flush=True)

    print(f"DONE: Full Awake->Asleep->Live-FPGA cycle finished in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
