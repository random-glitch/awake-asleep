"""Line-delimited JSON worker for running multi-day awake/asleep tests on the real Catapult cards.

Runs on the FPGA host (numpy only, no torch) and wraps aa_server.FPGADaemon + young_learn.CardYoung.
Driven over SSH stdin/stdout by scripts/run_card_cycle.py on the build workstation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aa_server import FPGADaemon      # noqa: E402
import young_learn as YLN             # noqa: E402


def greedy(dm: FPGADaemon, ids, n: int) -> list[int]:
    out = []
    for kind, x in dm.generate_stream(list(ids), max_tokens=n, temperature=0.0, use_day_memory=False):
        if kind == "tok":
            out.append(x["id"])
        elif kind == "error":
            raise RuntimeError(x)
    return out[:n]


def eval_recall(dm: FPGADaemon, eps, kinds) -> dict:
    res = {}
    for kind in kinds:
        hit = 0
        for e in eps:
            p, t = e[kind]
            pi, ti = dm.encode(p), dm.encode(t)
            hit += int(greedy(dm, pi, len(ti)) == ti)
        res[kind] = hit
    res["n"] = len(eps)
    return res


def disable_young(dm: FPGADaemon, n_cards: int) -> None:
    for k in range(n_cards):
        r = dm._cmd_line(f"YCFG {k} 0 0 0x1800000 0x200000 0x2400000 55706 436907")
        if r.get("_cmd") != "OK":
            raise RuntimeError(f"YCFG disable card {k} failed: {r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--resources", required=True)
    a = ap.parse_args()

    dm = FPGADaemon(a.bin, a.bundle, resources=a.resources, restore_episodes=False)
    n_cards = int(dm.ready_info.get("cards", 1) or 1)
    yl = None
    print(json.dumps({"ok": True, "ready": dm.ready_info}), flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req["cmd"]
        if cmd == "quit":
            with dm.lock:
                dm.proc.stdin.write("QUIT\n")
                dm.proc.stdin.flush()
                dm.proc.wait(timeout=5)
            print(json.dumps({"ok": True}), flush=True)
            return
        elif cmd == "status":
            print(json.dumps({"ok": True, "status": dm.status()}), flush=True)
        elif cmd == "setup":
            layers = req.get("layers", list(range(6, 17)))
            yl = YLN.CardYoung(dm, req["cfg"], layers=layers,
                               theta=float(req.get("theta", 0.85)),
                               theta_new=float(req.get("theta_new", 0.85)),
                               lr=float(req.get("lr", 0.1)),
                               seed=int(req.get("seed", 0)))
            t0 = time.time()
            yl.setup(zero=bool(req.get("zero", True)))
            print(json.dumps({"ok": True, "setup_s": round(time.time() - t0, 3)}), flush=True)
        elif cmd == "learn":
            if yl is None:
                raise RuntimeError("setup must be called before learn")
            docs = req["docs"]
            passes = int(req.get("passes", 3))
            rng = np.random.default_rng(int(req.get("seed", 0)))
            yl.last_timings = dict(card_ms=0.0, pio_ms=0.0, head_ms=0.0)
            t0, ntok, writes = time.time(), 0, 0
            st = {}
            for _ in range(passes):
                for i in rng.permutation(len(docs)):
                    st = yl.learn(docs[i], use_bin=bool(req.get("use_bin", True)))
                    ntok += st["tokens"]
                    writes += st["writes"]
            dt = time.time() - t0
            print(json.dumps({
                "ok": True,
                "seconds": round(dt, 2),
                "tokens": ntok,
                "tok_per_s": round(ntok / dt, 1) if dt > 0 else 0.0,
                "writes": writes,
                "neurons": st.get("neurons", 0),
                "timings": {k: round(v, 1) for k, v in yl.last_timings.items()},
            }), flush=True)
        elif cmd == "recall":
            kinds = req.get("kinds", ["verbatim", "paraphrase"])
            t0 = time.time()
            res = eval_recall(dm, req["eps"], kinds)
            res["seconds"] = round(time.time() - t0, 2)
            print(json.dumps({"ok": True, **res}), flush=True)
        elif cmd == "clear":
            t0 = time.time()
            if yl is not None:
                yl.clear()
                yl = None
            disable_young(dm, n_cards)
            print(json.dumps({"ok": True, "clear_s": round(time.time() - t0, 3)}), flush=True)
        elif cmd == "disable":
            disable_young(dm, n_cards)
            print(json.dumps({"ok": True}), flush=True)
        elif cmd == "patch":
            t0 = time.time()
            files = req["files"]
            assert len(files) == n_cards, (len(files), n_cards)
            for k, p in enumerate(files):
                r = dm.patch_experts(p, card=k)
                if r.get("_cmd") != "OK":
                    raise RuntimeError(f"PATCHC {k} {p} failed: {r}")
            print(json.dumps({"ok": True, "patch_s": round(time.time() - t0, 3)}), flush=True)
        else:
            raise ValueError(f"unknown cmd: {cmd}")


if __name__ == "__main__":
    main()
