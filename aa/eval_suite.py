"""Standardized evaluation suite for Awake-Asleep checkpoints (ckpt.pt or in-progress state.pt).

Measures:
  - FineWeb-Edu `val` & GitHub Python/Go `val-code` loss and perplexity
  - Exact FPGA arithmetic parity (10-bit per-row block-float state + int4 experts via aa.statebits.Probe)
  - Standardized prose + Python + Go generation samples

Usage:
    python -m aa.eval_suite --runs e2-t4 e3-t4-2b --device cuda:1
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import aa.statebits as SB_MOD
from aa.model import AwakeAsleep, Config
from aa.train import ROOT

EVAL_PROMPTS = [
    ("prose", "The heart pumps blood"),
    ("science", "In 1905, Albert Einstein"),
    ("python", "def binary_search(arr, target):\n    "),
    ("go", "func worker(jobs <-chan int, results chan<- int) {\n    "),
]


def load_run(run_name: str, device: torch.device, dtype: torch.dtype | None = None):
    rdir = os.path.join(ROOT, "runs", run_name)
    meta = json.load(open(os.path.join(rdir, "meta.json")))
    ckpt_p = os.path.join(rdir, "ckpt.pt")
    state_p = os.path.join(rdir, "state.pt")
    if os.path.exists(ckpt_p):
        src = ckpt_p
        st = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        step = meta["args"].get("steps", -1)
    elif os.path.exists(state_p):
        src = state_p
        st = torch.load(state_p, map_location="cpu", weights_only=False)
        step = int(st.get("step", -1))
    else:
        raise FileNotFoundError(f"No ckpt.pt or state.pt in {rdir}")
    cfg = Config(**st.get("config", meta["config"]))
    # Build and load on the CPU, then move: an 18-layer e4 in fp32 does not fit a 12 GB card,
    # in bf16 it does (dtype=torch.bfloat16).
    model = AwakeAsleep(cfg)
    model.load_state_dict(st["model"])
    del st
    model = model.to(device=device, dtype=dtype) if dtype is not None else model.to(device)
    torch.cuda.empty_cache()
    model.eval()
    return model, meta, step, src


@torch.no_grad()
def eval_val(model: AwakeAsleep, mm, device: torch.device, B: int = 8, T: int = 512, n: int = 20):
    rng = np.random.default_rng(0)
    tot = 0.0
    for _ in range(n):
        x = np.stack([mm[i:i + T + 1] for i in rng.integers(0, len(mm) - (T + 1), size=B)]).astype(np.int64)
        xt = torch.from_numpy(x).to(device)
        _, loss = model(xt[:, :-1], xt[:, 1:])
        tot += float(loss.item())
    loss_v = tot / n
    return round(loss_v, 4), round(math.exp(loss_v), 2)


@torch.no_grad()
def eval_intref_parity(model: AwakeAsleep, mm, device: torch.device, sb: int = 10,
                       windows: int = 4, T: int = 256):
    """Compare fp32 recurrence vs exact FPGA 10-bit block-float state + int4 experts."""
    im = SB_MOD.Probe(model)
    im.rows = True
    im.bits = sb
    im.clipped = 0
    im.peak = [np.zeros(model.c.n_head, dtype=np.int64) for _ in im.layers]

    rng = np.random.default_rng(42)
    fl_losses, int_losses = [], []
    top1_ok, top2_ok, total = 0, 0, 0
    # Compare against fp32 recurrence (matches FPGA math; fla bf16 chunk kernel differs ~1%)
    import aa.model as M
    saved_chunk = M.chunk_gated_delta_rule
    M.chunk_gated_delta_rule = None
    try:
        for _ in range(windows):
            i = int(rng.integers(0, len(mm) - (T + 1)))
            seq = np.asarray(mm[i:i + T + 1], dtype=np.int64)
            inp, tgt = seq[:-1], seq[1:]
            xt = torch.from_numpy(inp[None]).to(device)
            fl_lg = model(xt)[0].float().cpu()
            fl_losses.append(float(F.cross_entropy(fl_lg, torch.from_numpy(tgt)).item()))

            int_lg, _ = im.forward(inp[None])
            int_lg_t = torch.from_numpy(int_lg[0].astype(np.float32) / 65536.0)
            int_losses.append(float(F.cross_entropy(int_lg_t, torch.from_numpy(tgt)).item()))

            f_top2 = fl_lg.topk(2, dim=-1).indices.numpy()
            i_top1 = int_lg_t.argmax(dim=-1).numpy()
            top1_ok += int((i_top1 == f_top2[:, 0]).sum())
            top2_ok += int(((i_top1 == f_top2[:, 0]) | (i_top1 == f_top2[:, 1])).sum())
            total += len(tgt)
    finally:
        M.chunk_gated_delta_rule = saved_chunk
    fl_m = float(np.mean(fl_losses))
    in_m = float(np.mean(int_losses))
    return {
        "positions": total,
        "float_loss": round(fl_m, 4),
        "int_loss": round(in_m, 4),
        "delta_nats": round(in_m - fl_m, 4),
        "top1_agree": round(100.0 * top1_ok / total, 2),
        "in_float_top2": round(100.0 * top2_ok / total, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--intref-windows", type=int, default=4)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    device = torch.device(a.device)
    torch.cuda.set_device(device)
    tok = Tokenizer.from_file(a.tok)
    val_mm = np.memmap(f"{ROOT}/data/v2/val.bin", dtype=np.uint16, mode="r")
    val_code_mm = np.memmap(f"{ROOT}/data/v2/val-code.bin", dtype=np.uint16, mode="r")
    val_tools_p = f"{ROOT}/data/v2/val-tools.bin"
    val_tools_mm = np.memmap(val_tools_p, dtype=np.uint16, mode="r") if os.path.exists(val_tools_p) else None
    val_inst_p = f"{ROOT}/data/v2/val-instruct.bin"
    val_inst_mm = np.memmap(val_inst_p, dtype=np.uint16, mode="r") if os.path.exists(val_inst_p) else None

    results = {}
    for run in a.runs:
        t0 = time.time()
        model, meta, step, src = load_run(run, device)
        val_l, val_p = eval_val(model, val_mm, device)
        code_l, code_p = eval_val(model, val_code_mm, device)
        tools_l, tools_p = eval_val(model, val_tools_mm, device, n=12) if val_tools_mm is not None else (None, None)
        inst_l, inst_p = eval_val(model, val_inst_mm, device, n=12) if val_inst_mm is not None else (None, None)
        parity = eval_intref_parity(model, val_mm, device, windows=a.intref_windows) if a.intref_windows > 0 else None

        samples = {}
        torch.manual_seed(0)
        for tag, prompt in EVAL_PROMPTS:
            ids = torch.tensor([tok.encode(prompt).ids], device=device)
            out = model.generate(ids, 48, temperature=0.7, top_k=50)[0].tolist()
            samples[tag] = tok.decode(out).replace("\n", "\\n")

        res = {
            "source": os.path.basename(src),
            "step": step,
            "val_loss": val_l, "val_ppl": val_p,
            "val_code_loss": code_l, "val_code_ppl": code_p,
            "val_tools_loss": tools_l, "val_tools_ppl": tools_p,
            "val_instruct_loss": inst_l, "val_instruct_ppl": inst_p,
            "fpga_intref_sb10": parity,
            "samples": samples,
            "elapsed_s": round(time.time() - t0, 1),
        }
        results[run] = res
        print(f"\n=== {run} ({res['source']} @ step {step}) ===")
        t_str = f"  val_tools={tools_l} (ppl {tools_p})" if tools_l is not None else ""
        i_str = f"  val_instruct={inst_l} (ppl {inst_p})" if inst_l is not None else ""
        print(f"  val={val_l} (ppl {val_p})  val_code={code_l} (ppl {code_p}){t_str}{i_str}")
        if parity:
            print(f"  FPGA SB=10 intref ({parity['positions']} pos): float={parity['float_loss']} "
                  f"int={parity['int_loss']} (Δ={parity['delta_nats']:+.4f} nats), "
                  f"top1={parity['top1_agree']}%, in-top2={parity['in_float_top2']}%")
        for tag, txt in samples.items():
            print(f"  [{tag}] {txt[:140]}")
        del model
        torch.cuda.empty_cache()

    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(results, open(a.out, "w"), indent=2)
        print(f"\nSaved eval report -> {a.out}")


if __name__ == "__main__":
    main()
