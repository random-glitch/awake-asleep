"""Whole-conversation, Assistant-only loss-masked SFT for Awake-Asleep.

Key improvements over raw packed-stream annealing for linear-RNN (Gated DeltaNet) models:
  1. Zero-state alignment: every conversation begins at position 0 (matching live FPGA
     `state_clr` with zero cross-document recurrent state bleed into `Tools:` schemas).
  2. Exact Assistant-only loss masking (`targets = -100` on `System:`, `Tools:`, `User:`,
     and `Tool:` tokens; loss ONLY on `Assistant:` responses + end-of-turn / `<|endoftext|>`).
  3. Balanced pool sampling across `tool_call` (40%), `tool_abstain` (20%), `instruct` (30%),
     and a `web_anchor` regularizer (10%) to preserve base language quality & FPGA SB=10 parity.

Usage:
    python -u -m aa.sft --init-from ./work/runs/e3-t4-2b-anneal/ckpt.pt \
        --steps 4000 --name e3-t4-2b-sft
"""
import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from aa.model import AwakeAsleep, Config, RowAdagrad
from aa.train import ROOT, evaluate, save_atomic


def find_subseq_all(arr: np.ndarray, pat: list[int]) -> list[int]:
    m = len(pat)
    n = len(arr)
    if n < m:
        return []
    hits = []
    first = pat[0]
    idxs = np.nonzero(arr[: n - m + 1] == first)[0]
    for i in idxs:
        ok = True
        for k in range(1, m):
            if arr[i + k] != pat[k]:
                ok = False
                break
        if ok:
            hits.append(int(i))
    return hits


def build_assistant_targets(ids: np.ndarray, asst_pat: list[int],
                            user_pat: list[int], tool_pat: list[int]) -> np.ndarray:
    """Return next-token target array (len = len(ids)-1) with -100 everywhere except
    Assistant response tokens and their terminating newline / <|endoftext|>."""
    n = len(ids)
    y = np.full(n - 1, -100, dtype=np.int64)
    asst_hits = find_subseq_all(ids, asst_pat)
    if not asst_hits:
        return y
    stops = sorted(find_subseq_all(ids, user_pat) + find_subseq_all(ids, tool_pat))
    asst_len = len(asst_pat)
    for ah in asst_hits:
        # Target at pos `ah + asst_len - 1` predicts the first token AFTER `\n\nAssistant:`
        start_pos = ah + asst_len - 1
        # Find next User: or Tool: boundary after this Assistant header
        end_tok = n  # inclusive of final <|endoftext|> (ids[n-1])
        for st in stops:
            if st > ah + asst_len:
                # Supervise up to the first '\n' of `\n\nUser:` / `\n\nTool:` so model learns turn stop
                end_tok = st + 1
                break
        end_pos = min(end_tok - 1, n - 1)
        if end_pos > start_pos:
            y[start_pos:end_pos] = ids[start_pos + 1 : end_pos + 1]
    return y


def index_conversations(bin_path: str, max_seq: int, tc_pat: list[int],
                        tools_pat: list[int], tok: Tokenizer | None = None,
                        min_len: int = 24) -> tuple[np.memmap, list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Split a uint16 <|endoftext|>-delimited .bin file into (start, end_incl_eot) spans:
    (multi_tool_call, single_tool_call, abstain_with_tools, no_tools_chat)."""
    mm = np.memmap(bin_path, dtype=np.uint16, mode="r")
    eots = np.nonzero(mm == 0)[0]
    multi_tc: list[tuple[int, int]] = []
    single_tc: list[tuple[int, int]] = []
    abstain_tools: list[tuple[int, int]] = []
    no_tools: list[tuple[int, int]] = []
    prev = 0
    for e in eots:
        end = int(e) + 1
        length = end - prev
        if min_len <= length <= max_seq:
            seg = mm[prev:end]
            has_tc = bool(find_subseq_all(seg, tc_pat))
            has_tools = bool(find_subseq_all(seg, tools_pat))
            if has_tc:
                is_multi = False
                if tok is not None and has_tools:
                    # Check number of top-level tool objects in Tools:\n[...]
                    txt = tok.decode(seg[: min(length, 512)].tolist())
                    idx_t = txt.find("Tools:\n")
                    if idx_t >= 0:
                        line = txt[idx_t + 7 :].split("\n", 1)[0]
                        # Each tool object starts with {"name":
                        is_multi = line.count('{"name":') >= 2
                if is_multi:
                    multi_tc.append((prev, end))
                else:
                    single_tc.append((prev, end))
            elif has_tools:
                abstain_tools.append((prev, end))
            else:
                no_tools.append((prev, end))
        prev = end
    return mm, multi_tc, single_tc, abstain_tools, no_tools


def make_sft_batch(pools: list[tuple[float, np.memmap, list[tuple[int, int]], bool]],
                   B: int, max_seq: int, rng: np.random.Generator,
                   asst_pat: list[int], user_pat: list[int], tool_pat: list[int],
                   device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    probs = np.array([p[0] for p in pools], dtype=np.float64)
    probs /= probs.sum()
    xs, ys = [], []
    max_t = 0
    for _ in range(B):
        pi = int(rng.choice(len(pools), p=probs))
        _, mm, spans, mask_asst = pools[pi]
        if mask_asst:
            s, e = spans[int(rng.integers(0, len(spans)))]
            ids = np.asarray(mm[s:e], dtype=np.int64)
            y = build_assistant_targets(ids, asst_pat, user_pat, tool_pat)
            x = ids[:-1]
        else:
            # Unmasked web anchor window (512 tokens)
            T_w = min(512, max_seq - 1)
            i0 = int(rng.integers(0, len(mm) - T_w - 1))
            ids = np.asarray(mm[i0 : i0 + T_w + 1], dtype=np.int64)
            x, y = ids[:-1], ids[1:]
        xs.append(x)
        ys.append(y)
        if len(x) > max_t:
            max_t = len(x)

    # Round batch sequence length up to a multiple of 64 for fast fla chunk_gated_delta_rule
    T = ((max_t + 63) // 64) * 64
    T = max(64, min(T, max_seq))
    xb = np.zeros((B, T), dtype=np.int64)
    yb = np.full((B, T), -100, dtype=np.int64)
    for b in range(B):
        L = min(len(xs[b]), T)
        xb[b, :L] = xs[b][:L]
        yb[b, :L] = ys[b][:L]
    return torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)


@torch.no_grad()
def eval_sft_masked(model: AwakeAsleep, mm: np.memmap, spans: list[tuple[int, int]],
                    device: torch.device, asst_pat: list[int], user_pat: list[int],
                    tool_pat: list[int], max_seq: int, n_batches: int = 16, B: int = 8) -> float:
    model.eval()
    rng = np.random.default_rng(0)
    tot_loss, tot_toks = 0.0, 0
    pools = [(1.0, mm, spans, True)]
    for _ in range(n_batches):
        x, y = make_sft_batch(pools, B, max_seq, rng, asst_pat, user_pat, tool_pat, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        valid = int((y != -100).sum().item())
        if valid > 0:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                                   ignore_index=-100, reduction="sum")
            tot_loss += float(loss.item())
            tot_toks += valid
    model.train()
    return tot_loss / max(tot_toks, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--tools-bin", default=f"{ROOT}/data/v2/distill-tools-open.bin")
    ap.add_argument("--flash-tools-bin", default=f"{ROOT}/data/v2/distill-tools-flashnext.bin")
    ap.add_argument("--instruct-bin", default=f"{ROOT}/data/v2/distill-instruct-open.bin")
    ap.add_argument("--specialist-bin", help="extra assistant-only E6 role data")
    ap.add_argument("--specialist-val", help="held-out E6 role conversations")
    ap.add_argument("--specialist-share", type=float, default=0.65)
    ap.add_argument("--web-glob", default=f"{ROOT}/data/v2/[fc]*.bin")
    ap.add_argument("--val", default=f"{ROOT}/data/v2/val.bin")
    ap.add_argument("--val-tools", default=f"{ROOT}/data/v2/val-tools.bin")
    ap.add_argument("--val-instruct", default=f"{ROOT}/data/v2/val-instruct.bin")
    ap.add_argument("--max-seq", type=int, default=768)
    ap.add_argument("--eval-only", action="store_true", help="print the step-0 validation and exit")
    ap.add_argument("--soup-with", default="", help="checkpoint to average with --init-from")
    ap.add_argument("--soup-alpha", type=float, default=0.5, help="weight of --init-from in the average")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--expert-lr", type=float, default=4e-4)
    ap.add_argument("--acc-init", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--freeze-experts", action="store_true",
                    help="leave the fp32 expert tables in host RAM, frozen; train the dense core only "
                         "(e4 on a 12 GB GPU)")
    ap.add_argument("--loops", type=int, default=0,
                    help="override the checkpoint's loops (run the block stack N times, shared weights)")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)

    tok = Tokenizer.from_file(a.tok)
    asst_pat = tok.encode("\n\nAssistant:").ids
    user_pat = tok.encode("\n\nUser:").ids
    tool_pat = tok.encode("\n\nTool:").ids
    tc_pat = tok.encode("<tool_call>").ids
    tools_pat = tok.encode("Tools:\n").ids

    t0 = time.time()
    tools_mm, mtc_spans, stc_spans, ab_tools_spans, _ = index_conversations(
        a.tools_bin, a.max_seq, tc_pat, tools_pat, tok=tok
    )
    inst_mm, i1, i2, i3, i4 = index_conversations(a.instruct_bin, a.max_seq, tc_pat, tools_pat)
    inst_spans = i1 + i2 + i3 + i4
    print(f"Indexed SFT conversations (<= {a.max_seq} toks) in {time.time() - t0:.1f}s: "
          f"multi_tool={len(mtc_spans):,}, single_tool={len(stc_spans):,}, "
          f"abstain_with_tools={len(ab_tools_spans):,}, instruct={len(inst_spans):,}",
          flush=True)

    pools: list[tuple[float, np.memmap, list[tuple[int, int]], bool]] = []
    if mtc_spans:
        pools.append((0.28, tools_mm, mtc_spans, True))
    if stc_spans:
        pools.append((0.12, tools_mm, stc_spans, True))
    if ab_tools_spans:
        pools.append((0.24, tools_mm, ab_tools_spans, True))
    pools.append((0.22, inst_mm, inst_spans, True))

    if a.flash_tools_bin and os.path.exists(a.flash_tools_bin) and os.path.getsize(a.flash_tools_bin) > 4096:
        fm, fmtc, fstc, fab, _ = index_conversations(a.flash_tools_bin, a.max_seq, tc_pat, tools_pat, tok=tok)
        f_all = fmtc + fstc + fab
        if f_all:
            pools.append((0.06, fm, f_all, True))
            print(f"  + Flash-Next tool trajectories: {len(f_all)} docs "
                  f"(multi={len(fmtc)}, single={len(fstc)}, abstain={len(fab)})", flush=True)

    web_files = sorted(glob.glob(a.web_glob))
    if web_files:
        web_mm = np.memmap(web_files[0], dtype=np.uint16, mode="r")
        pools.append((0.08, web_mm, [], False))

    if a.specialist_bin:
        if not 0 < a.specialist_share < 1:
            ap.error("--specialist-share must be strictly between zero and one")
        role_mm, *role_groups = index_conversations(a.specialist_bin, a.max_seq, tc_pat, tools_pat)
        role_spans = [span for group in role_groups for span in group]
        if not role_spans:
            ap.error("no usable specialist conversations")
        # Keep the remaining rehearsal mixture in its original proportions.
        w = sum(pool[0] for pool in pools) * a.specialist_share / (1 - a.specialist_share)
        pools.append((w, role_mm, role_spans, True))
        print(f"E6: {len(role_spans)} specialist conversations, share {a.specialist_share}")

    if a.specialist_val:
        rv_mm, *rv_groups = index_conversations(a.specialist_val, a.max_seq, tc_pat, tools_pat)
        rv_spans = [span for group in rv_groups for span in group]
        if not rv_spans:
            ap.error("no usable specialist validation conversations")
        val_code = np.memmap(f"{ROOT}/data/v2/val-code.bin", dtype=np.uint16, mode="r")

    val_web = np.memmap(a.val, dtype=np.uint16, mode="r")
    vt_mm, vt1, vt2, vt3, vt4 = index_conversations(a.val_tools, a.max_seq, tc_pat, tools_pat)
    vt_spans = vt1 + vt2 + vt3 + vt4
    vi_mm, vi1, vi2, vi3, vi4 = index_conversations(a.val_instruct, a.max_seq, tc_pat, tools_pat)
    vi_spans = vi1 + vi2 + vi3 + vi4

    st = torch.load(a.init_from, map_location="cpu", weights_only=False)
    cfg = Config(**st["config"])
    if a.loops:
        cfg.loops = a.loops
    model = AwakeAsleep(cfg)
    if a.soup_with:
        # Weight averaging: alpha * init + (1 - alpha) * other, same architecture.
        other = torch.load(a.soup_with, map_location="cpu", weights_only=False)["model"]
        for k, v in st["model"].items():
            if v.is_floating_point():
                st["model"][k] = (a.soup_alpha * v.float() + (1 - a.soup_alpha) * other[k].float()).to(v.dtype)
        del other
    model.load_state_dict(st["model"])
    del st
    if a.freeze_experts:
        from aa.model import to_device_host_experts
        to_device_host_experts(model, dev)
    else:
        model.to(dev)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    core, experts = model.param_groups()
    opt = torch.optim.AdamW(core, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.05)
    for b in model.blocks:
        if a.freeze_experts:
            b.mem.values.requires_grad_(False)
            b.mem.opt = None
            continue
        ea = RowAdagrad(b.mem.values, a.expert_lr, b.mem.q_values, cfg.val_bits)
        ea.acc.fill_(a.acc_init)
        b.mem.opt = ea

        def _make_hook(o):
            def _h(p):
                if p.grad is not None:
                    o.step(p.grad)
                    p.grad = None
            return _h

        b.mem.values.register_post_accumulate_grad_hook(_make_hook(ea))

    out_dir = f"{ROOT}/runs/{a.name}"
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/meta.json", "w") as f:
        json.dump({"args": vars(a), "config": model.config_dict()}, f, indent=2)
    log_f = open(f"{out_dir}/log.jsonl", "a")

    def lr_scale(step: int) -> float:
        if step < a.warmup:
            return step / max(a.warmup, 1)
        p = (step - a.warmup) / max(a.steps - a.warmup, 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    def role_metrics():
        if not a.specialist_val:
            return {}
        return {
            "val_role": round(eval_sft_masked(model, rv_mm, rv_spans, dev, asst_pat,
                                               user_pat, tool_pat, a.max_seq), 4),
            "val_code": round(evaluate(model, val_code, 8, 512, 16), 4),
        }

    # Step 0 baseline eval
    v_web0 = evaluate(model, val_web, 8, 512, 16)
    v_t0 = eval_sft_masked(model, vt_mm, vt_spans, dev, asst_pat, user_pat, tool_pat, a.max_seq)
    v_i0 = eval_sft_masked(model, vi_mm, vi_spans, dev, asst_pat, user_pat, tool_pat, a.max_seq)
    print(f"Step    0 baseline: val_web={v_web0:.4f}  val_tools_asst={v_t0:.4f}  val_inst_asst={v_i0:.4f}", flush=True)

    if a.specialist_val:
        before = dict(step=0, val_web=round(v_web0, 4), val_tools_asst=round(v_t0, 4),
                      val_inst_asst=round(v_i0, 4), **role_metrics())
        print(before, flush=True)
        log_f.write(json.dumps(before) + "\n")
        log_f.flush()
    if a.eval_only:
        return

    model.train()
    t_run = time.time()
    sup_toks = 0
    tot_toks = 0
    for step in range(1, a.steps + 1):
        sc = lr_scale(step)
        for pg in opt.param_groups:
            pg["lr"] = a.lr * sc
        for b in model.blocks:
            if b.mem.opt is not None:
                b.mem.opt.lr = a.expert_lr * sc

        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(a.accum):
            x, y = make_sft_batch(pools, a.batch, a.max_seq, rng, asst_pat, user_pat, tool_pat, dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                loss = loss / a.accum
            loss.backward()
            loss_acc += float(loss.item())
            tot_toks += int(x.numel())
            sup_toks += int((y != -100).sum().item())

        gnorm = float(torch.nn.utils.clip_grad_norm_(core, 1.0))
        opt.step()

        if step % 100 == 0 or step == a.steps:
            dt = time.time() - t_run
            rec = {
                "step": step,
                "loss": round(loss_acc, 4),
                "gnorm": round(gnorm, 3),
                "tok_s": round(tot_toks / max(dt, 1e-3)),
                "sup_pct": round(100.0 * sup_toks / max(tot_toks, 1), 1),
                "mem_GB": round(torch.cuda.max_memory_allocated(dev) / 1e9, 2) if dev.type == "cuda" else 0.0,
            }
            if step % a.eval_every == 0 or step == a.steps:
                rec["val_web"] = round(evaluate(model, val_web, 8, 512, 16), 4)
                rec["val_tools_asst"] = round(
                    eval_sft_masked(model, vt_mm, vt_spans, dev, asst_pat, user_pat, tool_pat, a.max_seq), 4
                )
                rec["val_inst_asst"] = round(
                    eval_sft_masked(model, vi_mm, vi_spans, dev, asst_pat, user_pat, tool_pat, a.max_seq), 4
                )
                rec.update(role_metrics())
            log_f.write(json.dumps(rec) + "\n")
            log_f.flush()
            print(rec, flush=True)

    model.refresh()
    save_atomic({"model": model.state_dict(), "config": model.config_dict()}, f"{out_dir}/ckpt.pt")
    print(f"Saved {out_dir}/ckpt.pt in {time.time() - t_run:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
