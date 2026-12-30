"""Tool choice by forward vs reverse (noisy-channel) scoring, offline.

    python -m aa.tool_channel --run e4-t4-2b-sft [--device cpu]

forward : log P('<tool_call>{"name":"X","arguments":{"' | chat prompt with the tools + request)
reverse : log P(request | 'Tool: X: description\\nUser request: ') minus the same request's
          log P with no tool (PMI, so long or common requests don't win by default)
Sets: the 8 select-tool cases with their 4 tools, and all 18 tool cases against all 13 tools.
"""
import argparse
import os
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "hw", "board"))
from aa_server import format_chat_prompt  # noqa: E402
from aa.eval_suite import load_run  # noqa: E402
import aa.eval_tools as ET  # noqa: E402


@torch.no_grad()
def cont_lp(model, tok, dev, prefix, cont):
    p = tok.encode(prefix).ids
    c = tok.encode(prefix + cont).ids[len(p):] if tok.encode(prefix + cont).ids[:len(p)] == p else tok.encode(cont).ids
    x = torch.tensor([(p + c)[-768:]], dtype=torch.long, device=dev)
    lg = model(x).float()
    lp = torch.log_softmax(lg[0, -len(c) - 1:-1], -1)
    return lp.gather(1, x[0, -len(c):, None]).sum().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e4-t4-2b-sft")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    model, meta, step, _ = load_run(a.run, dev, None)
    model.eval()
    tok = Tokenizer.from_file(meta["args"]["tok"])
    all_tools = [v for k, v in vars(ET).items() if k.startswith("T_")]
    cases = [c for c in ET.CASES if c["cat"] in ("single_tool", "select_tool")]

    def desc(t):
        f = t["function"]
        return f"{f['name']}: {f['description']}"

    null_cache = {}
    for setname, pick in (("select 8 (4 tools)", lambda c: c["cat"] == "select_tool"),
                          (f"all 18 ({len(all_tools)} tools)", lambda c: True)):
        hit = {"fwd": 0, "rev": 0, "rev_raw": 0, "fwd_top3": 0, "rev_top3": 0}
        n = 0
        for c in cases:
            if not pick(c):
                continue
            tools = c["tools"] if c["cat"] == "select_tool" and setname.startswith("select") else all_tools
            req = c["messages"][0]["content"]
            prompt = format_chat_prompt(c["messages"], tools) + "\nAssistant: <tool_call>"
            fwd = {t["function"]["name"]: cont_lp(model, tok, dev, prompt,
                   '{"name":"' + t["function"]["name"] + '","arguments":{"') for t in tools}
            if req not in null_cache:
                null_cache[req] = cont_lp(model, tok, dev, "User request:", " " + req)
            raw = {t["function"]["name"]: cont_lp(model, tok, dev, f"Tool: {desc(t)}\nUser request:", " " + req)
                   for t in tools}
            rev = {k: v - null_cache[req] for k, v in raw.items()}
            want = c["expect_tool"]
            n += 1
            for key, sc in (("fwd", fwd), ("rev", rev), ("rev_raw", raw)):
                order = sorted(sc, key=sc.get, reverse=True)
                hit[key] += order[0] == want
                if key + "_top3" in hit:
                    hit[key + "_top3"] += want in order[:3]
            print(f"  {c['id']:22s} want {want:16s} fwd->{max(fwd, key=fwd.get):16s} rev->{max(rev, key=rev.get)}",
                  flush=True)
        print(f"{a.run} {setname}: forward {hit['fwd']}/{n} (top3 {hit['fwd_top3']})  "
              f"reverse-PMI {hit['rev']}/{n} (top3 {hit['rev_top3']})  reverse-raw {hit['rev_raw']}/{n}\n", flush=True)


if __name__ == "__main__":
    main()
