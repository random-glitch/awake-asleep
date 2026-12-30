"""Convert open-licensed tool-calling datasets (ToolACE, Glaive FC v2, NVIDIA When2Call)
into a single canonical, JSON-validated chat + <tool_call> format and pack into uint16
bpe16k-v2 token files for Awake-Asleep annealing / SFT.

Canonical format (matches aa/distill_tools.py and hw/board/aa_server.py):
    System: You are a helpful assistant with access to tools.
    Tools:
    [{"name":"...","description":"...","parameters":{...}}]

    User: ...

    Assistant:
    <tool_call>{"name":"...","arguments":{...}}</tool_call>

    Tool: ...

    Assistant: ...<|endoftext|>

Usage:
    python -m aa.prep_tools --src ./datasets/tool-calling \
        --out ./work/data/v2/distill-tools-open.bin \
        --val-out ./work/data/v2/val-tools.bin
"""
import argparse
import ast
import json
import os
import random
import re
import time

import numpy as np
from tokenizers import Tokenizer

from aa.train import ROOT


def compact_tool(t: dict) -> dict:
    out = {"name": str(t.get("name", "")).strip()}
    if t.get("description"):
        out["description"] = str(t["description"]).strip()
    if t.get("parameters") is not None:
        out["parameters"] = t["parameters"]
    return out


def format_conversation(tools: list[dict], turns: list[tuple[str, str]]) -> str:
    """Format a validated conversation into canonical plain-text chat/tool wire format."""
    parts = ["System: You are a helpful assistant with access to tools."]
    if tools:
        tjson = json.dumps([compact_tool(t) for t in tools], ensure_ascii=False, separators=(",", ":"))
        parts.append(f"Tools:\n{tjson}")
    for role, content in turns:
        content = content.strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            if content.startswith("<tool_call>"):
                parts.append(f"Assistant:\n{content}")
            else:
                parts.append(f"Assistant: {content}")
        elif role == "tool":
            parts.append(f"Tool: {content}")
    return "\n\n".join(parts)


def extract_json_objects(text: str) -> list:
    """Extract all top-level JSON objects/arrays embedded in free text."""
    dec = json.JSONDecoder()
    objs = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "{[":
            try:
                obj, end = dec.raw_decode(text, i)
                objs.append(obj)
                i = end
                continue
            except Exception:
                pass
        i += 1
    return objs


def parse_toolace_calls(text: str) -> list[dict] | None:
    """Parse ToolACE assistant call syntax `[Func Name(k=v, ...), ...]` -> list of {name, arguments}."""
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return None

    calls = []
    i, n = 0, len(inner)
    while i < n:
        while i < n and inner[i] in " ,\n\t":
            i += 1
        if i >= n:
            break
        # Find '(' for function name (ToolACE allows spaces/hyphens/dots in names)
        lp = inner.find("(", i)
        if lp < 0:
            return None
        fname = inner[i:lp].strip()
        if not fname or len(fname) > 120:
            return None
        # Find matching ')' respecting quotes and nested brackets
        depth = 0
        in_str = None
        esc = False
        rp = -1
        for j in range(lp, n):
            c = inner[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == in_str:
                    in_str = None
            else:
                if c in "\"'":
                    in_str = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        rp = j
                        break
        if rp < 0:
            return None
        arg_str = inner[lp + 1:rp].strip()
        args = {}
        if arg_str:
            # Normalize JSON booleans/null before Python AST parsing
            py_src = f"_f({arg_str})"
            try:
                tree = ast.parse(py_src, mode="eval")
                call_node = tree.body
                if not isinstance(call_node, ast.Call):
                    return None
                for kw in call_node.keywords:
                    if kw.arg is None:
                        return None
                    args[kw.arg] = _eval_ast_val(kw.value)
            except Exception:
                return None
        calls.append({"name": fname, "arguments": args})
        i = rp + 1
    return calls if calls else None


def _eval_ast_val(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id == "true":
            return True
        if node.id == "false":
            return False
        if node.id == "null":
            return None
        return node.id
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_ast_val(node.operand)
    if isinstance(node, ast.List):
        return [_eval_ast_val(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return [_eval_ast_val(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {str(_eval_ast_val(k)): _eval_ast_val(v) for k, v in zip(node.keys, node.values)}
    raise ValueError("unsupported AST value")


def load_toolace(path: str) -> tuple[list[str], dict]:
    raw = json.load(open(path))
    docs = []
    n_calls, n_skip = 0, 0
    for row in raw:
        objs = extract_json_objects(row.get("system", ""))
        tools = []
        for o in objs:
            if isinstance(o, list) and o and isinstance(o[0], dict) and "name" in o[0]:
                tools = o
                break
        if not tools:
            n_skip += 1
            continue
        turns = []
        ok = True
        has_call = False
        for c in row.get("conversations", []):
            frm = c.get("from", "")
            val = (c.get("value") or "").strip()
            if frm == "user":
                turns.append(("user", val))
            elif frm == "tool":
                turns.append(("tool", val))
            elif frm == "assistant":
                if val.startswith("[") and val.endswith("]") and "(" in val:
                    parsed = parse_toolace_calls(val)
                    if not parsed:
                        ok = False
                        break
                    call_str = "\n".join(
                        f"<tool_call>{json.dumps(pc, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
                        for pc in parsed
                    )
                    turns.append(("assistant", call_str))
                    has_call = True
                else:
                    turns.append(("assistant", val))
        if not ok or len(turns) < 2:
            n_skip += 1
            continue
        if has_call:
            n_calls += 1
        docs.append(format_conversation(tools, turns))
    return docs, {"source": "ToolACE", "kept": len(docs), "with_calls": n_calls, "skipped": n_skip}


_GLAIVE_SPLIT = re.compile(r"(?m)^(USER:|ASSISTANT:|FUNCTION RESPONSE:)\s*")


def load_glaive(path: str, max_rows: int = 50000, seed: int = 42) -> tuple[list[str], dict]:
    raw = json.load(open(path))
    rng = random.Random(seed)
    indices = list(range(len(raw)))
    rng.shuffle(indices)

    docs = []
    n_calls, n_nocall, n_skip = 0, 0, 0
    for idx in indices:
        if len(docs) >= max_rows:
            break
        row = raw[idx]
        sys_txt = row.get("system", "")
        tools = [o for o in extract_json_objects(sys_txt) if isinstance(o, dict) and "name" in o]
        chat = (row.get("chat") or "").replace("<|endoftext|>", "").strip()
        if not chat:
            n_skip += 1
            continue

        parts = _GLAIVE_SPLIT.split(chat)
        # parts = [prefix, marker1, body1, marker2, body2, ...]
        turns = []
        ok = True
        has_call = False
        for k in range(1, len(parts) - 1, 2):
            marker = parts[k]
            body = parts[k + 1].strip()
            if not body:
                continue
            if marker == "USER:":
                turns.append(("user", body))
            elif marker == "FUNCTION RESPONSE:":
                turns.append(("tool", body))
            elif marker == "ASSISTANT:":
                if "<functioncall>" in body:
                    after = body.split("<functioncall>", 1)[1].strip()
                    # Glaive often wraps arguments in single quotes: "arguments": '{"k": "v"}'
                    after_norm = re.sub(r":\s*'(\{.*?\})'", lambda m: ": " + json.dumps(m.group(1)), after)
                    try:
                        fc = json.loads(after_norm)
                        name = str(fc["name"]).strip()
                        args = fc.get("arguments", {})
                        if isinstance(args, str):
                            args = json.loads(args)
                        if not isinstance(args, dict):
                            ok = False
                            break
                        call_obj = {"name": name, "arguments": args}
                        turns.append(("assistant", f"<tool_call>{json.dumps(call_obj, ensure_ascii=False, separators=(',', ':'))}</tool_call>"))
                        has_call = True
                    except Exception:
                        ok = False
                        break
                else:
                    turns.append(("assistant", body))
        if not ok or len(turns) < 2:
            n_skip += 1
            continue
        # Keep tool-call examples prioritized, cap plain no-tool chats at 25% of Glaive
        if not has_call and n_nocall >= max_rows // 4:
            continue
        if has_call:
            n_calls += 1
        else:
            n_nocall += 1
        docs.append(format_conversation(tools, turns))
    return docs, {"source": "Glaive-FC-v2", "kept": len(docs), "with_calls": n_calls,
                  "no_call": n_nocall, "skipped": n_skip}


def load_when2call(path: str, max_rows: int = 4000, seed: int = 42) -> tuple[list[str], dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    rng = random.Random(seed)
    rng.shuffle(rows)
    docs = []
    n_skip = 0
    for row in rows[:max_rows]:
        tools = []
        for ts in row.get("tools", []):
            try:
                t = json.loads(ts) if isinstance(ts, str) else ts
                if isinstance(t, dict) and "name" in t:
                    tools.append(t)
            except Exception:
                pass
        turns = [(m["role"], (m.get("content") or "").strip()) for m in row.get("messages", [])
                 if m.get("role") in ("user", "assistant") and (m.get("content") or "").strip()]
        if len(turns) < 2:
            n_skip += 1
            continue
        docs.append(format_conversation(tools, turns))
    return docs, {"source": "When2Call", "kept": len(docs), "skipped": n_skip}


TOOLS_RE = re.compile(r"Tools:\n(\[.*?\])\n\n", re.S)


def _name_words(name: str) -> set[str]:
    """Lower-case words of a tool name: get_current_weather / getWeather / a.weatherNow."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return {w for w in re.split(r"[^a-z0-9]+", spaced.lower()) if len(w) >= 4}


def rebalance_tools(docs: list[str], tok: Tokenizer, rng: random.Random,
                    max_tokens: int = 760, p_distract: float = 0.7) -> tuple[list[str], dict]:
    """Remove the "call the first tool" shortcut from the tool data.

    In the raw sources 74% of multi-tool conversations call tools[0] and half offer one tool,
    so e3-sft learned to call whatever tool is listed first (0/8 on select_tool). Here every
    tool list is shuffled, and conversations that make a call get 1-3 distractor tools from
    other conversations. A distractor is skipped if its name shares a word (>= 4 letters) with
    a tool already offered, so it can't be a second valid choice, and distractors are dropped
    again if the conversation would exceed max_tokens (aa/sft.py skips longer ones).
    """
    parsed, pool = [], {}
    for d in docs:
        m = TOOLS_RE.search(d)
        tl = None
        if m:
            try:
                tl = json.loads(m.group(1))
            except json.JSONDecodeError:
                tl = None
            if not (isinstance(tl, list) and all(isinstance(t, dict) and t.get("name") for t in tl)):
                tl = None
        parsed.append((m, tl))
        for t in tl or []:
            if len(json.dumps(t, ensure_ascii=False, separators=(",", ":"))) <= 400:
                pool.setdefault(t["name"], t)
    pool_l = list(pool.values())
    out, st = [], {"tool_docs": 0, "with_distractors": 0, "distractors": 0, "pool": len(pool_l)}
    for d, (m, tl) in zip(docs, parsed):
        if not tl:
            out.append(d)
            continue
        st["tool_docs"] += 1
        words = set().union(*(_name_words(t["name"]) for t in tl))
        names = {t["name"] for t in tl}
        k = rng.randint(1, 3) if ("<tool_call>" in d and len(tl) < 4 and rng.random() < p_distract) else 0
        extra, tries = [], 0
        while len(extra) < k and tries < 50:
            tries += 1
            t = rng.choice(pool_l)
            if t["name"] in names or (_name_words(t["name"]) & words):
                continue
            extra.append(t)
            names.add(t["name"])
            words |= _name_words(t["name"])
        for kk in range(len(extra), -1, -1):
            tl2 = tl + extra[:kk]
            rng.shuffle(tl2)
            nd = d[:m.start(1)] + json.dumps(tl2, ensure_ascii=False, separators=(",", ":")) + d[m.end(1):]
            if kk == 0 or len(tok.encode(nd).ids) < max_tokens:
                break
        if kk:
            st["with_distractors"] += 1
            st["distractors"] += kk
        out.append(nd)
    return out, st


def pack_docs(docs: list[str], tok: Tokenizer, out_path: str) -> int:
    eot_id = tok.token_to_id("<|endoftext|>")
    assert eot_id == 0
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    total = 0
    with open(out_path, "wb") as f:
        chunk = []
        for d in docs:
            ids = tok.encode(d).ids + [eot_id]
            chunk.extend(ids)
            total += len(ids)
            if len(chunk) >= 1_000_000:
                f.write(np.asarray(chunk, dtype=np.uint16).tobytes())
                chunk.clear()
        if chunk:
            f.write(np.asarray(chunk, dtype=np.uint16).tobytes())
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./datasets/tool-calling")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--out", default=f"{ROOT}/data/v2/distill-tools-open.bin")
    ap.add_argument("--val-out", default=f"{ROOT}/data/v2/val-tools.bin")
    ap.add_argument("--max-glaive", type=int, default=45000)
    ap.add_argument("--max-when2call", type=int, default=15000)
    ap.add_argument("--val-n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-rebalance", action="store_true",
                    help="keep tool lists in source order with no distractors (pre-v3 data)")
    a = ap.parse_args()

    t0 = time.time()
    tok = Tokenizer.from_file(a.tok)

    all_docs, stats = [], []
    for fn, loader in [
        ("toolace.json", lambda p: load_toolace(p)),
        ("glaive_fc_v2.json", lambda p: load_glaive(p, max_rows=a.max_glaive, seed=a.seed)),
        ("when2call_sft.jsonl", lambda p: load_when2call(p, max_rows=a.max_when2call, seed=a.seed)),
    ]:
        p = os.path.join(a.src, fn)
        if os.path.exists(p):
            docs, st = loader(p)
            print(f"Loaded {st}", flush=True)
            all_docs.extend(docs)
            stats.append(st)

    rng = random.Random(a.seed)
    rng.shuffle(all_docs)
    if not a.no_rebalance:
        all_docs, rb = rebalance_tools(all_docs, tok, rng)
        stats.append({"source": "rebalance", **rb})
        print(f"Rebalanced tools: {rb}", flush=True)
    val_docs = all_docs[:a.val_n]
    train_docs = all_docs[a.val_n:]

    val_toks = pack_docs(val_docs, tok, a.val_out)
    train_toks = pack_docs(train_docs, tok, a.out)

    summary = {
        "sources": stats,
        "train_docs": len(train_docs), "train_tokens": train_toks,
        "val_docs": len(val_docs), "val_tokens": val_toks,
        "sample": train_docs[0][:1000] if train_docs else "",
        "elapsed_s": round(time.time() - t0, 1),
    }
    stats_p = os.path.splitext(a.out)[0] + "_stats.json"
    json.dump(summary, open(stats_p, "w"), indent=2)
    print(f"\nPacked {len(train_docs):,} train docs ({train_toks/1e6:.2f}M toks) -> {a.out}")
    print(f"Packed {len(val_docs):,} val docs ({val_toks/1e3:.1f}k toks) -> {a.val_out}")
    print(f"Done in {summary['elapsed_s']}s. Sample:\n---\n{train_docs[0][:600]}\n---")


if __name__ == "__main__":
    main()
