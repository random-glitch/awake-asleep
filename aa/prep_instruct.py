"""Pack permissive, non-proprietary open intelligence, reasoning, and chat datasets
into canonical Awake-Asleep chat format (`System:/User:/Assistant:<|endoftext|>`).

Sources (all ungated, strictly excluding closed-model synthetic sets & heavy coding):
  1. HuggingFaceTB/smol-smoltalk (Apache-2.0): ONLY open-weight Qwen2.5/Llama3.1 non-code subsets
     (`smol-magpie-ultra-short`, `smol-contraints`, `smollm-rewrite-30k`,
      `smol-summarize-20k`, `smol-summarize-5k`, `everyday-conversations`).
  2. openai/gsm8k (MIT): human-written multi-step arithmetic word problems.
  3. OpenAssistant/oasst2 (Apache-2.0): English top-ranked human-written multi-turn trees.
  4. databricks/databricks-dolly-15k (CC-BY-SA-3.0): human-written QA, extraction, summarization.

Usage:
    python -m aa.prep_instruct --src ./datasets/instruct \
        --out ./work/data/v2/distill-instruct-open.bin \
        --val-out ./work/data/v2/val-instruct.bin
"""
import argparse
import json
import os
import random
import re
import time
from collections import Counter

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from aa.train import ROOT

SMOL_ALLOWED_SOURCES = {
    "smol-magpie-ultra-short",
    "smol-contraints",
    "smollm-rewrite-30k",
    "smol-summarize-20k",
    "smol-summarize-5k",
    "everyday-conversations",
}

_CALC_TAG_RE = re.compile(r"<<[^>]*>>")


def format_chat(turns: list[tuple[str, str]],
                system: str = "You are a helpful, accurate, and concise assistant.") -> str:
    parts = [f"System: {system.strip()}"] if system else []
    for role, text in turns:
        text = text.strip()
        if not text:
            continue
        if role == "user":
            parts.append(f"User: {text}")
        elif role == "assistant":
            parts.append(f"Assistant: {text}")
    return "\n\n".join(parts)


def load_smol(path: str, max_magpie: int = 24000, rng: random.Random | None = None) -> list[tuple[str, str]]:
    if not os.path.exists(path):
        return []
    t = pq.read_table(path, columns=["messages", "source"])
    msgs_col = t["messages"].to_pylist()
    src_col = t["source"].to_pylist()
    by_src: dict[str, list[str]] = {}
    for msgs, src in zip(msgs_col, src_col):
        if src not in SMOL_ALLOWED_SOURCES:
            continue
        sys_txt = "You are a helpful, accurate, and concise assistant."
        turns = []
        for m in msgs:
            role = (m.get("role") or "").strip().lower()
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                sys_txt = content
            elif role in ("user", "assistant"):
                turns.append((role, content))
        if len(turns) >= 2 and turns[0][0] == "user" and any(r == "assistant" for r, _ in turns):
            doc = format_chat(turns, system=sys_txt)
            if 60 <= len(doc) <= 8000:
                by_src.setdefault(src, []).append(doc)

    docs: list[tuple[str, str]] = []
    for src, items in by_src.items():
        if rng:
            rng.shuffle(items)
        if src == "smol-magpie-ultra-short" and max_magpie > 0:
            items = items[:max_magpie]
        for d in items:
            docs.append((f"smol:{src}", d))
    return docs


def load_gsm8k(path: str) -> list[tuple[str, str]]:
    if not os.path.exists(path):
        return []
    t = pq.read_table(path, columns=["question", "answer"])
    docs = []
    for q, a in zip(t["question"].to_pylist(), t["answer"].to_pylist()):
        q = (q or "").strip()
        a = _CALC_TAG_RE.sub("", (a or "").strip())
        if "####" in a:
            reasoning, final = a.rsplit("####", 1)
            a = f"{reasoning.strip()}\n\nFinal answer: {final.strip()}"
        if q and a:
            doc = format_chat(
                [("user", q), ("assistant", a)],
                system="You are a careful reasoning assistant. Solve problems step by step and state the final answer clearly.",
            )
            docs.append(("gsm8k", doc))
    return docs


def load_oasst2(path: str) -> list[tuple[str, str]]:
    if not os.path.exists(path):
        return []
    t = pq.read_table(
        path,
        columns=["message_id", "parent_id", "text", "role", "lang", "deleted", "rank", "synthetic"],
    )
    rows = {}
    children: dict[str, list[dict]] = {}
    roots = []
    for i in range(len(t)):
        if t["deleted"][i].as_py() or t["synthetic"][i].as_py():
            continue
        if t["lang"][i].as_py() != "en":
            continue
        mid = t["message_id"][i].as_py()
        pid = t["parent_id"][i].as_py()
        rec = {
            "id": mid,
            "pid": pid,
            "text": (t["text"][i].as_py() or "").strip(),
            "role": "user" if t["role"][i].as_py() == "prompter" else "assistant",
            "rank": t["rank"][i].as_py(),
        }
        if not rec["text"]:
            continue
        rows[mid] = rec
        if pid is None:
            roots.append(rec)
        else:
            children.setdefault(pid, []).append(rec)

    docs = []
    for r in roots:
        if r["role"] != "user":
            continue
        # Follow highest-ranked (rank == 0) path down each human conversation tree
        turns = [("user", r["text"])]
        cur = r
        while True:
            kids = children.get(cur["id"], [])
            if not kids:
                break
            expected = "assistant" if cur["role"] == "user" else "user"
            kids = [k for k in kids if k["role"] == expected]
            if not kids:
                break
            kids.sort(key=lambda k: (k["rank"] is None, k["rank"] if k["rank"] is not None else 999))
            best = kids[0]
            if expected == "assistant" and best["rank"] not in (0, None):
                break
            turns.append((best["role"], best["text"]))
            cur = best
            if len(turns) >= 8:
                break
        if turns[-1][0] == "user":
            turns.pop()
        if len(turns) >= 2:
            doc = format_chat(turns)
            if 60 <= len(doc) <= 8000:
                docs.append(("oasst2", doc))
    return docs


def load_dolly(path: str) -> list[tuple[str, str]]:
    if not os.path.exists(path):
        return []
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            inst = (r.get("instruction") or "").strip()
            ctx = (r.get("context") or "").strip()
            resp = (r.get("response") or "").strip()
            if not inst or not resp:
                continue
            user = f"{inst}\n\nContext:\n{ctx}" if ctx else inst
            doc = format_chat([("user", user), ("assistant", resp)])
            if 60 <= len(doc) <= 8000:
                docs.append(("dolly15k", doc))
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./datasets/instruct")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--out", default=f"{ROOT}/data/v2/distill-instruct-open.bin")
    ap.add_argument("--val-out", default=f"{ROOT}/data/v2/val-instruct.bin")
    ap.add_argument("--val-docs", type=int, default=500)
    ap.add_argument("--max-magpie", type=int, default=24000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    t0 = time.time()
    rng = random.Random(a.seed)

    docs = []
    docs.extend(load_smol(os.path.join(a.src, "smol_train_0.parquet"), max_magpie=a.max_magpie, rng=rng))
    # Upsample gsm8k 2x since it is compact (7.5k) and pure step-by-step math reasoning
    gsm = load_gsm8k(os.path.join(a.src, "gsm8k_train.parquet"))
    docs.extend(gsm)
    docs.extend(gsm)
    docs.extend(load_oasst2(os.path.join(a.src, "oasst2_train.parquet")))
    docs.extend(load_dolly(os.path.join(a.src, "dolly15k.jsonl")))

    rng.shuffle(docs)
    counts = Counter(src for src, _ in docs)
    print(f"Loaded {len(docs):,} total docs in {time.time() - t0:.1f}s:")
    for k, v in counts.most_common():
        print(f"  {k:32s}: {v:6,d}")

    # Dedicated clean val split from gsm8k_test + smol_test (zero overlap with train)
    val_docs_list = []
    val_gsm = load_gsm8k(os.path.join(a.src, "gsm8k_test.parquet"))
    val_smol = load_smol(os.path.join(a.src, "smol_test.parquet"), max_magpie=400, rng=rng)
    rng.shuffle(val_gsm)
    rng.shuffle(val_smol)
    val_docs_list.extend(val_gsm[:150])
    val_docs_list.extend(val_smol[: max(0, a.val_docs - len(val_docs_list))])
    rng.shuffle(val_docs_list)

    tok = Tokenizer.from_file(a.tok)
    eot = tok.token_to_id("<|endoftext|>")
    assert eot == 0, f"unexpected eot={eot}"

    def encode_all(items: list[tuple[str, str]]) -> np.ndarray:
        chunks = []
        batch_size = 2048
        texts = [d for _, d in items]
        for i in range(0, len(texts), batch_size):
            encs = tok.encode_batch(texts[i : i + batch_size])
            for e in encs:
                if e.ids:
                    chunks.append(np.asarray(e.ids + [eot], dtype=np.uint16))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.uint16)

    train_arr = encode_all(docs)
    val_arr = encode_all(val_docs_list)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    train_arr.tofile(a.out)
    val_arr.tofile(a.val_out)

    stats = {
        "train_docs": len(docs),
        "train_tokens": int(len(train_arr)),
        "train_mb": round(len(train_arr) * 2 / 1e6, 2),
        "val_docs": len(val_docs_list),
        "val_tokens": int(len(val_arr)),
        "sources": dict(counts),
        "elapsed_s": round(time.time() - t0, 1),
    }
    stats_path = a.out.replace(".bin", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Packed train: {len(train_arr):,} tokens ({len(train_arr)*2/1e6:.1f} MB) -> {a.out}")
    print(f"Packed val  : {len(val_arr):,} tokens ({len(val_arr)*2/1e6:.2f} MB) -> {a.val_out}")
    print(f"Stats       : {stats_path}")


if __name__ == "__main__":
    main()
