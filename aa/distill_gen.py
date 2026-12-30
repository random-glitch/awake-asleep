"""Generate synthetic textbook, reasoning, and code distillation data from a local HTTP /v1-compatible
teacher (default: Strata Flash-Next 125B on 127.0.0.1:8087) and pack directly into uint16
bpe16k-v2 token files compatible with aa.train.

Usage:
    python -m aa.distill_gen --n 500 --out ./work/data/v2/distill-flashnext.bin
"""
import argparse
import json
import threading
import os
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from tokenizers import Tokenizer

ROOT = os.environ.get("AA_DATA_DIR", "./work")
DEFAULT_URL = "http://127.0.0.1:8087/v1/chat/completions"
DEFAULT_MODEL = "flashnext-unc-q5"

TOPICS = [
    # CS, Systems, Hardware, FPGA, Math, Science, History, Economics, Coding
    ("computer architecture", "explain how pipelining, branch prediction, and caches work with concrete numbers"),
    ("digital logic and FPGAs", "write a clear textbook section on lookup tables, block RAM, timing closure, and fixed-point math"),
    ("SystemVerilog RTL design", "teach synthesisable SystemVerilog patterns: pipelines, skid buffers, credit flow control, and CDC with clean RTL examples"),
    ("PCIe and DMA systems", "explain memory-mapped I/O versus bus-master DMA, scatter-gather tables, and latency hiding"),
    ("memory subsystems and DDR3/DDR4", "explain DRAM banks, row buffers, burst lengths, refresh, ECC, and random-access bandwidth"),
    ("Python systems programming", "write a thorough tutorial with clean, complete Python code examples and explanations"),
    ("Go concurrency", "write a practical guide to goroutines, channels, select, and context cancellation with runnable Go code"),
    ("C systems programming", "explain pointers, structs, memory alignment, mmap, and zero-copy I/O with clean, safe C examples"),
    ("Rust ownership and systems", "explain lifetimes, borrowing, traits, and fearless concurrency with clear, idiomatic Rust examples"),
    ("algorithms and data structures", "explain an algorithm step-by-step, analyze time and space complexity, and give clean Python code"),
    ("compilers and interpreters", "explain lexing, parsing, SSA form, register allocation, or JIT compilation with small worked examples"),
    ("operating systems internals", "explain virtual memory, page tables, scheduling, futexes, and io_uring clearly"),
    ("Linux kernel and networking", "explain TCP/IP, congestion control, virtual memory, hugepages, or epoll clearly with practical examples"),
    ("distributed systems", "explain consensus (Raft/Paxos), replication, vector clocks, or backpressure with concrete failure scenarios"),
    ("databases and storage engines", "explain B-trees, LSM-trees, WAL, MVCC, and query planning with clear trade-offs and SQL examples"),
    ("applied cryptography", "explain AEAD, public-key signatures, key exchange, hashing, and common implementation pitfalls"),
    ("embedded systems and microcontrollers", "explain interrupts, DMA, SPI/I2C/UART/RS-485, watchdogs, and real-time constraints"),
    ("digital signal processing", "explain FFTs, FIR/IIR filters, sampling, quantization noise, and fixed-point scaling with equations"),
    ("control theory and robotics", "explain PID loops, state-space models, Kalman filters, and stability margins with worked examples"),
    ("debugging and software engineering", "present a realistic bug scenario, diagnose the root cause step-by-step, and show the clean fix in Python or Go"),
    ("shell scripting and Unix tools", "teach practical Bash, awk, sed, jq, and process/network diagnostics with clean runnable snippets"),
    ("linear algebra for ML", "write a clear textbook lesson with worked numerical examples and geometric intuition"),
    ("calculus and differential equations", "explain derivatives, integrals, or ODEs with intuition, step-by-step derivations, and applications"),
    ("probability and statistics", "explain a core concept with intuition, equations, and a worked real-world example"),
    ("information theory", "explain entropy, KL divergence, cross-entropy, compression bounds, and channel capacity with examples"),
    ("step-by-step math problem solving", "create 3 progressively harder word problems with clear step-by-step derivations and verified final answers"),
    ("logic and formal reasoning", "present 3 multi-step deductive or quantitative reasoning puzzles and solve each cleanly step-by-step"),
    ("machine learning and neural networks", "explain quantization, attention, recurrence, or optimization clearly with math and code"),
    ("numerical methods and scientific computing", "explain root finding, numerical integration, floating-point error, and vectorization with Python examples"),
    ("classical physics", "write an engaging textbook explanation with formulas, units, and a worked problem"),
    ("electromagnetism and circuits", "explain transmission lines, impedance matching, op-amps, or Maxwell's equations with practical numbers"),
    ("thermodynamics and heat transfer", "explain conduction, convection, radiation, entropy, and heat engines with concrete engineering examples"),
    ("chemistry and materials science", "explain chemical bonding, kinetics, electrochemistry, or semiconductors clearly with real-world examples"),
    ("modern biology and neuroscience", "explain a biological or neural mechanism clearly from molecules and synapses to systems"),
    ("human physiology and medicine", "explain how an organ system maintains homeostasis, what goes wrong in disease, and how interventions work"),
    ("earth science and climate", "explain plate tectonics, atmospheric circulation, ocean currents, or radiative balance clearly"),
    ("astronomy and astrophysics", "explain orbital mechanics, stellar evolution, spectroscopy, or cosmology with clear numbers"),
    ("world history", "write a clear, factual historical essay covering causes, turning points, and consequences"),
    ("history of science and technology", "tell the factual story of a major scientific or engineering breakthrough and why it mattered"),
    ("economics and finance", "explain a macroeconomic, microeconomic, or market mechanism clearly with concrete examples"),
    ("cognitive science and learning", "explain memory consolidation, attention, decision heuristics, and skill acquisition with empirical findings"),
    ("philosophy and critical thinking", "explain an epistemological, ethical, or logical framework clearly with concrete counterexamples"),
    ("clear technical writing and communication", "show how to turn muddled technical prose into clear, concise, well-structured documentation with before/after examples"),
    ("practical engineering problem solving", "walk through a real-world engineering trade-off (power, thermal, cost, reliability) with back-of-the-envelope calculations"),
]

STYLES = [
    "Write a self-contained, deeply informative textbook chapter section (~600-900 words). No meta-commentary or filler.",
    "Write a clear Q&A study guide with 3 detailed questions and thorough, accurate answers (~600-900 words).",
    "Write a concise technical reference note with worked examples and clean code (~600-900 words).",
    "Write a Socratic tutor-student dialogue where a student asks sharp follow-up questions and the tutor explains step-by-step (~600-900 words).",
    "Write a troubleshooting case study: start with symptoms and measurements, rule out hypotheses methodically, and explain the fix (~600-900 words).",
    "Write a comparative explainer contrasting two competing designs or approaches, with a clear summary of when to pick each (~600-900 words).",
]

ANGLES = [
    "focus on first-principles intuition and concrete numerical orders of magnitude",
    "focus on common misconceptions, subtle edge cases, and failure modes",
    "focus on an intermediate-to-advanced practitioner audience",
    "focus on connecting theory directly to practical implementation details",
    "focus on worked step-by-step derivations from start to finish",
]


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


OUT_OF_CREDIT = threading.Event()


def query_teacher(url, model, topic, task, style, angle, seed, max_tokens=1024, timeout=180,
                  api_key=None, disable_thinking=False, extra_body=None):
    prompt = (
        f"Topic: {topic} (variant #{seed}).\n"
        f"Task: {task}.\n"
        f"Angle: {angle}.\n"
        f"Format: {style}\n"
        f"Choose a specific sub-topic within {topic} so this piece stands on its own. "
        f"Be accurate, concrete, and well-structured."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are an expert professor and systems engineer writing high-signal educational training text."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.85,
        "top_p": 0.92,
        "max_tokens": max_tokens,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if extra_body:
        payload.update(extra_body)
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode())
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                return ""  # cut off by max_tokens: drop rather than train on half a piece
            msg = choice["message"]
            text = (msg.get("content") or "").strip()
            text = _THINK_RE.sub("", text).strip()
            return text
        except urllib.error.HTTPError as e:
            if e.code == 402:  # out of credit: no point retrying this or any other doc
                OUT_OF_CREDIT.set()
                raise
            last_err = e
            time.sleep(2 * (attempt + 1))
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL, help="HTTP /v1-compatible /v1/chat/completions endpoint")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="model ID at --url")
    ap.add_argument("--tag", default=None, help="short teacher tag; sets default --out/--jsonl to distill-<tag>.*")
    ap.add_argument("--api-key-env", default=None, help="env var holding Bearer API key (preferred over --api-key)")
    ap.add_argument("--api-key", default=None, help="literal Bearer API key (prefer --api-key-env)")
    ap.add_argument("--disable-thinking", action="store_true",
                    help="send chat_template_kwargs.enable_thinking=false (auto-on for local .71:8087)")
    ap.add_argument("--extra-body", default=None, help="optional JSON object merged into request payload")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--n", type=int, default=500, help="number of synthetic documents to generate")
    ap.add_argument("--workers", type=int, default=2, help="concurrent teacher requests")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test", action="store_true", help="generate 1 sample doc and print it without saving")
    a = ap.parse_args()

    tag = a.tag or "flashnext"
    out_path = a.out or f"{ROOT}/data/v2/distill-{tag}.bin"
    jsonl_path = a.jsonl or f"{ROOT}/data/v2/distill-{tag}.jsonl"

    api_key = a.api_key
    if a.api_key_env:
        api_key = os.environ.get(a.api_key_env)
        if not api_key:
            raise SystemExit(f"ERROR: env var {a.api_key_env} is unset or empty")

    disable_thinking = a.disable_thinking or ("127.0.0.1:8087" in a.url)
    extra_body = json.loads(a.extra_body) if a.extra_body else None

    tok = Tokenizer.from_file(a.tok)
    eot_id = tok.token_to_id("<|endoftext|>")
    assert eot_id == 0

    if a.test:
        topic, task = TOPICS[0]
        txt = query_teacher(a.url, a.model, topic, task, STYLES[0], ANGLES[0], a.seed,
                            a.max_tokens, api_key=api_key, disable_thinking=disable_thinking,
                            extra_body=extra_body)
        ids = tok.encode(txt).ids + [eot_id]
        print(f"TEST OK ({len(ids)} toks, model={a.model}):\n{txt[:600]}\n...")
        return

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(jsonl_path) or ".", exist_ok=True)

    rng = random.Random(a.seed)
    jobs = []
    for i in range(a.n):
        topic, task = TOPICS[i % len(TOPICS)]
        style = STYLES[(i // len(TOPICS)) % len(STYLES)]
        angle = ANGLES[(i // (len(TOPICS) * len(STYLES))) % len(ANGLES)]
        jobs.append((i, topic, task, style, angle, rng.randint(1, 1_000_000)))
    rng.shuffle(jobs)
    if os.path.exists(jsonl_path):  # resume: same --seed and --tag rebuild the same job list
        seen = {json.loads(l)["i"] for l in open(jsonl_path) if l.strip()}
        jobs = [j for j in jobs if j[0] not in seen]
        print(f"resume: {len(seen)} docs already in {jsonl_path}, {len(jobs)} to go", flush=True)

    total_toks = 0
    done = 0
    t0 = time.time()
    with open(out_path, "ab") as fbin, open(jsonl_path, "a") as fj:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {
                ex.submit(query_teacher, a.url, a.model, topic, task, style, angle, s,
                          a.max_tokens, api_key=api_key, disable_thinking=disable_thinking,
                          extra_body=extra_body): (i, topic)
                for (i, topic, task, style, angle, s) in jobs
            }
            try:
                for fut in as_completed(futs):
                    i, topic = futs[fut]
                    try:
                        text = fut.result()
                    except Exception as e:
                        if OUT_OF_CREDIT.is_set():
                            print(f"distill[{tag}]: out of credit (402) after {done} docs, {total_toks/1e3:.1f}k toks; stopping", flush=True)
                            os._exit(0)  # every finished doc is already flushed to .bin and .jsonl
                        print(f"[warn] doc {i} ({topic}) failed: {e}", flush=True)
                        continue
                    if len(text) < 200:
                        continue
                    ids = tok.encode(text).ids + [eot_id]
                    arr = np.asarray(ids, dtype=np.uint16)
                    fbin.write(arr.tobytes())
                    fbin.flush()
                    fj.write(json.dumps({"i": i, "model": a.model, "topic": topic, "toks": len(ids), "text": text}) + "\n")
                    fj.flush()
                    total_toks += len(ids)
                    done += 1
                    if done % 5 == 0 or done == a.n:
                        dt = time.time() - t0
                        print(f"distill[{tag}]: {done}/{a.n} docs, {total_toks/1e3:.1f}k toks ({total_toks/dt:.1f} tok/s)", flush=True)

            except BaseException:
                # a write error (disk full, 12-16) must not leave the pool generating every
                # remaining doc into the void while holding the teacher's slots
                ex.shutdown(wait=False, cancel_futures=True)
                raise


if __name__ == "__main__":
    main()
