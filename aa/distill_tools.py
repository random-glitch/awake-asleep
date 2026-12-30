"""Generate high-signal multi-step tool-calling & reasoning dialogues using a local or
remote HTTP /v1-compatible teacher (default: Strata Flash-Next 125B on 127.0.0.1:8087),
strictly validated against the canonical Awake-Asleep <tool_call> wire format and packed
directly into uint16 bpe16k-v2 token files.

Usage:
    # Local .71 Flash-Next 125B (free, 99.7% agentic on llm-eval):
    python -m aa.distill_tools --n 1000 --workers 2 --tag local

    # Any HTTP /v1-compatible API later (e.g. OpenRouter DeepSeek V4 Pro):
    export OPENROUTER_API_KEY=...
    python -m aa.distill_tools --url https://openrouter.ai/api/v1/chat/completions \
        --model deepseek/deepseek-v4-pro --api-key-env OPENROUTER_API_KEY --tag deepseek-v4 --n 1000
"""
import argparse
import json
import os
import random
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from tokenizers import Tokenizer

from aa.prep_tools import format_conversation
from aa.train import ROOT

DEFAULT_URL = "http://127.0.0.1:8087/v1/chat/completions"
DEFAULT_MODEL = "flashnext-unc-q5"

TOOL_SUITES = [
    ("homelab_ops", [
        {"name": "host_status", "description": "Check CPU, RAM, disk, and uptime of a LAN host",
         "parameters": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]}},
        {"name": "service_logs", "description": "Fetch recent systemd log lines for a service on a host",
         "parameters": {"type": "object", "properties": {"host": {"type": "string"}, "unit": {"type": "string"}, "lines": {"type": "integer"}}, "required": ["host", "unit"]}},
        {"name": "restart_service", "description": "Restart a systemd service on a host",
         "parameters": {"type": "object", "properties": {"host": {"type": "string"}, "unit": {"type": "string"}}, "required": ["host", "unit"]}},
    ]),
    ("smart_home_iot", [
        {"name": "read_sensor", "description": "Read current temperature, humidity, power, or status of a sensor",
         "parameters": {"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]}},
        {"name": "set_device", "description": "Turn a switch/light/fan on or off or set a target value",
         "parameters": {"type": "object", "properties": {"entity_id": {"type": "string"}, "state": {"type": "string"}, "value": {"type": "number"}}, "required": ["entity_id", "state"]}},
        {"name": "sensor_history", "description": "Get min/max/avg telemetry for an entity over the last N hours",
         "parameters": {"type": "object", "properties": {"entity_id": {"type": "string"}, "hours": {"type": "integer"}}, "required": ["entity_id", "hours"]}},
    ]),
    ("calendar_tasks", [
        {"name": "list_events", "description": "List calendar events in a date range (YYYY-MM-DD)",
         "parameters": {"type": "object", "properties": {"start_date": {"type": "string"}, "end_date": {"type": "string"}}, "required": ["start_date", "end_date"]}},
        {"name": "add_reminder", "description": "Create a dated reminder or deadline",
         "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "due_date": {"type": "string"}, "note": {"type": "string"}}, "required": ["title", "due_date"]}},
        {"name": "search_notes", "description": "Search local knowledge base notes by keywords",
         "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]}},
    ]),
    ("finance_calc", [
        {"name": "get_transactions", "description": "Query recent expenses by category or merchant",
         "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "days": {"type": "integer"}}, "required": ["query"]}},
        {"name": "calculate", "description": "Evaluate an exact arithmetic or unit conversion expression",
         "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
        {"name": "convert_currency", "description": "Convert an amount between two ISO currencies",
         "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from_ccy": {"type": "string"}, "to_ccy": {"type": "string"}}, "required": ["amount", "from_ccy", "to_ccy"]}},
    ]),
    ("research_verify", [
        {"name": "web_search", "description": "Search the web for factual information",
         "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}}, "required": ["query"]}},
        {"name": "fetch_page", "description": "Fetch plain text from a URL",
         "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
        {"name": "lookup_spec", "description": "Look up datasheet specs for an electronic part or IC",
         "parameters": {"type": "object", "properties": {"part_number": {"type": "string"}}, "required": ["part_number"]}},
    ]),
    ("network_diag", [
        {"name": "ping_host", "description": "Ping an IP or hostname and return latency and packet loss",
         "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "count": {"type": "integer"}}, "required": ["target"]}},
        {"name": "check_port", "description": "Check if a TCP port is open on a host",
         "parameters": {"type": "object", "properties": {"host": {"type": "string"}, "port": {"type": "integer"}}, "required": ["host", "port"]}},
        {"name": "dns_lookup", "description": "Resolve DNS records for a domain",
         "parameters": {"type": "object", "properties": {"domain": {"type": "string"}, "record_type": {"type": "string"}}, "required": ["domain"]}},
    ]),
]

SCENARIOS = [
    ("single_call", "The user asks a concrete question requiring exactly 1 tool call, then a crisp, grounded final answer."),
    ("multi_step", "The user asks a question requiring 2-3 sequential tool calls where each step uses information from the previous tool result, ending in a clear reasoned answer."),
    ("error_recovery", "The first tool call returns a realistic error or empty result (e.g. wrong unit name, timeout, or missing record); the assistant diagnoses it, calls a second tool with corrected arguments, and solves the user's request."),
    ("clarify_missing", "The user's request is missing a required parameter or is ambiguous; the assistant does NOT call any tool yet and instead asks one brief, specific clarifying question."),
    ("direct_no_tool", "The user asks a general reasoning/math/conceptual question that needs NO tool call; the assistant answers accurately and concisely without invoking any tool."),
]

_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def generate_one(url, model, suite_name, tools, scen_name, scen_desc, seed,
                 api_key=None, disable_thinking=False, timeout=180):
    tjson = json.dumps(tools, separators=(",", ":"))
    prompt = (
        f"Domain: {suite_name} (variant #{seed})\n"
        f"Scenario type: {scen_name} — {scen_desc}\n"
        f"Available tools:\n{tjson}\n\n"
        f"Generate ONE realistic, concise conversation as a strict JSON array of turn objects.\n"
        f"Each element MUST be one of:\n"
        f'  {{"role": "user", "content": "..."}}\n'
        f'  {{"role": "tool_call", "name": "<valid tool name>", "arguments": {{...}}}}\n'
        f'  {{"role": "tool", "content": "<realistic compact JSON tool output>"}}\n'
        f'  {{"role": "assistant", "content": "<clear, grounded assistant reply>"}}\n'
        f"Rules:\n"
        f"- Output ONLY the raw JSON array, no markdown fences or commentary.\n"
        f"- Every tool_call name and required argument MUST strictly match the provided tool schemas.\n"
        f"- Keep tool outputs realistic and concise (<400 chars) and answers accurate and direct."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You create flawless, realistic tool-calling training conversations in strict JSON."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.8,
        "top_p": 0.92,
        "max_tokens": 1024,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(payload).encode()

    last_err = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                txt = json.loads(resp.read().decode())["choices"][0]["message"]["content"]
            txt = _THINK_RE.sub("", (txt or "")).strip()
            if txt.startswith("```"):
                txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
                txt = re.sub(r"\n?```$", "", txt).strip()
            arr = json.loads(txt)
            if not isinstance(arr, list) or len(arr) < 2:
                return None
            valid_tools = {t["name"]: set(t.get("parameters", {}).get("required", [])) for t in tools}
            turns = []
            for item in arr:
                role = item.get("role")
                if role == "user":
                    turns.append(("user", str(item.get("content", "")).strip()))
                elif role == "assistant":
                    turns.append(("assistant", str(item.get("content", "")).strip()))
                elif role == "tool":
                    c = item.get("content", "")
                    if not isinstance(c, str):
                        c = json.dumps(c, ensure_ascii=False, separators=(",", ":"))
                    turns.append(("tool", c.strip()))
                elif role == "tool_call":
                    name = str(item.get("name", "")).strip()
                    args = item.get("arguments", {})
                    if name not in valid_tools or not isinstance(args, dict):
                        return None
                    if not valid_tools[name].issubset(set(args.keys())):
                        return None
                    call_s = f"<tool_call>{json.dumps({'name': name, 'arguments': args}, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
                    turns.append(("assistant", call_s))
                else:
                    return None
            if turns[0][0] != "user" or turns[-1][0] != "assistant":
                return None
            return format_conversation(tools, turns)
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise last_err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tag", default="local")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jsonl", default=None)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3001)
    ap.add_argument("--test", action="store_true", help="generate 1 validated sample and print it")
    a = ap.parse_args()

    out_path = a.out or f"{ROOT}/data/v2/distill-tools-{a.tag}.bin"
    jsonl_path = a.jsonl or f"{ROOT}/data/v2/distill-tools-{a.tag}.jsonl"
    api_key = os.environ.get(a.api_key_env) if a.api_key_env else a.api_key
    if a.api_key_env and not api_key:
        raise SystemExit(f"ERROR: env var {a.api_key_env} is unset or empty")
    disable_thinking = a.disable_thinking or ("127.0.0.1:8087" in a.url)

    tok = Tokenizer.from_file(a.tok)
    eot_id = tok.token_to_id("<|endoftext|>")
    assert eot_id == 0

    if a.test:
        sname, tools = TOOL_SUITES[0]
        scname, scdesc = SCENARIOS[1]
        doc = generate_one(a.url, a.model, sname, tools, scname, scdesc, a.seed,
                           api_key=api_key, disable_thinking=disable_thinking)
        if not doc:
            raise SystemExit("TEST FAILED: invalid or malformed output")
        ids = tok.encode(doc).ids + [eot_id]
        print(f"TEST OK ({len(ids)} toks, model={a.model}):\n{doc}")
        return

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    rng = random.Random(a.seed)
    jobs = []
    for i in range(a.n):
        sname, tools = TOOL_SUITES[i % len(TOOL_SUITES)]
        scname, scdesc = SCENARIOS[(i // len(TOOL_SUITES)) % len(SCENARIOS)]
        jobs.append((i, sname, tools, scname, scdesc, rng.randint(1, 1_000_000)))
    rng.shuffle(jobs)

    done, rejected, total_toks = 0, 0, 0
    t0 = time.time()
    with open(out_path, "ab") as fbin, open(jsonl_path, "a") as fj:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {
                ex.submit(generate_one, a.url, a.model, sname, tools, scname, scdesc, s,
                          api_key=api_key, disable_thinking=disable_thinking): (i, sname, scname)
                for (i, sname, tools, scname, scdesc, s) in jobs
            }
            for fut in as_completed(futs):
                i, sname, scname = futs[fut]
                try:
                    doc = fut.result()
                except Exception as e:
                    rejected += 1
                    print(f"[warn] tool-doc {i} ({sname}/{scname}) error: {e}", flush=True)
                    continue
                if not doc:
                    rejected += 1
                    continue
                ids = tok.encode(doc).ids + [eot_id]
                fbin.write(np.asarray(ids, dtype=np.uint16).tobytes())
                fbin.flush()
                fj.write(json.dumps({"i": i, "model": a.model, "suite": sname, "scenario": scname,
                                     "toks": len(ids), "text": doc}) + "\n")
                fj.flush()
                done += 1
                total_toks += len(ids)
                if done % 10 == 0 or (done + rejected) == a.n:
                    dt = time.time() - t0
                    print(f"distill_tools[{a.tag}]: {done}/{a.n} valid ({rejected} rej), "
                          f"{total_toks/1e3:.1f}k toks ({total_toks/dt:.1f} tok/s)", flush=True)


if __name__ == "__main__":
    main()
