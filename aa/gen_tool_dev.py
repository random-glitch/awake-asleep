"""Write a tool-calling dev set with an open model (Flash-Next on .71), kept apart from the
42-case eval in eval_tools.py so argument decoding can be tuned without seeing the eval.

Each line: {"tool": <JSON function tool>, "request": str, "args": {...}, "literal": bool}
`literal` says every expected string value appears word for word in the request.

    python -m aa.gen_tool_dev --out ./work/data/tool_dev/flashnext.jsonl --batches 20
"""
import argparse
import json
import random
import re
import urllib.request

from aa.eval_tools import valid_value

EVAL_NAMES = {"get_weather", "calculate", "convert_units", "create_reminder", "search_emails",
              "get_stock_price", "find_files", "translate_text", "schedule_meeting",
              "query_inventory", "set_timer", "set_lights"}

DOMAINS = ["travel booking", "home automation", "music and media", "personal finance", "fitness",
           "cooking and recipes", "software development", "customer support", "shopping",
           "maps and navigation", "education", "healthcare appointments", "news", "sports scores",
           "car and transport", "pets", "gardening", "office documents", "social media", "weather-free utilities"]

PROMPT = """Write {n} test cases for an assistant that calls tools. Domain: {domain}.

Each case is one JSON object on its own line, no other text:
{{"tool": {{"name": "...", "description": "...", "parameters": {{"type": "object", "properties": {{...}}, "required": [...]}}}}, "request": "...", "args": {{...}}}}

Rules:
- Invent a different tool for each case. Use 1 to 4 parameters with types string, integer, number, boolean, or a string with an "enum" list.
- "request" is what a user types: natural, varied, 6 to 30 words. It must contain everything needed for the required parameters.
- "args" is the exact correct call. Include every required parameter, and an optional one only if the request states it.
- For strings, use the user's own wording from the request when they give it. Numbers are JSON numbers, not strings.
- Do not use these tool names: {avoid}."""


def chat(url, prompt, temperature):
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "temperature": temperature,
                       "max_tokens": 3000}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["message"]["content"]


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


def check(case):
    tool, req, args = case.get("tool"), case.get("request"), case.get("args")
    if not (isinstance(tool, dict) and isinstance(req, str) and isinstance(args, dict)):
        return None
    name, params = tool.get("name"), tool.get("parameters")
    if not isinstance(name, str) or name in EVAL_NAMES or not isinstance(params, dict):
        return None
    if not params.get("properties") or not valid_value(args, params):
        return None
    low = req.casefold()
    literal = all(str(v).casefold() in low for v in args.values() if isinstance(v, str))
    return {"tool": {"type": "function", "function": tool}, "request": req, "args": args,
            "literal": literal}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8087/v1/chat/completions")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    seen, kept = set(), 0
    with open(a.out, "a", encoding="utf-8") as f:
        for b in range(a.batches):
            domain = DOMAINS[b % len(DOMAINS)] if b < len(DOMAINS) else rng.choice(DOMAINS)
            try:
                text = chat(a.url, PROMPT.format(n=a.per, domain=domain, avoid=", ".join(sorted(EVAL_NAMES))), 0.8)
            except Exception as e:  # keep going on a single failed batch
                print(f"batch {b} failed: {e}", flush=True)
                continue
            n = 0
            for case in parse(text):
                c = check(case)
                if c and c["request"] not in seen:
                    seen.add(c["request"])
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
                    n += 1
            f.flush()
            kept += n
            print(f"batch {b} {domain}: kept {n}, total {kept}", flush=True)


if __name__ == "__main__":
    main()
