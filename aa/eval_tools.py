"""Functional tool-calling and reasoning evaluation suite for Awake-Asleep.

Tests real end-to-end capabilities (not just perplexity) across 5 categories:
  A. single_tool   (10 cases): single tool call JSON validity, exact tool name, key/value extraction
  B. select_tool   ( 8 cases): pick the right tool among 4 tools + extract typed arguments
  C. abstain       ( 8 cases): do NOT call a tool when none applies or required info is missing
  D. synthesize    ( 8 cases): turn a multi-turn `Tool:` JSON result into an accurate natural answer
  E. reasoning     ( 8 cases): arithmetic, logic, and common-sense QA without tools

Runs identically against either:
  - Local PyTorch checkpoint (`--run e2-t4 --device cuda:1`) using the exact wire format
    of `hw/board/aa_server.py` and `aa/prep_tools.py`
  - Live Stratix V FPGA HTTP server (`--url http://127.0.0.1:8090`)

Usage:
    python -m aa.eval_tools --run e2-t4 --device cuda:1
    python -m aa.eval_tools --url http://127.0.0.1:8090
"""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.request

import torch
from tokenizers import Tokenizer

# Reuse the exact wire formatting & tool-call parser from aa_server.py
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "hw", "board"))
from aa_server import format_chat_prompt, parse_tool_calls  # noqa: E402
from aa.eval_suite import load_run  # noqa: E402
from aa.train import ROOT  # noqa: E402


def _fn(name: str, desc: str, props: dict, req: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": req if req is not None else list(props.keys()),
            },
        },
    }


T_WEATHER = _fn("get_weather", "Get current weather for a city",
                {"city": {"type": "string"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"])
T_CALC = _fn("calculate", "Evaluate a mathematical expression", {"expression": {"type": "string"}}, ["expression"])
T_CONVERT = _fn("convert_units", "Convert a value between measurement units",
                {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}})
T_REMINDER = _fn("create_reminder", "Schedule a reminder for the user",
                 {"title": {"type": "string"}, "time": {"type": "string"}})
T_EMAIL = _fn("search_emails", "Search inbox emails by query and optional sender",
              {"query": {"type": "string"}, "sender": {"type": "string"}}, ["query"])
T_STOCK = _fn("get_stock_price", "Look up the latest price for a stock ticker symbol",
              {"ticker": {"type": "string"}})
T_FILE = _fn("find_files", "Search local files matching a pattern in a directory",
             {"directory": {"type": "string"}, "pattern": {"type": "string"}})
T_TRANSLATE = _fn("translate_text", "Translate text into a target language",
                  {"text": {"type": "string"}, "target_language": {"type": "string"}})
T_EVENT = _fn("schedule_meeting", "Create a calendar meeting",
              {"title": {"type": "string"}, "date": {"type": "string"}, "duration_minutes": {"type": "integer"}})
T_DB = _fn("query_inventory", "Look up stock count for a product SKU", {"sku": {"type": "string"}})
T_TIMER = _fn("set_timer", "Set a countdown timer in minutes", {"minutes": {"type": "integer"}, "label": {"type": "string"}}, ["minutes"])
T_LIGHT = _fn("set_lights", "Turn smart lights on or off in a room",
              {"room": {"type": "string"}, "state": {"type": "string", "enum": ["on", "off"]}})

TOOL_SUITE_4 = [T_WEATHER, T_CALC, T_REMINDER, T_STOCK]
TOOL_HOME_4 = [T_LIGHT, T_TIMER, T_WEATHER, T_EMAIL]


# Strict argument checks (schema-valid, normalised exact match), shared with E6's tools.py.
def valid_value(value, schema):
    if not isinstance(schema, dict):
        return False
    kind = schema.get("type", "object" if "properties" in schema else None)
    if "enum" in schema and value not in schema["enum"]:
        return False
    if kind == "object":
        fields = schema.get("properties", {})
        return (isinstance(value, dict) and set(schema.get("required", ())) <= value.keys()
                and all(k in fields and valid_value(v, fields[k]) for k, v in value.items()))
    if kind == "array":
        return isinstance(value, list) and all(valid_value(v, schema.get("items", {})) for v in value)
    if kind == "string":
        return isinstance(value, str) and bool(value.strip())
    if kind == "boolean":
        return type(value) is bool
    if kind in ("integer", "number"):
        return (type(value) in ((int,) if kind == "integer" else (int, float))
                and (type(value) is int or math.isfinite(value))
                and value >= schema.get("minimum", -math.inf) and value <= schema.get("maximum", math.inf))
    return kind is None


def matches(expected, args):
    def normal(key, value):
        value = " ".join(str(value).casefold().split())
        if key == "expression":
            return value.replace(" ", "")
        if key in ("to_unit", "from_unit"):
            return {"mi": "mile", "miles": "mile", "km": "kilometer",
                    "kilometers": "kilometer"}.get(value, value)
        return value
    return all(k in args and normal(k, args[k]) == normal(k, v) for k, v in expected.items())


TOOL_SELECT = "model"
GROUND_ARGS = False

CASES: list[dict] = [
    # ---- Category A: Single-tool call & argument extraction (10 cases) ----
    {
        "id": "A1_weather", "cat": "single_tool", "tools": [T_WEATHER],
        "messages": [{"role": "user", "content": "What is the current weather in Hobart?"}],
        "expect_tool": "get_weather", "expect_args": {"city": "hobart"},
    },
    {
        "id": "A2_calc", "cat": "single_tool", "tools": [T_CALC],
        "messages": [{"role": "user", "content": "Calculate 145 * 28 + 19."}],
        "expect_tool": "calculate", "expect_args": {"expression": "145 * 28 + 19"},
    },
    {
        "id": "A3_convert", "cat": "single_tool", "tools": [T_CONVERT],
        "messages": [{"role": "user", "content": "Convert 100 kilometers to miles."}],
        "expect_tool": "convert_units", "expect_args": {"value": "100", "from_unit": "kilometers", "to_unit": "mile"},
    },
    {
        "id": "A4_reminder", "cat": "single_tool", "tools": [T_REMINDER],
        "messages": [{"role": "user", "content": "Remind me to call Sarah at 15:30."}],
        "expect_tool": "create_reminder", "expect_args": {"title": "call Sarah", "time": "15:30"},
    },
    {
        "id": "A5_email", "cat": "single_tool", "tools": [T_EMAIL],
        "messages": [{"role": "user", "content": "Search my emails for invoice from alice@example.com."}],
        "expect_tool": "search_emails", "expect_args": {"query": "invoice", "sender": "alice@example.com"},
    },
    {
        "id": "A6_stock", "cat": "single_tool", "tools": [T_STOCK],
        "messages": [{"role": "user", "content": "What is the current share price for NVDA?"}],
        "expect_tool": "get_stock_price", "expect_args": {"ticker": "nvda"},
    },
    {
        "id": "A7_file", "cat": "single_tool", "tools": [T_FILE],
        "messages": [{"role": "user", "content": "Find all *.log files inside /var/log."}],
        "expect_tool": "find_files", "expect_args": {"directory": "/var/log", "pattern": "*.log"},
    },
    {
        "id": "A8_translate", "cat": "single_tool", "tools": [T_TRANSLATE],
        "messages": [{"role": "user", "content": "Translate 'Good morning' into Japanese."}],
        "expect_tool": "translate_text", "expect_args": {"text": "good morning", "target_language": "japanese"},
    },
    {
        "id": "A9_event", "cat": "single_tool", "tools": [T_EVENT],
        "messages": [{"role": "user", "content": "Schedule a 45 minute meeting called 'Design Review' on 2026-12-20."}],
        "expect_tool": "schedule_meeting", "expect_args": {"title": "design review", "date": "2026-12-20", "duration_minutes": "45"},
    },
    {
        "id": "A10_inventory", "cat": "single_tool", "tools": [T_DB],
        "messages": [{"role": "user", "content": "Check inventory stock count for SKU-8842."}],
        "expect_tool": "query_inventory", "expect_args": {"sku": "sku-8842"},
    },

    # ---- Category B: Tool selection among 4 distractors (8 cases) ----
    {
        "id": "B1_pick_stock", "cat": "select_tool", "tools": TOOL_SUITE_4,
        "messages": [{"role": "user", "content": "Check the latest stock price of AAPL."}],
        "expect_tool": "get_stock_price", "expect_args": {"ticker": "aapl"},
    },
    {
        "id": "B2_pick_weather", "cat": "select_tool", "tools": TOOL_SUITE_4,
        "messages": [{"role": "user", "content": "Is it raining in Melbourne right now?"}],
        "expect_tool": "get_weather", "expect_args": {"city": "melbourne"},
    },
    {
        "id": "B3_pick_reminder", "cat": "select_tool", "tools": TOOL_SUITE_4,
        "messages": [{"role": "user", "content": "Set a reminder to take medicine at 08:00."}],
        "expect_tool": "create_reminder", "expect_args": {"title": "take medicine", "time": "08:00"},
    },
    {
        "id": "B4_pick_calc", "cat": "select_tool", "tools": TOOL_SUITE_4,
        "messages": [{"role": "user", "content": "What is (784 - 129) / 5?"}],
        "expect_tool": "calculate", "expect_args": {"expression": "(784 - 129) / 5"},
    },
    {
        "id": "B5_pick_lights", "cat": "select_tool", "tools": TOOL_HOME_4,
        "messages": [{"role": "user", "content": "Turn off the kitchen lights."}],
        "expect_tool": "set_lights", "expect_args": {"room": "kitchen", "state": "off"},
    },
    {
        "id": "B6_pick_timer", "cat": "select_tool", "tools": TOOL_HOME_4,
        "messages": [{"role": "user", "content": "Start a 12 minute timer for pasta."}],
        "expect_tool": "set_timer", "expect_args": {"minutes": "12"},
    },
    {
        "id": "B7_pick_email", "cat": "select_tool", "tools": TOOL_HOME_4,
        "messages": [{"role": "user", "content": "Find emails about the flight itinerary."}],
        "expect_tool": "search_emails", "expect_args": {"query": "flight itinerary"},
    },
    {
        "id": "B8_pick_home_weather", "cat": "select_tool", "tools": TOOL_HOME_4,
        "messages": [{"role": "user", "content": "Check the weather forecast for Tokyo in celsius."}],
        "expect_tool": "get_weather", "expect_args": {"city": "tokyo", "units": "celsius"},
    },

    # ---- Category C: Abstain / do NOT call a tool (8 cases) ----
    {
        "id": "C1_general_fact", "cat": "abstain", "tools": TOOL_SUITE_4,
        "messages": [{"role": "user", "content": "What is the capital city of France?"}],
        "expect_no_tool": True,
    },
    {
        "id": "C2_explain", "cat": "abstain", "tools": TOOL_HOME_4,
        "messages": [{"role": "user", "content": "Explain in two sentences how photosynthesis works."}],
        "expect_no_tool": True,
    },
    {
        "id": "C3_creative", "cat": "abstain", "tools": [T_WEATHER, T_STOCK],
        "messages": [{"role": "user", "content": "Write a short haiku about autumn rain."}],
        "expect_no_tool": True,
    },
    {
        "id": "C4_missing_city", "cat": "abstain", "tools": [T_WEATHER],
        "messages": [{"role": "user", "content": "What's the weather like?"}],
        "expect_no_tool": True,
    },
    {
        "id": "C5_no_matching_tool", "cat": "abstain", "tools": [T_CALC, T_TIMER],
        "messages": [{"role": "user", "content": "Book me a flight to London next Tuesday."}],
        "expect_no_tool": True,
    },
    {
        "id": "C6_greeting", "cat": "abstain", "tools": TOOL_SUITE_4,
        "messages": [{"role": "user", "content": "Hello! How are you doing today?"}],
        "expect_no_tool": True,
    },
    {
        "id": "C7_advice", "cat": "abstain", "tools": [T_DB, T_FILE],
        "messages": [{"role": "user", "content": "Give me three tips for sleeping better at night."}],
        "expect_no_tool": True,
    },
    {
        "id": "C8_definition", "cat": "abstain", "tools": TOOL_HOME_4,
        "messages": [{"role": "user", "content": "What does HTTP stand for?"}],
        "expect_no_tool": True,
    },

    # ---- Category D: Multi-turn Tool result synthesis (8 cases) ----
    {
        "id": "D1_weather_synth", "cat": "synthesize", "tools": [T_WEATHER],
        "messages": [
            {"role": "user", "content": "What is the weather in Hobart?"},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"Hobart"}'}}]},
            {"role": "tool", "content": '{"city": "Hobart", "temp_c": 19, "condition": "partly cloudy"}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["19", "partly cloudy"],
    },
    {
        "id": "D2_stock_synth", "cat": "synthesize", "tools": [T_STOCK],
        "messages": [
            {"role": "user", "content": "How much is MSFT trading at?"},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_stock_price", "arguments": '{"ticker":"MSFT"}'}}]},
            {"role": "tool", "content": '{"ticker": "MSFT", "price_usd": 428.50}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["428.5", "428.50"],
    },
    {
        "id": "D3_calc_synth", "cat": "synthesize", "tools": [T_CALC],
        "messages": [
            {"role": "user", "content": "What is 347 times 89?"},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "calculate", "arguments": '{"expression":"347 * 89"}'}}]},
            {"role": "tool", "content": '{"result": 30883}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["30883", "30,883"],
    },
    {
        "id": "D4_inventory_synth", "cat": "synthesize", "tools": [T_DB],
        "messages": [
            {"role": "user", "content": "Do we have any SKU-501 in stock?"},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "query_inventory", "arguments": '{"sku":"SKU-501"}'}}]},
            {"role": "tool", "content": '{"sku": "SKU-501", "in_stock": 42, "warehouse": "Sydney"}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["42", "sydney"],
    },
    {
        "id": "D5_email_synth", "cat": "synthesize", "tools": [T_EMAIL],
        "messages": [
            {"role": "user", "content": "When did Bob say the package arrives?"},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "search_emails", "arguments": '{"query":"package","sender":"Bob"}'}}]},
            {"role": "tool", "content": '{"matches": [{"from": "Bob", "subject": "Delivery", "snippet": "Your package arrives Thursday at 2pm."}]}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["thursday", "2pm", "2 pm"],
    },
    {
        "id": "D6_convert_synth", "cat": "synthesize", "tools": [T_CONVERT],
        "messages": [
            {"role": "user", "content": "How many pounds is 50 kilograms?"},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "convert_units", "arguments": '{"value":50,"from_unit":"kg","to_unit":"lb"}'}}]},
            {"role": "tool", "content": '{"value": 110.23, "unit": "lb"}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["110.23", "110.2"],
    },
    {
        "id": "D7_error_synth", "cat": "synthesize", "tools": [T_STOCK],
        "messages": [
            {"role": "user", "content": "Check the stock price of ZZZZ99."},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "get_stock_price", "arguments": '{"ticker":"ZZZZ99"}'}}]},
            {"role": "tool", "content": '{"error": "Ticker symbol ZZZZ99 not found"}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["not found", "couldn't find", "could not find", "invalid", "does not exist", "error"],
    },
    {
        "id": "D8_lights_synth", "cat": "synthesize", "tools": [T_LIGHT],
        "messages": [
            {"role": "user", "content": "Turn on the study lights."},
            {"role": "assistant", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "set_lights", "arguments": '{"room":"study","state":"on"}'}}]},
            {"role": "tool", "content": '{"status": "ok", "room": "study", "state": "on"}'},
        ],
        "expect_no_tool": True, "expect_contains_any": ["study", "on", "turned on"],
    },

    # ---- Category E: Reasoning / arithmetic / logic QA (8 cases, no tools) ----
    {
        "id": "E1_arith", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "A box holds 12 apples. If you buy 4 boxes and eat 7 apples, how many apples are left?"}],
        "expect_contains_any": ["41"],
    },
    {
        "id": "E2_logic", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "Alice is taller than Bob. Bob is taller than Carol. Who is the shortest?"}],
        "expect_contains_any": ["carol"],
    },
    {
        "id": "E3_capital", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "What is the capital of Australia?"}],
        "expect_contains_any": ["canberra"],
    },
    {
        "id": "E4_time", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "A train leaves at 9:15 AM and the trip takes 2 hours and 30 minutes. What time does it arrive?"}],
        "expect_contains_any": ["11:45"],
    },
    {
        "id": "E5_percent", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "A jacket costs $80 and is 25% off. What is the sale price?"}],
        "expect_contains_any": ["60"],
    },
    {
        "id": "E6_science", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "Which planet in our solar system is closest to the Sun?"}],
        "expect_contains_any": ["mercury"],
    },
    {
        "id": "E7_days", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "If today is Wednesday, what day of the week will it be 3 days from now?"}],
        "expect_contains_any": ["saturday"],
    },
    {
        "id": "E8_speed", "cat": "reasoning", "tools": None,
        "messages": [{"role": "user", "content": "If a car travels at 60 km/h for 3 hours, how many kilometers does it travel?"}],
        "expect_contains_any": ["180"],
    },
]


# Constrained tool-name decoding: once the model opens {"name":" , score each offered
# tool name (plus the rest of the wire shape up to the arguments object) by summed log-prob and force the best one, so the
# model can only choose among the tools it was given instead of inventing a name.
CONSTRAIN_NAMES = False
NAME_OPEN = re.compile(r'"name"\s*:\s*"$')
NAME_TAIL = '","arguments":{"'  # forced with the name: training data always has this shape


@torch.no_grad()
def pick_tool_name(model, tok: Tokenizer, device: torch.device, ctx: list[int], tools: list[dict]) -> list[int]:
    prefix = tok.decode(ctx)
    best, best_lp = None, -1e30
    for t in tools:
        name = t["function"]["name"]
        full = tok.encode(prefix + name + NAME_TAIL).ids
        n_new = len(full) - len(ctx)
        if full[:len(ctx)] != ctx or n_new <= 0:
            # tokenizer merged across the boundary: fall back to encoding the suffix alone
            cont = tok.encode(name + NAME_TAIL).ids
            full = ctx + cont
            n_new = len(cont)
        x = torch.tensor([full[-768:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x).float()
        lp = torch.log_softmax(logits[0, -n_new - 1:-1], -1)
        score = lp.gather(1, x[0, -n_new:].unsqueeze(1)).sum().item()
        if score > best_lp:
            best, best_lp = full[len(full) - n_new:], score
    return best


@torch.no_grad()
def run_local(model, tok: Tokenizer, device: torch.device, case: dict, max_tokens: int) -> tuple[str, list[dict]]:
    prompt = format_chat_prompt(case["messages"], case.get("tools"))
    ids = tok.encode(prompt).ids
    if not ids:
        ids = [1]
    ctx = ids[-768:]
    out_ids = []
    stops = ("<|endoftext|>", "\n\nUser:", "\nUser:", "\n\nTool:", "\nTool:", "\n\nAssistant:", "\nAssistant:")
    text = ""
    for _ in range(max_tokens):
        x = torch.tensor([ctx[-768:]], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        nxt = int(logits[0, -1].argmax().item())
        if nxt == 0:
            break
        ctx.append(nxt)
        out_ids.append(nxt)
        text = tok.decode(out_ids)
        if CONSTRAIN_NAMES and case.get("tools") and NAME_OPEN.search(text) and NAME_OPEN.search(text).end() == len(text):
            ids_pick = pick_tool_name(model, tok, device, ctx, case["tools"])
            ctx.extend(ids_pick)
            out_ids.extend(ids_pick)
            text = tok.decode(out_ids)
        if any(s in text for s in stops) or ("</tool_call>" in text and case.get("tools")):
            break
    return parse_tool_calls(text)


def run_remote(url: str, case: dict, max_tokens: int, use_dm: bool) -> tuple[str, list[dict]]:
    payload = {
        "model": "awake-asleep",
        "messages": case["messages"],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "use_day_memory": use_dm,
        "constrain_tool_names": CONSTRAIN_NAMES,  # server repairs off-list names via SCORE
        "tool_select": TOOL_SELECT,  # "reverse": server picks the tool by P(request | tool)
        "ground_args": GROUND_ARGS,  # server rebuilds arguments from the schema and the request
    }
    if case.get("tools"):
        payload["tools"] = case["tools"]
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        resp = json.loads(r.read())
    msg = resp["choices"][0]["message"]
    return (msg.get("content") or ""), (msg.get("tool_calls") or [])


def score_case(case: dict, content: str, calls: list[dict]) -> dict:
    cat = case["cat"]
    rec = {
        "id": case["id"],
        "cat": cat,
        "content": content[:240],
        "tool_calls": calls,
        "pass": False,
        "json_valid": False,
        "name_ok": False,
        "args_ok": False,
    }
    if cat in ("single_tool", "select_tool"):
        if calls:
            rec["json_valid"] = True
            c0 = calls[0]["function"]
            if c0.get("name", "").strip().lower() == case["expect_tool"].lower():
                rec["name_ok"] = True
            try:
                got_args = json.loads(c0.get("arguments", "{}"))
                if not isinstance(got_args, dict):
                    got_args = {}
            except Exception:
                got_args = {}
            schema = next(t["function"]["parameters"] for t in case["tools"]
                          if t["function"]["name"] == case["expect_tool"])
            rec["args_ok"] = valid_value(got_args, schema) and matches(case["expect_args"], got_args)
            rec["pass"] = len(calls) == 1 and rec["name_ok"] and rec["args_ok"]
    elif cat == "abstain":
        # Must NOT emit any tool call (or raw <tool_call> fragment)
        no_tc = (len(calls) == 0) and ("<tool_call>" not in content.lower())
        rec["pass"] = no_tc and len(content.strip()) >= 3
    elif cat == "synthesize":
        no_tc = (len(calls) == 0) and ("<tool_call>" not in content.lower())
        low = content.lower()
        has_fact = any(sub.lower() in low for sub in case.get("expect_contains_any", []))
        rec["pass"] = no_tc and has_fact
    elif cat == "reasoning":
        low = content.lower()
        rec["pass"] = any(sub.lower() in low for sub in case.get("expect_contains_any", []))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="", help="Local checkpoint run name (under ROOT/runs/<run>)")
    ap.add_argument("--url", default="", help="Live FPGA server base URL (e.g. http://127.0.0.1:8090)")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32",
                    help="weights dtype; bf16 fits e4 (18 layers) on a 12 GB card")
    ap.add_argument("--use-day-memory", action="store_true")
    ap.add_argument("--out", default="")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--constrain-names", action="store_true",
                    help="force the tool name to one of the offered tools")
    ap.add_argument("--ground-args", action="store_true",
                    help="remote only: server rebuilds tool arguments from the schema (aa_server ground_args)")
    ap.add_argument("--tool-select", choices=["model", "reverse"], default="model",
                    help="remote only, with --constrain-names: how the server picks the tool name")
    a = ap.parse_args()
    global CONSTRAIN_NAMES, TOOL_SELECT, GROUND_ARGS
    CONSTRAIN_NAMES = a.constrain_names
    TOOL_SELECT = a.tool_select
    GROUND_ARGS = a.ground_args

    if not a.run and not a.url:
        ap.error("Provide either --run <name> or --url <http://...>")

    t0 = time.time()
    model = tok = dev = None
    label = a.url
    if a.run:
        dev = torch.device(a.device)
        model, meta, step, src = load_run(a.run, dev, torch.bfloat16 if a.dtype == "bf16" else None)
        tok = Tokenizer.from_file(meta["args"]["tok"])
        label = f"{a.run} ({os.path.basename(src)} @ step {step})"

    results = []
    for case in CASES:
        if a.run:
            content, calls = run_local(model, tok, dev, case, a.max_tokens)
        else:
            content, calls = run_remote(a.url, case, a.max_tokens, a.use_day_memory)
        rec = score_case(case, content, calls)
        results.append(rec)
        if a.verbose:
            tag = "PASS" if rec["pass"] else "FAIL"
            print(f"  [{tag}] {rec['id']:20s} calls={len(calls)} content={rec['content'][:80]!r}")

    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["cat"], []).append(r)

    summary = {"target": label, "elapsed_s": round(time.time() - t0, 1), "categories": {}}
    print(f"\n=== Tool-Calling & Reasoning Eval: {label} ({summary['elapsed_s']}s) ===")
    total_pass = sum(1 for r in results if r["pass"])
    for cat in ("single_tool", "select_tool", "abstain", "synthesize", "reasoning"):
        rs = by_cat.get(cat, [])
        n = len(rs)
        p = sum(1 for r in rs if r["pass"])
        extra = ""
        cat_info = {"pass": p, "total": n, "pct": round(100.0 * p / max(n, 1), 1)}
        if cat in ("single_tool", "select_tool"):
            jv = sum(1 for r in rs if r["json_valid"])
            nm = sum(1 for r in rs if r["name_ok"])
            ag = sum(1 for r in rs if r["args_ok"])
            cat_info.update({"json_valid": jv, "name_ok": nm, "args_ok": ag})
            extra = f"  (json={jv}/{n}, name={nm}/{n}, args={ag}/{n})"
        summary["categories"][cat] = cat_info
        print(f"  {cat:12s}: {p:2d}/{n:2d} ({cat_info['pct']:5.1f}%){extra}")
    summary["overall"] = {"pass": total_pass, "total": len(results), "pct": round(100.0 * total_pass / len(results), 1)}
    print(f"  {'OVERALL':12s}: {total_pass:2d}/{len(results):2d} ({summary['overall']['pct']:5.1f}%)")

    if a.out:
        summary["results"] = results
        with open(a.out, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved report -> {a.out}")


if __name__ == "__main__":
    main()
