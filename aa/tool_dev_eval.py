"""Score tool-call arguments on the open-model dev set (aa.gen_tool_dev) through a live
server, so server-side decoding changes can be tuned without the 42-case eval.

    python -m aa.tool_dev_eval --url http://127.0.0.1:8090 --data dev.jsonl --set ground_args=1
"""
import argparse
import json
import random
import time
import urllib.request

from aa.eval_tools import matches, valid_value


def call(url, body):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--data", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--distractors", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="extra body field, key=json")
    ap.add_argument("--out")
    a = ap.parse_args()
    cases = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    if a.limit:
        cases = cases[:a.limit]
    extra = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            extra[k] = json.loads(v)
        except json.JSONDecodeError:
            extra[k] = v
    rng = random.Random(a.seed)
    tot = {"n": 0, "name": 0, "valid": 0, "pass": 0, "lit_n": 0, "lit_pass": 0, "keys": 0, "keys_ok": 0}
    rows, t0 = [], time.time()
    for i, c in enumerate(cases):
        others = [x["tool"] for j, x in enumerate(cases) if j != i
                  and x["tool"]["function"]["name"] != c["tool"]["function"]["name"]]
        tools = rng.sample(others, min(a.distractors, len(others))) + [c["tool"]]
        rng.shuffle(tools)
        body = {"messages": [{"role": "user", "content": c["request"]}], "tools": tools,
                "temperature": 0, "max_tokens": 160, "constrain_tool_names": True}
        body.update(extra)
        try:
            out = call(a.url, body)
            msg = out["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
        except Exception as e:
            out, calls = {"error": str(e)}, []
        name = calls[0]["function"]["name"] if calls else None
        try:
            args = json.loads(calls[0]["function"]["arguments"]) if calls else None
        except Exception:
            args = None
        params = c["tool"]["function"]["parameters"]
        ok_name = name == c["tool"]["function"]["name"]
        ok_valid = ok_name and args is not None and valid_value(args, params)
        ok = ok_valid and len(calls) == 1 and matches(c["args"], args) and set(args) == set(c["args"])
        tot["keys"] += len(c["args"])
        if ok_name and isinstance(args, dict):
            tot["keys_ok"] += sum(matches({k: v}, args) for k, v in c["args"].items())
        tot["n"] += 1
        tot["name"] += ok_name
        tot["valid"] += ok_valid
        tot["pass"] += ok
        tot["lit_n"] += c["literal"]
        tot["lit_pass"] += ok and c["literal"]
        rows.append({"i": i, "request": c["request"], "want": c["args"], "name": name, "args": args,
                     "pass": ok, "literal": c["literal"], "fpga": out.get("fpga", {}) if isinstance(out, dict) else {}})
    tot["s_per_case"] = round((time.time() - t0) / max(1, tot["n"]), 2)
    print(json.dumps({"set": extra, **tot}))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"summary": tot, "set": extra, "rows": rows}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
