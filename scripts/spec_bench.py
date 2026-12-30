"""Greedy generation bench for speculative decoding on the card chain.

Sends a fixed set of prompts at temperature 0 to an HTTP /v1-style /v1/chat/completions server and
records each reply with the daemon's DONE stats (wall time, spec_runs/spec_draft/spec_acc). Run it
once with the daemon's AA_SPEC off and once on, then compare with --compare: replies must match
exactly, and the speed-up is the ratio of summed wall time.

    python3 scripts/spec_bench.py --url http://127.0.0.1:8090 --out off.json
    python3 scripts/spec_bench.py --url http://127.0.0.1:8090 --out on.json
    python3 scripts/spec_bench.py --compare off.json on.json
"""
import argparse
import json
import time
import urllib.request

NOTE = ("Household notes: The wifi password for the guest network is maple-river-42. The bin day is "
        "Tuesday for general waste and Friday for recycling. The plumber is Dana Whitfield on 0412 555 019. "
        "The car registration renews on 3 March. The spare key is in the blue pot by the back door.")

PROMPTS = [
    # Free text: drafts only come from the model repeating itself.
    ("free", "Write a short paragraph about the history of bread.", 128),
    ("free", "Explain how a bicycle gear works.", 128),
    ("free", "Give me five tips for sleeping better.", 128),
    ("free", "Describe a rainy afternoon in a small town.", 128),
    # Copying from the prompt: where prompt lookup should help.
    ("copy", NOTE + "\n\nWhat is the guest wifi password?", 48),
    ("copy", NOTE + "\n\nWho is the plumber and what is their number?", 48),
    ("copy", NOTE + "\n\nRepeat the household notes above word for word.", 128),
    ("copy", "Turn this list into a numbered list: apples, oranges, bread, milk, eggs, butter, rice, "
             "coffee, tea, sugar.", 96),
    ("copy", "Fix the spelling in this sentence and write it out again: The quick brwon fox jumpd over "
             "the lazzy dog becuase it was bored.", 64),
    ("copy", 'Call the weather tool for Sydney. Tools: get_weather(city: string, units: "metric"|'
             '"imperial"). Reply with a JSON tool call like {"name": "get_weather", "arguments": {...}}.', 64),
    ("copy", "Write the JSON object {\"name\": \"Ada\", \"age\": 36, \"city\": \"Perth\"} again but with "
             "the age changed to 37.", 64),
    ("code", "Write a Python function that returns the sum of a list of numbers, with a docstring and "
             "two example calls.", 128),
]


def run(url, out):
    rows = []
    for cat, prompt, max_tokens in PROMPTS:
        body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                           "max_tokens": max_tokens, "temperature": 0}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                     headers={"content-type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        ms = (time.time() - t0) * 1e3
        f = d.get("fpga", {})
        row = {"cat": cat, "prompt": prompt[:60], "text": d["choices"][0]["message"]["content"],
               "http_ms": round(ms, 1), "wall_ms": f.get("wall_ms"), "n_gen": f.get("n_gen"),
               "spec_runs": f.get("spec_runs", 0), "spec_draft": f.get("spec_draft", 0),
               "spec_acc": f.get("spec_acc", 0)}
        for k in ("spec_toks", "spec_ms", "spec_fix_ms", "plain_toks", "plain_ms"):
            row[k] = f.get(k, 0)
        rows.append(row)
        print(f"{cat:5s} n_gen={row['n_gen']:4d} wall={row['wall_ms']:8.1f} ms  "
              f"spec {row['spec_acc']}/{row['spec_draft']} in {row['spec_runs']} runs  {prompt[:40]!r}")
    tot = sum(r["wall_ms"] for r in rows)
    st, sm = sum(r["spec_toks"] for r in rows), sum(r["spec_ms"] for r in rows)
    pt, pm = sum(r["plain_toks"] for r in rows), sum(r["plain_ms"] for r in rows)
    fx = sum(r["spec_fix_ms"] for r in rows)
    if st:
        print(f"spec: {st} tokens in {sm:.1f} ms ({sm / st:.2f} ms/tok, rollback {fx:.1f} ms)")
    if pt:
        print(f"plain: {pt} tokens in {pm:.1f} ms ({pm / pt:.2f} ms/tok)")
    print(f"total wall {tot:.1f} ms, {sum(r['n_gen'] for r in rows)} tokens")
    if out:
        json.dump(rows, open(out, "w"), indent=1)


def compare(a_path, b_path):
    a, b = json.load(open(a_path)), json.load(open(b_path))
    same = sum(x["text"] == y["text"] for x, y in zip(a, b))
    print(f"identical replies: {same}/{len(a)}")
    for cat in sorted({r["cat"] for r in a}):
        ta = sum(r["wall_ms"] for r in a if r["cat"] == cat)
        tb = sum(r["wall_ms"] for r in b if r["cat"] == cat)
        print(f"{cat:5s} {ta:8.1f} -> {tb:8.1f} ms  x{ta / tb:.2f}")
    ta, tb = sum(r["wall_ms"] for r in a), sum(r["wall_ms"] for r in b)
    print(f"all   {ta:8.1f} -> {tb:8.1f} ms  x{ta / tb:.2f}")
    for x, y in zip(a, b):
        if x["text"] != y["text"]:
            print("DIFF", x["prompt"], "\n  A:", x["text"][:160], "\n  B:", y["text"][:160])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        compare(*a.compare)
    else:
        run(a.url, a.out)
