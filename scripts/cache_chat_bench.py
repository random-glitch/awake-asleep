"""Multi-turn chat latency on the card server, to measure the on-card prompt cache.

Each turn resends the whole conversation, as chat clients do. Prints per-turn wall time and
writes the replies, so a cache-on run can be checked identical to a cache-off run.
    python3 scripts/cache_chat_bench.py --url http://127.0.0.1:8090 --out on.json
"""
import argparse, json, time, urllib.request

SYSTEM = ("You are a careful home assistant for a small household. You keep answers short and "
          "practical. You know the house has solar panels on the north roof, a heat pump for hot "
          "water, a vegetable garden with tomatoes, beans and herbs, two cats called Miso and "
          "Pepper, and a car that is charged overnight on the off-peak tariff from 11pm to 6am. "
          "When you are unsure, say so instead of guessing.")
TURNS = ["When should I charge the car tonight?",
         "What about running the dishwasher?",
         "The tomatoes have yellow leaves at the bottom. What might cause that?",
         "Should I water them in the morning or evening?",
         "Miso keeps scratching the couch. Any ideas?",
         "Can you remind me what our off-peak hours are?",
         "Is the heat pump better to run during the day or at night?",
         "Give me a two-line summary of today's advice."]

def post(url, body):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8090")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--out")
    a = ap.parse_args()
    msgs, rows = [{"role": "system", "content": SYSTEM}], []
    for i, t in enumerate(TURNS):
        msgs.append({"role": "user", "content": t})
        t0 = time.time()
        r = post(a.url, {"messages": msgs, "max_tokens": a.max_tokens, "temperature": 0})
        ms = (time.time() - t0) * 1000
        txt = r["choices"][0]["message"]["content"]
        f = r.get("fpga", {})
        rows.append({"turn": i, "ms": round(ms, 1), "n_prompt": f.get("n_prompt"), "cached": f.get("cached"),
                     "reply": txt})
        print(f"turn {i}: {ms:7.1f} ms  prompt={f.get('n_prompt')} cached={f.get('cached')}")
        msgs.append({"role": "assistant", "content": txt})
    tot = sum(r["ms"] for r in rows)
    print(f"total {tot:.0f} ms, mean {tot/len(rows):.0f} ms/turn")
    if a.out:
        json.dump(rows, open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
