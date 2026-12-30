"""Generate a larger sleep-recall fact set with the free .71 teacher (Flash-Next).

Each episode is a fictional "day" fact with a verbatim query (the doc cut just before
the answer) and a paraphrased question whose answer is the same span. The 20 built-in
EPISODES from aa.sleep are kept first so old numbers stay comparable.

    python -m aa.gen_episodes --n 100 --out data/sleep_episodes_100.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from aa.sleep import EPISODES

URL = "http://127.0.0.1:8087/v1/chat/completions"
MODEL = "flashnext-unc-q5"

TOPICS = [
    "a fictional server or network device (hostname, IP address, port, path)",
    "a fictional scientist or engineer (name, city, institute, field)",
    "a fictional hardware product spec (model name, a count, a frequency or capacity with unit)",
    "a fictional software library or API (package name, function name, flag, default value)",
    "a fictional company or project (codename, budget, deadline date, lead person)",
    "a fictional ship, aircraft or vehicle (name, home port, cargo count, route)",
    "a fictional chemical, alloy or material (name, melting point or density with unit)",
    "a fictional plant or animal species (latin name, region, season, size)",
    "a fictional transit line, road or building (name, schedule, floor count, address)",
    "a fictional error code, config key or protocol (code, meaning, numeric setting)",
]

SYSTEM = "You invent short, specific, entirely fictional facts for a memory test. Output JSON only."

PROMPT = """Invent {k} distinct fictional facts about {topic}.
Use made-up names that do not exist in the real world. Never write the word "fictional" in a fact.
The question must name the fact's subject (its proper name or code) so it is answerable on its own. Each fact needs:
- "doc": one sentence (15-35 words) stating the fact plainly.
- "answer": a short exact span copied from the doc (1-4 words: a number with unit, a name,
  a code, a city...). It must appear exactly once in the doc and NOT at its start.
- "question": a natural question asking for that answer in DIFFERENT wording from the doc,
  ending with "?" and optionally a short lead-in such as "It is" or "Port". It must not
  contain the answer.
Return a JSON list of {k} objects with keys doc, answer, question. No other text."""


def ask(topic: str, k: int, seed: int) -> list[dict]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": PROMPT.format(k=k, topic=topic)}],
        "temperature": 0.9, "seed": seed, "max_tokens": 2500,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        txt = json.loads(r.read())["choices"][0]["message"]["content"]
    m = re.search(r"\[.*\]", txt, re.DOTALL)
    try:
        return json.loads(m.group(0)) if m else []
    except json.JSONDecodeError:
        return []


CAP_RUN = re.compile(r"\b[A-Z][\w-]*(?:\s+[A-Z0-9][\w-]*)*")
STOP_CAPS = {"The", "A", "An", "In", "On", "At", "Dr", "Dr.", "Set", "Error", "Located"}


def subjects(doc: str) -> set[str]:
    """Proper-name runs ("Zylora X9", "Vantus Port") and coded tokens ("Vex-002")."""
    out = set()
    for m in CAP_RUN.finditer(doc):
        words = [w for w in m.group(0).split() if w not in STOP_CAPS]
        if words:
            out.add(" ".join(words).lower())
    out |= {w.strip(".,;:'\"()").lower() for w in doc.split() if re.search(r"\d|-", w) and re.search(r"[A-Za-z]", w)}
    return out


def to_episode(raw: dict, idx: int) -> dict | None:
    doc, ans, q = (str(raw.get(k, "")).strip() for k in ("doc", "answer", "question"))
    if not (doc and ans and q) or doc.count(ans) != 1 or ans.lower() in q.lower():
        return None
    # The question must name the fact's subject, or it is unanswerable ("What is the name of
    # the lunar docking station?" for a fact about the ship Zylora).
    names = {w.strip(".,;:'\"()").lower() for w in doc.replace(ans, " ").split()[1:]
             if any(c.isdigit() for c in w) or w[:1].isupper() or any(c.isupper() for c in w[1:])}
    names = {n for n in names if len(n) > 2 and n not in {"the", "fictional"}}
    if not names or not any(n in q.lower() for n in names):
        return None
    pos = doc.index(ans)
    prefix = doc[:pos]
    if len(prefix.split()) < 4 or not prefix.endswith(" "):
        return None  # answer at the start, or glued to the previous word
    return {
        "id": f"gen_{idx:03d}",
        "doc": doc,
        "verbatim": [prefix.rstrip(), " " + ans],
        "paraphrase": [q.rstrip(), " " + ans],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="total episodes, including the 20 built-in")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    need = a.n - len(EPISODES)
    jobs = [(TOPICS[i % len(TOPICS)], 6, a.seed * 1000 + i) for i in range(len(TOPICS) * 6)]
    with ThreadPoolExecutor(max_workers=4) as ex:
        batches = list(ex.map(lambda j: ask(*j), jobs))

    # Round-robin across topics so the set stays balanced; dedupe answers and docs.
    seen_ans = {ep["verbatim"][1].strip().lower() for ep in EPISODES}
    seen_doc = set()
    seen_subj = set().union(*(subjects(ep["doc"]) for ep in EPISODES))
    out, idx = [], 0
    queues = [list(b) for b in batches]
    random.Random(a.seed).shuffle(queues)
    while len(out) < need and any(queues):
        for qu in queues:
            if not qu or len(out) >= need:
                continue
            ep = to_episode(qu.pop(0), idx)
            if not ep:
                continue
            key = ep["verbatim"][1].strip().lower()
            subj = subjects(ep["doc"])
            if key in seen_ans or ep["doc"] in seen_doc or subj & seen_subj:
                continue  # one fact per subject: shared names would blur the recall test
            seen_subj |= subj
            seen_ans.add(key)
            seen_doc.add(ep["doc"])
            out.append(ep)
            idx += 1
    if len(out) < need:
        raise SystemExit(f"only {len(out)}/{need} valid episodes; rerun with another --seed")

    base = [{**ep, "verbatim": list(ep["verbatim"]), "paraphrase": list(ep["paraphrase"])} for ep in EPISODES]
    json.dump(base + out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {len(base) + len(out)} episodes -> {a.out}")


if __name__ == "__main__":
    main()
