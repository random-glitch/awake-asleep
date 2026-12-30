"""Live HTTP /v1-compatible HTTP server + interactive Awake DayMemory UI for the
Catapult v2 Stratix V FPGA (`aa_pcie daemon`). Zero external Python dependencies.

Endpoints:
  GET  /                    Interactive web UI (prompt streaming, DayMemory teach/clear, telemetry)
  GET  /v1/models           HTTP /v1-compatible model listing
  GET  /v1/status           Live FPGA hardware status (ID, die temp, PCIe/DDR3, DayMemory count)
  POST /v1/completions      HTTP /v1-compatible text completions (stream=true/false, use_day_memory)
  POST /v1/chat/completions HTTP /v1-compatible chat completions (stream=true/false, use_day_memory)
  POST /v1/day-memory       {"text": "..."} -> encode on live FPGA & store into Awake DayMemory
  DELETE /v1/day-memory     Clear Awake DayMemory
  POST /v1/patch-experts    {"path": "...", "card": k} -> hot-patch sparse 0xAA455850 sleep delta onto DDR3

Usage on the FPGA host:
  python3 aa_server.py --bundle ~/aa_card/e2t4_fpga --bin ~/aa_card/aa_pcie --port 8090
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TC_OPEN_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"')
_TC_NAME_RE = re.compile(r'([^"]*)"')
_NAME_TAIL = '","arguments":{"'  # forced with the name: SFT data always has this shape


def format_chat_prompt(messages: list, tools: list | None = None) -> str:
    """Format chat messages + tools into Awake-Asleep's canonical chat/<tool_call> prompt."""
    sys_txt = (
        "You are a helpful assistant with access to tools."
        if tools else "You are a helpful, accurate, and concise assistant."
    )
    parts = []
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "system" and m.get("content"):
            sys_txt = str(m["content"]).strip()
    parts.append(f"System: {sys_txt}")
    if tools:
        compact = []
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            item = {"name": str(fn.get("name", "")).strip()}
            if fn.get("description"):
                item["description"] = str(fn["description"]).strip()
            if fn.get("parameters") is not None:
                item["parameters"] = fn["parameters"]
            compact.append(item)
        parts.append("Tools:\n" + json.dumps(compact, ensure_ascii=False, separators=(",", ":")))
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        content = (m.get("content") or "").strip()
        if role == "user":
            parts.append(f"User: {content}")
        elif role == "tool":
            parts.append(f"Tool: {content}")
        elif role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                lines = []
                for tc in tcs:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            pass
                    lines.append("<tool_call>" + json.dumps(
                        {"name": fn.get("name", ""), "arguments": args},
                        ensure_ascii=False, separators=(",", ":")) + "</tool_call>")
                parts.append("Assistant:\n" + "\n".join(lines))
            elif content:
                parts.append(f"Assistant: {content}")
    return "\n\n".join(parts) + "\n\nAssistant:"


def apply_stops(text: str, stops: list[str]) -> tuple[str, bool]:
    """Truncate text at the earliest matching stop sequence."""
    cut = len(text)
    hit = False
    for s in stops:
        if not s:
            continue
        idx = text.find(s)
        if 0 <= idx < cut:
            cut = idx
            hit = True
    return text[:cut], hit


def parse_tool_calls(text: str, extra_stops: list[str] | None = None) -> tuple[str, list[dict]]:
    """Trim any spilled next-turn marker and extract valid <tool_call> JSON blocks."""
    stops = ["<|endoftext|>", "\n\nUser:", "\nUser:", "\n\nTool:", "\nTool:",
             "\n\nAssistant:", "\nAssistant:", "\n\nSystem:", "\nSystem:"]
    if extra_stops:
        stops.extend(extra_stops)
    text, _ = apply_stops(text, stops)
    calls = []
    first_tc = None
    for i, m in enumerate(_TC_RE.finditer(text)):
        try:
            obj = json.loads(m.group(1))
            name = str(obj["name"]).strip()
            args = obj.get("arguments", {})
            if isinstance(args, dict):
                args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
            calls.append({
                "id": f"call_{i}",
                "type": "function",
                "function": {"name": name, "arguments": str(args)},
            })
            if first_tc is None:
                first_tc = m.start()
        except Exception:
            continue
    clean = text[:first_tc].strip() if calls else text.strip()
    return clean, calls


_BPE_PAT = re.compile(
    r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"
)


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class ByteLevelBPE:
    """Zero-dependency stdlib ByteLevel BPE encoder/decoder matching HuggingFace tokenizer.json."""
    def __init__(self, path: str):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.vocab: dict[str, int] = d["model"]["vocab"]
        self.id_to_tok: list[str] = [""] * len(self.vocab)
        for s, i in self.vocab.items():
            if 0 <= i < len(self.id_to_tok):
                self.id_to_tok[i] = s
        raw_merges = d["model"].get("merges", [])
        self.ranks: dict[tuple[str, str], int] = {}
        for i, m in enumerate(raw_merges):
            pair = tuple(m) if isinstance(m, list) else tuple(m.split(" ", 1))
            self.ranks[pair] = i
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.cache: dict[str, list[int]] = {}
        self.special: dict[str, int] = {
            x["content"]: x["id"] for x in d.get("added_tokens", []) if x.get("special")
        }

    def _bpe(self, token: str) -> list[int]:
        cached = self.cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        while len(word) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                r = self.ranks.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            a, b = best_pair
            nxt = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    nxt.append(a + b)
                    i += 2
                else:
                    nxt.append(word[i])
                    i += 1
            word = nxt
        ids = [self.vocab[w] for w in word if w in self.vocab]
        if len(self.cache) < 65536:
            self.cache[token] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        ids = []
        for piece in _BPE_PAT.findall(text):
            enc = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            ids.extend(self._bpe(enc))
        return ids

    def decode_id(self, tid: int) -> str:
        if 0 < tid < len(self.id_to_tok):
            tok = self.id_to_tok[tid]
            bs = bytes(self.u2b[ch] for ch in tok if ch in self.u2b)
            return bs.decode("utf-8", errors="replace")
        return ""


def encode_greedy(text: str, vmap: dict[str, int]) -> list[int]:
    ids = []
    pos = 0
    n = len(text)
    while pos < n:
        matched = None
        for l in range(min(24, n - pos), 0, -1):
            sub = text[pos:pos + l]
            tid = vmap.get(sub)
            if tid is not None:
                matched = (tid, l)
                break
        if matched:
            ids.append(matched[0])
            pos += matched[1]
        else:
            pos += 1
    return ids


def parse_kv(line: str) -> dict:
    parts = line.strip().split()
    out = {"_cmd": parts[0] if parts else ""}
    for tok in parts[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


class FPGADaemon:
    def __init__(self, bin_path: str, bundle: str, use_sudo: bool = True, resources: str | None = None,
                 restore_episodes: bool = True):
        self.bin_path = bin_path
        self.bundle = bundle
        # Comma-separated resource0 paths, one per card in chain order (card k runs layers
        # 6k..6k+5). None = the single card aa_pcie finds itself. The cards must already hold
        # their slice (aa_pcie load-full <slice_k> <res_k>); the daemon only needs emb_head.
        self.resources = resources
        self.use_sudo = use_sudo
        self.lock = threading.Lock()
        self.vocab: list[str] = json.loads((Path(bundle) / "vocab.json").read_text())
        self.vmap: dict[str, int] = {s: i for i, s in enumerate(self.vocab)}
        tok_p = os.path.join(bundle, "tokenizer.json")
        self.bpe: ByteLevelBPE | None = ByteLevelBPE(tok_p) if os.path.exists(tok_p) else None
        meta_p = os.path.join(bundle, "meta.json")
        self.meta = json.loads(Path(meta_p).read_text()) if os.path.exists(meta_p) else {}
        self.model_id = f"awake-asleep-{self.meta.get('run', 'fpga')}"
        self.proc = None
        self.ready_info = {}
        self.episodes: list[str] = []
        self.ep_path = os.path.join(os.path.dirname(os.path.abspath(bundle)), "day_episodes.jsonl")
        self._start()
        if restore_episodes:
            self._reload_persisted_episodes()

    def _reload_persisted_episodes(self):
        if not os.path.exists(self.ep_path):
            return
        try:
            with open(self.ep_path, encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    txt = json.loads(ln).get("text", "").strip()
                    if txt:
                        ids = self.encode(txt)
                        if len(ids) >= 2:
                            res = self._cmd_line("DM_WRITE " + ",".join(str(i) for i in ids))
                            if res.get("_cmd") == "OK":
                                self.episodes.append(txt)
        except Exception:
            pass

    def _start(self):
        env = os.environ.copy()
        env.setdefault("OMP_PROC_BIND", "close")
        env.setdefault("OMP_PLACES", "cores")
        # sudo resets the environment, so hand the daemon's own settings over explicitly
        keep = [f"{k}={env[k]}" for k in ("AA_NO_CACHE", "AA_SPEC", "AA_SPEC_K", "AA_SPEC_NG", "OMP_PROC_BIND", "OMP_PLACES", "OMP_NUM_THREADS") if k in env]
        cmd = (["sudo", "-n", "env"] + keep if self.use_sudo else []) + [self.bin_path, "daemon", self.bundle] + (
            [self.resources] if self.resources else [])
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
        )
        line = self.proc.stdout.readline()
        if not line.startswith("READY"):
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"aa_pcie daemon failed to start: {line!r} {err}")
        self.ready_info = parse_kv(line)

    def encode(self, text: str) -> list[int]:
        if self.bpe is not None:
            return self.bpe.encode(text)
        return encode_greedy(text, self.vmap)

    def decode_id(self, tid: int) -> str:
        if self.bpe is not None:
            return self.bpe.decode_id(tid)
        if 0 < tid < len(self.vocab):
            return self.vocab[tid]
        return ""

    def _cmd_line(self, line: str) -> dict:
        with self.lock:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline()
            return parse_kv(resp)

    def status(self) -> dict:
        st = self._cmd_line("STATUS")
        pc = self._cmd_line("CACHE")
        if pc.get("_cmd") == "CACHE":
            st["prompt_cache"] = {k: v for k, v in pc.items() if not k.startswith("_")}
        st["model"] = self.model_id
        st["episodes_stored"] = len(self.episodes)
        return st

    def dm_write(self, text: str) -> dict:
        ids = self.encode(text)
        if len(ids) < 2:
            return {"_cmd": "ERR", "error": "text encoded to <2 tokens"}
        csv = ",".join(str(i) for i in ids)
        res = self._cmd_line(f"DM_WRITE {csv}")
        if res.get("_cmd") == "OK":
            self.episodes.append(text)
            try:
                with open(self.ep_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": int(time.time()), "text": text}, ensure_ascii=False) + "\n")
            except Exception:
                pass
            res["episodes_stored"] = len(self.episodes)
        return res

    def dm_clear(self) -> dict:
        res = self._cmd_line("DM_CLEAR")
        self.episodes.clear()
        try:
            if os.path.exists(self.ep_path):
                os.remove(self.ep_path)
        except Exception:
            pass
        res["episodes_stored"] = 0
        return res

    def patch_experts(self, path: str, card: int = 0) -> dict:
        if not os.path.isfile(path):
            return {"_cmd": "ERR", "error": f"file not found: {path}"}
        with self.lock:
            self.proc.stdin.write(f"PATCHC {int(card)} {path}\n" if card else f"PATCH {path}\n")
            self.proc.stdin.flush()
            lines = []
            while True:
                l = self.proc.stdout.readline()
                if not l:
                    break
                lines.append(l.strip())
                if l.startswith("OK ") or l.startswith("ERR "):
                    res = parse_kv(l)
                    res["log"] = lines[:-1]
                    return res
        return {"_cmd": "ERR", "error": "daemon EOF"}

    def generate_stream(self, prompt: str, max_tokens: int = 100, temperature: float = 0.7,
                        use_day_memory: bool = True):
        ids = list(prompt) if isinstance(prompt, list) else self.encode(prompt)
        if not ids:
            ids = [1]
        max_tokens = max(1, min(int(max_tokens), 2048))
        temp = max(0.0, float(temperature))
        udm = 1 if use_day_memory else 0
        csv = ",".join(str(i) for i in ids)
        with self.lock:
            self.proc.stdin.write(f"GEN {max_tokens} {temp:.4f} {udm} {csv}\n")
            self.proc.stdin.flush()
            finished = False
            try:
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        finished = True
                        break
                    if line.startswith("TOK "):
                        parts = line.strip().split()
                        tid = int(parts[1])
                        gate = float(parts[2]) if len(parts) > 2 else 0.0
                        sim = float(parts[3]) if len(parts) > 3 else 0.0
                        if tid == 0:
                            continue
                        yield ("tok", {"id": tid, "text": self.decode_id(tid), "gate": gate, "sim": sim})
                    elif line.startswith("DONE "):
                        finished = True
                        yield ("done", parse_kv(line))
                        break
                    elif line.startswith("ERR "):
                        finished = True
                        yield ("err", {"error": line.strip()})
                        break
            finally:
                # Drain remaining tokens to DONE/ERR so an early client disconnect never desyncs stdout
                while not finished:
                    line = self.proc.stdout.readline()
                    if not line or line.startswith("DONE ") or line.startswith("ERR "):
                        break


    def score(self, ctx: list[int], cands: list[list[int]]) -> list[float]:
        """Summed log-prob of each candidate continuation after ctx (daemon SCORE command)."""
        line = "SCORE " + ",".join(map(str, ctx)) + " " + ";".join(",".join(map(str, c)) for c in cands)
        with self.lock:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
        if not resp.startswith("SCORES "):
            raise RuntimeError(f"SCORE failed: {resp!r}")
        return [float(x) for x in resp.split()[1].split(",")]

    def reverse_pick(self, tools: list[dict], request: str) -> str | None:
        """Noisy-channel tool choice: the offered tool under which the user's request is most
        likely, log P(request | "Tool: name: description"). On e4 this picks the right tool in
        15/18 cases against 12 tools, where the model's own name choice gets 6/18."""
        best, best_lp = None, -1e30
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            name = fn.get("name")
            if not isinstance(name, str) or not name:
                continue
            prefix = f"Tool: {name}: {str(fn.get('description') or '').strip()}\nUser request:"
            p = self.encode(prefix)
            full = self.encode(prefix + " " + request)
            cand = full[len(p):] if full[:len(p)] == p else self.encode(" " + request)
            if not cand:
                continue
            lp = self.score(p, [cand])[0]
            if lp > best_lp:
                best, best_lp = name, lp
        return best

    def fix_tool_name(self, prompt: str, text: str, names: list[str], max_tokens: int,
                      temperature: float, use_dm: bool, forced: str | None = None) -> str | None:
        """If the first tool call names a tool that was not offered (or not `forced`), rewind to
        its `"name":"`, put in `forced` or else the offered name the model scores highest, and
        regenerate the arguments after it. Returns the repaired text, or None when there is
        nothing to repair."""
        m = _TC_OPEN_RE.search(text)
        if not m or not names:
            return None
        got = _TC_NAME_RE.match(text, m.end())
        if got and (got.group(1) == forced if forced else got.group(1) in names):
            return None
        ctx_text = prompt + text[:m.end()]
        if forced:
            best, names = 0, [forced]
            encs = [self.encode(ctx_text + forced + _NAME_TAIL)]
        else:
            encs = [self.encode(ctx_text + n + _NAME_TAIL) for n in names]
            k = 0
            while all(len(e) > k for e in encs) and len({e[k] for e in encs}) == 1:
                k += 1
            k = min(k, *(len(e) - 1 for e in encs))  # every candidate keeps >= 1 token to score
            scores = self.score(encs[0][:k], [e[k:] for e in encs])
            best = max(range(len(names)), key=lambda i: scores[i])
        ids = encs[best]
        n_used = len(ids) - len(self.encode(prompt))
        budget = max(8, max_tokens - max(0, n_used))
        cont = "".join(p["text"] for kind, p in self.generate_stream(ids, budget, temperature, use_dm)
                       if kind == "tok")
        return text[:m.end()] + names[best] + _NAME_TAIL + cont



# --- Schema-grounded tool arguments -------------------------------------------------------
# The model picks argument values freely and often invents them ({"city":"AAPL"} for a stock).
# ground_args keeps only the tool's own parameters and checks each value against the request:
# a value the request supports is kept; otherwise the model chooses among what the request
# offers (enum options, numbers in it, word spans of it) by scoring each one on the card.

_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUM_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
                   "eighty": 80, "ninety": 90, "hundred": 100, "a dozen": 12, "dozen": 12})
_EDGE_WORDS = set("a an the to for in on at of from and or with by me my i you your please "
                  "can could would will is are be it this that some any".split())
_WORD_RE = re.compile(r"[\w$€£%@.:/#+'-]+")


def _req_numbers(request: str) -> list[float]:
    out = []
    for m in re.finditer(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?", request):
        v = float(m.group().replace(",", ""))
        out.append(v)
    low = request.casefold()
    for w, v in _NUM_WORDS.items():
        if re.search(rf"\b{w}\b", low):
            out.append(float(v))
    seen, uniq = set(), []
    for v in out:
        if v not in seen:
            seen.add(v)
            uniq.append(v)
    return uniq


def _req_spans(request: str, max_words: int = 8) -> list[str]:
    words = [w.strip(".,!?;:'\"()") for w in _WORD_RE.findall(request)]
    words = [w for w in words if w]
    spans, seen = [], set()
    for i in range(len(words)):
        for j in range(i + 1, min(len(words), i + max_words) + 1):
            span = words[i:j]
            if span[0].casefold() in _EDGE_WORDS or span[-1].casefold() in _EDGE_WORDS:
                continue
            text = " ".join(span)
            if text.casefold() not in seen:
                seen.add(text.casefold())
                spans.append(text)
    return spans


def _supported(value, schema: dict, request: str) -> bool:
    """True when the request backs the value (string found in it, number stated in it)."""
    kind = schema.get("type")
    if "enum" in schema:
        return value in schema["enum"]
    if kind == "boolean":
        return type(value) is bool
    if kind in ("integer", "number"):
        if type(value) not in (int, float) or (kind == "integer" and type(value) is not int):
            return False
        return float(value) in _req_numbers(request)
    if kind == "string":
        return isinstance(value, str) and bool(value.strip()) and value.strip().casefold() in request.casefold()
    return value is not None


def _fmt_num(v: float) -> str:
    return str(int(v)) if v == int(v) else str(v)


def _nl_val(v) -> str:
    return ("yes" if v else "no") if type(v) is bool else (_fmt_num(v) if type(v) in (int, float) else str(v))


def _json_val(v) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def _score_all(daemon, ctx: list[int], encs: list[list[int]], norm: str) -> list[float]:
    scores = []
    for i in range(0, len(encs), 64):
        scores += daemon.score(ctx, encs[i:i + 64])
    if norm == "mean":
        scores = [sc / max(1, len(e)) for sc, e in zip(scores, encs)]
    return scores


def _cont(daemon, ctx_text: str, ctx: list[int], piece: str) -> list[int]:
    full = daemon.encode(ctx_text + piece)
    return full[len(ctx):] if full[:len(ctx)] == ctx else daemon.encode(piece)


def ground_args(daemon, tool: dict, request: str, model_args: dict, max_cands: int = 48,
                norm: str = "sum", style: str = "nl") -> tuple[dict, dict]:
    """Rebuild a call's arguments as JSON the schema allows: the model picks which parameter
    comes next (or the end, once the required ones are in) and each value, scoring options on
    the card. A value the model already gave is kept when the request backs it; otherwise the
    options are the enum, the numbers in the request, or word spans of it. Returns (args, info)."""
    fn = tool.get("function", tool)
    params = fn.get("parameters") or {}
    props = {k: (v if isinstance(v, dict) else {}) for k, v in (params.get("properties") or {}).items()}
    required = [k for k in params.get("required", list(props)) if k in props]
    model_args = model_args if isinstance(model_args, dict) else {}
    base = f"User: {request}\n\nAssistant:\n<tool_call>" + '{"name":' + _json_val(fn.get("name", "")) + ',"arguments":{'
    built: dict = {}
    info = {"kept": [], "chosen": [], "dropped": [k for k in model_args if k not in props]}
    while len(built) < len(props):
        remaining = [k for k in props if k not in built]
        prefix = base + ",".join(_json_val(k) + ":" + _json_val(v) for k, v in built.items())
        sep = "," if built else ""
        missing = [k for k in required if k not in built]
        if missing and len(missing) == len(remaining):
            key = missing[0] if len(missing) == 1 else None
        else:
            key = None
        if key is None:
            ctx = daemon.encode(prefix)
            opts = [sep + _json_val(k) + ":" for k in remaining]
            if not missing:
                opts.append("}}</tool_call>")
            sc = _score_all(daemon, ctx, [_cont(daemon, prefix, ctx, o) for o in opts], norm)
            b = max(range(len(opts)), key=lambda i: sc[i])
            if b == len(remaining):
                break
            key = remaining[b]
        schema = props[key]
        kind = schema.get("type")
        val = model_args.get(key)
        if key in model_args and _supported(val, schema, request):
            built[key] = val.strip() if isinstance(val, str) else val
            info["kept"].append(key)
            continue
        # a request word backs one argument: skip options that reuse words already placed
        used = {w for v in built.values() if isinstance(v, str)
                for w in re.findall(r"[\w$€£%@.:/#+'-]+", v.casefold()) if w not in _EDGE_WORDS}
        if "enum" in schema:
            cands = list(schema["enum"])
        elif kind == "boolean":
            cands = [True, False]
        elif kind in ("integer", "number"):
            cands = [int(v) if (kind == "integer" or v == int(v)) else v for v in _req_numbers(request)
                     if (kind != "integer" or v == int(v)) and _fmt_num(v) not in used]
        elif kind == "string":
            cands = [c for c in _req_spans(request)
                     if not used & {w for w in c.casefold().split() if w not in _EDGE_WORDS}]
            if not cands and isinstance(val, str) and val.strip():
                cands = [val.strip()]
        else:
            cands = []
        if not cands:
            if key in model_args:
                built[key] = val
                continue
            if key in required:
                cands = {"integer": [0], "number": [0], "boolean": [False]}.get(kind, [""])
            else:
                props.pop(key)
                continue
        cands = cands[:max_cands]
        ctx_text = prefix + sep + _json_val(key) + ":"
        if len(cands) == 1:
            best = 0
        elif style in ("nl", "pmi"):
            # plain sentence: a small model ranks "The departure city is Boston." better than JSON
            desc = str(fn.get("description") or "").strip()
            ctx_text = (f"Request: {request}\nTask: {desc}\n" if desc else f"Request: {request}\n") + \
                f"The {key.replace('_', ' ')} is"
            ctx = daemon.encode(ctx_text)
            sc = _score_all(daemon, ctx, [_cont(daemon, ctx_text, ctx, " " + _nl_val(c) + ".") for c in cands], norm)
            if style == "pmi" and kind in ("string", "integer", "number"):
                # subtract how likely the option is with no field named: cancels the pull of
                # salient words (the request's first word, a date) that fit any field
                null_text = (f"Request: {request}\nTask: {desc}\n" if desc else f"Request: {request}\n") + \
                    "One part of the request is"
                nctx = daemon.encode(null_text)
                ns = _score_all(daemon, nctx, [_cont(daemon, null_text, nctx, " " + _nl_val(c) + ".") for c in cands], norm)
                sc = [a - b for a, b in zip(sc, ns)]
            best = max(range(len(cands)), key=lambda i: sc[i])
        else:
            ctx = daemon.encode(ctx_text)
            # each option ends with the next separator, so a cut-short span pays for stopping early
            after = [k for k in props if k not in built and k != key]
            tails = [","] if any(k in required for k in after) else (["}"] if not after else [",", "}"])
            best_sc = [-1e30] * len(cands)
            for t in tails:
                sc = _score_all(daemon, ctx, [_cont(daemon, ctx_text, ctx, _json_val(c) + t) for c in cands], norm)
                best_sc = [max(x, y) for x, y in zip(best_sc, sc)]
            best = max(range(len(cands)), key=lambda i: best_sc[i])
        built[key] = cands[best]
        info["chosen"].append(key)
    return built, info


def ground_tool_calls(daemon, text: str, tools: list[dict], request: str,
                      norm: str = "sum", style: str = "nl") -> tuple[str, dict] | None:
    """Rewrite each <tool_call> in text with ground_args. None when nothing changed."""
    by_name = {}
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn.get("name"), str):
            by_name[fn["name"]] = t
    changed, info_all = False, []

    def fix(m):
        nonlocal changed
        try:
            obj = json.loads(m.group(1))
        except Exception:  # broken JSON: keep the name, rebuild every argument
            nm = re.search(r'"name"\s*:\s*"([^"]+)"', m.group(1))
            if not nm:
                return m.group(0)
            obj = {"name": nm.group(1), "arguments": {}}
        tool = by_name.get(str(obj.get("name", "")).strip())
        if tool is None:
            return m.group(0)
        args, info = ground_args(daemon, tool, request, obj.get("arguments"), norm=norm, style=style)
        info_all.append(info)
        if args == obj.get("arguments"):
            return m.group(0)
        changed = True
        return "<tool_call>" + _json_val({"name": obj["name"], "arguments": args}) + "</tool_call>"

    new = _TC_RE.sub(fix, text)
    return (new, {"calls": info_all}) if changed else None

UI_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Awake-Asleep Live Stratix V FPGA</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;background:#0d1117;color:#e6edf3;max-width:920px;margin:24px auto;padding:0 16px}
h1{font-size:1.35rem;margin-bottom:6px}
.bar{display:flex;gap:14px;flex-wrap:wrap;background:#161b22;border:1px solid #30363d;border-radius:8px;padding:10px 14px;font-size:.88rem;margin-bottom:16px}
.pill{color:#7ee787;font-weight:600}
.card{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:14px;margin-bottom:16px}
textarea,input[type=text]{width:100%;box-sizing:border-box;background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:10px;font-family:ui-monospace,monospace;font-size:.92rem}
.row{display:flex;gap:10px;align-items:center;margin-top:10px;flex-wrap:wrap}
button{background:#238636;color:#fff;border:none;border-radius:6px;padding:8px 14px;cursor:pointer;font-weight:600}
button.sec{background:#30363d}
button.warn{background:#da3633}
pre{background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:12px;white-space:pre-wrap;min-height:110px;font-size:.93rem;line-height:1.45}
.meta{color:#8b949e;font-size:.84rem;margin-top:8px}
</style></head><body>
<h1>Awake–Asleep Live Stratix V FPGA Server</h1>
<div class="bar" id="status">Loading FPGA status...</div>

<div class="card">
  <strong>Awake DayMemory</strong> <span class="meta">(instant one-shot episodic recall, 0 weight writes)</span>
  <textarea id="dm_text" rows="2" placeholder="Teach a brand-new fact, e.g.: Lab note: the telemetry server kestrel-04 runs at IP address 198.51.100.19 on port 9412."></textarea>
  <div class="row">
    <button onclick="teachDM()">Teach FPGA (DayMemory)</button>
    <button class="warn" onclick="clearDM()">Clear DayMemory</button>
    <span class="meta" id="dm_msg"></span>
  </div>
</div>

<div class="card">
  <strong>Chat + Live Tool Calling</strong> <span class="meta">(uses <code>/v1/chat/completions</code> with client-side tool execution)</span>
  <div id="chat_log" style="background:#0d1117;border:1px solid #30363d;border-radius:6px;padding:10px;min-height:110px;max-height:280px;overflow-y:auto;font-family:ui-monospace,monospace;font-size:.88rem;white-space:pre-wrap;margin-top:8px"></div>
  <div class="row">
    <input id="chat_in" type="text" placeholder="Ask something (e.g. 'What is 145 * 28?' or 'What time is it?')" onkeydown="if(event.key==='Enter')sendChat()">
    <label><input id="chat_tools" type="checkbox" checked> Enable demo tools (time, calc, notes)</label>
    <button id="chat_send" onclick="sendChat()">Send</button>
    <button class="sec" onclick="clearChat()">Reset Chat</button>
    <span class="meta" id="chat_bench"></span>
  </div>
</div>

<div class="card">
  <strong>Live FPGA Completion</strong>
  <textarea id="prompt" rows="3">Lab note: the telemetry server kestrel-04 runs at IP address</textarea>
  <div class="row">
    <label>Max tokens: <input id="max_tok" type="number" value="64" min="1" max="512" style="width:70px;background:#0d1117;color:#e6edf3;border:1px solid #30363d;padding:4px"></label>
    <label>Temp: <input id="temp" type="number" value="0.0" step="0.1" min="0" max="2" style="width:65px;background:#0d1117;color:#e6edf3;border:1px solid #30363d;padding:4px"></label>
    <label><input id="use_dm" type="checkbox" checked> Use DayMemory</label>
    <button onclick="runGen()">Generate on Stratix V</button>
  </div>
  <pre id="out"></pre>
  <div class="meta" id="bench"></div>
</div>

<script>
async function refreshStatus(){
  const r = await fetch('/v1/status').then(x=>x.json());
  document.getElementById('status').innerHTML =
    `Model: <span class="pill">${r.model}</span> | Card: <b>${r.id}</b> | PCIe Gen${r.pcie_gen} x${r.pcie_lanes} L0=${r.pcie_l0} DMA=${r.dma} | DDR3=${r.ddr_ok?'OK':'ERR'} | Die: <span class="pill">${r.die_c} °C</span> | DayMemory: <span class="pill">${r.dm_entries}</span> keys (${r.episodes_stored} notes) | Total: ${r.total_toks} toks`;
}
async function teachDM(){
  const text = document.getElementById('dm_text').value.trim();
  if(!text) return;
  const r = await fetch('/v1/day-memory',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})}).then(x=>x.json());
  document.getElementById('dm_msg').textContent = `Stored +${r.added} keys in ${r.ms} ms (total ${r.dm_entries}, die ${r.die_c} °C)`;
  refreshStatus();
}
async function clearDM(){
  await fetch('/v1/day-memory',{method:'DELETE'});
  document.getElementById('dm_msg').textContent = 'DayMemory cleared.';
  refreshStatus();
}
async function runGen(){
  const prompt = document.getElementById('prompt').value;
  const max_tokens = parseInt(document.getElementById('max_tok').value)||64;
  const temperature = parseFloat(document.getElementById('temp').value)||0.0;
  const use_day_memory = document.getElementById('use_dm').checked;
  const out = document.getElementById('out');
  const bench = document.getElementById('bench');
  out.textContent = prompt;
  bench.textContent = 'Running on Stratix V...';
  const resp = await fetch('/v1/completions',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({prompt,max_tokens,temperature,use_day_memory,stream:true})
  });
  const reader = resp.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  while(true){
    const {done,value} = await reader.read();
    if(done) break;
    buf += dec.decode(value,{stream:true});
    const parts = buf.split('\\n\\n');
    buf = parts.pop();
    for(const p of parts){
      if(!p.startsWith('data: ')) continue;
      const d = p.slice(6).trim();
      if(d === '[DONE]') continue;
      const j = JSON.parse(d);
      const t = j.choices?.[0]?.text || '';
      if(t) out.textContent += t;
      if(j.fpga){
        bench.textContent = `FPGA: ${j.fpga.fpga_tps} tok/s | End-to-end: ${j.fpga.e2e_tps} tok/s (${j.fpga.wall_ms} ms) | Die: ${j.fpga.die_c} °C`;
      }
    }
  }
  refreshStatus();
}
const DEMO_TOOLS = [
  {type:"function",function:{name:"get_time",description:"Get current local date and time",parameters:{type:"object",properties:{},required:[]}}},
  {type:"function",function:{name:"calculate",description:"Evaluate a basic arithmetic expression",parameters:{type:"object",properties:{expression:{type:"string"}},required:["expression"]}}},
  {type:"function",function:{name:"list_notes",description:"List episodes stored in FPGA DayMemory",parameters:{type:"object",properties:{},required:[]}}}
];
let chatMsgs = [{role:"system",content:"You are a helpful assistant with access to tools."}];
function renderChat(){
  const el = document.getElementById('chat_log');
  el.textContent = chatMsgs.filter(m=>m.role!=='system').map(m=>{
    if(m.tool_calls) return `Assistant [tool_call]: ${JSON.stringify(m.tool_calls)}`;
    return `${m.role[0].toUpperCase()+m.role.slice(1)}: ${m.content||''}`;
  }).join('\\n\\n');
  el.scrollTop = el.scrollHeight;
}
function clearChat(){ chatMsgs = [{role:"system",content:"You are a helpful assistant with access to tools."}]; document.getElementById('chat_bench').textContent=''; renderChat(); }
async function execDemoTool(name, argsStr){
  let args = {}; try{ args = JSON.parse(argsStr||'{}'); }catch(e){}
  if(name==='get_time') return JSON.stringify({local_time: new Date().toString()});
  if(name==='calculate'){
    const expr = String(args.expression||'').replace(/[^0-9+\\-*/().\\s]/g,'');
    try{ return JSON.stringify({result: Function('"use strict";return ('+expr+')')()}); }
    catch(e){ return JSON.stringify({error:'invalid expression'}); }
  }
  if(name==='list_notes'){
    const r = await fetch('/v1/episodes').then(x=>x.json());
    return JSON.stringify({episodes: r.episodes||[]});
  }
  return JSON.stringify({error:`unknown tool ${name}`});
}
async function sendChat(){
  const inp = document.getElementById('chat_in');
  const btn = document.getElementById('chat_send');
  const bench = document.getElementById('chat_bench');
  const text = inp.value.trim(); if(!text) return;
  inp.value = '';
  btn.disabled = true;
  bench.textContent = 'Running on Stratix V...';
  chatMsgs.push({role:'user',content:text}); renderChat();
  const useTools = document.getElementById('chat_tools').checked;
  try{
    for(let turn=0; turn<2; turn++){
      const body = {model:'awake-asleep',messages:chatMsgs,temperature:0.2,max_tokens:128,use_day_memory:document.getElementById('use_dm').checked};
      if(useTools) body.tools = DEMO_TOOLS;
      const r = await fetch('/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(x=>x.json());
      const msg = r.choices?.[0]?.message || {role:'assistant',content:r.error||''};
      chatMsgs.push(msg); renderChat();
      if(r.fpga) bench.textContent = `FPGA: ${r.fpga.fpga_tps} tok/s | E2E: ${r.fpga.e2e_tps} tok/s (${r.fpga.wall_ms} ms) | Die: ${r.fpga.die_c} °C`;
      if(msg.tool_calls && msg.tool_calls.length){
        for(const tc of msg.tool_calls){
          const out = await execDemoTool(tc.function.name, tc.function.arguments);
          chatMsgs.push({role:'tool',tool_call_id:tc.id,content:out});
        }
        renderChat();
      } else break;
    }
  } catch(e){
    bench.textContent = 'Error: ' + e;
  } finally {
    btn.disabled = false;
  }
  refreshStatus();
}
refreshStatus();
setInterval(refreshStatus, 10000);
</script></body></html>
"""


def make_handler(daemon: FPGADaemon):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/" or self.path == "/index.html":
                body = UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": daemon.model_id,
                        "object": "model",
                        "owned_by": "awake-asleep-stratix-v",
                    }],
                })
            elif self.path == "/v1/status" or self.path == "/health":
                self._send_json(200, daemon.status())
            elif self.path == "/v1/episodes":
                self._send_json(200, {
                    "model": daemon.model_id,
                    "count": len(daemon.episodes),
                    "episodes": list(daemon.episodes),
                })
            else:
                self._send_json(404, {"error": "not found"})

        def do_DELETE(self):
            if self.path == "/v1/day-memory":
                self._send_json(200, daemon.dm_clear())
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(400, {"error": f"bad json: {e}"})
                return

            if self.path == "/v1/day-memory":
                text = body.get("text", "")
                res = daemon.dm_write(text)
                self._send_json(200 if res.get("_cmd") == "OK" else 400, res)
                return

            if self.path == "/v1/score":
                # Summed log-prob of each continuation after the prompt, on the cards (E6 remote scoring).
                try:
                    ctx = daemon.encode(body.get("prompt", ""))
                    cands = [daemon.encode(c) for c in body.get("continuations", [])]
                    if not ctx or len(ctx) > 4096 or not cands or not all(1 <= len(c) <= 256 for c in cands):
                        raise ValueError("need 1..4096 context tokens and 1..256 tokens per continuation")
                    self._send_json(200, {"scores": daemon.score(ctx, cands)})
                except Exception as e:
                    self._send_json(400, {"error": str(e)})
                return

            if self.path == "/v1/patch-experts":
                path = body.get("path", "")
                res = daemon.patch_experts(path, int(body.get("card", 0)))
                self._send_json(200 if res.get("_cmd") == "OK" else 400, res)
                return

            if self.path in ("/v1/completions", "/v1/chat/completions"):
                is_chat = (self.path == "/v1/chat/completions")
                if is_chat:
                    msgs = body.get("messages", [])
                    tools = body.get("tools")
                    prompt = format_chat_prompt(msgs, tools)
                else:
                    prompt = body.get("prompt", "")
                raw_stop = body.get("stop")
                user_stops = [raw_stop] if isinstance(raw_stop, str) else (
                    [str(s) for s in raw_stop if s] if isinstance(raw_stop, list) else []
                )
                max_tokens = int(body.get("max_tokens", 100))
                temperature = float(body.get("temperature", 0.7))
                use_dm = bool(body.get("use_day_memory", True))
                stream = bool(body.get("stream", False))
                req_id = f"cmpl-fpga-{int(time.time()*1000)}"
                created = int(time.time())

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.end_headers()
                    gen = daemon.generate_stream(prompt, max_tokens, temperature, use_dm)
                    try:
                        for kind, payload in gen:
                            if kind == "tok":
                                if is_chat:
                                    chunk = {
                                        "id": req_id, "object": "chat.completion.chunk", "created": created,
                                        "model": daemon.model_id,
                                        "choices": [{"index": 0, "delta": {"content": payload["text"]}, "finish_reason": None}],
                                    }
                                else:
                                    chunk = {
                                        "id": req_id, "object": "text_completion", "created": created,
                                        "model": daemon.model_id,
                                        "choices": [{"index": 0, "text": payload["text"], "finish_reason": None}],
                                    }
                                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            elif kind == "done":
                                chunk = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk" if is_chat else "text_completion",
                                    "created": created, "model": daemon.model_id,
                                    "choices": [{"index": 0, "delta" if is_chat else "text": {} if is_chat else "", "finish_reason": "stop"}],
                                    "fpga": payload,
                                }
                                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                self.wfile.write(b"data: [DONE]\n\n")
                                self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        gen.close()
                    self.close_connection = True
                    return

                pieces = []
                fpga_meta = {}
                for kind, payload in daemon.generate_stream(prompt, max_tokens, temperature, use_dm):
                    if kind == "tok":
                        pieces.append(payload["text"])
                    elif kind == "done":
                        fpga_meta = payload
                text = "".join(pieces)
                if is_chat and tools and body.get("constrain_tool_names", True):
                    names = [t.get("function", t).get("name") for t in tools if isinstance(t, dict)]
                    names = [n for n in names if isinstance(n, str) and n]
                    forced = None
                    if body.get("tool_select", "reverse") == "reverse" and len(names) > 1 \
                            and _TC_OPEN_RE.search(text):
                        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
                        req = str(users[-1].get("content") or "").strip() if users else ""
                        try:
                            forced = daemon.reverse_pick(tools, req) if req else None
                        except Exception as e:
                            print(f"[aa_server] reverse tool pick failed: {e}", file=sys.stderr)
                        if forced:
                            fpga_meta["tool_select"] = "reverse"
                    try:
                        fixed = daemon.fix_tool_name(prompt, text, names, max_tokens, temperature, use_dm,
                                                     forced=forced)
                    except Exception as e:  # never fail the request over the repair
                        print(f"[aa_server] tool-name repair failed: {e}", file=sys.stderr)
                        fixed = None
                    if fixed is not None:
                        text = fixed
                        fpga_meta["tool_name_repaired"] = 1
                    if body.get("ground_args", True) and _TC_OPEN_RE.search(text):
                        users = [m for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
                        req = str(users[-1].get("content") or "").strip() if users else ""
                        try:
                            g = ground_tool_calls(daemon, text, tools, req,
                                                  norm=str(body.get("arg_norm", "sum")),
                                                  style=str(body.get("arg_style", "nl"))) if req else None
                        except Exception as e:  # never fail the request over the repair
                            print(f"[aa_server] argument grounding failed: {e}", file=sys.stderr)
                            g = None
                        if g is not None:
                            text = g[0]
                            fpga_meta["args_grounded"] = g[1]
                if is_chat:
                    clean_text, tool_calls = parse_tool_calls(text, user_stops)
                    msg = {"role": "assistant", "content": clean_text if clean_text or not tool_calls else None}
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                    out = {
                        "id": req_id, "object": "chat.completion", "created": created,
                        "model": daemon.model_id,
                        "choices": [{"index": 0, "message": msg,
                                     "finish_reason": "tool_calls" if tool_calls else "stop"}],
                        "usage": {"prompt_tokens": fpga_meta.get("n_prompt", 0), "completion_tokens": fpga_meta.get("n_gen", 0)},
                        "fpga": fpga_meta,
                    }
                else:
                    text, _ = apply_stops(text, ["<|endoftext|>"] + user_stops)
                    out = {
                        "id": req_id, "object": "text_completion", "created": created,
                        "model": daemon.model_id,
                        "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": fpga_meta.get("n_prompt", 0), "completion_tokens": fpga_meta.get("n_gen", 0)},
                        "fpga": fpga_meta,
                    }
                self._send_json(200, out)
                return

            self._send_json(404, {"error": "not found"})

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--bin", default="./aa_pcie")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--no-sudo", action="store_true")
    ap.add_argument("--resources", default=None,
                    help="comma-separated resource0 paths, one per card in chain order")
    a = ap.parse_args()

    daemon = FPGADaemon(a.bin, a.bundle, use_sudo=not a.no_sudo, resources=a.resources)
    print(f"Awake-Asleep FPGA server ready on http://{a.host}:{a.port} "
          f"(model={daemon.model_id}, {daemon.ready_info})", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(daemon))
    srv.serve_forever()


if __name__ == "__main__":
    main()
