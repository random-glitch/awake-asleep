"""Awake-Asleep prototype: fast episodic Day Memory ("Awake") + nightly GPU sparse
int4 PKM expert consolidation ("Asleep") + incremental FPGA DDR3 delta export.

Runs on an idle GPU (e.g. --device cuda:1) against a trained checkpoint (default e2-t4):
  1. Base:   measure novel-fact NLL/recall + general val & val-code loss (frozen model).
  2. Awake:  write day episodes into associative DayMemory (frozen weights, 0 FPGA writes),
             measure immediate one-shot recall + interference on val/val-code + lookup latency.
  3. Asleep: freeze the entire ternary core (M20K untouched), consolidate the day episodes
             into ONLY the sparse PKM int4 experts (DDR3) with corpus rehearsal, clear
             DayMemory, and measure consolidated recall, forgetting (Δval), intref/FPGA parity,
             and exact incremental DDR3 slot delta (exporting sleep_delta.bin for aa_pcie).

Usage:
    python -m aa.sleep --run e2-t4 --device cuda:1 \
        --delta-out ./work/scratch/sleep_delta.bin
"""
import argparse
import json
import math
import os
import re
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

import aa.intref as I
import aa.statebits as SB_MOD
from aa.model import AwakeAsleep, Config
from aa.train import ROOT, evaluate

# 20 synthetic, completely unseen "day" episodes (fictional hosts, people, specs, APIs).
# Each has a day document, a verbatim completion query, and a paraphrased recall query.
EPISODES = [
    {
        "id": "host_kestrel",
        "doc": "Lab note: the telemetry server kestrel-04 runs at IP address 198.51.100.19 on port 9412 and stores sensor logs in /srv/kestrel.",
        "verbatim": ("Lab note: the telemetry server kestrel-04 runs at IP address", " 198.51.100.19"),
        "paraphrase": ("What IP address does the telemetry server kestrel-04 use? It runs at", " 198.51.100.19"),
    },
    {
        "id": "port_kestrel",
        "doc": "Service registry: the kestrel-04 telemetry collector listens on TCP port 9412 using protocol version v3.",
        "verbatim": ("Service registry: the kestrel-04 telemetry collector listens on TCP port", " 9412"),
        "paraphrase": ("Which TCP port is assigned to the kestrel-04 telemetry collector? Port", " 9412"),
    },
    {
        "id": "chip_zephyr",
        "doc": "Hardware datasheet: the Zephyr-9 accelerator contains 148 processing tiles and runs at a nominal clock of 625 MHz.",
        "verbatim": ("Hardware datasheet: the Zephyr-9 accelerator contains", " 148"),
        "paraphrase": ("How many processing tiles are on the Zephyr-9 accelerator? It has", " 148"),
    },
    {
        "id": "clk_zephyr",
        "doc": "Clock specification: the Zephyr-9 accelerator achieves peak efficiency at 625 MHz with a 0.85 V core rail.",
        "verbatim": ("Clock specification: the Zephyr-9 accelerator achieves peak efficiency at", " 625 MHz"),
        "paraphrase": ("What is the peak efficiency clock frequency of the Zephyr-9 accelerator?", " 625 MHz"),
    },
    {
        "id": "person_maren",
        "doc": "Team directory: Dr. Maren Halvorsen leads the cryo-optics group in Trondheim and authored the Borealis calibration manual.",
        "verbatim": ("Team directory: Dr. Maren Halvorsen leads the cryo-optics group in", " Trondheim"),
        "paraphrase": ("Which city is Dr. Maren Halvorsen's cryo-optics group based in?", " Trondheim"),
    },
    {
        "id": "manual_maren",
        "doc": "Documentation index: the Borealis calibration manual was written by Dr. Maren Halvorsen in March 2029.",
        "verbatim": ("Documentation index: the Borealis calibration manual was written by Dr.", " Maren Halvorsen"),
        "paraphrase": ("Who is the author of the Borealis calibration manual? Dr.", " Maren Halvorsen"),
    },
    {
        "id": "api_quokka",
        "doc": "SDK reference: call quokka.flush_ring(timeout_ms=250) to drain pending DMA descriptors before closing the handle.",
        "verbatim": ("SDK reference: call quokka.flush_ring(timeout_ms=", "250"),
        "paraphrase": ("In the quokka SDK, what function drains pending DMA descriptors? Call quokka.", "flush_ring"),
    },
    {
        "id": "err_4089",
        "doc": "Error catalog: status code ERR_4089 indicates an ECC double-bit scrub fault on bank 7 of the secondary DIMM.",
        "verbatim": ("Error catalog: status code ERR_4089 indicates an ECC double-bit scrub fault on bank", " 7"),
        "paraphrase": ("Which memory bank triggers status code ERR_4089? Bank", " 7"),
    },
    {
        "id": "ship_albatross",
        "doc": "Maritime log: research vessel MV Albatross-7 departed Hobart on Tuesday carrying 18 autonomous benthic gliders.",
        "verbatim": ("Maritime log: research vessel MV Albatross-7 departed Hobart on Tuesday carrying", " 18"),
        "paraphrase": ("How many autonomous benthic gliders did MV Albatross-7 carry from Hobart?", " 18"),
    },
    {
        "id": "alloy_corvex",
        "doc": "Materials note: Corvex-42 is a titanium-niobium alloy with a melting point of 1840 Kelvin and density 5.12 g/cm3.",
        "verbatim": ("Materials note: Corvex-42 is a titanium-niobium alloy with a melting point of", " 1840 Kelvin"),
        "paraphrase": ("What is the melting point of the Corvex-42 alloy?", " 1840 Kelvin"),
    },
    {
        "id": "sensor_barium",
        "doc": "Calibration sheet: probe SN-7741 uses a sampling rate of 48 kHz and has a zero-point offset of -14.5 millivolts.",
        "verbatim": ("Calibration sheet: probe SN-7741 uses a sampling rate of", " 48 kHz"),
        "paraphrase": ("At what sampling rate does probe SN-7741 operate?", " 48 kHz"),
    },
    {
        "id": "code_verdigris",
        "doc": "Project codename: Operation Verdigris is the internal name for migrating the billing queue from RabbitMQ to NATS JetStream.",
        "verbatim": ("Project codename: Operation Verdigris is the internal name for migrating the billing queue from RabbitMQ to", " NATS JetStream"),
        "paraphrase": ("What messaging system is Operation Verdigris migrating the billing queue to?", " NATS JetStream"),
    },
    {
        "id": "route_cobalt",
        "doc": "Transit bulletin: express rail line Cobalt-3 runs every 14 minutes between Northgate Station and Harbour Quay.",
        "verbatim": ("Transit bulletin: express rail line Cobalt-3 runs every", " 14 minutes"),
        "paraphrase": ("How frequently does express rail line Cobalt-3 run?", " 14 minutes"),
    },
    {
        "id": "plant_silva",
        "doc": "Botanical record: Silva montana blooms only in October at elevations above 2150 meters in the southern ranges.",
        "verbatim": ("Botanical record: Silva montana blooms only in", " October"),
        "paraphrase": ("In which month does Silva montana bloom?", " October"),
    },
    {
        "id": "rack_b4",
        "doc": "Datacenter inventory: UPS unit Orion-B4 supplies rack row Delta with 42 minutes of runtime at 6.8 kW load.",
        "verbatim": ("Datacenter inventory: UPS unit Orion-B4 supplies rack row Delta with", " 42 minutes"),
        "paraphrase": ("How much battery runtime does UPS unit Orion-B4 provide to rack row Delta?", " 42 minutes"),
    },
    {
        "id": "flag_turbo",
        "doc": "Compiler flag: passing --opt-vector-lane=32 enables wide SIMD epilogue fusion in the Talos C compiler.",
        "verbatim": ("Compiler flag: passing --opt-vector-lane=", "32"),
        "paraphrase": ("In the Talos C compiler, what value for --opt-vector-lane enables wide SIMD epilogue fusion?", " 32"),
    },
    {
        "id": "budget_q3",
        "doc": "Finance memo: the Q3 prototyping budget for the acoustic array is capped at 17500 Australian dollars.",
        "verbatim": ("Finance memo: the Q3 prototyping budget for the acoustic array is capped at", " 17500"),
        "paraphrase": ("What is the cap on the Q3 prototyping budget for the acoustic array?", " 17500"),
    },
    {
        "id": "sat_lyra",
        "doc": "Orbital bulletin: microsatellite Lyra-11 transmits its S-band beacon at 2245.5 MHz every 90 seconds.",
        "verbatim": ("Orbital bulletin: microsatellite Lyra-11 transmits its S-band beacon at", " 2245.5 MHz"),
        "paraphrase": ("What S-band frequency does microsatellite Lyra-11 transmit its beacon on?", " 2245.5 MHz"),
    },
    {
        "id": "db_wal",
        "doc": "Database config: the Meridian ledger sets wal_segment_mb=64 and checkpoint_interval_sec=300 on primary nodes.",
        "verbatim": ("Database config: the Meridian ledger sets wal_segment_mb=", "64"),
        "paraphrase": ("What value does the Meridian ledger use for wal_segment_mb?", " 64"),
    },
    {
        "id": "chem_solv",
        "doc": "Lab safety: cleaning solvent SolvX-9 must be stored below 18 degrees Celsius in cabinet C-12.",
        "verbatim": ("Lab safety: cleaning solvent SolvX-9 must be stored below", " 18 degrees Celsius"),
        "paraphrase": ("Below what temperature must cleaning solvent SolvX-9 be stored?", " 18 degrees Celsius"),
    },
]


def forward_with_hidden(model: AwakeAsleep, idx: torch.Tensor):
    """Run model and return (logits [B,T,V], norm_hidden [B,T,D])."""
    x = model.emb(idx)
    for b in model.blocks:
        x = b(x, idx)
    h = model.norm(x)
    logits = F.linear(h, model.emb.weight.to(h.dtype)).float()
    return logits, h.float()


class DayMemory:
    """Fast associative episodic memory ("Awake" mode) layered over a frozen AwakeAsleep model.

    Stores L2-normalized pre-lm_head hidden states h_t paired with target next tokens y_t.
    At inference time, retrieves top-k cosine neighbors and gates interpolation smoothly by
    max cosine similarity so irrelevant queries see near-zero perturbation.
    """

    def __init__(self, d: int, device: torch.device, k: int = 16, temp: float = 0.04,
                 tau: float = 0.90, sharp: float = 0.02, lam_max: float = 0.92):
        self.d = d
        self.device = device
        self.k = k
        self.temp = temp
        self.tau = tau
        self.sharp = sharp
        self.lam_max = lam_max
        self.keys = torch.empty((0, d), device=device, dtype=torch.float32)
        self.vals = torch.empty((0,), device=device, dtype=torch.long)

    def clear(self):
        self.keys = torch.empty((0, self.d), device=self.device, dtype=torch.float32)
        self.vals = torch.empty((0,), device=self.device, dtype=torch.long)

    @property
    def size(self) -> int:
        return int(self.vals.numel())

    @torch.no_grad()
    def write(self, model: AwakeAsleep, token_seqs: list[list[int]]):
        """Encode day episodes with the frozen model and append (h_t, y_t) entries."""
        model.eval()
        ks, vs = [], []
        for seq in token_seqs:
            if len(seq) < 2:
                continue
            idx = torch.tensor(seq, device=self.device, dtype=torch.long)[None]
            _, h = forward_with_hidden(model, idx[:, :-1])
            hn = F.normalize(h[0], dim=-1)
            ks.append(hn)
            vs.append(idx[0, 1:])
        if ks:
            self.keys = torch.cat([self.keys, torch.cat(ks, dim=0)], dim=0)
            self.vals = torch.cat([self.vals, torch.cat(vs, dim=0)], dim=0)

    @torch.no_grad()
    def apply(self, base_logits: torch.Tensor, h: torch.Tensor):
        """Combine base logits [B,T,V] with DayMemory retrieval using h [B,T,D].
        Returns (combined_log_probs [B,T,V], max_sim [B,T], gate [B,T])."""
        B, T, V = base_logits.shape
        base_probs = base_logits.softmax(dim=-1)
        if self.size == 0:
            z = torch.zeros((B, T), device=base_logits.device)
            return base_probs.clamp(min=1e-12).log(), z, z

        hn = F.normalize(h.reshape(-1, self.d), dim=-1)          # [N, D]
        sim = hn @ self.keys.T                                   # [N, M]
        k = min(self.k, self.size)
        top_sim, top_idx = sim.topk(k, dim=-1)                   # [N, k]
        max_sim = top_sim[:, 0]                                  # [N]
        gate = self.lam_max * torch.sigmoid((max_sim - self.tau) / self.sharp)

        w = ((top_sim - max_sim[:, None]) / self.temp).softmax(dim=-1)  # [N, k]
        toks = self.vals[top_idx]                                # [N, k]
        knn_probs = torch.zeros((hn.shape[0], V), device=base_logits.device, dtype=torch.float32)
        knn_probs.scatter_add_(1, toks, w)

        g = gate[:, None]
        comb = (1.0 - g) * base_probs.reshape(-1, V) + g * knn_probs
        logp = comb.clamp(min=1e-12).log().view(B, T, V)
        return logp, max_sim.view(B, T), gate.view(B, T)


@torch.no_grad()
def eval_queries(model: AwakeAsleep, tok: Tokenizer, kind: str, device: torch.device,
                 day_mem: DayMemory | None = None):
    """Evaluate target-span NLL, first-token top-1/top-5 accuracy, and exact greedy match."""
    model.eval()
    nlls, top1, top5, exact = [], [], [], []
    sims, gates = [], []
    samples = []
    for ep in EPISODES:
        prompt, target = ep[kind]
        p_ids = tok.encode(prompt).ids
        t_ids = tok.encode(target).ids
        full = torch.tensor(p_ids + t_ids, device=device, dtype=torch.long)[None]
        logits, h = forward_with_hidden(model, full[:, :-1])
        if day_mem is not None and day_mem.size > 0:
            logp, ms, gt = day_mem.apply(logits, h)
        else:
            logp = F.log_softmax(logits, dim=-1)
            ms = torch.zeros(logits.shape[:2], device=device)
            gt = torch.zeros(logits.shape[:2], device=device)

        start = len(p_ids) - 1
        end = start + len(t_ids)
        span_lp = logp[0, start:end]
        tgt = torch.tensor(t_ids, device=device, dtype=torch.long)
        nll = float(-span_lp.gather(1, tgt[:, None]).mean().item())
        nlls.append(nll)

        first_lp = span_lp[0]
        pred0 = int(first_lp.argmax().item())
        top5_ids = first_lp.topk(5).indices.tolist()
        top1.append(1.0 if pred0 == t_ids[0] else 0.0)
        top5.append(1.0 if t_ids[0] in top5_ids else 0.0)

        # Greedy multi-token completion for exact match
        gen = list(p_ids)
        for _ in range(len(t_ids)):
            inp = torch.tensor(gen, device=device, dtype=torch.long)[None]
            lg, hh = forward_with_hidden(model, inp)
            if day_mem is not None and day_mem.size > 0:
                lp, _, _ = day_mem.apply(lg[:, -1:], hh[:, -1:])
                nxt = int(lp[0, 0].argmax().item())
            else:
                nxt = int(lg[0, -1].argmax().item())
            gen.append(nxt)
        pred_ids = gen[len(p_ids):]
        exact.append(1.0 if pred_ids == t_ids else 0.0)
        sims.append(float(ms[0, start:end].mean().item()))
        gates.append(float(gt[0, start:end].mean().item()))
        if len(samples) < 5:
            samples.append((ep["id"], target, tok.decode(pred_ids)))
    return {
        "nll": round(float(np.mean(nlls)), 4),
        "top1": round(float(np.mean(top1)), 3),
        "top5": round(float(np.mean(top5)), 3),
        "exact": round(float(np.mean(exact)), 3),
        "mean_sim": round(float(np.mean(sims)), 4),
        "mean_gate": round(float(np.mean(gates)), 4),
        "samples": samples,
    }


@torch.no_grad()
def eval_corpus(model: AwakeAsleep, data_mm, device: torch.device,
                day_mem: DayMemory | None = None, B: int = 8, T: int = 512, n: int = 16):
    """Evaluate corpus NLL (same windows as aa.train.evaluate), optionally with DayMemory active."""
    model.eval()
    rng = np.random.default_rng(0)
    tot = 0.0
    sims, gates = [], []
    for _ in range(n):
        x = np.stack([data_mm[i:i + T + 1] for i in rng.integers(0, len(data_mm) - (T + 1), size=B)]).astype(np.int64)
        xt = torch.from_numpy(x).to(device)
        logits, h = forward_with_hidden(model, xt[:, :-1])
        if day_mem is not None and day_mem.size > 0:
            logp, ms, gt = day_mem.apply(logits, h)
            loss = F.nll_loss(logp.reshape(-1, logp.size(-1)), xt[:, 1:].reshape(-1))
            sims.append(float(ms.mean().item()))
            gates.append(float(gt.mean().item()))
        else:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), xt[:, 1:].reshape(-1))
        tot += float(loss.item())
    return {
        "loss": round(tot / n, 4),
        "mean_sim": round(float(np.mean(sims)), 4) if sims else 0.0,
        "mean_gate": round(float(np.mean(gates)), 4) if gates else 0.0,
    }


def snapshot_int4(model: AwakeAsleep):
    """Capture quantized int4 (w, mant, sh) per layer using aa.intref.ILin (exact FPGA format)."""
    snap = []
    for b in model.blocks:
        lin = I.ILin(b.mem.values, kind="int4" if model.c.val_bits == 4 else "ternary")
        snap.append((lin.w.copy(), lin.mant.copy(), lin.sh.copy()))
    return snap


def pack_experts_vec(w_arr, mant_arr, sh_arr, val_bits):
    """Identical to hw/board/aa_pack.py:pack_experts_vec."""
    n, d = w_arr.shape
    wbeats = (d * val_bits) // 512
    burst_b = 1 + wbeats
    out = np.zeros((n, burst_b, 16), dtype=np.uint32)
    out[:, 0, 0] = ((sh_arr.astype(np.uint32) & 0x3F) << 13) | (mant_arr.astype(np.uint32) & 0x1FFF)
    mask = (1 << val_bits) - 1
    elems_per_u32 = 32 // val_bits
    w_u = (w_arr.astype(np.int32) & mask).astype(np.uint32).reshape(n, wbeats, 16, elems_per_u32)
    acc = np.zeros((n, wbeats, 16), dtype=np.uint32)
    for k in range(elems_per_u32):
        acc |= w_u[..., k] << (k * val_bits)
    out[:, 1:, :] = acc
    return out


def export_delta(before_snap, after_snap, c: Config, path: str):
    """Diff quantized int4 expert slots and emit 0xAA455850 sparse patch file for aa_pcie."""
    wbeats = (c.d * c.val_bits) // 512
    burst_b = 1 + wbeats
    stride_log2 = math.ceil(math.log2(burst_b))
    ddr_layer_stride = (c.pk * c.pk) << stride_log2

    per_layer_counts = []
    recs = []
    for li, ((bw, bm, bs), (aw, am, as_)) in enumerate(zip(before_snap, after_snap)):
        changed = np.where((bm != am) | (bs != as_) | np.any(bw != aw, axis=1))[0]
        per_layer_counts.append(int(len(changed)))
        if len(changed) > 0:
            packed = pack_experts_vec(aw[changed], am[changed], as_[changed], c.val_bits)
            addrs = (li * ddr_layer_stride + (changed.astype(np.int64) << stride_log2)).astype("<u4")
            recs.append((addrs, packed))

    n_changed = sum(per_layer_counts)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<IIII", 0xAA455850, burst_b, n_changed, ddr_layer_stride))
        for addrs, packed in recs:
            flat = np.empty((len(addrs), 1 + burst_b * 16), dtype="<u4")
            flat[:, 0] = addrs
            flat[:, 1:] = packed.reshape(len(addrs), -1)
            f.write(flat.tobytes())
    n_bytes = os.path.getsize(path)
    return {
        "changed_slots": n_changed,
        "total_slots": c.n_layer * c.n_slots,
        "pct_changed": round(100.0 * n_changed / (c.n_layer * c.n_slots), 4),
        "per_layer": per_layer_counts,
        "delta_bytes": n_bytes,
        "est_dma_ms_gen2x4": round(n_bytes / (582.5e6) * 1000.0, 2),
    }


@torch.no_grad()
def measure_bg_freq(model: AwakeAsleep, rehearsal_files: list, device: torch.device,
                    n_batches: int = 16, B: int = 4, T: int = 256):
    """Count per-slot firing frequency on general corpus windows so sleep can freeze
    high-frequency shared language/syntax experts (zero-forgetting slot guard)."""
    model.eval()
    rng = np.random.default_rng(777)
    mms = [np.memmap(f, dtype=np.uint16, mode="r") for f in rehearsal_files]
    counts = [torch.zeros(model.c.n_slots, device=device, dtype=torch.int32) for _ in model.blocks]
    ones_cache = {}
    for bi in range(n_batches):
        mm = mms[bi % len(mms)]
        x = np.stack([mm[i:i + T] for i in rng.integers(0, len(mm) - T, size=B)]).astype(np.int64)
        xt = torch.from_numpy(x).to(device)
        _ = model(xt)
        for li, b in enumerate(model.blocks):
            sl = b.mem.last_slots.reshape(-1)
            n = sl.numel()
            if n not in ones_cache:
                ones_cache[n] = torch.ones(n, device=device, dtype=torch.int32)
            counts[li].index_add_(0, sl, ones_cache[n])
    return counts


LIST_MARK = re.compile(r"^\s*(?:[-*•]+|\d{1,2}[.)])\s+")


def generate_dreams(episodes: list[dict], cache_path: str,
                    url: str = "http://127.0.0.1:8087/v1/chat/completions",
                    model_name: str = "flashnext-unc-q5", n_per_ep: int = 4,
                    style: str = "mixed") -> dict[str, list[str]]:
    """REM sleep dreaming: ask local open teacher (.71 Flash-Next) to generate varied
    natural restatements & Q&A notes strictly from each day episode's raw `doc` text
    (zero access to held-out evaluation prompts)."""
    if cache_path and os.path.exists(cache_path):
        return json.load(open(cache_path))

    def one(ep):
        if style == "qa":
            # Questions first, answer last: the answer-predicting position then sits in a
            # question context, which is where recall queries read the experts from.
            prompt = (
                f"Fact observed today:\n{ep['doc']}\n\n"
                f"Write {n_per_ep} distinct question-and-answer lines about this fact. Each line is a "
                f"question followed by a short answer sentence that ENDS with the exact value "
                f"(number, name, IP, port, unit or code, copied exactly). Every question names the "
                f"subject in full (e.g. the exact device, person, product or project name), never "
                f"'the server' or 'it'. Vary the question wording, the words just before the "
                f"answer, and which detail is asked about.\n"
                f"Output one item per line, no numbering or bullets, no extra commentary."
            )
        else:
            prompt = (
                f"Fact observed today:\n{ep['doc']}\n\n"
                f"Write {n_per_ep} short, distinct restatements or Q&A lines that preserve every exact "
                f"number, name, IP, port, unit, and code from this fact, using varied wording.\n"
                f"Output one item per line, no numbering or bullets, no extra commentary."
            )
        body = json.dumps({
            "model": model_name,
            "messages": [
                {"role": "system", "content": "You rewrite factual notes into varied concise study sentences and Q&A lines."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": max(384, 48 * n_per_ep),
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode()
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            txt = json.loads(resp.read().decode())["choices"][0]["message"]["content"]
        # Strip only a LEADING list marker: stripping digits from both ends cut the
        # answer off every line that ends in a number ("...on TCP port 9412").
        lines = [LIST_MARK.sub("", ln).strip() for ln in txt.splitlines() if len(ln.strip()) > 20]
        return ep["id"], lines[:n_per_ep]

    dreams = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(one, ep) for ep in episodes]
        for fut in as_completed(futs):
            eid, lines = fut.result()
            dreams[eid] = lines
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        json.dump(dreams, open(cache_path, "w"), indent=2)
    tot = sum(len(v) for v in dreams.values())
    print(f"  REM dreams ready: {tot} varied restatements in {time.time()-t0:.1f}s -> {cache_path}", flush=True)
    return dreams


def consolidate_sleep(model: AwakeAsleep, tok: Tokenizer, rehearsal_files: list, device: torch.device,
                      steps: int = 100, expert_lr: float = 0.03, rehearsal_weight: float = 0.3,
                      anchor_lam: float = 0.005, acc_init: float = 1e-5,
                      sleep_layers: list[int] | None = None,
                      bg_max: int = -1, dreams: dict[str, list[str]] | None = None,
                      episodes: list[dict] | None = None, doc_repeat: int = 1,
                      rehearsal_batch: int = 4, anchor_ref: dict | None = None):
    """Nightly sleep consolidation: freeze entire ternary core (M20K untouched),
    update ONLY the episode-routed (and optionally low-background-frequency) PKM int4 expert
    slots (DDR3) with masked corpus rehearsal and L2 anchor toward pre-sleep weights."""
    if sleep_layers is None:
        sleep_layers = list(range(model.c.n_layer))
    sleep_set = set(sleep_layers)
    ep_list = EPISODES if episodes is None else episodes

    core, experts = model.param_groups()
    for p in core:
        p.requires_grad_(False)

    # Replay raw day episodes (+ optional REM dreams synthesized strictly from raw `doc`)
    eot = tok.token_to_id("<|endoftext|>")
    ep_seqs = []
    for ep in ep_list:
        ep_seqs.extend([tok.encode(ep["doc"]).ids + [eot]] * doc_repeat)
        if dreams and ep["id"] in dreams:
            for dline in dreams[ep["id"]]:
                ep_seqs.append(tok.encode(dline).ids + [eot])

    max_len = max(len(s) for s in ep_seqs)
    ep_batch = torch.full((len(ep_seqs), max_len), -100, device=device, dtype=torch.long)
    ep_in = torch.zeros((len(ep_seqs), max_len), device=device, dtype=torch.long)
    for i, s in enumerate(ep_seqs):
        ep_in[i, :len(s)] = torch.tensor(s, device=device, dtype=torch.long)
        ep_batch[i, :len(s) - 1] = torch.tensor(s[1:], device=device, dtype=torch.long)

    # Optional background-frequency slot guard: freeze frequently-used general language experts
    bg_counts = measure_bg_freq(model, rehearsal_files, device) if bg_max >= 0 else None

    # Record exact set of PKM slots routed by day episodes (in chunks to stay low-VRAM)
    model.eval()
    active_sets = [set() for _ in model.blocks]
    with torch.no_grad():
        for s0 in range(0, len(ep_seqs), 24):
            _ = model(ep_in[s0:s0 + 24, :-1])
            for li, b in enumerate(model.blocks):
                if li in sleep_set:
                    active_sets[li].update(torch.unique(b.mem.last_slots.reshape(-1)).tolist())

    active_idx = []
    v0_active = []
    guarded_dropped = []
    a0_active = []
    for li, b in enumerate(model.blocks):
        if li in sleep_set:
            uniq = torch.tensor(sorted(active_sets[li]), device=device, dtype=torch.long)
            n_raw = int(uniq.numel())
            if bg_counts is not None:
                keep = bg_counts[li][uniq] <= bg_max
                uniq = uniq[keep]
            guarded_dropped.append(n_raw - int(uniq.numel()))
            active_idx.append(uniq)
            v0_active.append(b.mem.values.detach()[uniq.to(b.mem.values.device)].to(device).clone())
            # anchor target: pre-sleep rows, or the original model's rows (stops drift compounding over nights)
            a0_active.append(anchor_ref[li][uniq.cpu()].to(device).float() if anchor_ref is not None else v0_active[-1])
        else:
            a0_active.append(None)
            guarded_dropped.append(0)
            active_idx.append(None)
            v0_active.append(None)
    if bg_counts is not None:
        print(f"  bg_guard (bg_max={bg_max}): locked common slots per layer = {guarded_dropped}, "
              f"plastic = {[int(x.numel()) if x is not None else 0 for x in active_idx]}", flush=True)

    # Set up masked RowAdagrad with warm acc_init (prevents cold-start step explosion)
    hooks = []
    host_layers = []   # --host-experts: fp32 table in host RAM, train a compact GPU copy of the active rows
    from aa.model import RowAdagrad
    for li, b in enumerate(model.blocks):
        if li not in sleep_set or active_idx[li].numel() == 0:
            b.mem.values.requires_grad_(False)
            continue
        if b.mem.values.device != b.mem.q_values.device:
            b.mem.values.requires_grad_(False)
            uniq = active_idx[li]
            rows = v0_active[li].clone().requires_grad_(True)
            q_rows = torch.empty(rows.shape, device=device, dtype=torch.bfloat16)
            smap = torch.full((model.c.n_slots,), -1, device=device, dtype=torch.long)
            smap[uniq] = torch.arange(uniq.numel(), device=device)
            b.mem.sleep_rows, b.mem.sleep_map = rows, smap
            opt = RowAdagrad(rows, expert_lr, q_rows, model.c.val_bits)
            opt.acc.fill_(acc_init)
            b.mem.opt = opt

            def make_row_hook(m_opt, qv, idx, q_r, v0):
                def hook(p):
                    if p.grad is not None:
                        g = p.grad
                        if anchor_lam > 0.0:
                            g += anchor_lam * (p.data - v0)
                        m_opt.step(g)
                        qv[idx] = q_r
                        p.grad = None
                return hook

            hooks.append(rows.register_post_accumulate_grad_hook(
                make_row_hook(opt, b.mem.q_values, uniq, q_rows, a0_active[li])))
            host_layers.append((b, uniq))
            continue
        b.mem.values.requires_grad_(True)
        b.mem.opt = None
        from aa.model import RowAdagrad
        opt = RowAdagrad(b.mem.values, expert_lr, b.mem.q_values, model.c.val_bits)
        opt.acc.fill_(acc_init)
        b.mem.opt = opt
        mask = torch.zeros(model.c.n_slots, device=device, dtype=torch.bool)
        mask[active_idx[li]] = True
        idx_li = active_idx[li]
        v0_li = a0_active[li]

        def make_hook(m_opt, m_mask, m_idx, m_v0):
            def hook(p):
                if p.grad is not None:
                    g = p.grad
                    g[~m_mask] = 0.0
                    if anchor_lam > 0.0:
                        g[m_idx] += anchor_lam * (p.data[m_idx] - m_v0)
                    m_opt.step(g)
                    p.grad = None
            return hook

        hooks.append(b.mem.values.register_post_accumulate_grad_hook(
            make_hook(opt, mask, idx_li, v0_li)))

    rng = np.random.default_rng(1234)
    mms = [np.memmap(f, dtype=np.uint16, mode="r") for f in rehearsal_files]
    mb = min(len(ep_seqs), 32)

    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        f = 0.5 * (1.0 + math.cos(math.pi * step / steps))
        lr_now = expert_lr * max(f, 0.05)
        for li, b in enumerate(model.blocks):
            if li in sleep_set and b.mem.opt is not None:
                b.mem.opt.lr = lr_now

        # 1) Episode consolidation loss (mini-batched if REM dreams expanded ep_seqs)
        if len(ep_seqs) <= mb:
            sel_in, sel_tg = ep_in[:, :-1], ep_batch[:, :-1]
        else:
            pick = rng.choice(len(ep_seqs), size=mb, replace=False)
            sel_in, sel_tg = ep_in[pick, :-1], ep_batch[pick, :-1]
        logits_ep = model(sel_in)
        loss_ep = F.cross_entropy(logits_ep.reshape(-1, logits_ep.size(-1)),
                                  sel_tg.reshape(-1), ignore_index=-100)

        # 2) Masked general corpus rehearsal (only pushes back on plastic episode-active slots)
        if rehearsal_weight > 0 and mms:
            mm = mms[step % len(mms)]
            B_r, T_r = rehearsal_batch, 256
            x_r = np.stack([mm[i:i + T_r + 1] for i in rng.integers(0, len(mm) - (T_r + 1), size=B_r)]).astype(np.int64)
            xt_r = torch.from_numpy(x_r).to(device)
            _, loss_r = model(xt_r[:, :-1], xt_r[:, 1:])
            loss = loss_ep + rehearsal_weight * loss_r
        else:
            loss_r = torch.tensor(0.0)
            loss = loss_ep

        loss.backward()

        if step in (1, steps // 2, steps):
            print(f"  sleep step {step:3d}/{steps}: ep_loss={loss_ep.item():.4f} "
                  f"rehearsal_loss={loss_r.item():.4f} lr={lr_now:.4f} ({time.time()-t0:.1f}s)", flush=True)

    for h in hooks:
        h.remove()
    for b, uniq in host_layers:
        with torch.no_grad():
            b.mem.values[uniq.to(b.mem.values.device)] = b.mem.sleep_rows.detach().to(b.mem.values.device)
        b.mem.sleep_rows = b.mem.sleep_map = None
    model.eval()
    model.refresh()
    return round(time.time() - t0, 2)


def verify_intref_queries(model: AwakeAsleep, tok: Tokenizer, sb: int = 10):
    """Run exact FPGA integer reference (aa.statebits.Probe, 10-bit row state + int4 experts)
    on the first 8 verbatim + 8 paraphrase queries to prove consolidated facts survive FPGA math."""
    im = SB_MOD.Probe(model)
    im.rows = True
    im.bits = sb
    im.clipped = 0
    im.peak = [np.zeros(model.c.n_head, dtype=np.int64) for _ in im.layers]

    out = {}
    for kind in ("verbatim", "paraphrase"):
        t1, exact = [], []
        for ep in EPISODES[:8]:
            prompt, target = ep[kind]
            p_ids = tok.encode(prompt).ids
            t_ids = tok.encode(target).ids
            gen = list(p_ids)
            for j in range(len(t_ids)):
                logits, _ = im.forward(np.asarray(gen, dtype=np.int64)[None])
                nxt = int(logits[0, -1].argmax())
                if j == 0:
                    t1.append(1.0 if nxt == t_ids[0] else 0.0)
                gen.append(nxt)
            exact.append(1.0 if gen[len(p_ids):] == t_ids else 0.0)
        out[kind] = {"intref_top1": round(float(np.mean(t1)), 3),
                     "intref_exact": round(float(np.mean(exact)), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2-t4")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--tok", default=f"{ROOT}/tok/bpe16k-v2.json")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--expert-lr", type=float, default=0.03)
    ap.add_argument("--rehearsal-weight", type=float, default=0.3)
    ap.add_argument("--anchor-lam", type=float, default=0.005)
    ap.add_argument("--anchor-base", default="", help="anchor toward this run's expert rows instead of pre-sleep rows")
    ap.add_argument("--acc-init", type=float, default=1e-5)
    ap.add_argument("--sleep-layers", default="3,4,5", help="comma-separated layer indices or 'all'")
    ap.add_argument("--bg-max", type=int, default=-1, help="lock slots with >bg-max hits on general corpus (-1=off)")
    ap.add_argument("--dream", action="store_true", help="synthesize REM restatements from raw docs via .71 teacher")
    ap.add_argument("--dream-n", type=int, default=4, help="restatements per episode")
    ap.add_argument("--dream-style", default="mixed", choices=["mixed", "qa"],
                    help="qa: question lines that end on the answer (writes where recall reads)")
    ap.add_argument("--dream-cache", default=f"{ROOT}/scratch/sleep_dreams.json")
    ap.add_argument("--save-rows", default=None,
                    help="save the fp32 expert rows the night changed (torch file) for offline evals")
    ap.add_argument("--delta-out", default=f"{ROOT}/scratch/sleep_delta.bin")
    ap.add_argument("--ckpt-out", default=None, help="optional path to save slept checkpoint")
    ap.add_argument("--skip-intref", action="store_true")
    ap.add_argument("--doc-repeat", type=int, default=1,
                    help="replay each raw doc this many times per night (keeps verbatim recall up beside Q&A dreams)")
    ap.add_argument("--rehearsal-batch", type=int, default=4, help="general-text sequences (x256 tokens) per sleep step")
    ap.add_argument("--host-experts", action="store_true",
                    help="keep the fp32 expert tables in host RAM and train only the active rows on the "
                         "GPU (needed for e4 on a 12 GB card)")
    ap.add_argument("--episodes", default="", help="JSON fact set (aa/gen_episodes.py) instead of the built-in 20")
    a = ap.parse_args()
    if a.episodes:
        global EPISODES
        EPISODES = json.load(open(a.episodes))
        print(f"Loaded {len(EPISODES)} episodes from {a.episodes}", flush=True)

    device = torch.device(a.device)
    torch.cuda.set_device(device)
    tok = Tokenizer.from_file(a.tok)

    print(f"Loading {a.run} on {device}...", flush=True)
    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu", weights_only=False)
    if a.host_experts:
        from aa.model import to_device_host_experts
        model = AwakeAsleep(Config(**ck["config"]))
        model.load_state_dict(ck["model"])
        del ck
        to_device_host_experts(model, device)
    else:
        model = AwakeAsleep(Config(**ck["config"])).to(device)
        model.load_state_dict(ck["model"])
        del ck
    torch.cuda.empty_cache()
    model.eval()

    val_mm = np.memmap(f"{ROOT}/data/v2/val.bin", dtype=np.uint16, mode="r")
    val_code_mm = np.memmap(f"{ROOT}/data/v2/val-code.bin", dtype=np.uint16, mode="r")
    rehearsal_files = [f"{ROOT}/data/v2/fw-000.bin", f"{ROOT}/data/v2/code.bin"]

    # ---- Stage 1: Base frozen model
    print("\n=== Stage 1: Base model (frozen, DayMemory OFF) ===", flush=True)
    base_val = eval_corpus(model, val_mm, device)
    base_code = eval_corpus(model, val_code_mm, device)
    base_v = eval_queries(model, tok, "verbatim", device)
    base_p = eval_queries(model, tok, "paraphrase", device)
    print(f"  val={base_val['loss']}  val_code={base_code['loss']}")
    print(f"  verbatim:   nll={base_v['nll']}  top1={base_v['top1']}  top5={base_v['top5']}  exact={base_v['exact']}")
    print(f"  paraphrase: nll={base_p['nll']}  top1={base_p['top1']}  top5={base_p['top5']}  exact={base_p['exact']}")
    for eid, tgt, pred in base_v["samples"][:3]:
        print(f"    sample [{eid}]: target={tgt!r} -> base={pred!r}")

    # ---- Stage 2: Awake mode (DayMemory ON, model 100% frozen)
    print("\n=== Stage 2: Awake mode (DayMemory ON, 0 weight updates) ===", flush=True)
    day_mem = DayMemory(model.c.d, device=device)
    day_seqs = [tok.encode(ep["doc"]).ids for ep in EPISODES]
    t_w = time.time()
    day_mem.write(model, day_seqs)
    write_ms = (time.time() - t_w) * 1000.0
    awake_val = eval_corpus(model, val_mm, device, day_mem=day_mem)
    awake_code = eval_corpus(model, val_code_mm, device, day_mem=day_mem)
    awake_v = eval_queries(model, tok, "verbatim", device, day_mem=day_mem)
    awake_p = eval_queries(model, tok, "paraphrase", device, day_mem=day_mem)

    # Benchmark CPU single-token lookup latency (host-side alongside 924 tok/s FPGA)
    k_cpu = day_mem.keys.cpu().numpy()
    q_cpu = k_cpu[0]
    t_l = time.perf_counter()
    for _ in range(1000):
        _ = k_cpu @ q_cpu
    lookup_us = (time.perf_counter() - t_l) * 1000.0  # us per call

    print(f"  stored {day_mem.size} episodic entries in {write_ms:.1f} ms (CPU lookup: {lookup_us:.1f} us/tok)")
    print(f"  val={awake_val['loss']} (gate={awake_val['mean_gate']}, sim={awake_val['mean_sim']})  "
          f"val_code={awake_code['loss']} (gate={awake_code['mean_gate']})")
    print(f"  verbatim:   nll={awake_v['nll']}  top1={awake_v['top1']}  top5={awake_v['top5']}  "
          f"exact={awake_v['exact']} (sim={awake_v['mean_sim']}, gate={awake_v['mean_gate']})")
    print(f"  paraphrase: nll={awake_p['nll']}  top1={awake_p['top1']}  top5={awake_p['top5']}  "
          f"exact={awake_p['exact']} (sim={awake_p['mean_sim']}, gate={awake_p['mean_gate']})")
    for eid, tgt, pred in awake_v["samples"][:3]:
        print(f"    sample [{eid}]: target={tgt!r} -> awake={pred!r}")

    # ---- Stage 3: Asleep mode (Nightly GPU sparse int4 consolidation, DayMemory CLEARED)
    print("\n=== Stage 3: Asleep consolidation (core FROZEN, sparse PKM int4 experts ONLY) ===", flush=True)
    before_snap = snapshot_int4(model)
    sleep_layers = None if a.sleep_layers == "all" else [int(x) for x in a.sleep_layers.split(",")]
    dreams = generate_dreams(EPISODES, a.dream_cache, n_per_ep=a.dream_n, style=a.dream_style) if a.dream else None
    anchor_ref = None
    if a.anchor_base:
        sd = torch.load(f"{ROOT}/runs/{a.anchor_base}/ckpt.pt", map_location="cpu", weights_only=False, mmap=True)["model"]
        anchor_ref = {li: sd[f"blocks.{li}.mem.values"] for li in range(len(model.blocks))}
    sleep_s = consolidate_sleep(model, tok, rehearsal_files, device,
                                steps=a.steps, expert_lr=a.expert_lr,
                                rehearsal_weight=a.rehearsal_weight,
                                anchor_lam=a.anchor_lam, acc_init=a.acc_init,
                                sleep_layers=sleep_layers, bg_max=a.bg_max, dreams=dreams,
                                doc_repeat=a.doc_repeat, rehearsal_batch=a.rehearsal_batch,
                                anchor_ref=anchor_ref)
    after_snap = snapshot_int4(model)
    delta_info = export_delta(before_snap, after_snap, model.c, a.delta_out)
    if a.save_rows:
        # fp32 master rows of every slot whose int4 form changed: base checkpoint + these rows
        # reproduces the slept model exactly (q_values are a per-row function of them).
        rows = {}
        for li, (b, (bw, bm, bs), (aw, am, as_)) in enumerate(zip(model.blocks, before_snap, after_snap)):
            ch = np.where((bm != am) | (bs != as_) | np.any(bw != aw, axis=1))[0]
            idx = torch.from_numpy(ch.astype(np.int64))
            rows[li] = (idx, b.mem.values.detach()[idx.to(b.mem.values.device)].float().cpu().clone())
        torch.save({"run": a.run, "rows": rows, "args": vars(a)}, a.save_rows)
        print(f"  saved {sum(len(r[0]) for r in rows.values()):,} changed rows -> {a.save_rows}", flush=True)

    # Clear DayMemory completely — knowledge must now live purely in quantized int4 DDR3 experts!
    day_mem.clear()
    asleep_val = eval_corpus(model, val_mm, device)
    asleep_code = eval_corpus(model, val_code_mm, device)
    asleep_v = eval_queries(model, tok, "verbatim", device)
    asleep_p = eval_queries(model, tok, "paraphrase", device)
    print(f"  sleep time: {sleep_s} s  (DayMemory CLEARED -> {day_mem.size} entries)")
    print(f"  val={asleep_val['loss']} (Δ={asleep_val['loss']-base_val['loss']:+.4f})  "
          f"val_code={asleep_code['loss']} (Δ={asleep_code['loss']-base_code['loss']:+.4f})")
    print(f"  verbatim:   nll={asleep_v['nll']}  top1={asleep_v['top1']}  top5={asleep_v['top5']}  exact={asleep_v['exact']}")
    print(f"  paraphrase: nll={asleep_p['nll']}  top1={asleep_p['top1']}  top5={asleep_p['top5']}  exact={asleep_p['exact']}")
    for eid, tgt, pred in asleep_v["samples"][:3]:
        print(f"    verbatim   [{eid}]: target={tgt!r} -> asleep={pred!r}")
    for eid, tgt, pred in asleep_p["samples"][:3]:
        print(f"    paraphrase [{eid}]: target={tgt!r} -> asleep={pred!r}")
    print(f"  FPGA delta: {delta_info['changed_slots']:,}/{delta_info['total_slots']:,} slots "
          f"({delta_info['pct_changed']}%), {delta_info['delta_bytes']/1e6:.2f} MB "
          f"(~{delta_info['est_dma_ms_gen2x4']} ms PCIe Gen2x4 DMA) -> {a.delta_out}")
    print(f"  per-layer changed slots: {delta_info['per_layer']}")

    intref_res = None
    if not a.skip_intref:
        print("\n=== Stage 4: Exact FPGA integer reference check (SB=10, int4 experts) ===", flush=True)
        intref_res = verify_intref_queries(model, tok, sb=10)
        print(f"  intref verbatim:   {intref_res['verbatim']}")
        print(f"  intref paraphrase: {intref_res['paraphrase']}")

    if a.ckpt_out:
        os.makedirs(os.path.dirname(a.ckpt_out) or ".", exist_ok=True)
        torch.save({"model": model.state_dict(), "config": model.config_dict()}, a.ckpt_out)
        print(f"  saved slept checkpoint -> {a.ckpt_out}")

    summary = {
        "run": a.run, "steps": a.steps, "expert_lr": a.expert_lr,
        "rehearsal_weight": a.rehearsal_weight, "sleep_s": sleep_s,
        "dreams": (f"{a.dream_style}x{a.dream_n}" if a.dream else None), "doc_repeat": a.doc_repeat, "rehearsal_batch": a.rehearsal_batch,
        "sleep_layers": a.sleep_layers, "episodes": a.episodes or "builtin-20",
        "base": {"val": base_val["loss"], "val_code": base_code["loss"], "verbatim": base_v, "paraphrase": base_p},
        "awake": {"entries": len(k_cpu), "lookup_us": round(lookup_us, 1),
                  "val": awake_val["loss"], "val_code": awake_code["loss"],
                  "verbatim": awake_v, "paraphrase": awake_p},
        "asleep": {"val": asleep_val["loss"], "val_code": asleep_code["loss"],
                   "verbatim": asleep_v, "paraphrase": asleep_p, "delta": delta_info, "intref": intref_res},
    }
    res_path = os.path.splitext(a.delta_out)[0] + "_report.json"
    with open(res_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full report -> {res_path}")


if __name__ == "__main__":
    main()
