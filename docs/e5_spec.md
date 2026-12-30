# E5 — lookup-heavy layers, prefetch and multi-token guesses (spec, 2026-12-16)

**Goal:** ~1,000 tok/s on one stream from a model that matches a dense ~1B on loss, on the
Catapult chain. Cards are a lookup machine, not a matmul machine: today's experts use ~3% of each
card's DDR3 random-read rate (672 rows/token × 1,089 tok/s ≈ 0.73 M of 26.6 M rows/s); the limit
is the on-chip core. At 1,000 tok/s a card can fetch ~26k rows/token.

## Measured first (`aa/prefetch_probe.py`, e3-t4-2b, 6×1,024 val tokens)

| Cache of rows read in the last W tokens | Hit (gate-weighted) | Rows held per layer |
|---|---|---|
| W = 8 | 24.5% | 867 |
| W = 64 | 60.6% | 4,363 |
| W = 512 | 84.6% | 14,663 (3.75 MB) |

| Layer l's reads predicted from layer l−k's input, over-fetching F× | F=1 | F=2 | F=4 | F=8 |
|---|---|---|---|---|
| k = 1 | 60.3% | 71.0% | 77.0% | 79.8% |
| k = 2 | 41.3% | 51.0% | 57.7% | 61.3% |

Readout: e3 was never trained for locality, yet a 22 MB/card recency cache in DDR3 catches 85% of
reads. So host RAM can hold the whole expert store with DDR3 as its cache: misses at 1,000 tok/s
are ~26 MB/s, inside even today's Gen2 ×1 link (246 MB/s). On-chip M20K is full (90%) and DDR3 is
not the bottleneck, so a cache in on-chip RAM buys nothing.

## Arms (same data, tokenizer v2, 1B tokens each, one RTX 5090)

| Arm | What | Why |
|---|---|---|
| D300 | dense ternary core, FFN instead of memory, ~300M | kill line |
| D1B | dense ternary core, ~1B | the bar |
| W | e3 core (6L, d=512) with ~19× lookups: r_heads 4→32, top 8→12, dq 128→32 (2,112 rows/layer, core 22.6M) | the bet |
| W-pre | W, layer l routes from layer l−1's input (pre-gated) | makes prefetch exact; measure the loss cost |
| W-mtp | W + 3 extra next-token heads | guess acceptance rate fills the idle chain |

Code (done 12-16): presets `e5w`, `e5w-pre`, `e5w-mtp`, `e5d300` (346M), `e5d1b` (1.13B) in
`aa/model.py`; `--route-from`, `--n-mtp` in `aa/train.py`; val logs `mtp_accept` (teacher-forced
mean tokens per verify). Old checkpoints load and give bit-identical logits. dq=32 because at
dq=128 the router (query + sub-keys, on-chip) doubles the core to 41.5M.

Smoke (4070, pk=128 stand-in, batch 4×512, 150 steps): all arms train; W 7.4 GB, W-mtp 8.4 GB,
accept 1.42 already. Full pk=512 adds ~8 GB of tables: batch 8 should fit 32 GB. W reads ~6× the
rows per token of e4, so expect ~8–12k tok/s on a 5090 (e4: 27k).

## Measures
val loss (prose, code) at equal tokens · facts recall after sleep (100-fact + skyports) ·
MTP acceptance (mean tokens per verify) · `prefetch_probe` on W and W-pre · rows/token vs the
26.6 M rows/s budget → modelled tok/s for a 3-card chain.

## Decide
- **Build** if W (or W-pre) is within 3% of D1B val loss and modelled ≥ 900 tok/s.
- **Kill** if W is worse than D300.
- Between: try W with 2B tokens before RTL.

Cost: ~25–35 h per W arm and ~23 h for D1B at 1B tokens → ~130 GPU-hours ≈ $90 on Vast at
~$0.67/h (first estimate of $30–50 was too low). Cheaper first pass: W + W-mtp + D300 at 300M
tokens ≈ 25 h ≈ $17. Status: superseded by E5-mini ablation results below.

## E5-mini readout: kill line hit (2026-12-17)
Equal tokens (24,400 steps, ~100M tokens, same data and tokenizer):

| Arm | val | val_code |
|---|---|---|
| e3 core | 4.141 | 2.746 |
| W | 4.081 | 2.729 |
| D300 (dense ternary, 346M) | **3.739** | **2.270** |
| D150 (dense ternary, 166M) | 3.793 | 2.452 |
| D80 (dense ternary, 97M) | 3.869 | 2.563 |

W is 8% worse than D300 on prose and 17% worse on code, so by the rule above W is killed.
Size curve (added 12-18): even D80, a quarter of D300's size, beats e3 and W at equal tokens;
halving dense size costs ~0.05-0.08 in val. Distinct dense weights, not expert tables, buy quality.
Caveat: D300 does ~15x the multiply work per token, and a dense 346M ternary model would stream
~68 MB of weights per token from DDR3 on the card, so it is not a drop-in card model either.
The full E5 on Vast as specified (~$90) is not worth running. W-pre (3060) and W-mtp (4070)
keep running for their own questions (prefetch exactness, MTP acceptance) but cannot rescue W.

### Stopped runs (2026-12-17 19:40)
* W-pre (3060, ~1.3k steps) and W-mtp (4070, ~13.4k of 24.4k steps) were stopped and g640
  dropped once W hit the kill line; the GPUs went to E6 Phase 3 role training.
* W-mtp answered its question early: draft acceptance held at ~1.32 tokens per step from
  ~37M tokens on, and val was 4.383 at step 13000 vs W's 4.41 at the same step (no loss cost).
  Worth reusing for speculative decoding on the e4 chain.

## Arm G: big general table + small desk tables (added 2026-12-16)

Per card: ~3.5 GB general expert bank (same on every card, trained once on the pretraining mix)
plus 3-4 desk banks of ~150 MB (Health, CFO, IT...) that sleep nightly and switch by writing
`ddr_base` (aa_host reg 0x12) — no reload. Each lookup reads general + desk.

3.5 GB / 320 B a slot = ~10.9M slots per card = pk ~1,350 per layer (e3: pk 512, 503 MB).
Training size: fp32 master + bf16 copy is ~35 GB per card's 6 layers, so the full run needs an
80 GB GPU or the fp32 rows offloaded to host RAM (updates are sparse rows, so offload is cheap).

Desktop scaling first (free, `scripts/e5_mini.sh 1 g512 g640`): e3 core with pk 256 / 512 / 640
(201M / 805M / 1.26B experts), same 100M tokens. Val loss vs table size says what pk 1,350 buys.
Desk tables: a second, small pkm per layer (model + RTL) — built only if the scaling is worth it.

## Brain-like arms (added 2026-12-16)

* **dend: dendritic experts.** Each slot also holds an input row `u` (same bits as its value row).
  A lookup fires as `gate * silu(u · x)`, so each expert is a small neuron, not a fixed vector.
  Card cost: one more DDR3 row per lookup, a d-wide ternary/int4 dot and the silu LUT the card
  already has. The table doubles, so compare with e3 (same slots) and g512 (bigger table).
* **carry: fast weights stay awake.** The mixer is already a delta-rule fast-weight memory.
  Here its state carries across windows (16 x 512 tokens per stream, truncated backprop) instead
  of resetting, like the card all day. Eval `val_win2_8` scores windows 2..8 with the state
  carried vs reset. Sleep would later consolidate that state into the expert table.
* CPU toy checks: dend learns slightly faster (0.023 vs 0.036 at step 40). Carry predicts a
  pattern that spans windows (window 2+ loss 0.008 carried vs 0.07-0.10 reset). Both are off by
  default; e3 checkpoints load unchanged.
* Queued on the 3060 after g512: g640, dend, carry, d300, w-pre.
* **Result (12-17, 100M tokens):** dend val 4.135 / code 2.762 vs e3 4.141 / 2.746 and g512 4.134 / 2.747,
  at half the speed (6,974 vs 14,558 tok/s). Its gain on val is what a bigger table gives anyway (g512),
  and code is worse, so dend is dropped for the card. W leads all arms (4.081 / 2.729).
