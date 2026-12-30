# Awake–Asleep

Custom FPGA language-model accelerator and continual-learning system designed from scratch for **$150 ex-cloud Stratix V Catapult v2 ("Storey Peak") FPGA cards**:

- **Ternary on-chip core** (82 × 25 trit-MAC engine in M20K SRAM) + **10-bit per-row block-float recurrent state** (gated delta rule, zero KV cache)
- **Ternary product-key router** selecting sparse **symmetric int4 experts** (`-7..+7`, 0 DSPs/lane) streamed from on-card DDR3 ECC or host RAM over PCIe Gen3 x8 DMA
- **Live on-card continual learning ("awake") + nightly GPU consolidation ("asleep")**: new facts are written into bucketed "young" neurons on the card during inference and folded into the main DDR3 expert table overnight, then hot-patched live in 0.35 s

## Measured Silicon Benchmark (3-Card Stratix V Chain)

Single consistent hardware configuration across every headline number below: **3 × Stratix V Catapult v2 cards** (`5SGSMD5K2F40I3L`), bitstream `0xAA06_0007` (Gen3 x8 DMA + young neurons + bulk D2H DMA, DDR3-1333 @ `166.667 MHz` AFI), **18-layer `e4-p3` model** (6 layers/card, zero-copy hugepage relay across cards):

| Metric | Measured on Physical Silicon | Notes |
|---|---|---|
| **End-to-end 256-token greedy decode** (HTTP `/v1/completions`) | **263.6 tok/s** (3-run mean: 263.4–263.8) | Full 18-layer 3-card chain + AVX2 `lm_head` + HTTP |
| **On-card recurrent state prompt cache** (~180-tok prompt + 16 gen) | **311.4 ms → 59.1 ms (5.27×)** | State save **0.31 ms**, state restore **0.96 ms** across all 3 cards |
| **Bit-exact silicon parity vs `aa/intref.py`** | **0 mismatches** | 9/9 cross-slice verify runs + 3/3 young-neuron verify runs (6-layer single-card verify: 906.3 tok/s) |
| **Die temperature & incremental wall power** | **39 °C** flat / **+21 W** (3 cards) | ~**0.08 J/tok** at 263.6 tok/s (measured at server iLO) |
| **Live on-card young-neuron learning** (`LEARN_BIN` + D2H DMA) | **172.0 tok/s** (6.2× vs PIO) | 177-beat trace read cut from 2.99 ms PIO to 0.063 ms D2H DMA |
| **4-day × 20-fact awake/asleep continual-learning cycle** | **75/80 verbatim, 23/80 paraphrase** | Daily awake recall 14/18/16/19 of 20 → nightly GPU sleep + live DDR3 hot-patch (0.35 s, 0 M20K writes); matches PC reference |

*(Underlying DDR3-1600 ECC bandwidth, latency, and thermal characterisation for these cards is published separately in [storey-ddr3](https://github.com/random-glitch/storey-ddr3).)*

## System Architecture

```text
                    Host CPU (AVX2/OpenMP embed + lm_head, shared 1 GiB hugepage)
                                              │  PCIe Gen3 x8 DMA (zero-copy slot relay, ~10.5 µs/hop)
                 ┌────────────────────────────┼────────────────────────────┐
                 ▼                            ▼                            ▼
       ┌───────────────────┐        ┌───────────────────┐        ┌───────────────────┐
       │ Card 0 (Layers 0–5)│ ──DMA─►│Card 1 (Layers 6–11)│ ──DMA─►│Card 2 (Layers 12–17)│
       └───────────────────┘        └───────────────────┘        └───────────────────┘

Inside each Stratix V card (`hw/rtl/aa_layer.sv`, `hw/board/aa_host.sv`):
  x_in (512×int32)
    │
    ├─► fx_norm_quant ──► tmv (82×25 ternary MACs, 512×40 M20K weights)
    ├─► 4× gdr_head (3-tap 27-bit conv, L2 norm, 10-bit block-float recurrent state S)
    ├─► pkm_router (ternary product-key 2-stage top-28 sorter + softmax)
    ├─► ddr3_expert_fetch + expert_acc (512-bit DDR3 burst fetcher, 0-DSP symmetric int4 MAC)
    ├─► young_match (PKM-bucketed int8-key / int4-value continual-learning table + D2H trace)
    └─► pcie_dma_mover + pcie3_txs_shim (H2D/D2H bulk DMA + 64 GiB host-RAM page LUT)
```

## Key Design Trade-Offs & Measured Ablations

Every architectural choice was gated by explicit pass/kill rules before touching RTL:

1. **Product-key ternary router vs fly hashing (E1, 1B tokens):** Learned product keys (`pkm`) reached val loss **3.709** vs fixed hash **3.770**; bio-inspired fly routing trailed by 6–8% perplexity and was killed at 459M tokens. Ternary sub-keys matched float sub-keys within +0.9% perplexity while fitting in ~6 Mbit of on-chip M20K.
2. **Symmetric int4 experts beat bf16 at 0 DSPs/lane (E2, 328M tokens):** Per-row symmetric int4 (`-7..+7`) reached val loss **3.8066** vs bf16 **3.8210** (**−1.43% perplexity**) and ternary **3.8713**. In `hw/rtl/expert_acc.sv`, signed-digit two-mux decomposition implements 32 parallel int4 lanes with **zero DSPs**.
3. **10-bit per-row block-float recurrent state:** Measuring state quantisation (`aa/statebits.py`) showed 10-bit per-row block float is lossless (**−0.0042 nats** vs fp32) while shrinking on-chip state RAM to 3.2 Mbit.
4. **Bit-exact integer golden model (`aa/intref.py`):** Matches float training within `+0.0032` nats (`96.44%` top-1, `99.63%` in float top-2). Every RTL module is verified bit-for-bit against `intref.py` (0 mismatches).
5. **Preventing catastrophic forgetting during continual learning:** Updating base expert rows in place degraded general text (`Δval +0.145`); isolating new facts into **bucketed young neurons** (filed under the base PKM router's top slots — checking only ~39 candidates/token, ~360 KB DDR3) cut general-text drift to `+0.014`. Nightly GPU sleep with masked episode-slot gradients, Q&A dream restatements, replay of prior facts, and base-row anchoring retained **74–78/80** facts across 4 days at near-zero drift.
6. **Honest negative results:**
   - *Layer looping* (`loop2`/`loop3`) gave zero perplexity improvement over the baseline at 100M tokens.
   - *Prompt-lookup speculative decoding* (`AA_SPEC=1`, rollback via state save slot 47) yielded only `0.99–1.01×` because multi-card verify pipe slots (~1 ms) consumed the gain from ~3-token accepted runs.
   - *Dense vs sparse capacity (E5-mini, 100M tokens):* A 346M dense ternary model (`D300`, val **3.739** / code **2.270**) beat sparse PKM expert models (`4.141` / `2.746`), showing that distinct dense parameters still buy raw language quality faster than larger sparse tables at this training scale.

## Repository Layout

| Path | Contents |
|---|---|
| `hw/rtl/` | Complete Stratix V SystemVerilog RTL: `tmv.sv`, `gdr_mixer.sv`, `pkm_router.sv`, `ddr3_expert_fetch.sv`, `expert_acc.sv`, `fx_ops.sv`, `fx_norm_quant.sv`, `young_match.sv`, `aa_layer.sv`, `pcie_dma_mover.sv`, `pcie3_txs_shim.sv`, `aa_rx_fifo.sv`, `sdp_ram.sv` |
| `hw/sim/` | Bit-exact Icarus Verilog testbenches (`tb_*.sv`), vector generators (`gen_*.py`), and regression runner (`run_all.sh`) |
| `hw/board/` | PCIe Gen3 x8 / Gen2 board wrappers (`aa_board.sv`, `aa_host.sv`), Qsys/Quartus scripts, AVX2/OpenMP C DMA engine (`aa_pcie.c`, `aa_multi.c`), weight packer (`aa_pack.py`), live HTTP server (`aa_server.py`), and `SCALING.md` |
| `aa/` | PyTorch model with fake quantisation (`model.py`), bit-exact integer golden reference (`intref.py`), training/SFT/sleep loops (`train.py`, `sft.py`, `sleep.py`), on-card young-neuron reference (`young_card.py`, `young_host.py`), resource/state studies (`budget.py`, `statebits.py`), and evals |
| `scripts/` | Continual-learning cycle drivers (`local_learn.py`, `days_cycle.py`, `run_card_cycle.py`), prompt-cache & speculative-decoding benchmarks |

## Quick Start & Verification (No FPGA or Weights Needed)

### 1. Run standalone Icarus Verilog PCIe/DMA RTL simulations

```sh
iverilog -g2012 -I hw/rtl -o /tmp/tb_shim hw/sim/tb_pcie3_shim.sv hw/rtl/pcie3_txs_shim.sv hw/rtl/sdp_ram.sv && vvp /tmp/tb_shim
iverilog -g2012 -I hw/rtl -o /tmp/tb_dma  hw/sim/tb_pcie_dma.sv  hw/rtl/pcie_dma_mover.sv hw/rtl/sdp_ram.sv && vvp /tmp/tb_dma
iverilog -g2012 -I hw/rtl -o /tmp/tb_d2h  hw/sim/tb_dma_d2h.sv   hw/rtl/pcie_dma_mover.sv hw/rtl/sdp_ram.sv && vvp /tmp/tb_d2h
```

### 2. Compile the AVX2/OpenMP host PCIe/DMA engines

```sh
cc -O3 -mavx2 -mfma -fopenmp -o /tmp/aa_pcie  hw/board/aa_pcie.c  -lm
cc -O3 -mavx2 -mfma -fopenmp -o /tmp/aa_multi hw/board/aa_multi.c -lm
```

### 3. Run Python + RTL golden-model checks (requires PyTorch + NumPy + `iverilog`)

```sh
python3 -m aa.budget                      # M20K SRAM budget calculator for Stratix V
PY=python3 ./hw/sim/run_all.sh            # runs fx_ops, expert_acc, ddr3_expert_fetch, young_match (+ real checkpoint suites if AA_DATA_DIR is populated)
```

## Known Limits

- **Timing closure on the full 94%-ALM Gen3 + Young + D2H image (`0xAA06_0007`):** Lowering the EMIF/engine clock from DDR3-1600 (200 MHz) to DDR3-1333 (166.667 MHz) cut worst-case Slow-100 °C `pll1` setup slack from `-2.20 ns` to `-0.881 ns` (`hold TNS = 0`), passing 9/9 cross-slice and 3/3 young-neuron bit-exact checks at 29–39 °C; however, because Slow-100 °C STA is not closed, bitstreams are loaded to volatile SRAM over JTAG only (never written to flash). Standalone compute blocks (`tmv` + `pkm_router` + `gdr_head` + `expert_acc` + `ddr3_expert_fetch`) close all 4 corners above 250 MHz (`TNS = 0.000`).
- **Model weights & datasets are not redistributed:** Code, RTL, simulation harnesses, and training/packing scripts are included; corpora and checkpoints stay outside git.
- **Quartus Stratix V PCIe build prerequisites:** Building full PCIe card bitstreams requires Quartus Prime Standard 25.1 plus external Storey Peak board support files noted in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
