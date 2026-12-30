"""Pack a trained Awake-Asleep checkpoint (e.g. e2-t4, 6 layers, D=512, PK=512, int4 experts)
into binary bundles for hw/board/aa_pcie.c on the Catapult v2 FPGA card.

Outputs in --out:
  meta.json          model/hardware parameters and DDR3 layout
  static.bin         BAR0 write stream for all 6 layers (tmv weights/scales, norms, LUTs, taps)
  verify_slots.bin   sparse DDR3 expert beats touched by --ntok validation tokens (<2 MB)
  verify_toks.bin    golden x_in and post-layer-5 x_out (F16 int32) for bit-exact FPGA check
  experts_full.bin   (with --full) ALL 6 x 262,144 int4 experts (5 beats/slot = ~480 MB)
  emb_head.npz       (with --full) intref embedding + final norm + lm_head for live generation

Multi-card (e4, 18 layers = 3 cards x 6): --layers A:B packs only model layers A..B-1 as card
layers 0..B-A-1. verify_toks then holds the residual stream entering layer A and leaving layer
B-1 of the FULL model's integer reference, so verifying each card's slice on its own proves the
chain bit-exact: slice k's golden input is slice k-1's golden output. Every slice carries the
same emb_head so any card's daemon can do host-side embedding / lm_head.
"""
import argparse
import json
import math
import os
import struct
import time
import numpy as np
import torch

import aa.intref as I
import aa.statebits as SB_MOD
from aa.model import AwakeAsleep, Config
from aa.train import ROOT


def pack_trits_word(trits):
    t = np.zeros(25, dtype=np.int64)
    t[:len(trits)] = trits
    w = 0
    for b in range(5):
        byte = sum(int(t[5 * b + i] + 1) * (3 ** i) for i in range(5))
        w |= byte << (8 * b)
    return w


def pack_experts_vec(w_arr, mant_arr, sh_arr, val_bits):
    """Vectorized packing of [N, D] expert rows into [N, 1 + WBEATS, 16] uint32 little-endian words."""
    n, d = w_arr.shape
    wbeats = (d * val_bits) // 512
    burst_b = 1 + wbeats
    out = np.zeros((n, burst_b, 16), dtype=np.uint32)
    # Beat 0 word 0: {sh[5:0] << 13 | mant[12:0]}
    out[:, 0, 0] = ((sh_arr.astype(np.uint32) & 0x3F) << 13) | (mant_arr.astype(np.uint32) & 0x1FFF)
    mask = (1 << val_bits) - 1
    elems_per_u32 = 32 // val_bits
    w_u = (w_arr.astype(np.int32) & mask).astype(np.uint32).reshape(n, wbeats, 16, elems_per_u32)
    acc = np.zeros((n, wbeats, 16), dtype=np.uint32)
    for k in range(elems_per_u32):
        acc |= w_u[..., k] << (k * val_bits)
    out[:, 1:, :] = acc
    return out


class BarWriter:
    """Emit compact BAR0 write records: (op_addr, count, uint32[count]).
    bit 31 = 0 -> write every word to word_addr; bit 31 = 1 -> alternate word_addr / word_addr+1.
    """
    def __init__(self, path):
        self.f = open(path, "wb")
        self.nwords = 0

    def reg(self, word_addr, val):
        self.f.write(struct.pack("<III", word_addr, 1, int(val) & 0xFFFFFFFF))
        self.nwords += 1

    def stream(self, word_addr, vals, alt=False):
        arr = np.asarray(vals, dtype="<u4").reshape(-1)
        op = (word_addr | 0x80000000) if alt else word_addr
        self.f.write(struct.pack("<II", op, len(arr)))
        self.f.write(arr.tobytes())
        self.nwords += len(arr)

    def close(self):
        self.f.write(struct.pack("<II", 0xFFFFFFFF, 0))
        self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="e2-t4")
    ap.add_argument("--units", type=int, default=64)
    ap.add_argument("--sb", type=int, default=10)
    ap.add_argument("--ntok", type=int, default=16)
    ap.add_argument("--full", action="store_true", help="also export all 6x262k experts + emb/head")
    ap.add_argument("--out", default="./work/scratch/e2t4_fpga")
    ap.add_argument("--layers", default=None,
                    help="A:B = pack model layers A..B-1 as one card's slice (default: all)")
    ap.add_argument("--young", action="store_true",
                    help="double the DDR layer stride so young-neuron value rows fit at slot 2^18+idx (v6 image)")
    ap.add_argument("--e6", action="store_true", help="include tokenizer and base digest for E6")
    ap.add_argument("--card-layers", type=int, default=6,
                    help="layers the bitstream implements (aa_card NLAYERS); a slice must match")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    c = model.c

    im = SB_MOD.Probe(model)
    im.rows = True
    im.bits = a.sb
    im.clipped = 0
    im.peak = [np.zeros(c.n_head, dtype=np.int64) for _ in im.layers]

    D, H, DK, DV = c.d, c.n_head, c.dk, c.dv
    RH, DQ, PK, P = c.r_heads, c.dq, c.pk, c.per_head
    NL_MODEL, VB, U = c.n_layer, c.val_bits, a.units
    LA, LB = (int(v) for v in a.layers.split(":")) if a.layers else (0, NL_MODEL)
    assert 0 <= LA < LB <= NL_MODEL, f"--layers {a.layers} outside 0:{NL_MODEL}"
    NL = LB - LA                         # layers on this card, indexed 0..NL-1 on the card
    if NL != a.card_layers:
        raise SystemExit(f"slice {LA}:{LB} has {NL} layers but the card implements {a.card_layers}")
    LAYERS = range(LA, LB)               # model layer indices packed into this bundle

    wbeats = (D * VB) // 512
    burst_b = 1 + wbeats
    stride_log2 = math.ceil(math.log2(burst_b))
    ddr_layer_stride = (PK * PK) << stride_log2
    if a.young:
        ddr_layer_stride *= 2   # rows [PK^2, 2*PK^2) hold young-neuron values (aa_layer YSLOT0)

    # ---- 1. Run golden multi-layer integer reference on --ntok real validation tokens
    args = json.load(open(f"{ROOT}/runs/{a.run}/meta.json"))["args"]
    val = np.memmap(args.get("val", f"{ROOT}/data/val.bin"), dtype=np.uint16, mode="r")
    idx = np.asarray(val[1000:1000 + a.ntok], dtype=np.int64)[None]
    e = im.emb
    x = I.rsr(e.w[idx] * e.mant[idx][..., None], e.sh[idx][..., None] - I.FX)
    x_in = x[0].astype(np.int32).copy()

    layer_slots = []
    for li in range(LB):                 # run the full model up to the slice's end
        if li == LA:
            x_in = x[0].astype(np.int32).copy()
        L = im.layers[li]
        x = x + im.mixer(L, x)
        m_out, slots = im.memory(L, x)
        x = x + m_out
        if li >= LA:
            layer_slots.append(slots)
    x_out = x[0].astype(np.int32).copy()

    # ---- 2. Pack static.bin (all 6 layers' tmv weights/scales, norms, LUTs, conv taps/onorm)
    nw_d = math.ceil(D / 25)
    nw_o = math.ceil((H * DV) / 25)
    nw_h = math.ceil((DQ // 2) / 25)

    w_by_u = [[] for _ in range(U)]
    s_by_u = [[] for _ in range(U)]
    for li in LAYERS:
        L = im.layers[li]
        mats = [
            (L["q"], nw_d), (L["k"], nw_d), (L["v"], nw_d), (L["g"], nw_d),
            (L["a"], nw_d), (L["b"], nw_d), (L["o"], nw_o), (L["query"], nw_d),
        ]
        for half in (0, 1):
            for rh in range(RH):
                mats.append((L["sk"][half][rh], nw_h))
        for lin, nw in mats:
            rows, cols = lin.w.shape
            nl = math.ceil(rows / U)
            for u in range(U):
                for lr in range(nl):
                    r = u + U * lr
                    tr = lin.w[r] if r < rows else np.zeros(cols, dtype=np.int64)
                    m, s = (int(lin.mant[r]), int(lin.sh[r])) if r < rows else (0, 0)
                    s_by_u[u].append((s << 13) | m)
                    for j in range(nw):
                        wd = pack_trits_word(tr[25 * j:25 * j + 25])
                        w_by_u[u].append(wd & 0xFFFFFFFF)
                        w_by_u[u].append((wd >> 32) & 0xFF)

    bw = BarWriter(f"{a.out}/static.bin")
    bw.reg(0x0012, 0)                  # DDR_BASE = 0
    bw.reg(0x0013, ddr_layer_stride)   # DDR_LAYER_STRIDE
    for u in range(U):
        bw.reg(0x0014, u); bw.reg(0x0015, 0)
        bw.stream(0x1000, w_by_u[u], alt=True)
    for u in range(U):
        bw.reg(0x0016, u); bw.reg(0x0017, 0)
        bw.stream(0x2000, s_by_u[u], alt=False)
    for li in LAYERS:
        L = im.layers[li]
        bw.reg(0x0011, li - LA)
        bw.reg(0x0018, 0x00000)
        bw.stream(0x2800, L["n1"].astype(np.int32) & 0xFFFF)
        bw.reg(0x0018, 0x10000)
        bw.stream(0x2800, L["n2"].astype(np.int32) & 0xFFFF)
    # Shared LUTs (0=silu20, 1=silu16, 2=sigmoid, 3=exp)
    t_exp = I.T_EXP.copy()
    t_exp[1026:] = 0
    bw.reg(0x0011, 0)
    for sel, tbl in ((0, I.T_SILU[I.MX]), (1, I.T_SILU[I.FX]), (2, I.T_SIGMOID), (3, t_exp)):
        bw.reg(0x0019, sel << 16)
        bw.stream(0x2C00, tbl[:2049].astype(np.int32) & 0x3FFFFFF)
    # Per-layer decay LUTs + conv taps + onorm
    for li in LAYERS:
        L = im.layers[li]
        bw.reg(0x0011, li - LA)
        for h in range(H):
            bw.reg(0x0019, (4 << 16) | (h << 12))
            bw.stream(0x2C00, L["decay"][h, :2049].astype(np.int32) & 0x3FFFFFF)
        for sel, key in ((0, "cq"), (1, "ck"), (2, "cv")):
            for h in range(H):
                bw.reg(0x001A, (sel << 16) | (h << 12))
                words = []
                for j in range(DV):
                    w = L[key][h * DV + j]
                    wd = sum((int(w[k]) & 0xFFFF) << (16 * k) for k in range(4))
                    words.append(wd & 0xFFFFFFFF)
                    words.append((wd >> 32) & 0xFFFFFFFF)
                bw.stream(0x3000, words, alt=True)
        bw.reg(0x001A, 3 << 16)
        words = []
        for j in range(DV):
            words.append(int(L["onorm"][j]) & 0xFFFF)
            words.append(0)
        bw.stream(0x3000, words, alt=True)
    bw.close()

    # ---- 3. Write verify_toks.bin and sparse verify_slots.bin
    with open(f"{a.out}/verify_toks.bin", "wb") as f:
        f.write(struct.pack("<III", 0xAA544F4B, a.ntok, D))
        f.write(x_in.astype("<i4").tobytes())
        f.write(x_out.astype("<i4").tobytes())

    sparse_recs = []
    for ci, li in enumerate(LAYERS):
        V = im.layers[li]["values"]
        uniq = np.array(sorted(set(int(s) for s in layer_slots[ci].reshape(-1))), dtype=np.int64)
        packed = pack_experts_vec(V.w[uniq], V.mant[uniq], V.sh[uniq], VB)
        addrs = (ci * ddr_layer_stride + (uniq << stride_log2)).astype("<u4")
        sparse_recs.append((addrs, packed))
    n_sparse = sum(len(x[0]) for x in sparse_recs)
    with open(f"{a.out}/verify_slots.bin", "wb") as f:
        f.write(struct.pack("<IIII", 0xAA455850, burst_b, n_sparse, ddr_layer_stride))
        for addrs, packed in sparse_recs:
            # Interleave [1 uint32 addr + burst_b*16 uint32 data] per slot
            flat = np.empty((len(addrs), 1 + burst_b * 16), dtype="<u4")
            flat[:, 0] = addrs
            flat[:, 1:] = packed.reshape(len(addrs), -1)
            f.write(flat.tobytes())

    # ---- 4. Optional full 6-layer expert table + embedding/head for live FPGA text generation!
    if a.full:
        n_total = NL * PK * PK
        with open(f"{a.out}/experts_full.bin", "wb") as f:
            f.write(struct.pack("<IIII", 0xAA455850, burst_b, n_total, ddr_layer_stride))
            chunk = 8192
            for ci, li in enumerate(LAYERS):
                V = im.layers[li]["values"]
                for s0 in range(0, PK * PK, chunk):
                    s1 = min(s0 + chunk, PK * PK)
                    sl = np.arange(s0, s1, dtype=np.int64)
                    packed = pack_experts_vec(V.w[s0:s1], V.mant[s0:s1], V.sh[s0:s1], VB)
                    flat = np.empty((s1 - s0, 1 + burst_b * 16), dtype="<u4")
                    flat[:, 0] = (ci * ddr_layer_stride + (sl << stride_log2)).astype("<u4")
                    flat[:, 1:] = packed.reshape(s1 - s0, -1)
                    f.write(flat.tobytes())
        # Save tied int8 embedding + final RMSNorm for host-side token I/O (both .npz and fast C .bin)
        np.savez(
            f"{a.out}/emb_head.npz",
            emb_w=im.emb.w.astype(np.int8),
            emb_mant=im.emb.mant.astype(np.int32),
            emb_sh=im.emb.sh.astype(np.int32),
            norm_f=im.norm.astype(np.int32),
        )
        with open(f"{a.out}/emb_head.bin", "wb") as f:
            vsz, dd = im.emb.w.shape
            w_scale = (im.emb.mant.astype(np.float32) *
                       np.ldexp(np.ones(vsz, dtype=np.float32), -im.emb.sh.astype(np.int32)))
            f.write(struct.pack("<III", 0xAA454D42, vsz, dd))
            f.write(im.norm.astype("<i4").tobytes())
            f.write(im.emb.w.astype(np.int8).tobytes())
            f.write(w_scale.astype("<f4").tobytes())
            f.write(im.emb.mant.astype("<i4").tobytes())
            f.write(im.emb.sh.astype("<i4").tobytes())

    meta = dict(
        run=a.run, nlayers=NL, model_layers=NL_MODEL, layer_range=[LA, LB], d=D, h=H, dk=DK, dv=DV, r_heads=RH, dq=DQ, pk=PK, p=P,
        units=U, sb=a.sb, val_bits=VB, burst_beats=burst_b, stride_log2=stride_log2,
        ddr_layer_stride=ddr_layer_stride, young=bool(a.young), ntok_verify=a.ntok, n_sparse_slots=n_sparse,
        static_words=bw.nwords, tmv_w_per_unit=len(w_by_u[0]) // 2, tmv_s_per_unit=len(s_by_u[0]),
        val_tokens=idx[0].tolist(),
    )
    if a.e6:
        import shutil
        import hashlib
        tok = f"{ROOT}/tok/bpe16k-v2.json"
        with open(f"{ROOT}/runs/{a.run}/ckpt.pt", "rb") as fh:
            meta["checkpoint_sha256"] = hashlib.file_digest(fh, "sha256").hexdigest()
        shutil.copyfile(tok, f"{a.out}/tokenizer.json")
        vocab = json.load(open(tok))["model"]["vocab"]
        arr = [""] * len(vocab)
        for token, tid in vocab.items():
            arr[tid] = token.replace("Ġ", " ").replace("Ċ", "\n")
        with open(f"{a.out}/vocab.json", "w") as f:
            json.dump(arr, f)
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=2)
    print(f"Packed {a.run} -> {a.out} in {time.time() - t0:.1f}s "
          f"(static={bw.nwords*4/1e6:.2f} MB, sparse={n_sparse} slots, full={a.full})")


if __name__ == "__main__":
    main()
