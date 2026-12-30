"""Host side of the card's young neurons: the card's per-layer trace plus the error at the output become
DDR3 writes (bucket beats, key beats, value rows) that the next token already uses.

The decisions are those of scripts/local_learn.Learner.grow in card mode (rule young, bmode slot, card,
bcap), so the recall measured there (60/80 verbatim, web +0.003, layers 6-16) carries over:

  * a young neuron that fired moves against the error:  V += sr(-lr * w * err / scale), int4 -7..7
  * a token the model got wrong, that no young neuron already matches to theta_new, gives birth to one:
    key = make_key(its query), filed under each of its 4 router buckets that still has room (BCAP per
    bucket beat), value sr(-lr * err / scale)

Updates are batched per sequence like Learner.step: the host reads the trace after each token, keeps
the records, and calls YoungHost.step(records) at the end of the sequence. Numpy only (the build server
runs the card daemon without torch); sr is injected so a check can share the reference's random stream.

Card memory (word = one 512-bit DDR3 beat, card-local layer L):
  bucket beat   young_base + L*young_stride + bucket        bucket = head << 18 | top slot
                bits [3:0] n, entry j at 32 + 36 j = {ks 16, idx 20}
  key beats     young_base + L*young_stride + 2^20 + 8 idx + r   lane l byte = k8[64 r + l]
  value row     L*ddr_layer_stride + ((2^18 + idx) << stride_log2) + b, the expert row format
  trace         trace_base + 32 L: 16 beats of qc>>2 int16 (beat 2r+h lane l = dim 64r+32h+l), then
                meta {w 4x20 @208, idx 4x20 @128, cmax @96, n_hit @88, n_cand @80, buckets 4x20 @0}
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ONE = 1 << 16
KS_BITS = 22
BCAP = 13
YSLOT0 = 1 << 18
YKEY_OFF = 1 << 20
TRACE_BEATS = 17
TRACE_STRIDE = 32
NB = 4


def fscale(x, bits=12):
    """Same as aa.intref.fscale: positive scale -> (mant, shift), x ~= mant / 2**shift."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    return np.round(m * (1 << bits)).astype(np.int64), (bits - e).astype(np.int64)


def beat_words(v: int) -> list[int]:
    return [(v >> (32 * j)) & 0xFFFFFFFF for j in range(16)]


def words_beat(w) -> int:
    return sum(int(x) << (32 * j) for j, x in enumerate(w))


def sfield(v: int, lo: int, bits: int) -> int:
    x = (v >> lo) & ((1 << bits) - 1)
    return x - (1 << bits) if x >> (bits - 1) else x


@dataclass
class Trace:
    q16: np.ndarray            # [D] int, qc >> 2
    buckets: np.ndarray        # [4] int
    n_cand: int
    n_hit: int
    cmax: int                  # best cosine checked, F16; -1 if none
    idx: np.ndarray            # [4] int (0 where unfilled)
    w: np.ndarray              # [4] int F16 gate (0 where unfilled)


def parse_trace_u32(words, d: int = 512) -> Trace:
    """Fast vectorized parse of 17 beats x 16 u32 (YTRACE / LEARN_BIN order) -> Trace."""
    w = np.asarray(words, dtype="<u4")
    assert w.size == TRACE_BEATS * 16, w.size
    q16 = w[:16 * (d // 32)].view("<i2").astype(np.int64)
    m = w[16 * 16:].astype(np.uint64)
    # word indices inside beat 16 (little-endian 32-bit words):
    # bits [79:0]   = 4 x 20-bit buckets (words 0..2)
    # bits [87:80]  = n_cand (word 2 >> 16)
    # bits [95:88]  = n_hit  (word 2 >> 24)
    # bits [127:96] = cmax   (word 3, signed int32)
    # bits [207:128]= 4 x 20-bit idx (words 4..6)
    # bits [287:208]= 4 x 20-bit w   (words 6..8)
    lo80 = int(m[0]) | (int(m[1]) << 32) | ((int(m[2]) & 0xFFFF) << 64)
    cmax = int(w[16 * 16 + 3].view("<i4"))
    iw = int(m[4]) | (int(m[5]) << 32) | (int(m[6]) << 64) | (int(m[7]) << 96) | (int(m[8]) << 128)
    return Trace(
        q16=q16,
        buckets=np.array([(lo80 >> (20 * h)) & 0xFFFFF for h in range(NB)], dtype=np.int64),
        n_cand=int((m[2] >> 16) & 0xFF),
        n_hit=int((m[2] >> 24) & 0xFF),
        cmax=cmax,
        idx=np.array([(iw >> (20 * k)) & 0xFFFFF for k in range(4)], dtype=np.int64),
        w=np.array([(iw >> (80 + 20 * k)) & 0xFFFFF for k in range(4)], dtype=np.int64),
    )


def parse_learn_bin(path: str):
    """Read LEARN_BIN output file -> (errs [n-1, d] f32, wrong [n-1] bool, trs [n-1] list of {card: {li: Trace}})."""
    raw = np.fromfile(path, dtype="<u4")
    if raw.size < 6 or int(raw[0]) != 0xAA4C524E:
        raise ValueError(f"bad LEARN_BIN header in {path}")
    n_tok, d, n_cards, nl, n_act = (int(raw[i]) for i in range(1, 6))
    masks = [int(raw[6 + k]) for k in range(n_cards)]
    active = [(k, l) for k in range(n_cards) for l in range(nl) if (masks[k] >> l) & 1]
    assert len(active) == n_act, (len(active), n_act)
    off = 6 + n_cards
    rec_u32 = d + 1 + n_act * TRACE_BEATS * 16
    body = raw[off:].reshape(n_tok, rec_u32)
    errs = body[:n_tok - 1, :d].view("<f4").copy()
    wrong = body[:n_tok - 1, d].astype(bool)
    tr_raw = body[:n_tok - 1, d + 1:].reshape(n_tok - 1, n_act, TRACE_BEATS * 16)
    trs = []
    for t in range(n_tok - 1):
        dt = {}
        for ai, (k, l) in enumerate(active):
            dt.setdefault(k, {})[l] = parse_trace_u32(tr_raw[t, ai], d)
        trs.append(dt)
    return errs, wrong, trs


def parse_trace(words, d: int = 512) -> Trace:
    """17 beats x 16 u32 (YTRACE order) -> Trace."""
    return parse_trace_u32(words, d)


def make_key_q16(q16: np.ndarray):
    """aa.young_card.make_key from the trace's qc >> 2: [N, D] -> k8 [N, D] int, ks [N] int."""
    q16 = np.asarray(q16, dtype=np.int64)
    m = np.maximum(np.abs(q16).max(-1), 1)
    k8 = np.round(q16.astype(np.float64) * 127 / m[:, None]).astype(np.int64)
    n = np.maximum(np.linalg.norm(k8.astype(np.float64), axis=-1), 1e-9)
    ks = np.round(float(1 << KS_BITS) / n).astype(np.int64)
    return k8, ks


def head_err(h: np.ndarray, norm_w: np.ndarray, emb: np.ndarray, target: int, eps: float = 1e-6):
    """Error at the final residual for one token: d CE(lm_head(RMSNorm(h)), target) / d h.
    Returns (err [D] float64, wrong: argmax != target). emb is the tied [V, D] embedding."""
    x = np.asarray(h, dtype=np.float64)
    r = 1.0 / np.sqrt(np.mean(x * x) + eps)
    n = x * r * norm_w
    logits = emb @ n
    p = np.exp(logits - logits.max())
    p /= p.sum()
    wrong = int(np.argmax(logits)) != int(target)
    p[target] -= 1.0
    gw = (p @ emb) * norm_w
    return r * gw - (r ** 3 / x.size) * x * float(gw @ x), wrong


@dataclass
class Layout:
    young_base: int
    young_stride: int
    ddr_layer_stride: int
    stride_log2: int = 3
    val_bits: int = 4


@dataclass
class YLayer:
    scale: float
    mant: int = 0
    sh: int = 0
    fill: dict = field(default_factory=dict)       # bucket -> [(ks, idx)]
    V: np.ndarray = None                             # [n, d] int
    K8: np.ndarray = None                            # [n, d] int (kept for checks and re-writes)
    KS: np.ndarray = None
    B: np.ndarray = None                             # [n, 4] buckets filed under (-1 = bucket was full)


class YoungHost:
    """layers: card-local layer -> row scale. Learner.grow's semantics, one sequence per step()."""

    def __init__(self, layout: Layout, scales: dict[int, float], d: int = 512, lr: float = 0.1,
                 theta_new: float = 0.85, bcap: int = BCAP, sr=None, seed: int = 0):
        self.lay, self.d, self.lr, self.theta_new, self.bcap = layout, d, lr, theta_new, bcap
        rng = np.random.default_rng(seed)
        # float32 throughout, like the torch reference (so a shared random stream gives identical rows)
        self.sr = sr or (lambda u: np.floor(u) + (rng.random(u.shape, dtype=np.float32) < (u - np.floor(u))))
        self.L = {}
        for li, sc in scales.items():
            m, s = fscale(sc)
            self.L[li] = YLayer(scale=float(sc), mant=int(m), sh=int(s), V=np.zeros((0, d), np.int64),
                                K8=np.zeros((0, d), np.int64), KS=np.zeros(0, np.int64),
                                B=np.zeros((0, NB), np.int64))

    # ---- addresses
    def a_bucket(self, li, b):
        return self.lay.young_base + li * self.lay.young_stride + int(b)

    def a_key(self, li, i):
        return self.lay.young_base + li * self.lay.young_stride + YKEY_OFF + 8 * int(i)

    def a_value(self, li, i):
        return li * self.lay.ddr_layer_stride + ((YSLOT0 + int(i)) << self.lay.stride_log2)

    # ---- beats
    def bucket_beat(self, ents) -> int:
        v = min(len(ents), 15)
        for j, (ks, i) in enumerate(ents[:self.bcap]):
            v |= ((int(ks) << 20) | int(i)) << (32 + 36 * j)
        return v

    def key_beats(self, k8) -> list[int]:
        raw = np.asarray(k8, dtype=np.int8).reshape(self.d // 64, 64)
        return [int.from_bytes(raw[r].tobytes(), "little") for r in range(self.d // 64)]

    def key_beats_u32(self, k8) -> np.ndarray:
        return np.asarray(k8, dtype=np.int8).reshape(self.d // 64, 64).view("<u4")

    def value_beats(self, L: YLayer, row) -> list[list[int]]:
        arr = self.value_beats_u32(L, row)
        return arr.tolist()

    def value_beats_u32(self, L: YLayer, row) -> np.ndarray:
        vb = self.lay.val_bits
        wbeats = self.d * vb // 512
        per = 32 // vb
        out = np.zeros((1 + wbeats, 16), dtype="<u4")
        out[0, 0] = ((L.sh & 0x3F) << 13) | (L.mant & 0x1FFF)
        u = (np.asarray(row, dtype=np.int64) & ((1 << vb) - 1)).astype(np.uint32).reshape(wbeats, 16, per)
        acc = np.zeros((wbeats, 16), dtype=np.uint32)
        for k in range(per):
            acc |= u[:, :, k] << (k * vb)
        out[1:] = acc
        return out

    # ---- learning
    def step(self, recs) -> list[tuple[int, list[int]]]:
        """recs: per token {'traces': {li: Trace}, 'err': [d] float, 'wrong': bool}, in sequence order.
        Applies one Learner.grow and returns the DDR3 writes (addr, 16 words) that make the card match."""
        err = np.stack([np.asarray(r["err"], dtype=np.float32) for r in recs])
        f32 = np.float32
        wrong = np.array([bool(r["wrong"]) for r in recs])
        writes = []
        for li in sorted(self.L):
            L = self.L[li]
            tr = [r["traces"][li] for r in recs]
            n0 = L.V.shape[0]
            covered = np.zeros(len(recs), bool)
            dirty = set()
            if n0:   # the card checked young neurons for these tokens: move the ones that fired
                delta = np.zeros((n0, self.d), f32)
                for t, x in enumerate(tr):
                    for k in range(4):
                        delta[int(x.idx[k])] += (f32(-self.lr) * f32(x.w[k] / ONE)) * err[t]
                hit = np.abs(delta).sum(-1) > 0
                if hit.any():
                    L.V[hit] = np.clip(L.V[hit] + self.sr(delta[hit] / f32(L.scale)), -7, 7)
                    dirty.update(np.nonzero(hit)[0].tolist())
                covered = np.array([x.cmax / ONE >= self.theta_new for x in tr])
            born = np.nonzero(wrong & ~covered)[0]
            nb_rows, keep = [], []
            pend = {}                                    # births already filed this step, per bucket
            for t in born:
                nb = tr[t].buckets.copy()
                for c in range(NB):
                    b = int(nb[c])
                    if len(L.fill.get(b, [])) + pend.get(b, 0) >= self.bcap:
                        nb[c] = -1
                    else:
                        pend[b] = pend.get(b, 0) + 1
                keep.append(bool((nb >= 0).any()))
                nb_rows.append(nb)
            born = born[np.array(keep, bool)] if len(born) else born
            nb_rows = [nb for nb, k in zip(nb_rows, keep) if k]
            if len(born):
                k8, ks = make_key_q16(np.stack([tr[t].q16 for t in born]))
                v = np.clip(self.sr((f32(-self.lr) * err[born]) / f32(L.scale)), -7, 7)
                for j, t in enumerate(born):
                    i = n0 + j
                    for b in nb_rows[j]:
                        if b >= 0:
                            L.fill.setdefault(int(b), []).append((int(ks[j]), i))
                    for r, kb in enumerate(self.key_beats(k8[j])):
                        writes.append((self.a_key(li, i) + r, beat_words(kb)))
                    dirty.add(i)
                L.K8 = np.concatenate([L.K8, k8])
                L.KS = np.concatenate([L.KS, ks])
                L.B = np.concatenate([L.B, np.stack(nb_rows)])
                L.V = np.concatenate([L.V, v.astype(np.int64)])
                for b in sorted({int(b) for nb in nb_rows for b in nb if b >= 0}):
                    writes.append((self.a_bucket(li, b), beat_words(self.bucket_beat(L.fill[b]))))
            L.V = L.V.astype(np.int64)
            for i in sorted(dirty):   # value rows last: a neuron is only findable once its bucket is written
                for b, w in enumerate(self.value_beats(L, L.V[i])):
                    writes.append((self.a_value(li, i) + b, w))
        return writes

    def n_rows(self) -> int:
        return sum(L.V.shape[0] for L in self.L.values())

    def clear(self) -> list[tuple[int, int]]:
        """After sleep: forget every young neuron. Returns (addr, n_beats) ranges to zero (the used buckets)."""
        out = []
        for li, L in self.L.items():
            out += [(self.a_bucket(li, b), 1) for b in sorted(L.fill)]
            self.L[li] = YLayer(scale=L.scale, mant=L.mant, sh=L.sh, V=np.zeros((0, self.d), np.int64),
                                K8=np.zeros((0, self.d), np.int64), KS=np.zeros(0, np.int64),
                                B=np.zeros((0, NB), np.int64))
        return out


def write_records(path, writes):
    """YWR file: records {u32 addr, u32 beat[16]}."""
    a = np.zeros((len(writes), 17), dtype="<u4")
    for j, (ad, w) in enumerate(writes):
        a[j, 0] = ad
        a[j, 1:] = w
    a.tofile(path)
