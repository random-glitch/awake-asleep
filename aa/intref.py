"""Integer reference of Awake-Asleep design A: the arithmetic the FPGA engine must reproduce bit for bit.

    python -m aa.intref --run p0-toy --windows 8      # compare with the float model on held-out text

Every value between operations is an int64 numpy array in fixed point. Activations carry
FX = 16 fractional bits ("F16") unless a comment says otherwise; inside the mixer, q, k, v and
the output carry MX = 20 and the state 24, because small values there lost too much at F16. Rules:

- Rounding is round-half-up: add half, then arithmetic shift right (rsr), or rdiv for division.
- Matrix products of small integers are done in float64 BLAS only where every partial sum stays
  below 2^53, so they are exact; the result is the same as an integer adder tree.
- Per-row float scales are stored as a 12-bit mantissa and a shift (fscale).
- sigmoid, silu and the per-head decay are piecewise-linear tables over [-16, 16) in 1/64 steps.
- Ties in a router's top-k go to the lower index (cell, sub-key, or candidate in row-major order).
- Product-key router: ternary sub-keys scored via tmv (plain_codes on q-half), scores F16,
  top-P per half, then top-P of the P*P pair sums, gates = softmax over those P scores via an exp table (F16).

Known differences from the float model (all small, measured by main()): activation codes
round at exact halves differently, the output head and embedding are int8 per row here but
float in training, and the tables clamp outside [-16, 16).
"""
import argparse
import json
import math

import numpy as np
import torch

import aa.model as M
from aa.model import AwakeAsleep, Config

FX = 16
MX = 20                            # mixer internals
C127 = round(2 ** 20 / 127)        # 1/127 in F20
EPS32 = round(1e-6 * 2 ** 32)      # RMSNorm eps in F32
LUT_LO, LUT_HI, LUT_RES = -16, 16, 6   # tables cover [-16, 16) in 1/64 steps
N_LUT = (LUT_HI - LUT_LO) << LUT_RES
LIMIT = 1 << 62
F64_EXACT = 1 << 53


# ---------------------------------------------------------------- integer helpers

def chk(a, limit=LIMIT):
    m = int(np.abs(a).max(initial=0))
    if m >= limit:
        raise OverflowError(f"value {m} reaches 2^{math.log2(limit):.0f}")
    return a


def rsr(v, s):
    """Round-half-up arithmetic shift right by s (int or array). s <= 0 shifts left."""
    v = chk(np.asarray(v, dtype=np.int64))
    s = np.asarray(s, dtype=np.int64)
    pos = np.maximum(s, 0)
    half = np.where(pos > 0, np.left_shift(np.int64(1), np.maximum(pos - 1, 0)), 0)
    right = (v + half) >> pos
    if (s >= 0).all():
        return right
    return chk(np.where(s > 0, right, v << np.maximum(-s, 0)))


def rdiv(n, d):
    """round(n / d), halves up; d > 0."""
    n = chk(np.asarray(n, dtype=np.int64), LIMIT >> 1)
    d = np.asarray(d, dtype=np.int64)
    return (2 * n + d) // (2 * d)


def isqrt(n):
    n = np.asarray(n, dtype=np.int64)
    r = np.floor(np.sqrt(n.astype(np.float64))).astype(np.int64)
    for _ in range(2):
        r = np.where(r * r > n, r - 1, r)
        r = np.where((r + 1) * (r + 1) <= n, r + 1, r)
    return r


def imatmul(a, b):
    """Exact integer a @ b via float64 BLAS, checked to stay inside float64's exact range."""
    bound = np.abs(a).max(initial=0).astype(np.float64) * np.abs(b).max(initial=0) * a.shape[-1]
    if bound >= F64_EXACT:
        raise OverflowError("product may leave float64's exact range")
    return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)


def fscale(x, bits=12):
    """Positive scales -> (mant, shift) with x ~= mant / 2**shift and mant in [2^(bits-1), 2^bits]."""
    m, e = np.frexp(np.asarray(x, dtype=np.float64))
    return np.round(m * (1 << bits)).astype(np.int64), (bits - e).astype(np.int64)


def make_lut(f, out_frac=FX):
    xs = LUT_LO + np.arange(N_LUT + 1) / (1 << LUT_RES)
    return np.round(f(xs) * (1 << out_frac)).astype(np.int64)


def lut(x, table, frac=FX):
    """Piecewise-linear lookup of x (frac fractional bits), clamped to [-16, 16)."""
    st = frac - LUT_RES
    t = np.clip(x - (LUT_LO << frac), 0, (N_LUT << st) - 1)
    i, fr = t >> st, t & ((1 << st) - 1)
    a, b = table[..., i], table[..., i + 1]
    return a + rsr((b - a) * fr, st)


T_SIGMOID = make_lut(lambda z: 1 / (1 + np.exp(-z)))
T_EXP = make_lut(np.exp)            # used on [-16, 0] only (softmax after subtracting the max)
T_SILU = {f: make_lut(lambda z: z / (1 + np.exp(-z)), f) for f in (FX, MX)}


def silu(x, frac=FX):
    """In and out with the same number of fractional bits."""
    return np.where(x >= LUT_HI << frac, x, np.where(x < LUT_LO << frac, 0, lut(x, T_SILU[frac], frac)))


# ---------------------------------------------------------------- quantised building blocks

def act_codes(u):
    """Per-token absmax int8 codes of any fixed-point vector. Returns codes and amax (same format as u)."""
    amax = np.abs(u).max(-1, keepdims=True)
    return np.clip(rdiv(127 * u, np.maximum(amax, 1)), -127, 127), amax


def act_scale(amax_f16):
    """amax/127 in F24: the per-token factor a linear layer multiplies its sums by."""
    return rsr(amax_f16 * C127, 12)


def plain_codes(x):
    codes, amax = act_codes(x)
    return codes, act_scale(amax)


def norm_codes(x, w12):
    """RMSNorm(x) * w, then int8 codes. The norm's 1/rms only changes the scale, so the codes come
    straight from x * w and 1/rms goes into the scale. x F16, w F12."""
    ms = (x * x).sum(-1, keepdims=True) // x.shape[-1]     # F32
    r = isqrt(ms + EPS32)                                  # F16
    codes, amax_u = act_codes(x * w12)                     # x*w is F28
    amax_n = rdiv(amax_u << 4, r)                          # F28 / F16 = F12, then F16
    return codes, act_scale(amax_n)


def rms_norm(x, w12, frac=FX):
    """Full RMSNorm, used where the result is not fed straight to a linear layer. Out F16."""
    ms = (x * x).sum(-1, keepdims=True) // x.shape[-1]     # 2*frac
    r = isqrt(ms + round(1e-6 * 2 ** (2 * frac)))           # frac
    return rdiv((x * w12) << 4, r)


class ILin:
    """Linear layer with ternary, int4, or int8 weights and a per-row scale."""

    def __init__(self, w, kind="ternary"):
        w = w.detach().float().cpu()
        if kind == "ternary":  # same ops as model.ternary, so the trits match exactly
            s = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
            q = (w / s).round().clamp(-1, 1)
        elif kind == "int4":   # same ops as model.int4, symmetric -7..7
            s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7
            q = (w / s).round().clamp(-7, 7)
        else:
            s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127
            q = (w / s).round().clamp(-127, 127)
        self.w = q.numpy().astype(np.int64)
        self.mant, self.sh = fscale(s.squeeze(-1).double().numpy())

    def __call__(self, codes, ka, frac=FX):
        acc = imatmul(codes, self.w.T)                       # exact sums
        return rsr(acc * self.mant * ka, self.sh + 24 - frac)  # sums * row scale * act scale


def q12(t):
    return np.round(t.detach().double().cpu().numpy() * 4096).astype(np.int64)


# ---------------------------------------------------------------- the model

class IntModel:
    def __init__(self, model: AwakeAsleep):
        c = self.c = model.c
        self.emb = ILin(model.emb.weight, kind="int8")
        self.norm = q12(model.norm.w)
        self.layers = []
        for i, b in enumerate(model.blocks):
            mx, mem = b.mix, b.mem
            L = {"n1": q12(b.n1.w), "n2": q12(b.n2.w), "onorm": q12(mx.onorm.w)}
            for n in "qkvabgo":
                L[n] = ILin(getattr(mx, n).weight)
            if c.conv:
                for n in ("cq", "ck", "cv"):  # depthwise taps, Q14
                    L[n] = np.round(getattr(mx, n).conv.weight[:, 0].detach().double().cpu().numpy()
                                    * (1 << 14)).astype(np.int64)
            A = mx.A_log.detach().double().exp().cpu().numpy()
            dtb = mx.dt_bias.detach().double().cpu().numpy()
            L["decay"] = np.stack([make_lut(lambda z, A=A[h], d=dtb[h]: np.exp(-A * np.logaddexp(0, z + d)), 24)
                                   for h in range(c.n_head)])   # per head, F24
            L["query"] = ILin(mem.query.weight)
            if c.router == "pkm":
                assert c.pk_keys == "ternary", "the card stores ternary sub-keys"
                L["sk"] = [[ILin(mem.subkeys[half, h]) for h in range(c.r_heads)] for half in (0, 1)]
            else:
                L["kc"] = mem.kc.cpu().numpy().astype(np.int64)
            L["values"] = ILin(mem.values, kind="int4" if c.val_bits == 4 else "ternary")
            self.layers.append(L)
        ii, jj = np.triu_indices(c.top, 1)
        self.ii, self.jj = ii, jj
        self.qscale = round(2 ** 16 / math.sqrt(c.dk))

    def store(self, L, S):
        """What the state RAM keeps between tokens. The reference keeps all of it; statebits.py
        overrides this to model a narrower RAM."""
        return S

    def conv(self, x, w):
        """Causal depthwise conv over time, then silu. x MX [B,T,C], w Q14 [C,K]."""
        K = w.shape[1]
        xp = np.pad(x, ((0, 0), (K - 1, 0), (0, 0)))
        acc = sum(xp[:, j:j + x.shape[1]] * w[:, j] for j in range(K))
        return silu(rsr(acc, 14), MX)

    def l2norm(self, x):
        """Unit vectors in F16 from any fixed-point input."""
        nrm = isqrt((x * x).sum(-1, keepdims=True))
        return rdiv(x << 16, np.maximum(nrm, 1))

    def mixer(self, L, x):
        c = self.c
        B, T, _ = x.shape
        H, dk, dv = c.n_head, c.dk, c.dv
        codes, ka = norm_codes(x, L["n1"])
        q, k, v = L["q"](codes, ka, MX), L["k"](codes, ka, MX), L["v"](codes, ka, MX)
        if c.conv:
            q, k, v = self.conv(q, L["cq"]), self.conv(k, L["ck"]), self.conv(v, L["cv"])
        q = rsr(self.l2norm(q.reshape(B, T, H, dk)) * self.qscale, 16)
        k = self.l2norm(k.reshape(B, T, H, dk))
        v = v.reshape(B, T, H, dv)
        beta = lut(L["b"](codes, ka), T_SIGMOID)                     # F16 [B,T,H]
        a = L["a"](codes, ka)
        dec = np.stack([lut(a[..., h], L["decay"][h]) for h in range(H)], -1)  # F24
        S = np.zeros((B, H, dk, dv), dtype=np.int64)                 # state, F24
        out = np.empty((B, T, H, dv), dtype=np.int64)
        for t in range(T):                                           # q, k F16; v, u, out MX
            S = rsr(S * dec[:, t, :, None, None], 24)
            kS = rsr(np.einsum("bhk,bhkv->bhv", k[:, t], S), 16 + 24 - MX)
            u = rsr((v[:, t] - kS) * beta[:, t, :, None], 16)
            S = self.store(L, S + rsr(k[:, t, :, :, None] * u[:, :, None, :], 16 + MX - 24))
            out[:, t] = rsr(np.einsum("bhk,bhkv->bhv", q[:, t], S), 16 + 24 - MX)
        o = rms_norm(out, L["onorm"], MX)
        o = rsr(o * silu(L["g"](codes, ka).reshape(B, T, H, dv)), 16)
        return L["o"](*plain_codes(o.reshape(B, T, H * dv)))

    def memory(self, L, x, chunk=512):
        c = self.c
        B, T, d = x.shape
        codes, ka = norm_codes(x.reshape(-1, d), L["n2"])
        q = L["query"](codes, ka).reshape(-1, c.r_heads, c.dq)                  # F16
        if c.router == "pkm":
            slot, gate = self.pkm_route(L, q)
        else:
            slot, gate = self.fly_route(L, q)
        return self.read(L, slot, gate, B, T, d, chunk)

    def pkm_route(self, L, q):
        """Product keys. Scores are tmv(plain_codes(q-half), subkeys), F16. Returns slots, gates F16."""
        c = self.c
        P, half = c.per_head, c.dq // 2
        slots, gates = [], []
        for h in range(c.r_heads):
            top = []
            for k, part in enumerate((q[:, h, :half], q[:, h, half:])):
                K = L["sk"][k][h]
                codes, ka = plain_codes(part)
                sc = K(codes, ka, FX)                                             # F16 [N, pk]
                i = np.argsort(-sc, axis=-1, kind="stable")[:, :P]                 # ties -> lower key
                top.append((np.take_along_axis(sc, i, -1), i))
            (v1, i1), (v2, i2) = top
            cand = (v1[:, :, None] + v2[:, None, :]).reshape(len(q), P * P)       # row-major pairs
            j = np.argsort(-cand, axis=-1, kind="stable")[:, :P]
            val = np.take_along_axis(cand, j, -1)                                  # F16, descending
            slots.append(np.take_along_axis(i1, j // P, -1) * c.pk + np.take_along_axis(i2, j % P, -1))
            z = val - val[:, :1]                                                   # <= 0
            e = np.where(z < LUT_LO << FX, 0, lut(z, T_EXP))                        # F16
            gates.append(rdiv(e << FX, e.sum(-1, keepdims=True)))                  # F16, sum ~1
        return np.concatenate(slots, -1), np.concatenate(gates, -1)

    def fly_route(self, L, q):
        c = self.c
        kc = np.stack([imatmul(q[:, h], L["kc"][h].T) for h in range(c.r_heads)], 1)  # Kenyon cells
        win = np.argsort(-kc, axis=-1, kind="stable")[..., :c.top + 1]           # ties -> lower index
        val = np.take_along_axis(kc, win, -1)
        a = rsr(val[..., :c.top] - val[..., c.top:], 4)                          # margins, F12
        ci, cj = win[..., self.ii], win[..., self.jj]
        lo, hi = np.minimum(ci, cj), np.maximum(ci, cj)
        slot = (lo * (2 * c.n_kc - lo - 1) // 2 + (hi - lo - 1)).reshape(len(q), -1)
        pair = (a[..., self.ii] * a[..., self.jj])                               # F24
        tot = pair.sum(-1, keepdims=True)
        gate = np.where(tot > 0, rdiv(pair << 16, np.maximum(tot, 1)), 0).reshape(len(q), -1)  # F16
        return slot, gate

    def read(self, L, slot, gate, B, T, d, chunk):
        """Gated sum of the slots' ternary/int4 expert rows. gate F16 -> F16 output."""
        V = L["values"]
        coef = rsr(gate * V.mant[slot], V.sh[slot] - 8)                          # F24 per expert
        wmax = 7 if self.c.val_bits == 4 else 1
        if np.abs(coef).sum(-1).max(initial=0) * wmax >= F64_EXACT:
            raise OverflowError("expert sum may leave float64's exact range")
        y = np.empty((len(slot), d), dtype=np.int64)
        for s in range(0, len(slot), chunk):
            y[s:s + chunk] = np.einsum("ns,nsd->nd", coef[s:s + chunk].astype(np.float64),
                                       V.w[slot[s:s + chunk]].astype(np.float64)).astype(np.int64)
        return rsr(y, 8).reshape(B, T, d), slot                                  # F16

    def forward(self, idx):
        e = self.emb
        x = rsr(e.w[idx] * e.mant[idx][..., None], e.sh[idx][..., None] - FX)   # F16
        slots = []
        for L in self.layers:
            x = x + self.mixer(L, x)
            m, s = self.memory(L, x)
            x = x + m
            slots.append(s)
        codes, ka = norm_codes(x, self.norm)
        return self.emb(codes, ka), slots                                        # logits, F16


# ---------------------------------------------------------------- compare with the float model

def main():
    from aa.train import ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    assert model.c.val_bits in (2, 4), "intref models ternary (2-bit) or int4 (4-bit) experts"
    model.load_state_dict(ck["model"])
    dev = a.device
    model.eval().to(dev)
    im = IntModel(model)

    args = json.load(open(f"{ROOT}/runs/{a.run}/meta.json"))["args"]
    val = np.memmap(args.get("val", f"{ROOT}/data/val.bin"), dtype=np.uint16, mode="r")
    rng = np.random.default_rng(7)
    starts = rng.integers(0, len(val) - a.seq - 1, a.windows)
    xy = np.stack([val[s:s + a.seq + 1] for s in starts]).astype(np.int64)
    x, y = xy[:, :-1], xy[:, 1:]

    M.chunk_gated_delta_rule = None  # float reference: fp32 step-by-step recurrence, no bf16 kernel
    with torch.no_grad():
        fl = model(torch.from_numpy(x).to(dev)).float().cpu()
        fslots = [b.mem.last_slots.cpu().numpy() for b in model.blocks]
    il, islots = im.forward(x)
    il = torch.from_numpy(il.astype(np.float64) / (1 << FX)).float()

    yt = torch.from_numpy(y)
    ce_f = torch.nn.functional.cross_entropy(fl.reshape(-1, fl.size(-1)), yt.reshape(-1)).item()
    ce_i = torch.nn.functional.cross_entropy(il.reshape(-1, il.size(-1)), yt.reshape(-1)).item()
    af, ai = fl.argmax(-1), il.argmax(-1)
    top2 = fl.topk(2, -1).indices
    agree = (af == ai).float().mean().item()
    in_top2 = (top2 == ai[..., None]).any(-1).float().mean().item()
    gap = (fl.topk(2, -1).values[..., 0] - fl.topk(2, -1).values[..., 1])
    flips = gap[af != ai]
    slot_match = [float(np.mean(np.sort(f, -1) == np.sort(s, -1))) for f, s in zip(fslots, islots)]
    print(f"positions {x.size}")
    print(f"next-token agreement {agree:.4%}  (int choice in float top-2: {in_top2:.4%})")
    print(f"loss float {ce_f:.4f}  int {ce_i:.4f}  diff {ce_i - ce_f:+.4f}")
    if len(flips):
        print(f"float top-1/top-2 gap at disagreements: median {flips.median():.3f}, max {flips.max():.3f}"
              f" (all positions median {gap.median():.3f})")
    print("router slots identical per layer:", [f"{m:.3f}" for m in slot_match])


if __name__ == "__main__":
    main()
