"""Card-exact integer arithmetic of the young-neuron lookup (the reference the RTL must match).

Per token and layer the card has the router query q in F16 (q_ram, 16 fraction bits). It subtracts the
layer's mean query, shifts down to an 18-bit signed vector qc, and works out 1/|qc| once:

    qc     = clamp((q - mu) >>> SQ, 18-bit)          512 values
    qn     = max(256, isqrt(sum qc^2))                 one sequential square root per layer
    inv_qn = rdiv(2^32, qn) = (2^33 + qn) // (2 qn)    one sequential divide per layer (fx_rdiv)

Each young neuron is stored as an int8 key k8 (unit key / ks, max |k8| = 127) with ks in 2^-22 units
(16 bits). Only neurons filed under one of the token's 4 router buckets are checked; a bucket is one
DDR3 beat holding up to 13 (ks, index) entries:

    dot   = sum qc * k8                               64 int8 MACs per 512-bit DDR3 beat, 8 beats
    t     = (dot * ks_q) >>> 22                        ~ cos * |qc|
    cos_q = (t * inv_qn) >>> 16                        cosine in F16
    fire if cos_q >= theta_q; keep the top 4 (ties -> lower index)
    w_q   = min(65536, ((cos_q - theta_q) * inv1mt_q) >>> 16)   gate in F16

For learning the card also writes a trace per layer: qc >> 2 as int16 (the host makes a newborn's key
from it, make_key) plus buckets, hits and the best cosine. The top 4 go to the existing expert fetch as (slot, gate) pairs: young values use the expert
table's own int4 row format, so the value path needs no new logic.
"""
from __future__ import annotations

import math

import torch

SQ = 4                    # (q - mu) F16 >> SQ fits 18 bits: |q - mu| < 12 measured on e4-p3 layers 6-17
QC_MAX = (1 << 17) - 1
KS_BITS = 22
BCAP = 13                 # neurons per bucket beat
QN_MIN = 256
ONE = 1 << 16             # F16 one


def theta_q(theta: float) -> int:
    return int(round(theta * ONE))


def inv1mt_q(theta: float) -> int:
    return int(round(ONE / (1.0 - theta)))


def f16(x: torch.Tensor) -> torch.Tensor:
    """Float to the card's F16 integers (round half away from zero, like intref)."""
    return (x.double() * ONE).round().long()


def prep_query(q: torch.Tensor, mu: torch.Tensor):
    """q [N, D] float router queries, mu [D] float -> qc [N, D] int64, inv_qn [N] int64."""
    qc = ((f16(q) - f16(mu)) >> SQ).clamp(-QC_MAX - 1, QC_MAX)
    qn2 = (qc * qc).sum(-1)
    qn = torch.tensor([math.isqrt(int(v)) for v in qn2.tolist()], dtype=torch.long).clamp(min=QN_MIN)
    inv = ((1 << 33) + qn) // (2 * qn)
    return qc, inv


def trace_qc(qc: torch.Tensor) -> torch.Tensor:
    return (qc >> 2).clamp(-32768, 32767)


def make_key(qc: torch.Tensor):
    """Host side of a birth: a token's qc [N, D] int -> k8 [N, D] int8 values, ks_q [N] int (unit key = k8 * ks).
    Uses only what the card's trace carries: qc >> 2 as int16."""
    q16 = trace_qc(qc)
    m = q16.abs().amax(-1).clamp(min=1)
    k8 = (q16.double() * 127 / m[:, None]).round().long()
    n = k8.double().norm(dim=-1).clamp(min=1e-9)
    ks = (float(1 << KS_BITS) / n).round().long()
    return k8, ks


def match(qc, inv, K8, KS, cand, th_q, inv1mt, k=4):
    """qc [N,D], inv [N], K8 [M,D], KS [M], cand [N,M] bool -> idx [N,k], w_q [N,k], cmax_q [N].
    Unfilled places come back with idx -1, w 0; cmax_q is -1 when nothing was checked."""
    N, M = qc.shape[0], K8.shape[0]
    idx = torch.full((N, k), -1, dtype=torch.long)
    w = torch.zeros((N, k), dtype=torch.long)
    cmax = torch.full((N,), -1, dtype=torch.long)
    if M == 0:
        return idx, w, cmax
    dot = qc @ K8.T                                             # exact in int64
    t = (dot * KS[None, :]) >> KS_BITS
    cos = (t * inv[:, None]) >> 16
    cos = torch.where(cand, cos, torch.full_like(cos, -(1 << 40)))
    has = cand.any(-1)
    cmax = torch.where(has, cos.max(-1).values, cmax)
    fire = cos >= th_q
    # top-k by cos, ties to the lower index: sort key cos * 2^24 - index (M < 2^24)
    key = torch.where(fire, cos * (1 << 24) - torch.arange(M)[None, :], torch.full_like(cos, -(1 << 62)))
    kk = min(k, M)
    v, i = key.topk(kk, -1)
    ok = v > -(1 << 62)
    c = (v + i) >> 24
    idx[:, :kk] = torch.where(ok, i, -1)
    w[:, :kk] = torch.where(ok, ((c - th_q) * inv1mt >> 16).clamp(0, ONE), 0)
    return idx, w, cmax
