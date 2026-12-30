"""Awake-Asleep design A in PyTorch (float model with ternary/int8 fake quantisation).

Block = norm -> gated delta-rule mixer -> norm -> memory layer, each with a residual add.
Memory layer = product-key router ("pkm", Lample et al. 2019) addressing a table of ternary
expert vectors: each head splits its query in two halves, scores each half against pk ternary
sub-keys, and the best pairs of sub-keys name expert slots (paper Section 3.2).
E1 (2026-12-09..12) chose pkm over the fly router (fixed random Kenyon cells + top-k
inhibition, 7-8% worse perplexity even with homeostasis) and a fixed token-id hash. Both are
kept here so the E1 runs can be reproduced.

The expert table is too big for dense optimiser state on a 12 GB card, so it is not trained by
AdamW: the forward pass reads a cached bf16 ternary copy, the straight-through gradient reaches
the fp32 table, and a row-wise Adagrad step runs inside backward, one layer at a time.

This is the training model. The integer reference that the RTL must match comes later
(aa/intref.py): anything here that the card cannot do exactly is marked "card:".
"""
import math
from dataclasses import dataclass, asdict, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
except Exception:  # pragma: no cover - CPU-only machines
    chunk_gated_delta_rule = None


@dataclass
class Config:
    vocab: int = 16384
    d: int = 256
    n_layer: int = 6
    n_head: int = 4        # mixer heads
    dk: int = 64           # mixer key size per head (paper: 128)
    dv: int = 64           # mixer value size per head
    conv: int = 4          # short causal conv taps on q, k, v (0 = off)
    r_heads: int = 4       # router heads per memory layer
    dq: int = 64           # router query size (paper: 128); power of two
    n_kc: int = 512        # Kenyon cells per router head (paper: 2,048)
    kc_fan: int = 16       # query entries each cell sums
    top: int = 8           # winners kept by inhibition -> top*(top-1)/2 experts per head
    seed: int = 1234
    router: str = "pkm"    # pkm (design A) | fly | hash (E1 baselines)
    homeo: float = 0.0     # fly: homeostatic threshold rate per step (0 = off)
    pk: int = 512          # pkm: sub-keys per half; table = pk^2
    pk_keys: str = "ternary"  # pkm sub-keys: ternary (card: on-chip, 5 trits a byte) | float (E1 run)
    val_bits: int = 2      # expert values: 2 = ternary (design A) | 4 = int4 | 16 = bf16 (E2)
    # E5 (docs/e5_spec.md). Defaults keep every earlier model and checkpoint unchanged.
    mem: str = "lookup"    # lookup = expert memory | ffn = dense ternary SwiGLU (the dense arms)
    ffn: int = 0           # ffn hidden size (0 = 8d/3 rounded up to 64)
    route_from: str = "self"  # self | prev: route from the previous layer's memory input (pre-gated,
                              # so the card knows a layer's rows one layer early and can prefetch)
    n_mtp: int = 0         # extra heads guessing tokens t+2 .. t+1+n_mtp (self-speculation)
    mtp_w: float = 0.3     # weight of the mean extra-head loss
    carry: int = 0         # >0 = fast weights stay awake: each mixer's delta-rule state carries over
                           # from one window to the next (this many windows per stream, then reset)
    loops: int = 1         # >1 = run the whole block stack this many times with the same weights
                           # (each pass keeps its own mixer state); the card chain re-feeds its output
    dend: int = 0          # 1 = dendritic experts: each slot also holds an input row u (same bits as
                           # its value row), so a lookup is a small neuron: weight = gate * silu(u.x)

    @property
    def n_slots(self):
        return self.pk * self.pk if self.router == "pkm" else self.n_kc * (self.n_kc - 1) // 2

    @property
    def per_head(self):
        """Experts each router head reads per token (same for every router)."""
        return self.top * (self.top - 1) // 2


PRESETS = {
    # P0 toy: ~6.6M core weights + 6 x 131k experts.
    "toy": Config(),
    # E1 scale: 17.9M core, ~262k experts per layer (pkm 512^2, fly 724*723/2).
    # E1 ran pkm with float sub-keys: reproduce with --router pkm and pk_keys="float".
    "e1": Config(d=512, dk=128, dv=128, dq=128, n_kc=724),
    # Design A on the card: 1024^2 = 1M experts per layer, sub-keys on-chip (~5 Mbit ternary).
    # dv=128 (not 192): at 192 the state and v/g/o rows overflow the M20K budget by 4 Mbit (aa/budget.py).
    "a": Config(d=768, dk=128, dv=128, dq=128, pk=1024),
    # E4: three Catapult cards x 6 layers of the e3 shape (D=512, PK=512, int4 experts), so each
    # card runs the timing-closed v5b image unchanged. ~41.5M core + 2.42B experts; ~20+ GB to train.
    "e4": Config(d=512, dk=128, dv=128, dq=128, n_kc=724, n_layer=18, val_bits=4),
}
# E5 arms (docs/e5_spec.md). W = the e3 core (6L, d=512) with ~16x the lookups:
# 32 router heads x 66 rows = 2,112 rows/token/layer (e3: 4 x 28 = 112). dq=32 keeps the router
# (query + ternary sub-keys, both on-chip) near e3 size: at dq=128 the core doubles to 41.5M.
_E3 = Config(d=512, dk=128, dv=128, dq=128, n_kc=724, val_bits=4)
PRESETS.update({
    "e3": _E3,
    "e5w": replace(_E3, r_heads=32, top=12, dq=32),
    "e5w-pre": replace(_E3, r_heads=32, top=12, dq=32, route_from="prev"),
    "e5w-mtp": replace(_E3, r_heads=32, top=12, dq=32, n_mtp=3),
    "e5dend": replace(_E3, dend=1),
    "e5carry": replace(_E3, carry=16),
    # Looped core: the same e3 weights run 2 or 3 times per token (on-chip weight space is the card's
    # limit, compute is not). Compare against the e3 arm at equal tokens.
    "e5loop2": replace(_E3, loops=2),
    "e5loop3": replace(_E3, loops=3),
    "e5d300": Config(mem="ffn", d=1024, n_layer=24, n_head=8, dk=128, dv=128),
    # Dense size curve for the DDR3-streamed card engine (weights read per token, ternary).
    "e5d150": Config(mem="ffn", d=768, n_layer=20, n_head=6, dk=128, dv=128),
    "e5d80": Config(mem="ffn", d=640, n_layer=16, n_head=5, dk=128, dv=128),
    "e5d1b": Config(mem="ffn", d=2048, n_layer=20, n_head=16, dk=128, dv=128),
})


# ---------------------------------------------------------------- quantisers

def ternary(w):
    """Per-row absmean ternary weights with a straight-through gradient (BitNet b1.58).
    card: one 16-bit scale per row, trits packed 5 per byte."""
    s = w.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    q = (w / s).round().clamp(-1, 1) * s
    return w + (q - w).detach()


def int4(w):
    """Per-row absmax symmetric int4 (-7..7), straight-through. card: one 16-bit scale per row."""
    s = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7
    q = (w / s).round().clamp(-7, 7) * s
    return w + (q - w).detach()


def quant_values(w, bits):
    if bits == 2:
        return ternary(w)
    if bits == 4:
        return int4(w)
    if bits == 16:
        return w
    raise ValueError(f"val_bits {bits}")


def int8_act(x):
    """Per-token absmax int8 activations with a straight-through gradient."""
    s = 127.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    q = (x * s).round().clamp(-128, 127) / s
    return x + (q - x).detach()


class TLinear(nn.Linear):
    def __init__(self, i, o):
        super().__init__(i, o, bias=False)
        nn.init.normal_(self.weight, std=i ** -0.5)

    def forward(self, x):
        return F.linear(int8_act(x), ternary(self.weight).to(x.dtype))


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w.to(x.dtype)


# ---------------------------------------------------------------- mixer

class ShortConv(nn.Module):
    """Depthwise causal conv. card: a few int8 taps per channel."""
    def __init__(self, c, k):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(c, c, k, groups=c, bias=False)

    def forward(self, x):  # x [B, T, C]
        x = F.pad(x.transpose(1, 2), (self.k - 1, 0))
        return F.silu(self.conv(x)).transpose(1, 2)


class Mixer(nn.Module):
    """Gated delta-rule recurrence (Gated DeltaNet). Fixed-size state per head, no KV cache."""
    def __init__(self, c: Config):
        super().__init__()
        H, dk, dv, d = c.n_head, c.dk, c.dv, c.d
        self.c = c
        self.q, self.k, self.v = TLinear(d, H * dk), TLinear(d, H * dk), TLinear(d, H * dv)
        self.a, self.b = TLinear(d, H), TLinear(d, H)
        self.g = TLinear(d, H * dv)
        self.o = TLinear(H * dv, d)
        self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1, 16)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.empty(H).uniform_(1e-3, 1e-1))))
        if c.conv:
            self.cq, self.ck, self.cv = ShortConv(H * dk, c.conv), ShortConv(H * dk, c.conv), ShortConv(H * dv, c.conv)
        self.onorm = RMSNorm(dv)

    def forward(self, x, state=None, return_state=False):
        c = self.c
        B, T, _ = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        if c.conv:
            q, k, v = self.cq(q), self.ck(k), self.cv(v)
        q = q.view(B, T, c.n_head, c.dk)
        k = k.view(B, T, c.n_head, c.dk)
        v = v.view(B, T, c.n_head, c.dv)
        beta = torch.sigmoid(self.b(x).float())
        g = -self.A_log.float().exp() * F.softplus(self.a(x).float() + self.dt_bias)
        if x.is_cuda and chunk_gated_delta_rule is not None:
            o, s = chunk_gated_delta_rule(q.bfloat16(), k.bfloat16(), v.bfloat16(), g, beta.bfloat16(),
                                          initial_state=state, output_final_state=return_state,
                                          use_qk_l2norm_in_kernel=True)
        else:
            o, s = recurrent_gdr(q.float(), k.float(), v.float(), g, beta, state)
        o = self.onorm(o.to(x.dtype)) * F.silu(self.g(x).view(B, T, c.n_head, c.dv))
        o = self.o(o.reshape(B, T, -1))
        return (o, s) if return_state else o


def recurrent_gdr(q, k, v, g, beta, state=None):
    """Step-by-step reference of the kernel (same maths the card runs). q, k get L2-normalised."""
    q = F.normalize(q, dim=-1) * q.shape[-1] ** -0.5
    k = F.normalize(k, dim=-1)
    B, T, H, K = k.shape
    S = torch.zeros(B, H, K, v.shape[-1], device=v.device) if state is None else state.float()
    out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        u = (v[:, t] - torch.einsum("bhk,bhkv->bhv", k[:, t], S)) * beta[:, t][..., None]
        S = S + k[:, t][..., None] * u[..., None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(out, 1), S


# ---------------------------------------------------------------- fly router + experts

def xorshift32(s):
    s ^= (s << 13) & 0xFFFFFFFF
    s ^= s >> 17
    s ^= (s << 5) & 0xFFFFFFFF
    return s


def kc_wiring(seed, layer, head, n_kc, dq, fan):
    """Kenyon-cell input sets. card: regenerated by an xorshift32 counter, never stored.
    Picks are with replacement, so a cell can count one input twice."""
    m = torch.zeros(n_kc, dq)
    for cell in range(n_kc):
        s = (((seed * 64 + layer) * 64 + head) * 65536 + cell) * 0x9E3779B1 & 0xFFFFFFFF or 1
        for _ in range(4):  # warm-up
            s = xorshift32(s)
        for _ in range(fan):
            s = xorshift32(s)
            m[cell, s & (dq - 1)] += 1
    return m


class GatedRead(torch.autograd.Function):
    """y[n] = sum_j gate[n,j] * q_values[slot[n,j]], straight-through to the fp32 rows.

    Written out by hand because the built-in per-sample-weights backward of embedding_bag hit a
    device-side assert after 18k steps of E1 (2026-12-10). Same maths, two plain kernels."""

    @staticmethod
    def forward(ctx, gate, slot, q_values, values):
        ctx.save_for_backward(gate, slot)
        ctx.q_values, ctx.values = q_values, values
        return F.embedding_bag(slot, q_values, per_sample_weights=gate.to(q_values.dtype), mode="sum").float()

    @staticmethod
    def backward(ctx, gy):
        gate, slot = ctx.saved_tensors
        g_gate = None
        if ctx.needs_input_grad[0]:
            g_gate = torch.empty_like(gate)
            for s in range(0, slot.shape[0], 512):
                rows = ctx.q_values[slot[s:s + 512]].float()               # [n, HP, d]
                g_gate[s:s + 512] = torch.einsum("npd,nd->np", rows, gy[s:s + 512].float())
        g_val = None
        if ctx.needs_input_grad[3]:
            with torch.enable_grad():
                v = ctx.values.detach().requires_grad_()
                y = F.embedding_bag(slot, v, per_sample_weights=gate.detach().float(), mode="sum")
                g_val, = torch.autograd.grad(y, v, gy.float())
        return g_gate, None, None, g_val


class SparseRowRead(torch.autograd.Function):
    """GatedRead for sleep with the fp32 expert table left in host RAM (`--host-experts`).

    Same forward. The table's gradient goes only to `rows`, a compact GPU copy of the slots sleep
    may change (`smap`: slot -> row, -1 = frozen), so the GPU never holds a dense fp32 table or
    its dense gradient. The gate gradient is unchanged: it carries the loss back to earlier layers."""

    @staticmethod
    def forward(ctx, gate, slot, q_values, rows, smap):
        ctx.save_for_backward(gate, slot)
        ctx.q_values, ctx.smap, ctx.n_rows = q_values, smap, rows.shape[0]
        return F.embedding_bag(slot, q_values, per_sample_weights=gate.to(q_values.dtype), mode="sum").float()

    @staticmethod
    def backward(ctx, gy):
        gate, slot = ctx.saved_tensors
        g_gate = None
        if ctx.needs_input_grad[0]:
            g_gate = torch.empty_like(gate)
            for s in range(0, slot.shape[0], 512):
                rows = ctx.q_values[slot[s:s + 512]].float()               # [n, HP, d]
                g_gate[s:s + 512] = torch.einsum("npd,nd->np", rows, gy[s:s + 512].float())
        g_rows = None
        if ctx.needs_input_grad[3]:
            r = ctx.smap[slot]                                            # [N, HP] row or -1
            n, j = (r >= 0).nonzero(as_tuple=True)
            g_rows = torch.zeros(ctx.n_rows, gy.shape[1], device=gy.device, dtype=torch.float32)
            g_rows.index_add_(0, r[n, j], gate[n, j].float().unsqueeze(1) * gy[n].float())
        return g_gate, None, None, g_rows, None


def to_device_host_experts(model, device):
    """Move the model to `device` but leave every fp32 expert table (Memory.values) in host RAM.

    Inference reads only the bf16 quantised copy (q_values), which does move. For sleep on a GPU
    too small for the fp32 table and its gradient (e4 needs ~19 GB that way; this way ~6 GB)."""
    held = [m._parameters.pop("values") for m in model.memories()]
    model.to(device)
    for m, v in zip(model.memories(), held):
        m._parameters["values"] = v
    return model


def _adagrad_refresh_int4(p, q, acc, g, lr, eps):
    acc.add_((g * g).mean(dim=-1))
    p.add_(g * (lr / (acc.sqrt() + eps)).unsqueeze(-1), alpha=-1.0)
    s = p.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / 7.0
    q.copy_(((p / s).round().clamp(-7.0, 7.0) * s).to(torch.bfloat16))


def _adagrad_refresh_int2(p, q, acc, g, lr, eps):
    acc.add_((g * g).mean(dim=-1))
    p.add_(g * (lr / (acc.sqrt() + eps)).unsqueeze(-1), alpha=-1.0)
    s = p.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5)
    q.copy_(((p / s).round().clamp(-1.0, 1.0) * s).to(torch.bfloat16))


def _adagrad_refresh_bf16(p, q, acc, g, lr, eps):
    acc.add_((g * g).mean(dim=-1))
    p.add_(g * (lr / (acc.sqrt() + eps)).unsqueeze(-1), alpha=-1.0)
    q.copy_(p.to(torch.bfloat16))


_FUSED_STEPS = {
    2: torch.compile(_adagrad_refresh_int2),
    4: torch.compile(_adagrad_refresh_int4),
    16: torch.compile(_adagrad_refresh_bf16),
}


class RowAdagrad:
    """One accumulator per expert row (paper Section 5.1). Fused step + quant refresh runs inside backward."""

    def __init__(self, param, lr, q_values=None, val_bits=2, eps=1e-8):
        self.p, self.lr, self.eps = param, lr, eps
        self.q_values, self.val_bits = q_values, val_bits
        self.acc = torch.zeros(param.shape[0], device=param.device)

    @torch.no_grad()
    def step(self, g):
        if self.q_values is not None and self.p.is_cuda:
            _FUSED_STEPS[self.val_bits](self.p, self.q_values, self.acc, g, self.lr, self.eps)
        else:
            self.acc += g.square().mean(-1)
            self.p.add_(g * (self.lr / (self.acc.sqrt() + self.eps)).unsqueeze(-1), alpha=-1.0)
            if self.q_values is not None:
                self.q_values.copy_(quant_values(self.p, self.val_bits).to(torch.bfloat16))


class Memory(nn.Module):
    def __init__(self, c: Config, layer: int):
        super().__init__()
        assert c.dq & (c.dq - 1) == 0
        self.c = c
        self.query = TLinear(c.d, c.r_heads * c.dq)  # projection neurons (learned)
        if c.router == "fly":
            self.register_buffer("kc", torch.stack([kc_wiring(c.seed, layer, h, c.n_kc, c.dq, c.kc_fan)
                                                    for h in range(c.r_heads)]), persistent=False)
            ii, jj = torch.triu_indices(c.top, c.top, 1)
            self.register_buffer("ii", ii, persistent=False)
            self.register_buffer("jj", jj, persistent=False)
            if c.homeo > 0:  # per-cell threshold: cells that win too often get harder to fire
                self.register_buffer("theta", torch.zeros(c.r_heads, c.n_kc))
        elif c.router == "pkm":
            self.subkeys = nn.Parameter(torch.randn(2, c.r_heads, c.pk, c.dq // 2) * (c.dq // 2) ** -0.5)
        elif c.router == "hash":
            g = torch.Generator().manual_seed(c.seed * 64 + layer)
            self.register_buffer("hash", torch.randint(0, c.n_slots, (c.vocab, c.r_heads * c.per_head),
                                                       generator=g), persistent=False)
        else:
            raise ValueError(c.router)
        self.values = nn.Parameter(torch.randn(c.n_slots, c.d) * 0.02)  # cortex: one expert per slot
        self.register_buffer("q_values", torch.empty(c.n_slots, c.d, dtype=torch.bfloat16), persistent=False)
        if c.dend:  # dendritic branch: per-slot input weights, ~N(0,1) dot with an RMS-normed input
            self.keys_in = nn.Parameter(torch.randn(c.n_slots, c.d) * c.d ** -0.5)
            self.register_buffer("q_keys_in", torch.empty(c.n_slots, c.d, dtype=torch.bfloat16),
                                 persistent=False)
        self.opt_in = None
        self.refresh()
        self.opt = None
        self.last_slots = None
        self.sleep_rows = self.sleep_map = None   # set by aa.sleep --host-experts (SparseRowRead)
        self.register_buffer("use", torch.zeros(c.n_slots), persistent=False)  # lookups since reset

    @torch.no_grad()
    def refresh(self):
        """Re-quantise the cached expert table (ternary, int4 or bf16) after the fp32 rows change."""
        for s in range(0, self.c.n_slots, 1 << 16):
            self.q_values[s:s + (1 << 16)] = quant_values(self.values[s:s + (1 << 16)],
                                                          self.c.val_bits).to(torch.bfloat16)
            if self.c.dend:
                self.q_keys_in[s:s + (1 << 16)] = quant_values(self.keys_in[s:s + (1 << 16)],
                                                               self.c.val_bits).to(torch.bfloat16)

    def attach_optimizer(self, lr):
        self.opt = RowAdagrad(self.values, lr, self.q_values, self.c.val_bits)

        def hook(p):
            if p.grad is not None:
                self.opt.step(p.grad)
                p.grad = None
        self.values.register_post_accumulate_grad_hook(hook)
        if self.c.dend:
            self.opt_in = RowAdagrad(self.keys_in, lr, self.q_keys_in, self.c.val_bits)

            def hook_in(p):
                if p.grad is not None:
                    self.opt_in.step(p.grad)
                    p.grad = None
            self.keys_in.register_post_accumulate_grad_hook(hook_in)

    def route(self, x, idx=None):
        """x [N, d] -> slots [N, H*P] (int64), gates [N, H*P] (sum to 1 per head)."""
        c = self.c
        if c.router == "hash":
            slot = self.hash[idx.reshape(-1)]
            return slot, torch.full(slot.shape, 1.0 / c.per_head, device=x.device)
        q = self.query(x).float().view(-1, c.r_heads, c.dq)
        if c.router == "pkm":
            P, half = c.per_head, c.dq // 2
            sk = ternary(self.subkeys) if c.pk_keys == "ternary" else self.subkeys  # per-key scale
            s1 = torch.einsum("nhq,hcq->nhc", q[..., :half], sk[0].float())
            s2 = torch.einsum("nhq,hcq->nhc", q[..., half:], sk[1].float())
            # CUDA topk can return out-of-range indices on NaN rows (killed e5mini-w at step 7.1k)
            s1, s2 = torch.nan_to_num(s1, nan=-1e4), torch.nan_to_num(s2, nan=-1e4)
            v1, i1 = s1.topk(P, -1)
            v2, i2 = s2.topk(P, -1)
            cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)          # P*P candidates
            val, j = cand.topk(P, -1)
            slot = i1.gather(-1, j // P) * c.pk + i2.gather(-1, j % P)
            return slot.flatten(1), val.softmax(-1).flatten(1)
        k = torch.einsum("nhq,hcq->nhc", q, self.kc)            # Kenyon cells
        if c.homeo > 0:
            k = k - self.theta                                     # card: one subtract per cell
        val, idx = k.topk(c.top + 1, dim=-1)                       # inhibition (APL)
        if c.homeo > 0 and self.training:
            with torch.no_grad():
                n = idx.shape[0]
                win = torch.zeros_like(self.theta).scatter_add_(
                    1, idx[..., :c.top].transpose(0, 1).reshape(c.r_heads, -1),
                    torch.ones(c.r_heads, n * c.top, device=k.device))
                err = (win / (n * c.top / c.n_kc) - 1).clamp(-1, 4)  # firing rate vs fair share
                self.theta += c.homeo * k.std() * err
        a = val[..., :c.top] - val[..., c.top:]                    # margins over the (top+1)-th cell
        ci, cj = idx[..., self.ii], idx[..., self.jj]
        lo, hi = torch.minimum(ci, cj), torch.maximum(ci, cj)
        slot = lo * (2 * c.n_kc - lo - 1) // 2 + (hi - lo - 1)    # triangular pair index
        gate = a[..., self.ii] * a[..., self.jj]
        gate = gate / (gate.sum(-1, keepdim=True) + 1e-6)
        return slot.flatten(1), gate.flatten(1)

    def forward(self, x, idx=None, rx=None):
        """rx: route from this instead of x (route_from=prev); the read still adds to x's stream."""
        B, T, d = x.shape
        slot, gate = self.route((x if rx is None else rx).reshape(-1, d), idx)
        self.last_slots = slot.detach()
        if self.training:
            self.use.index_add_(0, slot.flatten(), gate.detach().new_ones(slot.numel()))
        if self.c.dend:  # each looked-up slot fires by its own input weights (straight-through quant)
            xf = x.reshape(-1, d).float()
            u = F.embedding(slot, self.keys_in)
            u = u + (F.embedding(slot, self.q_keys_in).float() - u).detach()
            gate = gate * F.silu(torch.einsum("npd,nd->np", u, xf))
        if self.sleep_rows is not None:
            y = SparseRowRead.apply(gate, slot, self.q_values, self.sleep_rows, self.sleep_map)
        else:
            y = GatedRead.apply(gate, slot, self.q_values, self.values)
        return y.view(B, T, d).to(x.dtype)


# ---------------------------------------------------------------- model

class FFN(nn.Module):
    """Dense ternary SwiGLU: the E5 dense baselines put this where the expert memory goes."""
    def __init__(self, c: Config):
        super().__init__()
        h = c.ffn or -(-8 * c.d // 3 // 64) * 64
        self.up, self.down = TLinear(c.d, 2 * h), TLinear(h, c.d)

    def forward(self, x, idx=None, rx=None):
        a, b = self.up(x).chunk(2, -1)
        return self.down(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.c = c
        self.n1, self.mix, self.n2 = RMSNorm(c.d), Mixer(c), RMSNorm(c.d)
        self.mem = Memory(c, layer) if c.mem == "lookup" else FFN(c)

    def forward(self, x, idx=None, prev=None, return_min=False, state=None, want_state=False):
        """prev: the previous block's memory input, for route_from=prev (layer 0 routes from its
        own input, before its mixer). return_min also returns this block's memory input."""
        rx = None
        if self.c.route_from == "prev":
            rx = prev if prev is not None else self.n2(x)
        if want_state:  # fast weights: start from the state the last window left, keep the new one
            h, self.state_out = self.mix(self.n1(x), state, return_state=True)
            x = x + h
        else:
            x = x + self.mix(self.n1(x))
        m_in = self.n2(x)
        x = x + self.mem(m_in, idx, rx)
        return (x, m_in) if return_min else x


class MTPHead(nn.Module):
    """Guesses token t+1+k from the final residual at t: a ternary residual tweak, then the shared
    norm and tied unembedding. Card: one d x d ternary matmul per guess."""
    def __init__(self, d):
        super().__init__()
        self.n, self.w = RMSNorm(d), TLinear(d, d)

    def forward(self, h):
        return h + self.w(self.n(h))


@torch.no_grad()
def mtp_acceptance(main_logits, head_logits):
    """Mean tokens per verify for greedy self-speculation, teacher-forced: guess k at t is kept
    while every guess up to k equals the main head's own greedy pick for that position."""
    g0 = main_logits.argmax(-1)                     # [B, T]: g0[t] is the pick for token t+1
    n = g0.shape[1] - len(head_logits)
    ok = torch.ones_like(g0[:, :n], dtype=torch.bool)
    acc = torch.ones_like(g0[:, :n], dtype=torch.float)
    for k, lk in enumerate(head_logits, 1):         # lk[t] guesses token t+1+k (main's g0[t+k])
        ok &= lk[:, :n].argmax(-1) == g0[:, k:k + n]
        acc += ok
    return acc.mean().item()


class AwakeAsleep(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.carry_on, self.carry_state = False, None   # see Config.carry; off unless switched on
        self.c = c
        self.emb = nn.Embedding(c.vocab, c.d)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(c, i) for i in range(c.n_layer))
        self.norm = RMSNorm(c.d)
        if c.n_mtp:
            self.mtp = nn.ModuleList(MTPHead(c.d) for _ in range(c.n_mtp))
        self.loss_main, self.accept = None, None
        self.register_load_state_dict_post_hook(lambda m, _: m.refresh())
        # card: output becomes the two-level (cluster -> token) softmax of Section 3.6 in P1.

    def forward(self, idx, targets=None):
        x, prev = self.emb(idx), None
        carry = self.carry_on
        if carry and self.c.loops > 1:
            raise ValueError("carry and loops are not combined")
        for _ in range(self.c.loops):
            for i, b in enumerate(self.blocks):
                st = self.carry_state[i] if carry and self.carry_state else None
                x, prev = b(x, idx, prev, return_min=True, state=st, want_state=carry)
        if carry:  # truncated backprop: the state crosses windows, its gradient does not
            self.carry_state = [b.state_out.detach().float() for b in self.blocks]
        W = self.emb.weight.to(x.dtype)
        logits = F.linear(self.norm(x), W).float()
        if targets is None:
            return logits
        ce = lambda lg, y: F.cross_entropy(lg.reshape(-1, lg.size(-1)), y.reshape(-1))
        loss = ce(logits, targets)
        self.loss_main = loss.detach()
        if self.c.n_mtp:
            heads = [F.linear(self.norm(h(x[:, :-k])), W).float() for k, h in enumerate(self.mtp, 1)]
            extra = sum(ce(lk, targets[:, k:]) for k, lk in enumerate(heads, 1)) / len(heads)
            self.accept = None if self.training else mtp_acceptance(logits, heads)
            loss = loss + self.c.mtp_w * extra
        return logits, loss

    def memories(self):
        """The expert-memory layers (none in the dense ffn arms)."""
        return [b.mem for b in self.blocks if isinstance(b.mem, Memory)]

    def refresh(self):
        for m in self.memories():
            m.refresh()

    def param_groups(self):
        experts = [m.values for m in self.memories()] + [m.keys_in for m in self.memories() if m.c.dend]
        ids = {id(p) for p in experts}
        core = [p for p in self.parameters() if id(p) not in ids]
        return core, experts

    def counts(self):
        core, experts = self.param_groups()
        return sum(p.numel() for p in core), sum(p.numel() for p in experts)

    @torch.no_grad()
    def generate(self, idx, n, temperature=0.8, top_k=50):
        for _ in range(n):
            logits = self(idx)[:, -1] / temperature
            v, _ = logits.topk(top_k)
            logits[logits < v[:, -1:]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], 1)
        return idx

    def config_dict(self):
        return asdict(self.c)
