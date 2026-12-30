"""Live learning on the card: young neurons grown from what the card itself saw (numpy only, runs next to
the card daemon on the build server).

    yl = CardYoung(daemon, "young_cfg_e4-p3.npz")      # daemon: aa_server.FPGADaemon on a young bundle
    yl.setup()                                          # query means + thresholds into each card, tables empty
    yl.learn("The cafe on Mill Street is called the Blue Kettle.")   # one pass; call again to repeat
    yl.clear()                                          # after sleep: forget all young neurons

learn() runs the sentence through the chain with the daemon's LEARN command, which returns the final
residual and each young card's per-layer trace after every token. The error at the output comes from the
bundle's own head (RMSNorm + tied embedding, aa/young_host.head_err); aa/young_host.YoungHost turns the
traces and errors into DDR3 writes exactly as scripts/local_learn.Learner (card mode) does, and YWR puts
them on the cards. The young config (query means, value scales) comes from scripts/young_export.py.
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import young_host as YH                      # copied next to this file on the build server
except ImportError:                              # in the repo
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    import aa.young_host as YH

ONE = 1 << 16


class CardYoung:
    def __init__(self, daemon, cfg_path: str, layers=range(6, 17), theta=0.85, theta_new=0.85, lr=0.1,
                 young_base=0x1800000, young_stride=0x200000, trace_base=0x2400000, seed=0):
        meta = daemon.meta
        self.dm = daemon
        self.d = int(meta["d"])
        self.per = int(meta["nlayers"])
        self.n_cards = int(daemon.ready_info.get("cards", 1) or 1)
        self.layers = sorted(layers)
        self.theta, self.trace_base = theta, trace_base
        stride = int(meta["ddr_layer_stride"])
        if stride < (2 * YH.YSLOT0) << int(meta["stride_log2"]):
            raise ValueError(f"bundle has no room for young rows (ddr_layer_stride {stride:#x}): pack with --young")
        cfg = np.load(cfg_path)
        self.mu = cfg["mu_f16"]
        z = np.load(os.path.join(daemon.bundle, "emb_head.npz"))
        self.emb = z["emb_w"].astype(np.float64) * (z["emb_mant"].astype(np.float64) / 2.0 ** z["emb_sh"])[:, None]
        self.norm_w = z["norm_f"].astype(np.float64) / 4096.0
        lay = YH.Layout(young_base=young_base, young_stride=young_stride, ddr_layer_stride=stride,
                        stride_log2=int(meta["stride_log2"]), val_bits=int(meta["val_bits"]))
        # one host learner per card, keyed by card-local layer
        self.cards = {}
        for k in range(self.n_cards):
            loc = {li - k * self.per: float(cfg["scale"][li]) for li in self.layers if li // self.per == k}
            if loc:
                self.cards[k] = YH.YoungHost(lay, loc, d=self.d, lr=lr, theta_new=theta_new, seed=seed + k)
        self.lay = lay
        self.tmp = tempfile.mkdtemp(prefix="young-")
        shm = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else self.tmp
        self.learn_bin_path = os.path.join(shm, f"aa_learn_{os.getpid()}.bin")
        self.last_timings = dict(card_ms=0.0, pio_ms=0.0, head_ms=0.0)

    def _ok(self, line):
        r = self.dm._cmd_line(line)
        if r.get("_cmd") != "OK":
            raise RuntimeError(f"{line.split()[0]} failed: {r}")
        return r

    def setup(self, zero=True):
        """Query means and thresholds into every card that learns; empty its bucket tables."""
        for k, host in self.cards.items():
            mu = self.mu[k * self.per:(k + 1) * self.per].astype("<i4")
            p = os.path.join(self.tmp, f"mu{k}.bin")
            mu.tofile(p)
            self._ok(f"YMU {k} {p}")
            if zero:   # bucket beats only: keys and values are never read through an empty bucket
                for li in host.L:
                    self._ok(f"YZERO {k} {self.lay.young_base + li * self.lay.young_stride:#x} {1 << 20}")
            mask = sum(1 << li for li in host.L)
            self._ok(f"YCFG {k} {mask:#x} 1 {self.lay.young_base:#x} {self.lay.young_stride:#x} "
                     f"{self.trace_base:#x} {round(self.theta * ONE)} {round(ONE / (1 - self.theta))}")

    def run(self, ids):
        """LEARN: per token, the final residual (F16 ints) and {card: [layer traces]}."""
        line = f"LEARN {self.trace_base:#x} {self.per} " + ",".join(map(str, ids))
        hs, trs = [], []
        with self.dm.lock:
            self.dm.proc.stdin.write(line + "\n")
            self.dm.proc.stdin.flush()
            while True:
                r = self.dm.proc.stdout.readline()
                if not r:
                    raise RuntimeError("daemon closed")
                f = r.split()
                if f[0] == "LH":
                    hs.append(np.array([int(x, 16) for x in f[2:]], dtype=np.uint32).view(np.int32))
                    trs.append({})
                elif f[0] == "LT":
                    w = [int(x, 16) for x in f[3:]]
                    n = YH.TRACE_BEATS * 16
                    trs[-1][int(f[2])] = [YH.parse_trace(w[l * n:(l + 1) * n], self.d) for l in range(len(w) // n)]
                elif f[0] == "LEARN_DONE":
                    break
                else:
                    raise RuntimeError(f"LEARN failed: {r.strip()}")
        return np.stack(hs), trs

    def run_bin(self, ids):
        """LEARN_BIN: fast binary trace + AVX2/OMP head_err on the FPGA host."""
        line = f"LEARN_BIN {self.trace_base:#x} {self.per} {self.learn_bin_path} " + ",".join(map(str, ids))
        r = self.dm._cmd_line(line)
        if r.get("_cmd") != "LEARN_BIN_DONE":
            raise RuntimeError(f"LEARN_BIN failed: {r}")
        for k in ("card_ms", "pio_ms", "head_ms"):
            if k in r:
                self.last_timings[k] += float(r[k])
        return YH.parse_learn_bin(self.learn_bin_path)

    def learn(self, text_or_ids, use_bin=True):
        """One pass over a sentence: grow and update young neurons on every card. Returns stats."""
        ids = self.dm.encode(text_or_ids) if isinstance(text_or_ids, str) else list(text_or_ids)
        if use_bin:
            errs, wrong, trs = self.run_bin(ids)
        else:
            h, trs = self.run(ids)
            errs, wrong = [], []
            for t in range(len(ids) - 1):   # token t predicts ids[t+1]
                e, w = YH.head_err(h[t] / ONE, self.norm_w, self.emb, ids[t + 1])
                errs.append(e)
                wrong.append(w)
        stats = dict(tokens=len(ids) - 1, wrong=int(np.sum(wrong)), writes=0)
        for k, host in self.cards.items():
            recs = [dict(traces={li: trs[t][k][li] for li in host.L}, err=errs[t], wrong=wrong[t])
                    for t in range(len(ids) - 1)]
            ws = host.step(recs)
            if ws:
                p = os.path.join(self.tmp, f"ywr{k}.bin")
                YH.write_records(p, ws)
                self._ok(f"YWR {k} {p}")
                stats["writes"] += len(ws)
        stats["neurons"] = sum(h.n_rows() for h in self.cards.values())
        return stats

    def clear(self):
        """Forget every young neuron (after sleep has moved what matters into the main memory)."""
        for k, host in self.cards.items():
            for a, n in host.clear():
                self._ok(f"YZERO {k} {a:#x} {n}")
