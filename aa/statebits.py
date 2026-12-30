"""How many bits the mixer state needs in on-chip RAM (design A fit).

    python -m aa.statebits --run toy-pk-ternary --windows 4

The integer reference keeps the state S in F24 int64. On the card it sits in M20K between
tokens, so its width sets most of the on-chip budget not taken by weights. This stores S as a
signed b-bit word with one fixed shift per layer and head (sized by a calibration pass on other
text, with 2x headroom), and measures loss and next-token agreement against the float model.
"""
import argparse
import json

import numpy as np
import torch

import aa.intref as I
import aa.model as M
from aa.model import AwakeAsleep, Config


class Probe(I.IntModel):
    bits = None          # None = reference (no rounding)
    shift = None         # [layer][head] right shift from F24 into the stored word
    peak = None
    rows = False         # True: block floating point, one shift per state row (k index), set each token

    def store(self, L, S):
        li = next(i for i, l in enumerate(self.layers) if l is L)
        m = np.abs(S).max(axis=(0, 2, 3))                  # per head
        self.peak[li] = np.maximum(self.peak[li], m)
        if self.bits is None:
            return S
        lim = (1 << (self.bits - 1)) - 1
        if self.rows:   # smallest shift that fits the row's max: a leading-zero count in hardware
            rm = np.abs(S).max(-1, keepdims=True)
            sh = np.maximum(np.ceil(np.log2(np.maximum(rm, 1) / lim)).astype(np.int64), 0)
            sh = sh + (I.rsr(rm, sh) > lim)
        else:
            sh = self.shift[li][None, :, None, None]
        w = np.clip(I.rsr(S, sh), -lim, lim)
        self.clipped += int((np.abs(I.rsr(S, sh)) > lim).sum())
        return w << sh


def windows(path, n, seq, seed):
    val = np.memmap(path, dtype=np.uint16, mode="r")
    st = np.random.default_rng(seed).integers(0, len(val) - seq - 1, n)
    xy = np.stack([val[s:s + seq + 1] for s in st]).astype(np.int64)
    return xy[:, :-1], xy[:, 1:]


def main():
    from aa.train import ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--windows", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--bits", default="16,12,10,8,6")
    ap.add_argument("--rows", action="store_true", help="one shift per state row instead of per head")
    a = ap.parse_args()
    torch.set_num_threads(8)
    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cpu")
    model = AwakeAsleep(Config(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()
    im = Probe(model)
    im.rows = a.rows
    c = model.c
    vpath = json.load(open(f"{ROOT}/runs/{a.run}/meta.json"))["args"].get("val", f"{ROOT}/data/val.bin")

    # calibration on other windows: per layer/head peak of |S|
    im.peak = [np.zeros(c.n_head, dtype=np.int64) for _ in im.layers]
    im.forward(windows(vpath, 2, a.seq, 99)[0])
    cal = [p.copy() for p in im.peak]

    x, y = windows(vpath, a.windows, a.seq, 7)
    M.chunk_gated_delta_rule = None
    with torch.no_grad():
        fl = model(torch.from_numpy(x)).float()
    yt = torch.from_numpy(y).reshape(-1)
    ce_f = torch.nn.functional.cross_entropy(fl.reshape(-1, fl.size(-1)), yt).item()
    af = fl.argmax(-1)
    print(f"{a.run}: {x.size} positions, state {c.n_layer}x{c.n_head}x{c.dk}x{c.dv} = "
          f"{c.n_layer * c.n_head * c.dk * c.dv:,} values; float loss {ce_f:.4f}")
    print("peak |S| per layer (F24 -> real):", [f"{p.max() / 2**24:.2f}" for p in cal])
    print("shift per", "state row (block float, +5-bit exponent a row)" if a.rows else "layer and head")
    print(f"{'state bits':>10} {'loss':>8} {'vs float':>9} {'agree':>8} {'clipped':>8}")
    for b in [None] + [int(v) for v in a.bits.split(",")]:
        im.bits, im.clipped = b, 0
        if b is not None:   # word holds 2x the calibration peak
            im.shift = [np.maximum(np.ceil(np.log2(np.maximum(2 * p, 1))).astype(np.int64) - (b - 1), 0)
                        for p in cal]
        im.peak = [np.zeros(c.n_head, dtype=np.int64) for _ in im.layers]
        il, _ = im.forward(x)
        il = torch.from_numpy(il.astype(np.float64) / (1 << I.FX)).float()
        ce = torch.nn.functional.cross_entropy(il.reshape(-1, il.size(-1)), yt).item()
        ag = (il.argmax(-1) == af).float().mean().item()
        print(f"{'ref (F24)' if b is None else b:>10} {ce:8.4f} {ce - ce_f:+9.4f} {ag:8.2%} {im.clipped:8d}")


if __name__ == "__main__":
    main()
