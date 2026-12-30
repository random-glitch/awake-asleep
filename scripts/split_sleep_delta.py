"""Split an aa.sleep delta file (0xAA455850) into per-card slice delta files for aa_pcie PATCHC.

Supports --young to rebase slot addresses to the doubled layer stride (2 * PK^2 << stride_log2)
used by --young packed bundles on the AA06_0006 card image.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np


def split_delta(in_path: str, out_dir: str, prefix: str, model_layers: int = 18,
                card_layers: int = 6, young: bool = False) -> list[dict]:
    assert model_layers % card_layers == 0
    n_cards = model_layers // card_layers
    with open(in_path, "rb") as f:
        hdr = f.read(16)
        if len(hdr) != 16:
            raise ValueError(f"short header in {in_path}")
        magic, burst_b, n_slots, in_stride = struct.unpack("<IIII", hdr)
        if magic != 0xAA455850:
            raise ValueError(f"bad magic {magic:#x} in {in_path}")
        rec_u32 = 1 + burst_b * 16
        raw = np.fromfile(f, dtype="<u4")
    if raw.size != n_slots * rec_u32:
        raise ValueError(f"expected {n_slots * rec_u32} u32s, got {raw.size}")
    recs = raw.reshape(n_slots, rec_u32)
    addrs = recs[:, 0].astype(np.int64)
    in_layers = addrs // in_stride
    offs = addrs % in_stride
    if np.any(in_layers < 0) or np.any(in_layers >= model_layers):
        raise ValueError(f"layer index out of range 0..{model_layers - 1}")
    out_stride = in_stride * 2 if young else in_stride
    if np.any(offs >= out_stride):
        raise ValueError("slot offset exceeds target layer stride")

    os.makedirs(out_dir, exist_ok=True)
    summary = []
    for k in range(n_cards):
        la, lb = k * card_layers, (k + 1) * card_layers
        sel = (in_layers >= la) & (in_layers < lb)
        sub = recs[sel].copy()
        if sub.shape[0] > 0:
            loc_l = in_layers[sel] - la
            sub[:, 0] = (loc_l * out_stride + offs[sel]).astype("<u4")
        out_path = os.path.join(out_dir, f"{prefix}-L{la}-{lb}.bin")
        with open(out_path, "wb") as f:
            f.write(struct.pack("<IIII", 0xAA455850, burst_b, int(sub.shape[0]), out_stride))
            if sub.shape[0] > 0:
                f.write(sub.tobytes())
        summary.append(dict(card=k, layers=f"{la}:{lb}", slots=int(sub.shape[0]),
                            stride=out_stride, bytes=os.path.getsize(out_path), path=out_path))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("delta", help="Input 0xAA455850 delta file from aa.sleep")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="delta")
    ap.add_argument("--model-layers", type=int, default=18)
    ap.add_argument("--card-layers", type=int, default=6)
    ap.add_argument("--young", action="store_true", help="Double layer stride for --young card bundles")
    a = ap.parse_args()
    res = split_delta(a.delta, a.out_dir, a.prefix, a.model_layers, a.card_layers, a.young)
    for r in res:
        print(f"card {r['card']} ({r['layers']}): {r['slots']} slots, stride={r['stride']:#x}, "
              f"{r['bytes']/1e6:.2f} MB -> {r['path']}")


if __name__ == "__main__":
    main()
