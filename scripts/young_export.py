"""Export what the card's young neurons need from the PyTorch model: per-layer query mean (F16, the
card's YMU) and per-layer young value scale, exactly as scripts/local_learn.py computes them.

    PYTHONPATH=. python scripts/young_export.py --run e4-p3 --out young_cfg.npz
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import local_learn as LL           # noqa: E402
import aa.young_card as YC         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="e4-p3")
ap.add_argument("--out", required=True)
ap.add_argument("--threads", type=int, default=8)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
LL.patch_memory()
model, *_ = LL.load_run(a.run, torch.device("cpu"))
with torch.no_grad():
    mu = LL.mean_query(model)
mems = model.memories()
mu16 = np.stack([YC.f16(m.float()).numpy() for m in mu]).astype(np.int32)
scale = np.array([float((m.q_values[::64].float().abs().amax(-1) / 7).median()) for m in mems])
np.savez(a.out, mu_f16=mu16, scale=scale, run=a.run)
print(a.out, mu16.shape, "scale", np.round(scale, 5).tolist())
