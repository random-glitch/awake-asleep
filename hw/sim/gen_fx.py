"""Generate bit-exact golden test vectors for hw/rtl/fx_ops.sv from aa/intref.py."""
import argparse
import os
import numpy as np

import aa.intref as I


def u64(v):
    return int(v) & ((1 << 64) - 1)


def u32(v):
    return int(v) & ((1 << 32) - 1)


def u26(v):
    return int(v) & ((1 << 26) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    g = np.random.default_rng(42)

    # 1. fx_isqrt (64-bit unsigned -> 32-bit unsigned)
    rads = [0, 1, 2, 3, 4, 8, 9, 10, 15, 16, 17, 255, 256, 65535, 65536,
            (1 << 32) - 1, 1 << 32, (1 << 40) - 1, 1 << 40,
            (1 << 62) - 1, 1 << 62, (1 << 63) - 1, (1 << 64) - 1]
    for k in [12345, 65535, 65536, 1000000, (1 << 31) - 1, (1 << 32) - 1]:
        for d in (-1, 0, 1):
            v = k * k + d
            if 0 <= v < (1 << 64):
                rads.append(v)
    while len(rads) < 500:
        bits = int(g.integers(1, 65))
        rads.append(int(g.integers(0, min(1 << bits, (1 << 63) - 1))) if bits < 63
                    else int(g.integers(0, 1 << 32)) * int(g.integers(1, 1 << 32)))
    with open(f"{a.out}/isqrt.hex", "w") as f:
        for r in rads[:500]:
            # exact integer sqrt in Python math.isqrt matches intref.isqrt (and handles full uint64)
            import math
            rt = math.isqrt(r)
            if r < (1 << 62):
                assert rt == int(I.isqrt(np.int64(r)))
            f.write(f"{r:016x} {rt:08x}\n")

    # 2. fx_rdiv (64-bit signed num, 48-bit positive den)
    rdiv_cases = [
        (0, 1), (1, 1), (-1, 1), (0, 2), (1, 2), (-1, 2), (2, 2), (-2, 2),
        (3, 2), (-3, 2), (4, 2), (-4, 2), (5, 2), (-5, 2),
        (1, 3), (-1, 3), (2, 3), (-2, 3), (3, 3), (-3, 3),
        (3, 6), (-3, 6), (9, 6), (-9, 6), (127 * 65536, 65536), (-127 * 65536, 65536),
        ((1 << 58), 1), (-(1 << 58), 1), ((1 << 58), (1 << 40) + 7), (-(1 << 58), (1 << 40) + 7),
        ((1 << 50), (1 << 47)), (-(1 << 50), (1 << 47)),
    ]
    while len(rdiv_cases) < 500:
        db = int(g.integers(1, 47))
        d = int(g.integers(1, 1 << db))
        nb = int(g.integers(1, 59))
        n = int(g.integers(-(1 << nb), 1 << nb))
        rdiv_cases.append((n, d))
    with open(f"{a.out}/rdiv.hex", "w") as f:
        for n, d in rdiv_cases[:500]:
            q = int(I.rdiv(np.int64(n), np.int64(d)))
            f.write(f"{u64(n):016x} {d:012x} {u64(q):016x}\n")

    # 3. fx_rdiv_vec (10 denominators x 100 back-to-back numerators, |q| < 2^31)
    vec_dens = [1, 2, 3, 7, 127, 65536, 1234567, (1 << 28) + 12345, (1 << 36) - 1, (1 << 44) + 98765]
    with open(f"{a.out}/rdiv_vec.hex", "w") as f:
        for d in vec_dens:
            nums = [0, 1, -1, d // 2, -(d // 2), d, -d, 3 * d // 2, -(3 * d // 2),
                    127 * d, -127 * d]
            max_q = min((1 << 30), ((1 << 58) // d))
            for _ in range(100 - len(nums)):
                q_t = int(g.integers(-max_q, max_q + 1))
                off = int(g.integers(-d, d + 1))
                n = q_t * d + off
                if abs(n) < (1 << 59):
                    nums.append(n)
                else:
                    nums.append(0)
            for idx_n, n in enumerate(nums[:100]):
                q = int(I.rdiv(np.int64(n), np.int64(d)))
                assert abs(q) < (1 << 32)
                f.write(f"{1 if idx_n == 0 else 0} {d:012x} {u64(n):016x} {u64(q):016x}\n")

    # 4. fx_lut tables and test vectors
    def write_table(path, tbl):
        with open(path, "w") as f:
            for v in tbl:
                f.write(f"{u26(v):07x}\n")

    # Real decay F24 table (including exact 2^24 = 16777216 at z = -16)
    t_decay = I.make_lut(lambda z: np.exp(-1.5 * np.logaddexp(0, z - 4.0)), 24)
    assert t_decay.max() == (1 << 24)
    # T_EXP only used on [-16, 0] (indices 0..1024; 1025 also needed when x=0 reads [i,i+1])
    t_exp_hw = np.where(np.arange(I.N_LUT + 1) <= 1025, I.T_EXP, 0)

    write_table(f"{a.out}/t_sigmoid.hex", I.T_SIGMOID)
    write_table(f"{a.out}/t_silu16.hex", I.T_SILU[16])
    write_table(f"{a.out}/t_exp.hex", t_exp_hw)
    write_table(f"{a.out}/t_silu20.hex", I.T_SILU[20])
    write_table(f"{a.out}/t_decay24.hex", t_decay)

    def make_xs(frac, neg_only=False):
        xs = [0, -1, -(16 << frac) - 1, -(16 << frac), -(16 << frac) + 1,
              -(1 << frac), -(1 << (frac - 6)) - 1, -(1 << (frac - 6))]
        if not neg_only:
            xs += [1, (16 << frac) - 1, (16 << frac), (16 << frac) + 1,
                   (16 << frac) - (1 << (frac - 6)), 1 << frac, (1 << 28), -(1 << 28)]
        else:
            xs += [-(1 << 28)]
        while len(xs) < 500:
            v = int(g.integers(-(20 << frac), 1 if neg_only else (20 << frac)))
            xs.append(v)
        return xs[:500]

    # F16: sigmoid (mode 0), silu16 (mode 1), exp (mode 2, z <= 0), decay24 (mode 0)
    with open(f"{a.out}/lut_sig.hex", "w") as f:
        for x in make_xs(16):
            y = int(I.lut(np.int64(x), I.T_SIGMOID, 16))
            f.write(f"{u32(x):08x} {u32(y):08x}\n")
    with open(f"{a.out}/lut_silu16.hex", "w") as f:
        for x in make_xs(16):
            y = int(I.silu(np.int64(x), 16))
            f.write(f"{u32(x):08x} {u32(y):08x}\n")
    with open(f"{a.out}/lut_exp.hex", "w") as f:
        for x in make_xs(16, neg_only=True):
            y = 0 if x < (I.LUT_LO << 16) else int(I.lut(np.int64(x), I.T_EXP, 16))
            f.write(f"{u32(x):08x} {u32(y):08x}\n")
    with open(f"{a.out}/lut_decay24.hex", "w") as f:
        for x in make_xs(16):
            y = int(I.lut(np.int64(x), t_decay, 16))
            f.write(f"{u32(x):08x} {u32(y):08x}\n")
    with open(f"{a.out}/lut_silu20.hex", "w") as f:
        for x in make_xs(20):
            y = int(I.silu(np.int64(x), 20))
            f.write(f"{u32(x):08x} {u32(y):08x}\n")

    print(f"wrote fx_ops vectors to {a.out}")


if __name__ == "__main__":
    main()
