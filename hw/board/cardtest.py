"""Card test for tmv: turn gen_tmv.py vectors into a System Console command file, and check
what the card returns against expect.hex (and the per-unit hash) afterwards.

    python hw/board/cardtest.py make  VECDIR CMDFILE [PASS ...]   # UNITS must be the image's (82)
    python hw/board/cardtest.py check VECDIR RESULTS
"""
import re
import sys

GS, CHUNK = 9, 2048


def params(d):
    return {m[0]: int(m[1]) for m in re.findall(r"`define (\w+) (\d+)", open(f"{d}/params.svh").read())}


def hexes(path):
    return [int(x, 16) for x in open(path).read().split()]


def make(d, out, sel=None):
    p = params(d)
    U, NW, NL, T = p["UNITS"], p["NW"], p["NL"], p["NTOK"]
    assert U == 82, "the card image has 82 units"
    assert NL * NW <= 9216 and NL <= 512
    w, s, c, k = (hexes(f"{d}/{n}.hex") for n in ("weights", "scales", "codes", "ka"))
    f = open(out, "w")
    wr = lambda word, vals: f.write("w 0x%x %s\n" % (4 * word, " ".join("0x%x" % v for v in vals)))
    for u in range(U):
        wr(0x18, [u]); wr(0x19, [0])
        ws = w[u * NL * NW:(u + 1) * NL * NW]
        for i in range(0, len(ws), CHUNK):
            vals = []
            for x in ws[i:i + CHUNK]:
                vals += [x & 0xFFFFFFFF, x >> 32]
            wr(0x1000, vals)
        wr(0x1A, [u]); wr(0x1B, [0]); wr(0x2000, s[u * NL:(u + 1) * NL])
    wr(0x11, [0, NW, NL]); wr(0x15, [p["ADJ"]])
    for t in range(T):
        wr(0x1C, [0])
        vals = []
        for j in range(NW):
            x = c[t * NW + j]
            vals += [(x >> (32 * i)) & 0xFFFFFFFF for i in range(7)] + [0]
        wr(0x2800, vals); wr(0x14, [k[t]])
        for q in (sel if sel else range(NL)):         # every run hashes all passes
            f.write(f"run {t} {q}\n")


def check(d, res):
    p = params(d)
    U, NW, NL, T, R = p["UNITS"], p["NW"], p["NL"], p["NTOK"], p["ROWS"]
    e = [tuple(int(x, 16) for x in l.split()) for l in open(f"{d}/expect.hex")]
    runs = {}
    cyc = set()
    bad = 0
    for line in open(res):
        v = line.split()
        t, q, cycles, passes = int(v[1]), int(v[2]), int(v[3], 0), int(v[4], 0)
        runs[t, q] = [int(x, 0) for x in v[5:]]
        cyc.add(cycles)
        if passes != NL:
            print(f"tok {t} pass {q}: {passes} passes, want {NL}"); bad += 1
    M64 = (1 << 64) - 1
    nrow = 0
    for t in range(T):
        h = [0] * U                                   # expected hash over all passes
        for q in range(NL):
            for u in range(U):
                r = u + U * q
                ea, ey = e[t * R + r] if r < R else (0, 0)
                h[u] = (((h[u] << 7) | (h[u] >> 57)) & M64) ^ (ea << 46) ^ ey
        qs = [q for (tt, q) in runs if tt == t]
        if not qs:
            print(f"tok {t}: no runs"); bad += 1
        for q in qs:
            blk = runs[t, q]
            for u in range(U):
                o = 72 * (u // GS) + 8 * (u % GS)
                acc, ylo, yhi, hlo, hhi = blk[o:o + 5]
                r = u + U * q
                ea, ey = e[t * R + r] if r < R else (0, 0)
                got = (acc & 0x3FFFF, ((yhi & 0xFFFF) << 32) | ylo)
                nrow += r < R
                if r < R and got != (ea, ey):
                    if bad < 10:
                        print(f"tok {t} row {r}: acc {got[0]:05x} y {got[1]:012x}, want {ea:05x} {ey:012x}")
                    bad += 1
                if ((hhi << 32) | hlo) != h[u]:
                    if bad < 10:
                        print(f"tok {t} pass {q} unit {u}: hash {(hhi << 32) | hlo:016x}, want {h[u]:016x}")
                    bad += 1
    print(f"{'PASS' if not bad else 'FAIL'}: card, {T} tokens x {R} rows (all hashed, {nrow} read back), "
          f"{bad} mismatches; "
          f"busy cycles a run {sorted(cyc)} ({NL * NW} issue; {max(cyc) / 250:.1f} us at 250 MHz)")
    return bad == 0


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3], [int(q) for q in sys.argv[4:]])
    else:
        sys.exit(0 if check(sys.argv[2], sys.argv[3]) else 1)
