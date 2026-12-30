"""Fast live autoregressive text generation on the Catapult v2 FPGA card via aa_pcie (C + AVX2 + PCIe DMA).

Usage on the FPGA host:
  # 100% on-card DDR3 (after `sudo ./aa_pcie load-full <bundle_dir>`): ~880 tok/s end-to-end!
  python3 aa_gen_live.py --bundle ~/aa_card/e2t4_fpga --bin ~/aa_card/aa_pcie \
      --prompt "The president of the National Institute for Play" --tokens 120 --temp 0.7

  # Strata-style Hybrid DDR3 + Host-RAM streaming (e.g. --hot-layers 3 or --hot-layers 0 for 100% Host RAM!):
  python3 aa_gen_live.py --bundle ~/aa_card/e2t4_fpga --bin ~/aa_card/aa_pcie \
      --hot-layers 0 --prompt "The president of the National Institute for Play" --tokens 120 --temp 0.7
"""
import argparse
import json
import os
import subprocess
import sys


def encode_greedy(prompt, vocab):
    vmap = {s: i for i, s in enumerate(vocab)}
    ids = []
    pos = 0
    while pos < len(prompt):
        matched = None
        for l in range(min(24, len(prompt) - pos), 0, -1):
            sub = prompt[pos:pos + l]
            if sub in vmap:
                matched = (vmap[sub], l)
                break
        if matched:
            ids.append(matched[0])
            pos += matched[1]
        else:
            pos += 1
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--bin", default="./aa_pcie")
    ap.add_argument("--prompt", default="The president of the National Institute for Play")
    ap.add_argument("--tokens", type=int, default=100)
    ap.add_argument("--temp", type=float, default=0.7, help="0 = greedy argmax")
    ap.add_argument("--hot-layers", type=int, default=-1,
                    help="-1 = use already-loaded DDR3 (`gen`); 0..6 = live Strata hybrid (`gen-hybrid`)")
    ap.add_argument("--no-sudo", action="store_true")
    a = ap.parse_args()

    vocab = json.load(open(os.path.join(a.bundle, "vocab.json")))
    prompt_ids = encode_greedy(a.prompt, vocab)
    if not prompt_ids:
        sys.exit("ERROR: prompt encoded to 0 tokens")
    ids_csv = ",".join(str(i) for i in prompt_ids)

    cmd = [] if a.no_sudo else ["sudo"]
    if a.hot_layers >= 0:
        cmd += [a.bin, "gen-hybrid", a.bundle, str(a.hot_layers), str(a.tokens), str(a.temp), ids_csv]
    else:
        cmd += [a.bin, "gen", a.bundle, str(a.tokens), str(a.temp), ids_csv]

    env = os.environ.copy()
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")
    out = subprocess.check_output(cmd, text=True, env=env)
    for line in out.splitlines():
        if line.startswith("IDS:"):
            gen_ids = [int(x) for x in line[4:].split(",") if x]
            text = "".join(vocab[i] for i in gen_ids if 0 <= i < len(vocab))
            print(f"Prompt ({len(prompt_ids)} toks): {a.prompt}{text}")
            print("---")
        else:
            print(line)


if __name__ == "__main__":
    main()
