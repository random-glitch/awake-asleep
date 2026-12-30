"""Sample text from a trained run.

    python -m aa.generate --run p0-toy "The heart pumps blood"
"""
import argparse
import json

import torch
from tokenizers import Tokenizer

from aa.model import AwakeAsleep, Config

ROOT = os.environ.get("AA_DATA_DIR", "./work")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("prompt", nargs="+")
    a = ap.parse_args()
    ck = torch.load(f"{ROOT}/runs/{a.run}/ckpt.pt", map_location="cuda")
    model = AwakeAsleep(Config(**ck["config"])).cuda()
    model.load_state_dict(ck["model"])
    model.eval()
    args = json.load(open(f"{ROOT}/runs/{a.run}/meta.json"))["args"]
    tok = Tokenizer.from_file(args.get("tok", f"{ROOT}/tok/bpe16k.json"))
    ids = torch.tensor([tok.encode(" ".join(a.prompt)).ids], device="cuda")
    print(tok.decode(model.generate(ids, a.n, a.temperature)[0].tolist()))


if __name__ == "__main__":
    main()
