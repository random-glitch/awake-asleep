"""Train a 16k BPE tokenizer and pack FineWeb-Edu and code into uint16 token files.

v1 (P0 toy): prose only.
    python -m aa.prep_data tokenizer --shard 000             # tok/bpe16k.json
    python -m aa.prep_data pack --shard 000 --val-docs 5000  # data/000.bin + data/val.bin
v2 (E1 on): prose plus Python/Go from aa.prep_code, so code tokenizes about as well as text.
    python -m aa.prep_data tokenizer --name bpe16k-v2 --code-files 80000
    python -m aa.prep_data pack --name bpe16k-v2 --shard 000 --val-docs 5000   # data/v2/fw-000.bin, val.bin
    python -m aa.prep_data pack-code --name bpe16k-v2 --val-files 2000         # data/v2/code.bin, val-code.bin

Token files are flat uint16 arrays with EOT (id 0) between documents. They live under
./work, never in git.
"""
import argparse
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SRC = "./datasets/fineweb-edu"
CODE = "./datasets/github-code-pygo"
OUT = "./work"
VOCAB = 16384
EOT = "<|endoftext|>"


def docs(shard, limit=None, skip=0):
    pf = pq.ParquetFile(f"{SRC}/{shard}_00000.parquet")
    n = 0
    for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
        for t in batch.column(0).to_pylist():
            if n >= skip:
                yield t
            n += 1
            if limit is not None and n >= skip + limit:
                return


def code_files(limit=None, skip=0):
    """Python and Go files in a fixed order (shard by shard)."""
    import glob
    n = 0
    for f in sorted(glob.glob(f"{CODE}/[0-9]*.parquet")):
        for t in pq.read_table(f, columns=["code"]).column(0).to_pylist():
            if n >= skip:
                yield t
            n += 1
            if limit is not None and n >= skip + limit:
                return


def mixed(shard, n_docs, n_code):
    """Prose and code interleaved evenly, so the BPE merges see both throughout."""
    a, b = docs(shard, n_docs), code_files(n_code)
    every = max(1, n_docs // max(n_code, 1))
    for i, t in enumerate(a):
        yield t
        if n_code and i % every == every - 1:
            c = next(b, None)
            if c is not None:
                yield c
    yield from b


def paths(name):
    tok = f"{OUT}/tok/{name}.json"
    data = f"{OUT}/data" if name == "bpe16k" else f"{OUT}/data/{name.split('-')[-1]}"
    return tok, data


def train_tokenizer(shard, n_docs, name="bpe16k", n_code=0):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(
        vocab_size=VOCAB,
        special_tokens=[EOT],  # id 0
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
    )
    tok.train_from_iterator(mixed(shard, n_docs, n_code), trainer=tr, length=n_docs + n_code)
    path = paths(name)[0]
    os.makedirs(f"{OUT}/tok", exist_ok=True)
    tok.save(path)
    assert tok.token_to_id(EOT) == 0
    print("vocab", tok.get_vocab_size(), "->", path)


def writer(tok):
    def write(path, it):
        n = 0
        with open(path + ".part", "wb") as f:
            buf = []
            for t in it:
                buf.append(t)
                if len(buf) == 4096:
                    n += _flush(f, tok, buf)
                    buf = []
            if buf:
                n += _flush(f, tok, buf)
        os.replace(path + ".part", path)
        print(path, f"{n/1e6:.1f}M tokens", flush=True)
    return write


def pack(shard, val_docs, name="bpe16k"):
    tok_path, data = paths(name)
    write = writer(Tokenizer.from_file(tok_path))
    os.makedirs(data, exist_ok=True)
    prefix = "" if name == "bpe16k" else "fw-"
    # The first val_docs documents of the shard are held out (only taken from one shard).
    if val_docs:
        write(f"{data}/val.bin", docs(shard, val_docs))
    write(f"{data}/{prefix}{shard}.bin", docs(shard, skip=val_docs))


def pack_code(val_files, name):
    tok_path, data = paths(name)
    write = writer(Tokenizer.from_file(tok_path))
    os.makedirs(data, exist_ok=True)
    if val_files:
        write(f"{data}/val-code.bin", code_files(val_files))
    write(f"{data}/code.bin", code_files(skip=val_files))


def _flush(f, tok, texts):
    out = []
    for e in tok.encode_batch(texts):
        out.extend(e.ids)
        out.append(0)
    a = np.asarray(out, dtype=np.uint16)
    a.tofile(f)
    return a.size


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tokenizer", "pack", "pack-code"])
    ap.add_argument("--name", default="bpe16k", help="tokenizer name; anything but bpe16k packs to data/<suffix>/")
    ap.add_argument("--code-files", type=int, default=0, help="code files mixed into tokenizer training")
    ap.add_argument("--val-files", type=int, default=0)
    ap.add_argument("--shard", default="000")
    ap.add_argument("--docs", type=int, default=400_000, help="documents used to train the tokenizer")
    ap.add_argument("--val-docs", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "tokenizer":
        train_tokenizer(a.shard, a.docs, a.name, a.code_files)
    elif a.cmd == "pack":
        pack(a.shard, a.val_docs, a.name)
    else:
        pack_code(a.val_files, a.name)
    sys.exit(0)
