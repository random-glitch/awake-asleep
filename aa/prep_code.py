"""Pull permissively licensed Python and Go from codeparrot/github-code-clean.

    python -m aa.prep_code --shards 32        # shards 0..31, resumable

Each source shard (~355 MB, all languages) is downloaded, filtered and deleted; what is
kept goes to ./datasets/github-code-pygo/<nnnnn>.parquet (code, language, license,
repo, path). Kept: MIT, Apache-2.0, BSD-2/3, ISC, Unlicense, CC0; files of 100 bytes to
100 kB; Go files marked generated ("DO NOT EDIT") are dropped, as are files with very
long lines (minified or data blobs).
"""
import argparse
import os
import urllib.request

import pyarrow as pa
import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/codeparrot/github-code-clean/resolve/main/data/train-{:05d}-of-00880.parquet"
OUT = "./datasets/github-code-pygo"
TMP = "./scratch/code"
PERMISSIVE = {"mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0"}
LANGS = {"Python", "GO"}


def keep(code, lang):
    n = len(code)
    if n < 100 or n > 100_000:
        return False
    if lang == "GO" and "DO NOT EDIT" in code[:1000]:
        return False
    lines = code.count("\n") + 1
    return n / lines < 100 and max(map(len, code.split("\n"))) < 1000


def do_shard(i):
    dst = f"{OUT}/{i:05d}.parquet"
    if os.path.exists(dst):
        return
    src = f"{TMP}/{i:05d}.parquet"
    urllib.request.urlretrieve(URL.format(i), src + ".part")
    os.replace(src + ".part", src)
    t = pq.read_table(src, columns=["code", "repo_name", "path", "language", "license"])
    cols = {c: t.column(c).to_pylist() for c in t.column_names}
    rows = [k for k, (code, lang, lic) in enumerate(zip(cols["code"], cols["language"], cols["license"]))
            if lang in LANGS and lic in PERMISSIVE and keep(code, lang)]
    out = pa.table({"code": [cols["code"][k] for k in rows],
                    "language": ["Go" if cols["language"][k] == "GO" else "Python" for k in rows],
                    "license": [cols["license"][k] for k in rows],
                    "repo": [cols["repo_name"][k] for k in rows],
                    "path": [cols["path"][k] for k in rows]})
    pq.write_table(out, dst + ".part", compression="zstd")
    os.replace(dst + ".part", dst)
    os.remove(src)
    mb = {L: sum(len(c) for c, l in zip(out.column("code").to_pylist(), out.column("language").to_pylist())
                 if l == L) / 1e6 for L in ("Python", "Go")}
    print(f"{i:05d}: {len(rows)} files, Python {mb['Python']:.1f} MB, Go {mb['Go']:.1f} MB", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=32)
    ap.add_argument("--start", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    for i in range(a.start, a.start + a.shards):
        do_shard(i)
