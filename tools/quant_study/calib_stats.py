"""Accumulates, for every layer, the expert-input covariance H_L = sum x x^T over all tokens and, for every expert, the
sum of x_j^2 over its routed tokens and their count: what gptq_quant.py needs (the layer correlation and the expert
diagonals, see gptq_study.py).

  python calib_stats.py PSL.exe MODEL.psw TOK chats.txt files.txt OUT.npz [-t 6] [--root NAME=DIR ...]

chats.txt: conversations separated by a line "\\x00" (calib_gen.py --format); files.txt: one source file per line
(code and docs), of which at most PER_FILE tokens are taken from the middle. --root NAME=DIR maps a path that starts
with NAME/ to DIR (calib/files.txt, the list used for P6.5, names repo/, ik_llama.cpp/ and python3.12/). Every piece is tokenized with psl
--tokenize (a BOS first), the pieces are packed into sequences of up to SEQ tokens, and each sequence is run through
psl --stats (batched prefill, idle priority); the statistics file is read and deleted.
"""
import os
import random
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

E, N_EXP, SEQ, PER_FILE = 2816, 128, 4096, 1024
IDLE = 0x40  # IDLE_PRIORITY_CLASS


def tokenize(psl, tok, text, tmp):
    p = os.path.join(tmp, "piece.txt")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    out = subprocess.run([psl, "--tok", tok, "--tokenize", p], capture_output=True, text=True, check=True).stdout
    return [int(x) for x in out.strip().split(",")]


def pieces(psl, tok, chats_path, files_path, tmp, roots=None):
    rng = random.Random(0)
    res = []
    for c in open(chats_path, encoding="utf-8").read().split("\n\x00\n"):
        if c.strip():
            res.append(("chat", tokenize(psl, tok, c, tmp)[:SEQ]))
    for path in [l.strip() for l in open(files_path, encoding="utf-8") if l.strip()]:
        head, _, rest = path.partition("/")
        if roots and head in roots:
            path = os.path.join(roots[head], rest)
        text = open(path, encoding="utf-8", errors="replace").read()
        ids = tokenize(psl, tok, text, tmp)
        if len(ids) > PER_FILE:
            s = rng.randrange(1, len(ids) - PER_FILE + 1)
            ids = [ids[0]] + ids[s:s + PER_FILE - 1]
        res.append(("file", ids))
    return res


def pack(ps):
    seqs, cur = [], []
    for _, ids in ps:
        if cur and len(cur) + len(ids) > SEQ:
            seqs.append(cur)
            cur = []
        cur = cur + ids
    if cur:
        seqs.append(cur)
    return seqs


def main():
    psl, model, tok, chats, files, out = sys.argv[1:7]
    threads = sys.argv[sys.argv.index("-t") + 1] if "-t" in sys.argv else "6"
    roots = dict(sys.argv[i + 1].split("=", 1) for i, a in enumerate(sys.argv) if a == "--root")
    tmp = tempfile.mkdtemp(prefix="psl-stats-")
    ps = pieces(psl, tok, chats, files, tmp, roots)
    n_chat = sum(len(i) for k, i in ps if k == "chat")
    n_file = sum(len(i) for k, i in ps if k == "file")
    seqs = pack(ps)
    print(f"{len(ps)} pieces: chat {n_chat} tokens, files {n_file} tokens; {len(seqs)} sequences", flush=True)
    H = None
    D = np.zeros((0,))
    cnt = None
    ntok = 0
    t0 = time.time()
    for si, seq in enumerate(seqs):
        ids_path, st_path = os.path.join(tmp, "ids.txt"), os.path.join(tmp, "seq.stats")
        open(ids_path, "w").write(",".join(map(str, seq)))
        subprocess.run([psl, "-m", model, "--tokens-file", ids_path, "-n", "0", "-t", threads, "--ctx", str(SEQ + 64),
                        "--stats", st_path, "-q"], check=True, capture_output=True, creationflags=IDLE)
        with open(st_path, "rb") as f:
            while True:
                h = f.read(12)
                if not h:
                    break
                il, n, nu = struct.unpack("<3i", h)
                idx = np.frombuffer(f.read(4 * n * nu), np.int32).reshape(n, nu)
                X = np.frombuffer(f.read(4 * n * E), np.float32).reshape(n, E)
                if H is None:
                    H = {}
                    D = np.zeros((64, N_EXP, E))
                    cnt = np.zeros((64, N_EXP), np.int64)
                if il not in H:
                    H[il] = np.zeros((E, E), np.float32)
                H[il] += X.T @ X
                R = np.zeros((n, N_EXP), np.float32)  # routing one-hot: R[t, e] = 1 if token t uses expert e
                R[np.arange(n)[:, None], idx] = 1.0
                D[il] += R.T @ (X * X)
                cnt[il] += R.sum(0).astype(np.int64)
                if il == 0:
                    ntok += n
        os.remove(st_path)
        el = time.time() - t0
        print(f"sequence {si + 1}/{len(seqs)}: {len(seq)} tokens, total {ntok}, {el:.0f} s, "
              f"eta {el / (si + 1) * (len(seqs) - si - 1):.0f} s", flush=True)
    layers = sorted(H)
    np.savez(out, layers=np.array(layers), H=np.stack([H[i] for i in layers]), D=D[layers], cnt=cnt[layers],
             ntok=ntok, n_chat=n_chat, n_file=n_file)
    print(f"saved {out}: {ntok} tokens, {len(layers)} layers")


if __name__ == "__main__":
    main()
