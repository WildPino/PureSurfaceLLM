"""Compare two tensor dumps (tools/llama-dump and psl --dump), layer by layer.

For every tensor name present in both files and every position, prints the relative error ||a - b|| / ||b|| and the
cosine similarity, b being the reference. Summary: per layer, the worst relative error over positions of a few key
tensors, and the top-1 agreement of the logits.

  python tools/compare_dump.py ref/q2-capital.bin ref/psl-capital.bin [--names l_out,attn_out] [--pos 0]
"""

import argparse
import collections
import re
import struct

import numpy as np


def read(path):
    out = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                break
            n = struct.unpack("<I", h)[0]
            name = f.read(n).decode()
            pos, nd = struct.unpack("<iI", f.read(8))
            ne = struct.unpack("<4q", f.read(32))
            cnt = struct.unpack("<Q", f.read(8))[0]
            data = np.frombuffer(f.read(cnt * 4), dtype=np.float32)
            out[(name, pos)] = data  # a later record with the same name and position replaces an earlier one
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("test")
    ap.add_argument("--names", default="")
    ap.add_argument("--pos", type=int, default=None)
    a = ap.parse_args()
    ref, test = read(a.ref), read(a.test)
    names = set(a.names.split(",")) if a.names else None

    rows = []
    for key in sorted(set(ref) & set(test), key=lambda k: (k[1], k[0])):
        name, pos = key
        if a.pos is not None and pos != a.pos:
            continue
        base = re.sub(r"-\d+$", "", name)
        if names and base not in names and name not in names:
            continue
        r, t = ref[key].astype(np.float64), test[key].astype(np.float64)
        if r.shape != t.shape:
            # expert tensors: compare as sets of rows only when the shapes agree
            print(f"{name} pos {pos}: shape mismatch {r.shape} vs {t.shape}")
            continue
        rel = np.linalg.norm(r - t) / (np.linalg.norm(r) + 1e-30)
        cos = float(r @ t / (np.linalg.norm(r) * np.linalg.norm(t) + 1e-30))
        rows.append((pos, name, rel, cos))

    if names or a.pos is not None:
        for pos, name, rel, cos in rows:
            print(f"pos {pos:3d} {name:28s} rel {rel:.2e} cos {cos:.6f}")

    worst = collections.defaultdict(float)
    for pos, name, rel, cos in rows:
        worst[name] = max(worst[name], rel)
    layer_re = re.compile(r"^(.*)-(\d+)$")
    per_layer = collections.defaultdict(dict)
    for name, rel in worst.items():
        m = layer_re.match(name)
        if m:
            per_layer[int(m.group(2))][m.group(1)] = rel
    keys = ["attn_norm", "Qcur_pos", "Kcur_pos", "kqv_out", "attn_out", "ffn_moe_logits", "ffn_moe_out", "ffn_mlp",
            "l_out"]
    print("worst relative error over positions")
    print("layer " + " ".join(f"{k:>14s}" for k in keys))
    for il in sorted(per_layer):
        print(f"{il:5d} " + " ".join(f"{per_layer[il].get(k, float('nan')):14.2e}" for k in keys))
    for k in ["result_norm", "result_output"]:
        if k in worst:
            print(f"{k}: worst rel {worst[k]:.2e}")

    agree = total = 0
    for (name, pos), r in ref.items():
        if name == "result_output" and (name, pos) in test:
            total += 1
            agree += int(np.argmax(r) == np.argmax(test[(name, pos)]))
    if total:
        print(f"top-1 agreement: {agree}/{total}")


if __name__ == "__main__":
    main()
