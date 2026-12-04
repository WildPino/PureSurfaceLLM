"""Does a Hadamard rotation of the expert input lower the 2-bit quantization error of Gemma 4's expert gate/up?

For an expert matrix W (1408 x 2816) and its routed inputs x (the ffn_norm_2 output), W x = (W R)(R^T x) for any
orthogonal R. Quantize W R instead of W (importance matrix from R^T x) and compare the output error
||(Q(W R) - W R) R^T x||^2 / ||W x||^2 with the plain ||(Q(W) - W) x||^2 / ||W x||^2 on held-out tokens.

  PYTHONPATH=<ik>/gguf-py python rot_study.py act.bin Q8_0.gguf

act.bin: psl --dump with PSL_DUMP_ONLY=ffn_norm_2-L,ffn_moe_probs-L,... for the layers studied (bench/RESULTS.md P6.4).
"""
import os
import struct
import subprocess
import sys
import time

import gguf
import numpy as np
from gguf.quants import dequantize

HERE = os.path.dirname(os.path.abspath(__file__))
TMP_TAG = "rot"
E = 2816
LAYERS = [int(x) for x in os.environ.get("ROT_LAYERS", "3,10,17,24").split(",")]
N_EXP = int(os.environ.get("ROT_EXPERTS", "4"))
TYPES = {"IQ2_XS": 17, "IQ2_KS": 145, "IQ2_K": 137}
TYPES = {k: v for k, v in TYPES.items() if k in os.environ.get("ROT_TYPES", ",".join(TYPES)).split(",")}


def read_dump(path, layers):
    """-> {layer: (X [T, E] expert inputs, P [T, 128] router probabilities)}, records in token order."""
    want = {f"ffn_norm_2-{il}" for il in layers} | {f"ffn_moe_probs-{il}" for il in layers}
    acc = {n: [] for n in want}
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                break
            ln = struct.unpack("<I", h)[0]
            name = f.read(ln).decode()
            pos, nd = struct.unpack("<II", f.read(8))
            f.read(32)
            n = struct.unpack("<Q", f.read(8))[0]
            if name in want:
                acc[name].append(np.frombuffer(f.read(4 * n), dtype=np.float32))
            else:
                f.seek(4 * n, 1)
    return {il: (np.stack(acc[f"ffn_norm_2-{il}"]), np.stack(acc[f"ffn_moe_probs-{il}"])) for il in layers}


def hadamard_sylvester(n):
    h = np.array([[1.0]])
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h


def hadamard_paley(q):
    """Paley construction I: q prime, q = 3 mod 4 -> Hadamard matrix of order q + 1."""
    res = {(i * i) % q for i in range(1, q)}
    chi = lambda a: 0 if a % q == 0 else (1 if a % q in res else -1)
    Q = np.array([[chi(j - i) for j in range(q)] for i in range(q)], dtype=np.float64)
    S = np.zeros((q + 1, q + 1))
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Q
    return S + np.eye(q + 1)


def rotations(seed=0):
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], E)
    h44 = hadamard_paley(43)
    assert np.allclose(h44 @ h44.T, 44 * np.eye(44))
    full = np.kron(hadamard_sylvester(64), h44) / np.sqrt(E)
    bd = np.kron(np.eye(E // 256), hadamard_sylvester(256) / 16.0)
    rots = {"none": None, "had256": signs[:, None] * bd, "had64x44": signs[:, None] * full}
    for k, r in rots.items():
        if r is not None:
            assert np.allclose(r.T @ r, np.eye(E), atol=1e-9), k
    return rots


def qround(w, imat, tid):
    src, im, out = (os.path.join(HERE, f"_q_{TMP_TAG}_{s}.f32") for s in ("src", "im", "out"))
    np.ascontiguousarray(w, dtype=np.float32).tofile(src)
    np.ascontiguousarray(imat, dtype=np.float32).tofile(im)
    subprocess.run([os.path.join(HERE, "qround.exe"), str(tid), str(w.shape[1]), src, im, out], check=True,
                   capture_output=True)
    return np.fromfile(out, dtype=np.float32).reshape(w.shape)


def stats(w):
    """mean over rows of max|w| / rms(w) and of the excess kurtosis: how spiky the rows are."""
    rms = np.sqrt((w * w).mean(1))
    kurt = ((w ** 4).mean(1) / (w * w).mean(1) ** 2) - 3
    return float((np.abs(w).max(1) / rms).mean()), float(kurt.mean())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    act = read_dump(sys.argv[1], LAYERS)
    reader = gguf.GGUFReader(sys.argv[2])
    tens = {t.name: t for t in reader.tensors}
    rots = rotations()
    print(f"layers {LAYERS}, {N_EXP} most used experts each, types {list(TYPES)}\n")
    print("| layer | expert | tokens calib/test | rotation | max/rms | kurtosis | " +
          " | ".join(f"{t} rel. err" for t in TYPES) + " |")
    print("|---:|---:|---|---|---:|---:|" + "---:|" * len(TYPES))
    summary = {}
    for il in LAYERS:
        X, P = act[il]
        T = X.shape[0]
        top = np.argsort(-P, axis=1)[:, :8]
        counts = np.bincount(top.ravel(), minlength=P.shape[1])
        t = tens[f"blk.{il}.ffn_gate_up_exps.weight"]
        data = np.asarray(t.data)
        for e in np.argsort(-counts)[:N_EXP]:
            routed = np.where((top == e).any(1))[0]
            cal, test = routed[routed < T // 2], routed[routed >= T // 2]
            W = dequantize(data[e], gguf.GGMLQuantizationType.Q8_0).reshape(-1, E).astype(np.float64)
            ref = W @ X[test].T.astype(np.float64)
            ref_e = float((ref * ref).sum())
            for rn, R in rots.items():
                Wr = W if R is None else W @ R
                Xc = X[cal].astype(np.float64) if R is None else X[cal] @ R
                Xt = X[test].astype(np.float64) if R is None else X[test] @ R
                imat = (Xc * Xc).mean(0)
                mr, ku = stats(Wr)
                errs = []
                for tn, tid in TYPES.items():
                    d = qround(Wr, imat, tid).astype(np.float64) - Wr
                    out = d @ Xt.T
                    err = float((out * out).sum()) / ref_e
                    errs.append(err)
                    summary.setdefault((tn, rn), []).append(err)
                print(f"| {il} | {e} | {len(cal)}/{len(test)} | {rn} | {mr:.2f} | {ku:.2f} | " +
                      " | ".join(f"{x:.4f}" for x in errs) + " |", flush=True)
    print("\nMean relative output error (lower is better), and ratio to no rotation:\n")
    print("| type | none | had256 | had64x44 |")
    print("|---|---:|---:|---:|")
    for tn in TYPES:
        base = np.mean(summary[(tn, "none")])
        cells = [f"{np.mean(summary[(tn, rn)]):.4f}" + ("" if rn == "none" else
                 f" (×{np.mean(summary[(tn, rn)]) / base:.3f})") for rn in rots]
        print(f"| {tn} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\n{time.time() - t0:.0f} s")
