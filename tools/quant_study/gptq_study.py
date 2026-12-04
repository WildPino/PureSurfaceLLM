"""Error-compensated quantization (GPTQ / block LDLQ) of Gemma 4's expert gate/up, same file format.

The output error of a quantized matrix is tr(D H D^T), D = Q - W, H = E[x x^T] (the covariance of the expert's
inputs). Quantizing the input columns in blocks of 256 (IQ2_XS and IQ2_K superblocks are independent, so a block
quantizes the same as within a full row), the error E1 = W1 - Q1 of a block is compensated by changing the columns not
quantized yet:

  W_rest -= E1 · U11^-1 U12,   with H^-1 = U^T U (U upper triangular, the Cholesky factor of H^-1)

which equals the least-squares optimum W_rest += (W1 - Q1) H_1r H_rr^-1. What is left of the block's error after
that is E1 S E1^T with S = (U11^T U11)^-1 (a Schur complement of H): diag(S) is the block's importance matrix.

Estimates of the expert's H (n routed calibration tokens, d = 2816 dimensions):
  routed:  the sample covariance of the routed tokens (rank <= n; overfits when n is not >> d)
  shrink:  (n H_routed + d H_layer) / (n + d), pulled toward the covariance of all the layer's tokens
  corr:    D C D, C the correlation matrix of all the layer's tokens, D = sqrt of the expert's own E[x_j^2] (the
           diagonal an importance matrix already stores): one matrix per layer instead of one per expert

Calibration: the first half of the chat dump and calibration dumps 0..5; tests: the second half of the chat dump and
calibration dumps 6..7 (held out). Experts: per layer, the most used in both tests.

  PYTHONPATH=<ik>/gguf-py;. python gptq_study.py Q8_0.gguf chat.bin cal0.bin ... cal7.bin
"""
import os
import sys
import time

import gguf
import numpy as np
from gguf.quants import dequantize

import rot_study
from rot_study import E, qround, read_dump

rot_study.TMP_TAG = "gptq"

LAYERS = [int(x) for x in os.environ.get("ROT_LAYERS", "3,10,17,24").split(",")]
N_EXP = int(os.environ.get("ROT_EXPERTS", "2"))
TYPES = {"IQ2_XS": 17, "IQ2_K": 137}
TYPES = {k: v for k, v in TYPES.items() if k in os.environ.get("ROT_TYPES", ",".join(TYPES)).split(",")}
B = 256


def gptq(W, H, tid, damp):
    """W [rows, E] float64, H [E, E] -> dequantized Q, quantized block by block with error compensation."""
    H = H + damp * np.mean(np.diag(H)) * np.eye(E)
    U = np.linalg.cholesky(np.linalg.inv(H)).T  # H^-1 = U^T U, U upper triangular
    W = W.copy()
    Q = np.empty_like(W)
    for i1 in range(0, E, B):
        i2 = i1 + B
        U11 = U[i1:i2, i1:i2]
        S = np.linalg.inv(U11.T @ U11)
        Q[:, i1:i2] = qround(W[:, i1:i2], np.diag(S).copy(), tid)
        if i2 < E:
            E1 = W[:, i1:i2] - Q[:, i1:i2]
            W[:, i2:] -= E1 @ np.linalg.solve(U11, U[i1:i2, i2:])
    return Q


def top8(P):
    return np.argsort(-P, axis=1)[:, :8]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    reader = gguf.GGUFReader(sys.argv[1])
    tens = {t.name: t for t in reader.tensors}
    chat = read_dump(sys.argv[2], LAYERS)
    cal = [read_dump(p, LAYERS) for p in sys.argv[3:11]]
    methods = ["plain (imatrix)", "gptq routed-H", "gptq shrink", "gptq corr"]
    damps = {"gptq routed-H": 0.3, "gptq shrink": 0.1, "gptq corr": 0.3}
    print(f"layers {LAYERS}, {N_EXP} experts each, dampings {damps}\n")
    print("| layer | expert | calib tokens | test chat / code | method | " +
          " | ".join(f"{t} calib / chat / code" for t in TYPES) + " |")
    print("|---:|---:|---:|---|---|" + "---:|" * len(TYPES))
    summary = {}
    for il in LAYERS:
        Xch, Pch = chat[il]
        T = Xch.shape[0]
        parts = [(Xch[: T // 2], Pch[: T // 2])] + [c[il] for c in cal[:6]]
        Xc = np.concatenate([p[0] for p in parts]).astype(np.float64)
        Pc = np.concatenate([p[1] for p in parts])
        tests = {"chat": (Xch[T // 2:].astype(np.float64), Pch[T // 2:]),
                 "code": (np.concatenate([c[il][0] for c in cal[6:8]]).astype(np.float64),
                          np.concatenate([c[il][1] for c in cal[6:8]]))}
        cnt = {k: np.bincount(top8(P).ravel(), minlength=P.shape[1]) for k, (X, P) in tests.items()}
        H_layer = Xc.T @ Xc / len(Xc)
        dl = np.sqrt(np.diag(H_layer))
        C = H_layer / np.outer(dl, dl)
        top_c = top8(Pc)
        data = np.asarray(tens[f"blk.{il}.ffn_gate_up_exps.weight"].data)
        for e in np.argsort(-np.minimum(cnt["chat"], cnt["code"]))[:N_EXP]:
            Xe = Xc[(top_c == e).any(1)]
            Xt = {k: X[(top8(P) == e).any(1)] for k, (X, P) in tests.items()}
            W = dequantize(data[e], gguf.GGMLQuantizationType.Q8_0).reshape(-1, E).astype(np.float64)

            def err(Q, X):
                o, r = (Q - W) @ X.T, W @ X.T
                return float((o * o).sum() / (r * r).sum())

            n = len(Xe)
            H_rout = Xe.T @ Xe / n
            de = np.sqrt((Xe ** 2).mean(0))
            Hs = {"gptq routed-H": H_rout, "gptq shrink": (n * H_rout + E * H_layer) / (n + E),
                  "gptq corr": C * np.outer(de, de)}
            for mn in methods:
                cells = []
                for tn, tid in TYPES.items():
                    if mn.startswith("plain"):
                        Q = qround(W, de ** 2, tid).astype(np.float64)
                    else:
                        Q = gptq(W, Hs[mn], tid, damps[mn])
                    r = (err(Q, Xe), err(Q, Xt["chat"]), err(Q, Xt["code"]))
                    cells.append(" / ".join(f"{x:.4f}" for x in r))
                    summary.setdefault((tn, mn), []).append(r)
                print(f"| {il} | {e} | {n} | {len(Xt['chat'])} / {len(Xt['code'])} | {mn} | " + " | ".join(cells) + " |",
                      flush=True)
    print("\nMean relative output error, held-out chat and code (ratio to plain):\n")
    print("| method | " + " | ".join(f"{t} chat | {t} code" for t in TYPES) + " |")
    print("|---|" + "---:|---:|" * len(TYPES))
    for mn in methods:
        cells = []
        for tn in TYPES:
            base = np.mean(summary[(tn, methods[0])], axis=0)
            v = np.mean(summary[(tn, mn)], axis=0)
            for j in (1, 2):
                cells.append(f"{v[j]:.4f}" + ("" if mn == methods[0] else f" (×{v[j] / base[j]:.3f})"))
        print(f"| {mn} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\n{time.time() - t0:.0f} s")
