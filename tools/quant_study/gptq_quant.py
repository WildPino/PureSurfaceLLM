"""GPTQ (block LDLQ) quantization of every expert gate/up tensor of Gemma 4 26B-A4B, written as a donor GGUF for
tools/gguf_swap_experts.py (same tensor names, the new type's bytes).

  PYTHONPATH=<ik>/gguf-py;. python gptq_quant.py STATS.npz Q8_0.gguf BASE.gguf TYPE OUT.gguf [--lam 0.3] [-j 6]

STATS.npz from calib_stats.py; Q8_0.gguf the source weights; BASE.gguf the file whose IQ2_XS gate/up tensors are
replaced (UD-Q2_K_XL: its one IQ3_XXS layer is kept); TYPE IQ2_XS or IQ2_K. --imatrix GGUF takes the expert
diagonals from an importance matrix instead of STATS; --plain quantizes without error compensation (a baseline). Then:

  python tools/gguf_swap_experts.py UD-Q2_K_XL.gguf OUT.gguf FULL.gguf --only-type IQ2_XS     (bench/RESULTS.md P6.5)

The H of expert e in layer l is D_e (C_l + lam I) D_e: C_l the correlation matrix of the layer's expert inputs over
all calibration tokens, D_e = diag(sqrt(E[x_j^2])) over the expert's own tokens (shrunk toward the layer's by K0
tokens), the damping relative to each channel. Then one Cholesky factorization per layer serves every expert:

  (C + lam I)^-1 = V^T V  =>  H_e^-1 = (V D_e^-1)^T (V D_e^-1),  U_e = V D_e^-1  (upper triangular)

so the block update E1 U11^-1 U12 becomes (E1 D1) (V11^-1 V12) D2^-1 and the block importance diag((U11^T U11)^-1)
becomes d1^2 * diag((V11^T V11)^-1): the matrices in the middle are computed once per layer.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import ctypes
import time
from concurrent.futures import ThreadPoolExecutor

import gguf
import numpy as np
from gguf.quants import dequantize

E, B, K0 = 2816, 256, 64
TYPES = {"IQ2_XS": 17, "IQ2_K": 137}
HERE = os.path.dirname(os.path.abspath(__file__))


def load_qlib(path):
    L = ctypes.CDLL(path)
    L.ql_row_size.restype = ctypes.c_size_t
    L.ql_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    L.ql_quantize.restype = ctypes.c_size_t
    L.ql_quantize.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
                              ctypes.c_void_p, ctypes.c_void_p]
    return L


def layer_factors(H, lam):
    """-> per block k: G_k = V11^-1 V12 [256, E - i2] and s_k = diag((V11^T V11)^-1) [256]."""
    dl = np.sqrt(np.diag(H))
    C = H / np.outer(dl, dl)
    V = np.linalg.cholesky(np.linalg.inv(C + lam * np.eye(E))).T
    G, s = [], []
    for i1 in range(0, E, B):
        i2 = i1 + B
        V11 = V[i1:i2, i1:i2]
        G.append(np.linalg.solve(V11, V[i1:i2, i2:]).astype(np.float32) if i2 < E else None)
        s.append(np.diag(np.linalg.inv(V11.T @ V11)))
    return G, s


def quantize_expert(ql, tid, W, d, G, s, sb):
    """W [rows, E] float32 (modified), d [E] -> quantized bytes [rows, E / 256 * sb]."""
    rows = W.shape[0]
    out = np.empty((rows, E // B, sb), np.uint8)
    tmp = np.empty((rows, sb), np.uint8)
    deq = np.empty((rows, B), np.float32)
    for k, i1 in enumerate(range(0, E, B)):
        i2 = i1 + B
        Wk = np.ascontiguousarray(W[:, i1:i2])
        imp = np.ascontiguousarray((d[i1:i2] ** 2 * s[k]).astype(np.float32))
        ql.ql_quantize(tid, Wk.ctypes.data, tmp.ctypes.data, rows, B, imp.ctypes.data, deq.ctypes.data)
        out[:, k] = tmp
        if i2 < E and G[k] is not None:
            E1 = (Wk - deq) * d[None, i1:i2].astype(np.float32)
            W[:, i2:] -= (E1 @ G[k]) / d[None, i2:].astype(np.float32)
    return out.reshape(rows, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stats")
    ap.add_argument("q8")
    ap.add_argument("base")
    ap.add_argument("type", choices=list(TYPES))
    ap.add_argument("out")
    ap.add_argument("--lam", type=float, default=0.3)
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--qlib", default=os.path.join(HERE, "qlib.dll"))
    ap.add_argument("--layers", default="")
    ap.add_argument("--imatrix", default="", help="take the expert diagonals from this GGUF importance matrix")
    ap.add_argument("--plain", action="store_true", help="no error compensation (importance = the diagonal)")
    args = ap.parse_args()
    tid = TYPES[args.type]
    ql = load_qlib(args.qlib)
    ql.ql_init(tid)
    sb = ql.ql_row_size(tid, B)
    st = np.load(args.stats)
    layer_pos = {int(l): i for i, l in enumerate(st["layers"])}
    ntok = int(st["ntok"])
    H_all, D_all, cnt_all = st["H"], st["D"], st["cnt"]
    q8 = {t.name: t for t in gguf.GGUFReader(args.q8).tensors}
    imat = {t.name: t for t in gguf.GGUFReader(args.imatrix).tensors} if args.imatrix else None
    base = gguf.GGUFReader(args.base)
    todo = [t for t in base.tensors if "ffn_gate_up_exps" in t.name and t.tensor_type.name == "IQ2_XS"]
    if args.layers:
        keep = {int(x) for x in args.layers.split(",")}
        todo = [t for t in todo if int(t.name.split(".")[1]) in keep]
    tmpdir = args.out + ".parts"
    os.makedirs(tmpdir, exist_ok=True)
    t0 = time.time()
    for t in todo:
        il = int(t.name.split(".")[1])
        part = os.path.join(tmpdir, f"{il}.npy")
        if os.path.exists(part):
            continue
        p = layer_pos[il]
        H = H_all[p].astype(np.float64)
        G, s = layer_factors(H, args.lam)
        if args.plain:
            G, s = [None] * len(G), [np.ones(B)] * len(s)
        dl2 = np.diag(H) / ntok
        D, cnt = D_all[p], cnt_all[p]
        if imat:
            D = np.asarray(imat[t.name + '.in_sum2'].data, np.float64).reshape(-1, E)
            cnt = np.asarray(imat[t.name + '.counts'].data, np.float64).reshape(-1)
        src = np.asarray(q8[t.name].data)
        n_exp = src.shape[0]

        def one(e):
            d = np.sqrt((D[e] + K0 * dl2) / (cnt[e] + K0))
            W = dequantize(src[e], gguf.GGMLQuantizationType.Q8_0).reshape(-1, E).astype(np.float32)
            return quantize_expert(ql, tid, W, d, G, s, sb)

        with ThreadPoolExecutor(args.j) as ex:
            res = list(ex.map(one, range(n_exp)))
        np.save(part, np.stack(res))
        print(f"layer {il}: {n_exp} experts, {time.time() - t0:.0f} s", flush=True)

    # donor GGUF: the base's metadata, only the new tensors
    w = gguf.GGUFWriter(args.out, "gemma4")
    w.add_string("general.quantize.gptq", f"{args.type}, lam {args.lam}, {ntok} calibration tokens"
                 + (", plain" if args.plain else "") + (", diagonals from an imatrix" if args.imatrix else ""))
    parts = []
    for t in todo:
        a = np.load(os.path.join(tmpdir, f"{int(t.name.split('.')[1])}.npy"), mmap_mode="r")
        parts.append((t.name, a))
        w.add_tensor_info(t.name, a.shape, np.dtype(np.uint8), a.nbytes, gguf.GGMLQuantizationType[args.type])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    for _, a in parts:
        w.write_tensor_data(np.asarray(a))
    w.close()
    print(f"{args.out}: {len(parts)} tensors")


if __name__ == "__main__":
    main()
