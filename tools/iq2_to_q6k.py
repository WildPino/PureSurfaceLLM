"""Rewrite the IQ2_KS and IQ2_K tensors of a GGUF as Q6_K, exactly, so that stock llama.cpp can run the same model.

  PYTHONPATH=<ik_llama.cpp>/gguf-py python tools/iq2_to_q6k.py IN.gguf OUT.gguf

Both ik_llama.cpp types store a weight as d * s * v: d an fp16 scale (per row for IQ2_KS, per block of 256 for IQ2_K),
s an integer scale per 32 (IQ2_KS, -16..15) or per 16 weights (IQ2_K, -8..7), and v one of 8 values in -31..22. Q6_K
stores d (fp16, per 256), an int8 scale per 16 weights and a 6-bit value in -32..31: the same numbers, so the
dequantized weights are identical. The file grows (6.56 instead of 2.19 / 2.38 bits per weight); the point is to
evaluate the IQ2 model on an engine that does not have the IQ2 types. Other tensors are copied byte for byte.
"""
import argparse

import gguf
import numpy as np

QK = 256
VALUES = np.array([-31, -13, 1, 17, -26, -8, 6, 22], dtype=np.int8)


def decode_field(field):
    main = field.types[0]
    if main == gguf.GGUFValueType.ARRAY:
        sub = field.types[-1]
        if sub == gguf.GGUFValueType.STRING:
            return [str(bytes(field.parts[i]), encoding="utf-8") for i in field.data]
        return [v for i in field.data for v in field.parts[i].tolist()]
    if main == gguf.GGUFValueType.STRING:
        return str(bytes(field.parts[-1]), encoding="utf-8")
    return field.parts[-1][0]


def values_from_qs(qs, shift):
    """qs [R, nb, 64] bytes, shift [R, nb, 256] table choice per weight (0/1) -> values [R, nb, 256] in weight order.

    Both types put weight 32 * (4h + k) + j of a block in bits 2k of byte 32h + j."""
    q = qs.reshape(qs.shape[0], qs.shape[1], 2, 1, 32)
    idx = (q >> (2 * np.arange(4, dtype=np.uint8)).reshape(1, 1, 1, 4, 1)) & 3  # [R, nb, h, k, j]
    idx = idx.reshape(qs.shape[0], qs.shape[1], QK)
    return VALUES[idx + 4 * shift]


def iq2ks_rows(raw, nb):
    """IQ2_KS rows [R, 2 + 70 nb] -> d [R, nb] (fp16 bits), scales per 16 [R, nb, 16], values [R, nb, 256]."""
    R = raw.shape[0]
    d = np.repeat(raw[:, :2].copy().view(np.uint16), nb, axis=1)
    b = raw[:, 2:].reshape(R, nb, 70)
    extra = b[:, :, 0:2].copy().view(np.uint16)[..., 0].astype(np.int32)
    sc = b[:, :, 2:6].astype(np.int32)
    g = np.arange(8)
    low = (sc[:, :, g // 2] >> (4 * (g & 1))) & 0xF
    s32 = (low | (((extra[..., None] >> (8 + g)) & 1) << 4)) - 16  # [R, nb, 8]
    shift = np.repeat((extra[..., None] >> g) & 1, 32, axis=2)
    return d, np.repeat(s32, 2, axis=2), values_from_qs(b[:, :, 6:70], shift)


def iq2k_rows(raw, nb):
    """IQ2_K rows [R, 76 nb] -> d, scales per 16, values, as iq2ks_rows."""
    R = raw.shape[0]
    b = raw.reshape(R, nb, 76)
    d = b[:, :, 0:2].copy().view(np.uint16)[..., 0]
    extra = b[:, :, 2:4].copy().view(np.uint16)[..., 0].astype(np.int32)
    sc = b[:, :, 4:12].astype(np.int32)
    s = np.arange(16)
    s16 = ((sc[:, :, s // 2] >> (4 * (s & 1))) & 0xF) - 8
    shift = np.repeat((extra[..., None] >> s) & 1, 16, axis=2)
    return d, s16, values_from_qs(b[:, :, 12:76], shift)


def q6k_blocks(d, s16, v):
    """-> Q6_K blocks [R, nb, 210]: ql[128], qh[64], scales[16], d (ggml's layout)."""
    R, nb = d.shape
    q = (v.astype(np.int16) + 32).astype(np.uint8).reshape(R, nb, 2, 4, 32)  # [half n, quarter m, l]
    lo, hi = q & 0xF, q >> 4
    ql = np.concatenate([lo[:, :, :, 0] | (lo[:, :, :, 2] << 4), lo[:, :, :, 1] | (lo[:, :, :, 3] << 4)], axis=3)
    qh = hi[:, :, :, 0] | (hi[:, :, :, 1] << 2) | (hi[:, :, :, 2] << 4) | (hi[:, :, :, 3] << 6)
    out = np.empty((R, nb, 210), dtype=np.uint8)
    out[:, :, 0:128] = ql.reshape(R, nb, 128)
    out[:, :, 128:192] = qh.reshape(R, nb, 64)
    out[:, :, 192:208] = s16.astype(np.int8).view(np.uint8)
    out[:, :, 208:210] = d.astype(np.uint16).reshape(R, nb, 1).view(np.uint8)
    return out


def transcode(t):
    n = int(t.shape[0])
    nb = n // QK
    raw = np.asarray(t.data).reshape(-1, np.asarray(t.data).shape[-1])
    out = np.empty((raw.shape[0], nb * 210), dtype=np.uint8)
    rows = iq2ks_rows if t.tensor_type == gguf.GGMLQuantizationType.IQ2_KS else iq2k_rows
    for r in range(0, raw.shape[0], 8192):
        out[r:r + 8192] = q6k_blocks(*rows(raw[r:r + 8192], nb)).reshape(-1, nb * 210)
    return out.reshape(*np.asarray(t.data).shape[:-1], nb * 210)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    r = gguf.GGUFReader(args.src)
    w = gguf.GGUFWriter(args.dst, decode_field(r.fields["general.architecture"]))
    for f in r.fields.values():
        if f.name == gguf.Keys.General.ARCHITECTURE or f.name.startswith("GGUF."):
            continue
        sub = f.types[-1] if f.types[0] == gguf.GGUFValueType.ARRAY else None
        w.add_key_value(f.name, decode_field(f), f.types[0], sub_type=sub)
    w.add_string("general.quantize.q6k_from", "IQ2_KS / IQ2_K tensors rewritten exactly as Q6_K")
    conv = (gguf.GGMLQuantizationType.IQ2_KS, gguf.GGMLQuantizationType.IQ2_K)
    plan = []
    for t in r.tensors:
        if t.tensor_type in conv:
            shape = (*np.asarray(t.data).shape[:-1], t.shape[0] // QK * 210)
            w.add_tensor_info(t.name, shape, np.dtype(np.uint8), int(np.prod(shape)), gguf.GGMLQuantizationType.Q6_K)
        else:
            w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
        plan.append(t)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    n = 0
    for t in plan:
        if t.tensor_type in conv:
            w.write_tensor_data(transcode(t))
            n += 1
        else:
            w.write_tensor_data(t.data)
    w.close()
    print(f"{args.dst}: {n} tensors rewritten as Q6_K")


if __name__ == "__main__":
    main()
