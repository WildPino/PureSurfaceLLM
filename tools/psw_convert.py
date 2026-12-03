"""Convert a Gemma 4 GGUF into a .psw file (format in engine/psw.h).

Version 1 is a lossless copy of the quantized blocks: the always-read tensors go into one hot region, the expert
tensors (*_exps.weight) into a cold region, each region contiguous so the engine can lock the first and let Windows
page the second.

  PYTHONPATH=<llama.cpp>/gguf-py python tools/psw_convert.py models/x.gguf models/x.psw
"""

import struct
import sys

from gguf import GGUFReader

PSW_MAGIC = 0x31575350
PSW_VERSION = 1
MAX_LAYERS = 64
NAME_LEN = 96
HEADER_FMT = "<4I7Q"
HPARAMS_FMT = f"<16I{MAX_LAYERS}I{MAX_LAYERS}B4f"
TENSOR_FMT = f"<{NAME_LEN}s2I4Q2Q"
SUPPORTED = {"F32", "F16", "Q4_0", "Q8_0", "Q5_K", "Q6_K", "IQ2_XS", "IQ2_K", "IQ2_KS", "IQ3_XXS", "IQ4_NL"}
HOT_ALIGN = 64
COLD_ALIGN = 64 * 1024
PAGE = 4096


def align(x, a):
    return (x + a - 1) // a * a


def field(r, key, default=None):
    f = r.fields.get(key)
    return default if f is None else f.contents()


def main(src, dst):
    r = GGUFReader(src)
    arch = field(r, "general.architecture")
    # gemma4: the model; gemma4-assistant: its MTP draft head (no experts; embedding_length_out is the target's width)
    assert arch in ("gemma4", "gemma4-assistant"), arch
    a = lambda k, d=None: field(r, f"{arch}.{k}", d)

    n_layer = a("block_count")
    tokens = field(r, "tokenizer.ggml.tokens")
    kvh = a("attention.head_count_kv")
    kvh = kvh if isinstance(kvh, list) else [kvh] * n_layer
    swa = a("attention.sliding_window_pattern")
    eot = tokens.index("<turn|>")
    hp = struct.pack(
        HPARAMS_FMT,
        n_layer, a("embedding_length"), a("attention.head_count"), a("feed_forward_length"),
        a("expert_count", 0), a("expert_used_count", 0), a("expert_feed_forward_length", 0), len(tokens),
        a("attention.key_length_swa"), a("attention.key_length"), a("attention.sliding_window"),
        field(r, "tokenizer.ggml.bos_token_id"),
        field(r, "tokenizer.ggml.eos_token_id"), eot, a("embedding_length_out", 0), 0,
        *(kvh + [0] * (MAX_LAYERS - n_layer)),
        *([int(s) for s in swa] + [0] * (MAX_LAYERS - n_layer)),
        a("rope.freq_base"), a("rope.freq_base_swa"), a("attention.layer_norm_rms_epsilon"),
        a("final_logit_softcapping", 0.0),
    )
    assert len(hp) == 400

    vocab = b"".join(struct.pack("<I", len(t.encode("utf-8"))) + t.encode("utf-8") for t in tokens)

    for t in r.tensors:
        assert t.tensor_type.name in SUPPORTED, (t.name, t.tensor_type.name)
        assert len(t.name) < NAME_LEN, t.name
    cold = [t for t in r.tensors if t.name.endswith("_exps.weight")]
    hot = [t for t in r.tensors if not t.name.endswith("_exps.weight")]

    n = len(r.tensors)
    tensors_offset = align(struct.calcsize(HEADER_FMT) + 400, 64)
    vocab_offset = tensors_offset + n * struct.calcsize(TENSOR_FMT)
    hot_offset = align(vocab_offset + len(vocab), PAGE)
    placed = []
    off = hot_offset
    for t in hot:
        off = align(off, HOT_ALIGN)
        placed.append((t, off))
        off += int(t.n_bytes)
    hot_size = off - hot_offset
    cold_offset = align(off, COLD_ALIGN)
    off = cold_offset
    for t in cold:
        off = align(off, COLD_ALIGN)
        placed.append((t, off))
        off += int(t.n_bytes)
    cold_size = off - cold_offset

    header = struct.pack(HEADER_FMT, PSW_MAGIC, PSW_VERSION, n, 0, tensors_offset, vocab_offset, len(vocab),
                         hot_offset, hot_size, cold_offset, cold_size) + hp
    table = b""
    for t, o in placed:
        ne = [int(x) for x in t.shape] + [1] * (4 - len(t.shape))
        table += struct.pack(TENSOR_FMT, t.name.encode(), t.tensor_type.value, len(t.shape), *ne, o, int(t.n_bytes))

    with open(src, "rb") as fi, open(dst, "wb") as fo:
        fo.write(header)
        fo.write(b"\0" * (tensors_offset - fo.tell()))
        fo.write(table)
        fo.write(vocab)
        for t, o in placed:
            fo.write(b"\0" * (o - fo.tell()))
            fi.seek(int(t.data_offset))
            left = int(t.n_bytes)
            while left:
                chunk = fi.read(min(left, 64 << 20))
                fo.write(chunk)
                left -= len(chunk)
    print(f"{dst}: {n} tensors, hot {hot_size / 1e9:.2f} GB, cold {cold_size / 1e9:.2f} GB, vocab {len(tokens)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
