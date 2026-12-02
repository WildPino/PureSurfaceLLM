"""Exports the tokenizer of a Gemma 4 GGUF for the engine's own tokenizer (engine/tokenizer.c).

  python tools/tok_export.py models/gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf models/gemma-4-26B-A4B-it-UD-Q2_K_XL.tok

Needs llama.cpp's gguf-py on PYTHONPATH. Output, little endian:
  "PSLTOK01", u32 n_vocab, u32 n_merges, i32 bos, i32 eos,
  per token: u8 type (llama.cpp's: 1 normal, 3 control, 4 user-defined, 6 byte), u32 length, the UTF-8 bytes;
  per merge, in rank order: u32 left id, u32 right id.
"""

import struct
import sys

from gguf import GGUFReader


def strings(r, key):
    f = r.fields[key]
    return [bytes(f.parts[i]) for i in f.data]


def scalar(r, key):
    f = r.fields[key]
    return int(f.parts[f.data[0]][0])


def main(src, dst):
    r = GGUFReader(src)
    model = bytes(r.fields["tokenizer.ggml.model"].parts[r.fields["tokenizer.ggml.model"].data[0]]).decode()
    if model != "gemma4":
        sys.exit(f"tokenizer model {model!r}, expected 'gemma4'")
    tokens = strings(r, "tokenizer.ggml.tokens")
    tf = r.fields["tokenizer.ggml.token_type"]
    types = [int(tf.parts[i][0]) for i in tf.data]
    ids = {t: i for i, t in enumerate(tokens)}
    merges = []
    for m in strings(r, "tokenizer.ggml.merges"):
        a, b = m.split(b" ", 1)
        merges.append((ids[a], ids[b]))
    with open(dst, "wb") as f:
        f.write(b"PSLTOK01")
        f.write(struct.pack("<IIii", len(tokens), len(merges), scalar(r, "tokenizer.ggml.bos_token_id"),
                            scalar(r, "tokenizer.ggml.eos_token_id")))
        for t, ty in zip(tokens, types):
            f.write(struct.pack("<BI", ty, len(t)))
            f.write(t)
        for a, b in merges:
            f.write(struct.pack("<II", a, b))
    print(f"{dst}: {len(tokens)} tokens, {len(merges)} merges")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
