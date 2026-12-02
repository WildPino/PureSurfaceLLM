"""Convert a GGUF importance matrix (llama.cpp's current format) into the legacy .dat format that ik_llama.cpp's
llama-quantize reads.

  PYTHONPATH=<llama.cpp>/gguf-py python tools/imatrix_to_dat.py models/imatrix_unsloth.gguf_file models/imatrix.dat

Each entry stores the mean squared activation per input column (in_sum2 / counts, per expert for expert tensors),
written with ncall = 1, which is what llama.cpp's own legacy writer gives after its division.
"""
import struct
import sys

import numpy as np
from gguf import GGUFReader


def main(src, dst):
    r = GGUFReader(src)
    t = {x.name: x for x in r.tensors}
    names = sorted(n[: -len(".in_sum2")] for n in t if n.endswith(".in_sum2"))
    out = [struct.pack("<i", len(names))]
    for name in names:
        s = np.asarray(t[name + ".in_sum2"].data, dtype=np.float32)  # [n_mat, n_per_row]
        c = np.asarray(t[name + ".counts"].data, dtype=np.float32).reshape(-1)  # [n_mat]
        s = s.reshape(len(c), -1)
        v = np.where(c[:, None] > 0, s / np.maximum(c[:, None], 1), 1.0).astype(np.float32).reshape(-1)
        b = name.encode()
        out += [struct.pack("<i", len(b)), b, struct.pack("<ii", 1, v.size), v.tobytes()]
    ds = b"unsloth"
    out += [struct.pack("<i", int(r.fields["imatrix.chunk_count"].contents())), struct.pack("<i", len(ds)), ds]
    with open(dst, "wb") as f:
        f.write(b"".join(out))
    print(f"{dst}: {len(names)} entries")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
