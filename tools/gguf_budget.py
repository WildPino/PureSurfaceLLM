"""Per-token memory traffic and residency budget of a MoE GGUF (built for Gemma 4 26B-A4B and its REAP variants).

Splits the weights into "always read" (attention, dense MLP, router, norms, LM head) and "experts" (only
expert_used_count of expert_count are read per token per layer), then prints bytes per token, the decode ceiling
at a given bandwidth, and the KV cache size at a given context.

  PYTHONPATH=<llama.cpp>/gguf-py python tools/gguf_budget.py models/gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf --ctx 32768
"""

import argparse
import collections
import re

from gguf import GGUFReader


def field(r, key, default=None):
    f = r.fields.get(key)
    if f is None:
        return default
    return f.contents()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--bw", type=float, default=105.0, help="effective read bandwidth in GB/s (P0.1)")
    ap.add_argument("--kv-bytes", type=float, default=2.0, help="bytes per KV element (2 = f16, ~1.06 = q8_0)")
    a = ap.parse_args()

    r = GGUFReader(a.gguf)
    arch = field(r, "general.architecture")
    n_exp = field(r, f"{arch}.expert_count")
    n_used = field(r, f"{arch}.expert_used_count")

    groups = collections.defaultdict(lambda: [0, collections.Counter()])
    tied_head = not any(t.name == "output.weight" for t in r.tensors)
    for t in r.tensors:
        name = re.sub(r"blk\.\d+\.", "", t.name)
        if "_exps" in name:
            g = "experts"
        elif name.startswith("attn_"):
            g = "attention"
        elif name in ("ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
            g = "dense MLP"
        elif name.startswith("token_embd"):
            g = "embedding / LM head" if tied_head else "embedding"
        elif name.startswith("output.weight"):
            g = "LM head"
        else:
            g = "router, norms, scales"
        groups[g][0] += int(t.n_bytes)
        groups[g][1][t.tensor_type.name] += int(t.n_bytes)

    total = sum(b for b, _ in groups.values())
    print(f"{a.gguf}\n  arch={arch} experts={n_used}/{n_exp} total={total / 1e9:.2f} GB")
    per_token = 0.0
    print(f"  {'group':24s} {'resident GB':>11s} {'read/token GB':>13s}  types")
    for g, (b, types) in sorted(groups.items(), key=lambda x: -x[1][0]):
        # The embedding is a row lookup per token; with a tied head the whole matrix is read once for the logits.
        if g == "experts":
            read = b * n_used / n_exp
        elif g == "embedding":
            read = 0.0
        else:
            read = b
        per_token += read
        tys = ", ".join(f"{k} {v / 1e9:.2f}" for k, v in types.most_common())
        print(f"  {g:24s} {b / 1e9:11.2f} {read / 1e9:13.2f}  {tys}")
    print(f"  per token: {per_token / 1e9:.2f} GB -> decode ceiling {a.bw / (per_token / 1e9):.1f} t/s at {a.bw:g} GB/s")

    # KV cache: sliding-window layers keep at most `window` positions; global layers keep the full context.
    n_layer = field(r, f"{arch}.block_count")
    swa = field(r, f"{arch}.attention.sliding_window_pattern", [False] * n_layer)
    win = field(r, f"{arch}.attention.sliding_window", 0)
    kvh = field(r, f"{arch}.attention.head_count_kv")
    kvh = kvh if isinstance(kvh, list) else [kvh] * n_layer
    hk, hv = field(r, f"{arch}.attention.key_length"), field(r, f"{arch}.attention.value_length")
    hk_s = field(r, f"{arch}.attention.key_length_swa", hk)
    hv_s = field(r, f"{arch}.attention.value_length_swa", hv)
    kv = 0.0
    for il in range(n_layer):
        if swa[il]:
            kv += min(win, a.ctx) * kvh[il] * (hk_s + hv_s) * a.kv_bytes
        else:
            kv += a.ctx * kvh[il] * (hk + hv) * a.kv_bytes
    print(f"  KV cache at {a.ctx} tokens: {kv / 1e9:.2f} GB ({a.kv_bytes:g} bytes per element)")


if __name__ == "__main__":
    main()
