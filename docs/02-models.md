# 02 — Choosing the model

## Criteria

1. **Intelligence** first: reasoning, code, instruction following, Italian.
2. **Memory**: everything read *on every token* must stay in RAM. Budget ≤ ~8.5 GB.
3. **Bytes read per token**, which set decode speed (~90 GB/s effective).
4. **FLOPs per token**, which set prefill speed. This matters for long prompts and documents.
5. **Small KV cache** at 32k context.
6. Open license, with the heavy lifting (quantization/training) **already done by someone else**.

## Main candidates (November 2026)

| | **A. Ternary Bonsai 2.5 27B** | **B. Gemma 4 26B-A4B** | C. Qwen3.5-9B (fallback) |
|---|---|---|---|
| Base | Qwen3.8-27B, dense hybrid (75% linear attention) | MoE, 128 experts, top-8, SWA 5:1 | dense hybrid, Gated DeltaNet 3:1 |
| Total / active params | 27.4B / ~25.6B | 25.2B / 3.8B | 9B / 9B |
| Size on disk | **5.93 GB** (1.76 bpw, PTQ1_0) · 7.67 GB (Q2_0) | ~14 GB @Q4 · ~10 GB @3 bpw · ~8 GB with 25% REAP | ~5.5 GB @Q4 |
| GPQA-Diamond | **87.7** (FP16: 90.5) | 82.3 (unquantized) | 81.7 |
| LiveCodeBench v6 | **83.0** (FP16: 87.6) | 77.1 | 65.6 |
| AIME 2026 | **94.2** | 88.3 | — |
| IFEval | 90.8 | — | 91.5 |
| 16-benchmark average | 82.12 vs 84.32 FP16 (**97.4%**) | — | — |
| Bytes/token (decode) | ~5.6 GB | ~1.7–2.6 GB | ~4.7 GB |
| Estimated decode (our kernels, before MTP) | ~15–17 t/s | ~35–45 t/s | ~19 t/s |
| Estimated decode with MTP | **~28–32 t/s** | to measure | ~30 t/s |
| MTP | yes (`-mtp.gguf` files, 1.5–1.8× claimed) | separate drafter (Google: "may not yield speedups" without much parallelism) | yes, built in |
| **Prefill** (FLOPs/token) | ~51 GFLOP → **~60–100 t/s** | ~7.6 GFLOP → ~400–600 t/s | ~16 GFLOP → ~200–400 t/s |
| License | Apache 2.0 | Apache 2.0 | Apache 2.0 |

The Bonsai numbers come from PrismML's model card (thinking mode, "xhigh" effort) and are not independent. One
independent run (MODEL magazine, stock llama.cpp, CPU only) measured **3.3 t/s**. That shows **good ternary CPU kernels
are missing**, and writing them is exactly our job.

## Ternary research: what actually exists

**Ternary Gemma 4: nothing usable.**
- `CMSManhattan/JiRackTernaryGemma4_26b`: the repository's own logs say QAT **had not finished** (λ = 0.04 of 1.0,
  "expect broken output"). It uses a different tokenizer and has no evaluations. Rejected.
- `AsadIsmail/gemma-4-31B-it-ternary`: "ternary" in name only. It uses ~8–10 bits/weight, is not GGUF, and was
  checked on 3 prompts by eye.

**Doing it ourselves on Gemma 4 is not feasible with Kaggle.**
- The best 2026 post-training methods (CAT-Q, ScaleQ-1.58) need **8–60 hours on 8×A100-80GB**. Two T4s are roughly
  40× weaker.
- Quality stays low on MoE models anyway: post-training ternary Qwen3-30B-A3B keeps **~70–80%** on math and code
  (Math-500 97.6 → 76.8; HumanEval+ 86.6 → 60.4).
- What makes Bonsai different is the **large-scale QAT/distillation** done by PrismML. We cannot afford that, so
  **we use their result**.

**Bonsai 2.5 27B is the only well-made ternary model that suits us.**
- Format: trits {-1, 0, +1} with one FP16 scale per 128 weights, in a **blockwise Hadamard basis**. At runtime the
  same transform must be applied to the activations.
- Q2_0 runs on stock llama.cpp (build ≥ b11556). PTQ1_0, the most compact format, needs the PrismML fork, which only
  has CUDA and Metal kernels: **there is nothing optimized for ARM CPUs**.

## External reference: openset-llm (x86, November 2026)

[openset-llm](https://github.com/opensetlabs/openset-llm) (MIT) runs **Bonsai-2-27B PTQ1_0 (5.95 GB)** on x86 CPUs only,
as patches on PrismML's llama.cpp fork. Their numbers, from their README:

| Machine | Plain decode | With MTP (speculative) | Prefill pp512 |
|---|---|---|---|
| Ice Lake, 8 vCPU / 8 GB | 9–10 t/s | **17–20 t/s** | 44–49 t/s |
| Zen 4 EPYC, 8 vCPU | — | 21 t/s | ~40 t/s |
| Zen 5 EPYC, 8 vCPU | ~22 t/s | **35–36 t/s** | — |

What this tells us:
- **What we want to build already works**: hand-written ternary kernels, MTP (~0.75 acceptance, about 1.9×) and
  prompt resume from states saved on disk. Quality is unchanged (GSM8K 39/40, identical perplexity).
- **There is nothing for ARM**: on ARM64 they fall back to the fork's generic kernel ("builds; untested"). Their kernels
  use AVX-512 VBMI (`vpermb` as a lookup table); the NEON equivalent is `TBL`. **Porting and improving them for Oryon
  is our contribution.**
- **Prefill really is the weak spot**: ~45 t/s on x86, and they write "50 minutes" for a 64k prompt. Their answer is
  prompt resume from saved states, which is part of our plan (Phase 4).

### How fast it can really go (Bonsai, dense)

Every forward pass reads ~5.6 GB. That is a physical limit, whatever the kernels:

| | Forward passes/s | × accepted tokens per pass | = tokens/s |
|---|---|---|---|
| Theoretical limit (135 GB/s) | 24 | — | — |
| Realistic (85–95 GB/s) | **15–17** | 1 (no speculation) | 15–17 |
| + MTP as in openset-llm (~1.9×) | 15–17 | ~1.9 | **~28–32** |
| + tree drafting / lookup on code and rewrites | 15–17 | 2.2–2.5 (text-dependent) | 33–40 on favorable text |

Whether memory is "separate" or "unified" does not change this math: the CPU reads from LPDDR5x either way. Unified
memory only matters for letting the CPU and GPU share the same weights without copies (prefill). Going **well beyond
~30–40 t/s** requires fewer bytes per pass, that is a MoE like Gemma 4 (~2 GB/pass → 45+ t/s), at some cost in
intelligence.

## Windows "making room"

Here is how it works: when the weights are **memory-mapped from a file** (mmap), Windows can drop rarely used pages
from RAM and read them back from the SSD on demand, without touching the pagefile.

- **This works well with a MoE (Gemma 4).** Each token needs only 8 of 128 experts per layer. Hot experts stay in RAM
  and rare ones come back from the SSD, which the P310 reads at several GB/s. A Gemma 4 26B larger than the free RAM
  can be left to the OS, and performance degrades gradually.
- **It does not work with a dense model (Bonsai).** Every token reads *all* weights: if part of them is on disk, speed
  collapses. So the 5.93 GB must stay resident. They fit, but they are fixed.

## Trade-off summary

- **A — Bonsai 2.5 ternary**: the **smartest** option, beating even unquantized Gemma 4 26B, and the smallest. The
  kernel work is new and interesting: a ternary GEMV plus a Hadamard transform on NEON, where the only result today is
  3.3 t/s. Downside: **slow prefill**. With 27B dense, a 32k prompt costs minutes, which the prefix cache has to
  mitigate. Decode is around 15 t/s, ~30 with MTP.
- **B — Gemma 4 26B-A4B**: **faster**, especially on long prompts (5–8×), and elastic with RAM thanks to MoE + mmap.
  Downside: less smart than A, we would have to do the sub-4-bit quantization ourselves (a quality risk to measure),
  and no good ternary version exists.
- **C — Qwen3.5-9B**: safety net if A and B both fail their gates.

**Recommendation:** it depends on usage.
- For reasoning, code and high-quality answers with medium prompts (≤ 8k): **A**.
- For agents that churn through long documents on every request: **B**.

Phase 1 measures both on this machine before deciding.
