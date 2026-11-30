# 03 — Runtime and kernel strategy

## The truth about the limits (keep this in mind at all times)

Decode is **bandwidth-bound**. llama.cpp already reaches ~70% of the theoretical peak (95 of 135 GB/s). Even perfect
kernels at 85–90% of peak are worth **at most ~1.2–1.3× on decode by themselves**.

The real multipliers are three, and the plan pursues all of them:

| Lever | Expected gain | Where it applies |
|---|---|---|
| **Tokens per forward pass** (MTP / speculative decoding) | **1.5–2.2×** | decode |
| **Fewer bytes per token** (targeted quantization, reduced draft vocabulary, possibly MoE) | 1.1–2× | decode |
| **Specialized kernels** (layout, fusion, thread pool, large pages) | 1.1–1.3× on decode, **2–3× on prefill** | both |

On **prefill** (long prompts, 32k) the picture flips: compute is what matters, and there llama.cpp uses only ~30% of
the CPU's INT8 peak. **That is where our own kernels pay off most.**

## Proposed architecture: "one engine, one model, one machine"

A C/C++ runtime that can run **only** the model chosen at gate G1. Tensor shapes are compile-time constants and the
weight layout is chosen for Oryon and Adreno.

```
           ┌───────────── weights: ONE copy in RAM (unified memory) ────────────────────┐
           │  our .psw format: chunks ≤128 MB, interleaved layout for SDOT/SMMLA/TBL    │
           └──────────────┬───────────────────────────────────────┬────────────────────┘
                          │ zero-copy                             │ zero-copy
                  ┌───────▼────────┐                     ┌────────▼─────────┐
                  │ CPU (decode)   │                     │ Adreno GPU       │
                  │ GEMV, NEON     │                     │ (prefill GEMM)   │
                  │ SDOT / TBL     │                     │ OpenCL, FP16/I8  │
                  └────────────────┘                     └──────────────────┘
```

- **Decode on the CPU**: GEMV with low-bit weights and int8 activations quantized on the fly. The weight layout is
  reordered so each thread streams contiguous memory.
- **Prefill**: two candidates, chosen with the Phase 0 microbenchmarks:
  - A) CPU GEMM with **i8mm (SMMLA)**: simpler, one memory and one code path;
  - B) GEMM on the **Adreno via OpenCL** over the same buffers, **with no copy** (the benefit of unified memory).
    Risk: the best GPU layout (SoA, image-backed) differs from the best CPU layout. Possible compromise: a shared
    "blocks of 32" layout, or a GPU-only copy of the FFN weights.
- **Reference and oracle**: llama.cpp and HF transformers stay the tools for checking correctness layer by layer
  (tensor dumps, comparison within tolerances). No "looks like it works".

## Kernel list (the `qwen35` family: applies to both Bonsai 2.5 27B and Qwen3.5-9B)

Bonsai 2.5 derives from Qwen3.8-27B with the same hybrid architecture (GGUF arch `qwen35`). Only the GEMV changes:
it becomes ternary.

| Kernel | Decode | Prefill | Notes |
|---|---|---|---|
| RMSNorm + int8 activation quantization (fused) | ✓ | ✓ | removes one memory pass |
| GEMV (int4×int8 SDOT or ternary), fused gate+up + SiLU | ✓ | | ~80% of decode time |
| GEMM (SMMLA) or OpenCL | | ✓ | the prefill bottleneck |
| Gated DeltaNet: recurrent step (128×128 state per head) | ✓ | ✓ (scan) | ~12M MAC/token: negligible, a sequential scan is fine even for prefill |
| Causal Conv1D (kernel 4) for DeltaNet | ✓ | ✓ | |
| Gated attention with partial RoPE (64/256) + Q8 KV | ✓ | ✓ | split-K over context for 32k |
| `lm_head` + sampling (top-k/top-p) | ✓ | | candidate for a reduced draft vocabulary |
| MTP head (1 layer) + 2–4 token verification | ✓ | | batched verification: bandwidth cost ≈ one token |

## Windows on ARM infrastructure that matters

- **Persistent thread pool** with spin-waits, threads pinned to cores (`SetThreadAffinityMask` / CPU Sets), no
  `std::thread` per op. With about 200 GEMVs per token, synchronization cost is real.
- **Large pages** (`VirtualAlloc` + `MEM_LARGE_PAGES`, requires `SeLockMemoryPrivilege`) to cut TLB misses across
  5+ GB of weights.
- **Compiler**: clang-cl ARM64 (LLVM for Windows on ARM). MSVC is a fallback. The MSYS2 gcc on this machine is x64
  under emulation: **excluded**.
- "Best performance" power mode, on AC power. Thermal throttling must be measured over 5–10 minutes.

## GPU: OpenCL or Vulkan?

**OpenCL** for the Adreno. Qualcomm itself uses it for llama.cpp (IWOCL 2026 slides) because it exposes weights in
*images/textures*, on-chip memory, `cl_qcom_reqd_sub_group_size`, recordable queues and INT8 dot products. Vulkan has
tighter limits (128 MB buffers) and has historically been slower on this chip. The OpenCL driver is already registered:
`OpenCL_adreno.dll`.

## If Bonsai ternary wins (model A): kernels to write

**Reference to study:** [openset-llm](https://github.com/opensetlabs/openset-llm) (MIT): `kernels/ptq1-*.inc`
(AVX-512 VBMI / AVX2), `patches/0003-x1-speculation.patch` (MTP), `patches/0007-resume.patch` (prompt resume).
Everything there is x86. The job is to translate the ideas to NEON (`vpermb` → `TBL`, VNNI → `SDOT`) and adapt them to
Oryon, which has four 128-bit NEON pipes and 10 real cores. If we reuse their code, the MIT license and attribution
must be kept.

- **Ternary GEMV.** Each weight is −1/0/+1 with one scale per 128. Two approaches to compare in Phase 0:
  - **LUT (T-MAC style)**: for groups of 4 activations, precompute the 81 possible combinations (or 16 with a
    sign/presence decomposition) and use the trits as `TBL` indices. No multiplications.
  - **SDOT**: unpack trits to int8 on the fly and use `vdotq_s32`. Simpler, but unpacking costs instructions.

  Target: ~12 weights/cycle/core to keep up with bandwidth. PTQ1_0 (1.76 bpw) reads fewer bytes but is costlier to
  decode than Q2_0 (plain 2 bits). The microbenchmark decides.
- **Blockwise Hadamard on activations** (in-place FWHT, O(n log n)), fused with RMSNorm and activation quantization.
- **Prefill**: the weak spot (27B dense). Ternary GEMM on the CPU (SMMLA after unpacking) and/or the Adreno. Then a
  **mandatory prefix cache**: KV + linear-attention state saved, so the same context is never prefilled twice.

## If Gemma 4 26B-A4B wins (model B): experts and memory

- **MoE GEMV** (`mul_mat_id`): only the 8 selected experts, each ~2816×704. Ideal decode work for the CPU.
- **Experts on mmap**, with Windows managing RAM. On top of that, our own *hot-expert cache* (routing statistics) and
  asynchronous SSD prefetch for the next layer while the current one computes.
- SWA attention with a 1024 window plus 5 global layers with unified K=V: the KV cache is almost free.

## Hexagon NPU: off the critical path

It is potentially the best option for prefill (45 TOPS, low power), but on Windows it needs signed HTP libraries, caps
each session at ~3.5 GB, and uses a separate toolchain (Hexagon SDK). llama.cpp's `ggml-hexagon` backend is still
experimental. With 2–4 weeks the risk is too high: it is "Phase 6, if time allows".
