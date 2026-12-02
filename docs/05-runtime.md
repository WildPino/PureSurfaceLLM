# 05 — Runtime design for Gemma 4 26B-A4B

Model chosen at gate G1 (2026-12-01). This document fixes what the engine has to compute and where the time and the
memory go, before any code is written. Sources: the GGUF metadata of `gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf` and
llama.cpp `779b413` (`src/models/gemma4.cpp`, `src/llama-graph.cpp`), which is the reference implementation we verify
against. Budgets from [`tools/gguf_budget.py`](../tools/gguf_budget.py).

## Model facts

| | |
|---|---|
| Layers | 30: five sliding-window layers, then one global layer, repeated (globals are layers 5, 11, 17, 23, 29) |
| Hidden size | 2816 |
| Attention, sliding-window layers | 16 query heads × 256, 8 KV heads, window 1024, RoPE base 10 000 |
| Attention, global layers | 16 query heads × 512, 2 KV heads, **no V projection** (V is derived from K), RoPE base 1 000 000 with per-dimension `rope_freqs` ("proportional" RoPE) |
| FFN per layer | a dense GELU MLP (2816 → 2112 → 2816) **plus** an MoE block: 128 experts (2816 → 704 → 2816), top-8 |
| Vocabulary | 262 144 tokens; LM head tied to the embedding |
| Other | embedding scaled by √2816; final logit soft-capping at 30; per-layer scalar output scale |

## Forward pass (one token, decode)

```
x = embed[token] * sqrt(2816)
for each layer l:
    h = rmsnorm(x, attn_norm)
    q = rmsnorm_per_head(Wq h, q_norm); q = rope(q)                  # no 1/sqrt(d) scaling: q_norm takes its place
    if l is sliding-window:
        k = rmsnorm_per_head(Wk h, k_norm); v = rmsnorm_per_head(Wv h) # V norm has no weight
    else:  # global
        k0 = Wk h; k = rmsnorm_per_head(k0, k_norm); v = rmsnorm_per_head(k0)
    k = rope(k); append k, v to this layer's KV cache (ring of 1024 for sliding-window layers)
    a = Wo · attention(q, K, V, scale = 1)
    x1 = x + rmsnorm(a, post_attention_norm)

    mlp = rmsnorm(Wd (gelu(Wg u) * (Wu u)), post_ffw_norm_1),     u = rmsnorm(x1, ffn_norm)
    r   = Wr · (rmsnorm(x1) / sqrt(2816) * router_scale)            # 128 logits, F32
    p   = softmax(r); top-8 experts e_i with weights p_i renormalized to sum 1
    moe = rmsnorm( sum_i p_i * s_e_i * Wd_e_i (gelu(Wg_e_i v) * (Wu_e_i v)), post_ffw_norm_2),   v = rmsnorm(x1, pre_ffw_norm_2)
    x = (x1 + rmsnorm(mlp + moe, post_ffw_norm)) * layer_output_scale    # s_e = per-expert down scale
logits = 30 * tanh((embed^T · rmsnorm(x, output_norm)) / 30)
```

The exact order of the fused gate/up halves, the GELU variant (tanh approximation) and the per-expert scale are to be
confirmed tensor by tensor against llama.cpp in Phase 2. That check is the gate G2 test anyway.

## Where the bytes go

UD-Q3_K_XL, per token (decode reads every weight it uses once):

| Group | Resident | Read per token | Types |
|---|---:|---:|---|
| Experts (128 per layer, 8 used) | 10.31 GB | 0.64 GB | IQ3_XXS gate/up, IQ4_NL down |
| Attention | 1.18 GB | 1.18 GB | Q8_0 |
| Embedding = LM head | 0.78 GB | 0.78 GB | Q8_0 |
| Dense MLP | 0.57 GB | 0.57 GB | Q8_0 |
| Router, norms, scales | 0.05 GB | 0.05 GB | F32 |
| **Total** | **12.89 GB** | **3.22 GB** | ceiling **32.6 t/s** at 105 GB/s |

KV cache at 32k context: **0.88 GB** in f16. The sliding-window layers are capped at 1024 positions (0.21 GB), and only
the 5 global layers grow with the context (2 KV heads each).

Consequences:
1. **Decode speed is decided by the always-read tensors, not by the experts.** 2.58 of the 3.22 GB per token are
   attention, dense MLP and LM head, all kept at Q8_0 by this mix. Requantizing them to a ~4.5 bpw format would bring
   the per-token read to ~2.0 GB (ceiling ~52 t/s). Measure the quality cost first (KL against a Q8_0 reference plus the
   task evals); attention is usually the most sensitive part.
   **Update (P1.5/P1.6):** the chosen target mix UD-Q2_K_XL already does this (attention and LM head at Q5_K/Q6_K,
   dense MLP at Q5_K/Q8_0): 2.35 GB per token, ceiling 44.8 t/s, with no measurable quality loss on the task evals.
2. **The experts decide residency.** They are 80% of the file but 20% of the traffic. P1.4 showed that with only
   3.9 GB available, ~99% of the per-token accesses still hit RAM. REAP (fewer experts) or lower-bit experts shrink
   the paged set without changing speed much.
3. **The LM head is the single largest read** (0.78 GB for 262k × 2816). Candidates: a 4-bit head, or a two-stage
   head that scores a shortlist first and computes exact logits only for it. Both must keep sampling exact enough
   (top-p/top-k at temperature 1.0).
4. **MTP is cheap.** The Gemma MTP draft (`gemma4-assistant`, 0.24 GB Q4_0) costs ~7% of a main-model token. During
   verification of k draft tokens the always-read 2.58 GB is read once. The experts are the union over the k tokens
   (worst case 8k per layer). So verification of 4 drafts costs roughly 2.6 + 1.5 ≈ 4 GB instead of 4 × 3.2 GB.
   Measured in P3.2: a draft step costs ~2.9 ms (~8% of a token), and each verified token beyond the first ~25% of a
   token, the expert gate/up (IQ2_XS, compute bound) being most of it.

## Engine plan

- **Weights**: GGUF → `.psw` converter. Lossless repack of the existing quant blocks into kernel-friendly layouts
  (row-interleaved for SDOT/i8mm, experts stored contiguously so one expert = one sequential range). Always-read tensors
  go into one region that is locked in RAM (`VirtualLock` / large pages if the privilege is available). Experts go into
  a separate mmapped region that Windows may page.
- **Expert prefetch**: the router is computed before the dense MLP (both read `x1`). As soon as the top-8 are known,
  `PrefetchVirtualMemory` is issued for those 8 experts and the dense MLP runs while they come in from the SSD.
  Measured in P2.2: it slows decode when the experts are already in the page cache (the usual case), so it is off by
  default (`psl --prefetch`).
- **Kernels (CPU, NEON, Phase 2–3)**: GEMV for the types of the target mix (UD-Q2_K_XL: IQ2_XS, IQ3_XXS, IQ4_NL
  through codebook lookups with `TBL`; Q5_K, Q6_K, Q8_0), with on-the-fly
  int8 activations and `SDOT`. Fused RMSNorm + quantize-activation, fused gate/up + GELU, expert down + weighted
  accumulate. A persistent pool of 10 threads, work split by bytes (P0.3/P0.5: 8 threads saturate the bus; with the
  Phase 3 kernels 10 are faster, P3.1).
- **Attention**: decode attention over at most 1024 positions on 25 layers and up to 32k on 5 layers with 2 KV heads.
  In bytes this is small next to the weights (~0.9 GB of KV at 32k against 2.35 GB of weights per token), but not in
  compute: f32 attention costs ~1 µs per cached position per layer on one core (P2.2), ~40 ms per token at 32k on the
  global layers. The KV cache is f16 in v0; q8 with SDOT is needed for 32k.
- **Prefill**: Adreno OpenCL in Phase 4. Per token, Gemma needs ~7× less compute than a dense 27B model.
- **Verification**: tensor dumps from llama.cpp (`GGML_SCHED` callback / `llama-eval-callback`) on fixed prompts,
  compared layer by layer with tolerances, then top-1 agreement ≥ 99% over a few thousand tokens (gate G2).

## Open choices that depend on Phase 1 data

- ~~Expert set~~ decided in P1.5: all 128 experts at UD-Q2_K_XL (REAP 103 or 90 experts loses 13–22 points pooled).
- ~~Precision of the always-read tensors~~ decided in P1.6: Q5_K/Q6_K as shipped in UD-Q2_K_XL. Going lower is
  possible later, measured by KL against Q8_0 reference logits.
- Kernel set for UD-Q2_K_XL: IQ2_XS (expert gate/up), IQ4_NL (expert down), IQ3_XXS (a few experts), Q5_K, Q6_K, Q8_0.
- KV precision (f16 vs q8_0): only if memory demands it.
