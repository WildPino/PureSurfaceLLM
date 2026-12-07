# 04 — Phased plan with validation gates

Rule: **no phase starts until the previous gate has passed with numbers written down** in `bench/RESULTS.md`. If a gate
fails, we go back or change direction. No moving on by gut feeling.

Duration: MVP in **2 weeks** (Phases 0–3), complete in **4 weeks** (Phases 4–5).

---

## Phase 0 — Measurements and setup (days 1–2)

Goal: replace the estimates in 01-hardware.md with measured numbers.

- [ ] Toolchain: LLVM ARM64 (clang-cl) + Ninja. Native ARM64 build of llama.cpp (CPU + Adreno OpenCL).
- [ ] Bandwidth microbenchmarks: CPU (STREAM-like, 1→10 threads, per cluster) and GPU (OpenCL, buffer vs. image).
- [ ] Compute peaks: SDOT/SMMLA loops on the CPU, FP16/INT8 dot on the GPU.
- [ ] Thermal test: 10 minutes of sustained load to see whether and how much clocks drop.
- [ ] Stock `llama-bench` (build ≥ b11556) on these models → pp512, tg128, tg at 16k/32k depth, CPU vs. OpenCL:
  - Ternary Bonsai 2.5 27B Q2_0;
  - Gemma 4 26B-A4B Q3/Q4 with mmap, two runs: everything in RAM, and limited RAM (experts from the SSD);
  - Qwen3.5-9B Q4_K_M as a reference.
- [ ] Ternary kernel microbenchmark: how many weights/cycle a NEON ternary GEMV (LUT/TBL and SDOT) can do relative to
      bandwidth. If compute rather than bandwidth is the limit, Bonsai decode stays below the estimates.

**Gate G0**: effective CPU bandwidth ≥ 80 GB/s; baselines for all three models recorded. If bandwidth is much lower
(< 60 GB/s), the whole speed budget gets revisited.

## Phase 1 — Validate the model choice (days 2–5) · Kaggle

Goal: pick **model + quantization** from data, not from online leaderboards.

- [ ] Kaggle (llama.cpp CUDA on 2×T4): Q8_0 reference logits on ~300 prompts (Italian, code, reasoning, chat).
- [ ] **KL divergence and top-1 agreement** of the candidate quantizations against the reference.
- [ ] Task evals (Kaggle, same GGUFs): subsets of GPQA-D, MMLU-Pro, LiveCodeBench, IFEval, plus ~50 judged Italian
      prompts. With and without thinking.
- [ ] Same evals for A (Bonsai 2.5 Q2_0) and B (Gemma 4 26B-A4B: Q4_K_M, a 3 bpw mix, 20–25% REAP + 3 bpw). For Bonsai,
      independently check the claimed "97% of FP16".
- [ ] imatrix / per-tensor sensitivity (B only: Bonsai is already quantized and stays untouched).
- [ ] Usage profile: measure the typical length of real prompts. It decides how much A's slow prefill matters.

**Gate G1**: a signed-off choice of **one** model, since the runtime is specialized. A wins if its quality holds up and
prefill with a prefix cache is acceptable for real use. B wins if the quality gap is small and speed on long prompts is
needed. C only if both A and B fail.

**Decided 2026-12-01: B, Gemma 4 26B-A4B** (task evals in [bench/RESULTS.md](../bench/RESULTS.md), P1.1–P1.3). Still in
Phase 1: the REAP / lighter-mix evals and the on-device paging check, which pick the final mix.

## Phase 2 — Runtime v0: correct CPU decode (days 5–11)

- [x] GGUF → `.psw` converter (`tools/psw_convert.py`): always-read tensors in one region, experts in another, mmap.
      Blocks are copied as they are; row interleaving is left for when a kernel needs it.
- [x] Single-model C engine (`engine/`): embedding, RMSNorm, sliding-window and global attention, dense MLP + MoE,
      LM head with softcap, greedy decoding. The tokenizer is llama.cpp's (vocabulary only).
- [x] Layer-by-layer verification against llama.cpp (`tools/llama-dump`, `tools/compare_dump.py`, `tools/g2_agree.py`).
- [x] NEON GEMV kernels for every type of the mix, persistent spinning thread pool, byte-balanced work split,
      flash-decoding attention. Not done: large pages (need a privilege the user would have to grant), fusions.

**Gate G2**: top-1 agreement ≥ 99% with llama.cpp on the same weights; decode **≥ the llama.cpp baseline**, aiming at
≥ 85% of the bandwidth measured in G0.

**Status 2026-12-02** ([bench/RESULTS.md](../bench/RESULTS.md), P2.1–P2.2): llama.cpp agrees with itself (flash
attention on vs off) on only 97.8% of positions of generated text and 75% of human text, so "≥ 99%" cannot be met by
any implementation. Proposed restatement: top-1 agreement at least llama.cpp's own FA / no-FA agreement, and ≥ 99% on
positions where the top-two margin is > 0.5. psl meets it (97.6% / 99.3%). Decode is 25.4 t/s warm against 22.2 for
llama.cpp (+15%), 57% of the bandwidth. The restated criterion needs sign-off.

## Phase 3 — Decode multipliers (days 10–16)

- [x] Speculative decoding with the **MTP head** (draft up to 3 tokens while the head is confident, batched
      verification): ×1.49 over plain decoding on chat prompts, output identical (P3.2).
- [x] Batched forward pass and multi-token kernels (P3.1), used for verification and prefill.
- [x] Reduced vocabulary (32k most frequent tokens) for the draft only (FR-Spec): +3% (P3.4).
- [x] Q8 KV cache (P4.4).
- [x] Final quantization mix from Phase 1: UD-Q2_K_XL as shipped (P1.5–P1.6).

**Gate G3 (= MVP, end of week 2)**: on real Italian chats and code, **effective speed ≥ 1.5× the G0 baseline** with
output identical to non-speculative decoding (greedy) or statistically equivalent (sampling).

**Status 2026-12-02** ([bench/RESULTS.md](../bench/RESULTS.md), P3.1–P3.5): output identical with MTP on every run;
×1.58 over stock llama.cpp measured in the same thermal state (hot), ×1.86 cool (P5.2). Under sustained load the memory bandwidth halves
(P3.3), so speeds from different thermal states differ by up to 2×: cool, psl with MTP decodes at ~40 t/s (×1.8 the
G0 number), in the steady state of continuous generation at 24.7 t/s (×1.11). Proposed reading of the gate: same
thermal state. **Signed off 2026-12-02** (×1.86 cool, ×1.58 hot, P5.2).

## Phase 4 — Prefill and long context (days 15–23)

- [x] Prefill GEMM: A) CPU i8mm (SMMLA) and B) zero-copy Adreno OpenCL. Chosen with the G0 data: A, ×3.08 llama.cpp
      in the same thermal state (P4.1–P4.2).
- [x] Split-K attention for 32k, Q8 KV: split-K decode attention, tiled prefill attention (P4.3), 8-bit KV cache and
      one cache read per MTP verification batch on the global layers (P4.4).
- [x] **Prefix cache**: snapshots of the KV state on disk, so system prompts and documents are never prefilled twice
      (`--prompt-cache`, P4.5; Gemma 4 has no linear-attention state). Reuse in RAM across chat turns: with the server.

**Gate G4**: prefill ≥ 2.5× the baseline; a 32k prompt with measured TTFT; decode at 32k ≥ 80% of decode at empty
context.

**Status 2026-12-02** ([bench/RESULTS.md](../bench/RESULTS.md), P4.1–P4.4): prefill met, ×3.08 stock llama.cpp in
the same thermal state and ×2.73 the cool baseline number (212 vs 77.6 t/s). 32k prompt: TTFT 339 s (93 t/s). Plain
decode at 32k is 92% of decode at empty context, same thermal state: met (81% cool, P5.2). Prefix cache done (P4.5: a 3.2k-token
document re-asked in 2.0 s instead of 23.6). MTP at 32k gains little over plain decoding (12.7 vs 11.6 t/s).

## Phase 5 — Real use and wrap-up (days 22–28)

- [x] HTTP server with a `/v1/chat/completions` API (streaming), chat template, tool calling (P5.1).
- [x] Final report: table baseline → v0 → MTP → prefill, with quality at every step ([06-report.md](06-report.md)).
- [x] One script for the final numbers: `tools/final_bench.py` (P5.2).

**Gate G5**: one week of daily use with no crashes; final numbers reproducible with a single script.

**Status 2026-12-02** ([bench/RESULTS.md](../bench/RESULTS.md), P5.2): the script reproduces every gate number in
about an hour: G2 top-1 97.5% (llama.cpp's own 97.8%), G3 ×1.86 llama.cpp with MTP cool (×1.58 hot), G4 prefill
×3.09, 32k TTFT 320 s, decode at 32k 81% of empty context cool (92% hot). The week of daily use is open.

**Gate G5 — signed off 2026-12-07** ([bench/RESULTS.md](../bench/RESULTS.md)): four days of daily use as the backend
of the OpenCode coding agent, no crashes; the three server bugs it found are fixed.

## Phase 6 — Only if time allows

Done instead of the original list: a better 2-bit quantization of the experts (P6.1–P6.6, [07-model.md](07-model.md)):
IQ2_KS and IQ2_K kernels, offline Hadamard rotations (no gain) and GPTQ over the whole model. IQ2_K GPTQ is the final
model, checked on the Kaggle task evals and with the final-numbers script.

Not done, left as future work:
- Hexagon NPU for prefill.
- Quantization "healing" with LoRA/distillation from the bf16 model's logits; a tool-use LoRA for coding agents.
- Abliteration (offline refusal removal).
- An IQ2_K kernel for several tokens at once, to make MTP verification cheaper.
- The other candidate model as a second engine.

---

## Kaggle budget (90 h/week, 2×T4)

| Use | Estimated hours | Phase |
|---|---|---|
| Reference logits + KL for 4–6 quantizations | ~8 h | 1 |
| Task evals (thinking = many tokens) | ~30–40 h | 1, 3 |
| imatrix / per-tensor sensitivity | ~5 h | 1 |
| Track B: REAP + quantization + MoE evals | ~25–35 h | 1 |
| (Optional) quality-recovery LoRA | ~30 h | 6 |

T4 note: no native bf16. The reference is built from Q8_0 GGUFs on llama.cpp CUDA (practically lossless), not from
transformers in fp16, which risks overflows on Qwen/Gemma.

## Main risks

| Risk | Impact | Mitigation |
|---|---|---|
| Real bandwidth of the 10-core part lower than expected | speed | measured in G0 before anything else |
| Surface thermal throttling | sustained speed | 10-minute test in G0; P3.3: bandwidth halves under sustained decode, compare in the same thermal state |
| RAM taken by Windows and apps | crashes / swapping | ≤ 8.5 GB budget, mmap, measured allocations |
| DeltaNet kernel is new with few references | correctness | llama.cpp/HF oracle, layer by layer |
| Ternary GEMV compute-bound on 128-bit NEON | speed | microbenchmark in G0 before committing |
| Low MTP acceptance on our prompts | smaller Phase 3 gain | measured immediately; tree drafting as an option |
| Zero-copy GPU prefill needs different layouts | complexity | data-driven decision in G0/G4; CPU i8mm fallback |
