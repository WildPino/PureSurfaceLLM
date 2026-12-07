# 06 — Final report

The goal was a smart local LLM with a usable 32k context on one machine, the Surface Pro 11 (Snapdragon X Plus
X1P-64-100, 10 Oryon cores, 16 GB LPDDR5x, ~105–119 GB/s CPU read bandwidth), running on a runtime written for it.
This page sums up where it got to; every number comes from [bench/RESULTS.md](../bench/RESULTS.md), where the method
and raw files of each measurement are.

## In one table

The model is **Gemma 4 26B-A4B** (3.8B active parameters per token), run by `psl`, the C engine in `engine/`:
Phases 2–5 on unsloth's UD-Q2_K_XL (10.5 GB), the final model since Phase 6 the same file with its 2-bit expert
gate/up re-quantized as IQ2_K with GPTQ (10.66 GB, [07-model.md](07-model.md)). The baseline is stock llama.cpp
`779b413` on UD-Q2_K_XL, CPU, on the same machine.

| Step | Decode (t/s) | Prefill, 512 tokens (t/s) | 32k context | Quality check at this step |
|---|---:|---:|---|---|
| Baseline: stock llama.cpp (P0.3, P2.2, P4.2) | 22.2 cool | 77.6 cool | — | the reference |
| Engine v0: NEON kernels, flash-decoding attention (P2.1–P2.2) | 25.4 (+15%) | one token at a time | — | top-1 agreement with llama.cpp 97.6%, its own FA / no-FA 97.8% |
| + MTP speculative decoding, draft vocabulary (P3.1–P3.5) | ~40 cool; ×1.58 llama.cpp hot | — | — | output byte-identical to greedy decoding on every run |
| + SMMLA prefill GEMM, tiled prefill attention (P4.1–P4.3) | — | 212 hot (×3.08 llama.cpp) | — | GEMM vs row kernels ≤ 1e-6; top-1 98.3% |
| + 8-bit KV cache, shared cache reads in verification (P4.4) | — | — | TTFT 339 s for 31.6k tokens; decode 92% of empty context hot | top-1 97.8% |
| + prompt cache, tokenizer, HTTP server (P4.5, P5.1) | — | — | a 3.2k document re-asked in 2.0 s instead of 23.6 | tokenizer ids identical to llama.cpp's; prompt cache bit-identical |
| Final run, one script (P5.2) | cool: 33.3 plain, 43.5 MTP (×1.86 llama.cpp) | 231 (×3.09 llama.cpp) | TTFT 320 s for 31.4k tokens; decode 25.7 t/s, 81% of empty context cool | top-1 97.5%, llama.cpp's own 97.8%; tokenizer identical |
| Final model, IQ2_K GPTQ experts (P6.5–P6.6) | 31–36 plain (×1.43 llama.cpp); MTP ×1.08 the UD-Q2_K_XL model's, from a cool start | 241–252 (×3.58) | TTFT 261 s for 31.5k tokens; decode 26.0 t/s, 76% of empty context | top-1 97.1%, llama.cpp's own 96.8%; task evals 0.928 vs 0.920 |

"Cool" and "hot" matter on this machine: under sustained decode the memory bandwidth halves (112 → 51 GB/s, P3.3),
so the same engine decodes at ~33 t/s after a pause and ~17 t/s after minutes of load. Engines are compared in the
same thermal state (alternating, with idle time before each run); numbers from different thermal states are not
comparable.

## The model (Phase 1)

Three candidates were evaluated on Kaggle (502 items: MMLU-Pro, MATH-500, AIME 25, IFEval, HumanEval; thinking on,
budgets near 32k tokens):

| Model | Accuracy | Median tokens per answer | Weights |
|---|---:|---:|---:|
| Gemma 4 26B-A4B UD-Q3_K_XL | 0.934 | 2963 | 12.9 GB |
| **Gemma 4 26B-A4B UD-Q2_K_XL** (chosen) | **0.920** | as Q3_K_XL | **10.5 GB** |
| Ternary Bonsai 2.5 27B PTQ1_0 | 0.884 | 1028 | 6.0 GB |
| Qwen3.5-9B Q4_K_M | 0.839 | 4299 | 5.7 GB |
| Gemma 4 REAP-21B (20% of the experts pruned) | 0.807 | | 11.0 GB |

UD-Q2_K_XL is statistically indistinguishable from Q3_K_XL on these items (paired sign test, p = 0.17) and 2.3 GB
smaller; expert pruning (REAP) costs 13–22 points. Gemma won on quality and on prefill (3.8B active parameters vs 27B
dense): a 32k prompt is minutes on Gemma and would be tens of minutes on Bonsai. Bonsai's advantages, 6 GB and
reasoning three times shorter, did not outweigh that.

Phase 6 replaced the 2-bit expert gate/up tensors (IQ2_XS in UD-Q2_K_XL) with IQ2_K quantized by GPTQ on a 460k-token
calibration set, offline (P6.5). Same 502 items: 0.928, between UD-Q2_K_XL (0.920) and Q3_K_XL (0.934), neither
difference significant (P6.3); KL divergence to Q8_0 14% lower than UD-Q2_K_XL's; 10.66 GB; decode 3–8% faster on the
Surface. It is the model the engine runs since 2026-12-05; [07-model.md](07-model.md) rebuilds it. Two cheaper
routes were measured first and dropped: IQ2_KS (smaller and faster, but the only variant significantly below
Q3_K_XL on the task evals) and Hadamard rotations of the expert inputs (no gain on Gemma's experts, P6.4).

## The engine (Phases 2–4)

- **Weights**: `.psw`, a lossless re-layout of the GGUF (always-read tensors in one region, experts in another),
  memory-mapped. The 10.5 GB do not all fit in the RAM left by Windows and the desktop apps; cold experts page in
  from the SSD.
- **Decode kernels**: NEON matrix-vector products for every quantization type of the mix (Q5_K, Q6_K, Q8_0, IQ2_XS,
  IQ4_NL), at 107–114 GB/s on large weight sets except IQ2_XS (40 GB/s, compute bound); a thread pool that spins
  while it has work and sleeps after 100 ms without (so an idle chat leaves the cores free);
  work split by bytes across all the matrices of a step.
- **MTP**: Gemma 4's assistant head drafts up to 3 tokens while it is confident, with an LM head cut to the 32k most
  frequent ids; the main model verifies them in one batched pass. Each extra verified token costs ~25% of a single one.
- **Prefill**: an int8 SMMLA GEMM, panels decoded once per 4 weight rows; attention by tiles of query rows over
  blocks of the cache.
- **Long context**: 25 sliding-window layers (window 1024) and 5 global layers. Split-K attention, cache laid out per
  KV head, an 8-bit KV cache (int8 with an f16 scale per 32 values, integer dot products for the scores), and one cache
  read for all the tokens of a verification batch.
- **Serving**: Gemma 4's tokenizer, the chat template with thinking and tool calls, an OpenAI-compatible server with
  streaming, sampling with speculative acceptance, KV reuse across turns, and KV snapshots on disk.

## Correctness

- **Kernels**: every intermediate tensor of every layer matches llama.cpp to ~1e-7 relative error at position 0
  (P2.1); the prefill GEMM matches the row kernels to ≤ 1e-6 (P4.1).
- **Long sequences**: the 2-bit MoE is chaotic (a 1e-7 difference changes an expert choice a few layers later), so
  even llama.cpp with and without flash attention agrees on only 97.8% of the top-1 tokens of a generated sequence and
  75% of a human-written one. psl stays at that level at every step (97.6–98.3%), and above 99% where the top two
  tokens are more than 0.5 apart.
- **Speculative decoding**: greedy output with MTP is byte-identical to plain decoding on every benchmark run, at short
  and long context, and from a reused prompt cache.

## Gates

| Gate | Criterion | Result |
|---|---|---|
| G0 | CPU bandwidth ≥ 80 GB/s; baselines | met: 105–119 GB/s |
| G1 | one model chosen from measurements | signed off: Gemma 4 26B-A4B; mix UD-Q2_K_XL |
| G2 | top-1 ≥ 99% vs llama.cpp; decode ≥ baseline, ≥ 85% of the bandwidth | top-1: met on the restated criterion (llama.cpp's own noise floor); decode +15%; bandwidth 57%, not met |
| G3 | effective speed ≥ 1.5× the G0 baseline, output identical | with MTP ×1.86 llama.cpp cool and ×1.58 hot, same thermal state; identical output; signed off |
| G4 | prefill ≥ 2.5× baseline; 32k TTFT measured; decode at 32k ≥ 80% of empty | met: ×3.08–3.09; 318–339 s; 92% hot, 81% cool |
| G5 | a week of daily use with no crashes; numbers reproducible with one script | signed off: four days as OpenCode's backend, no crashes, three server bugs found and fixed; script `tools/final_bench.py` (P5.2) |

## Known limits

- **Thermals**: continuous generation settles at ~55% of the cool speed after ~8 minutes. A chat answer (a few hundred
  tokens) lives in the cool regime; long batch jobs do not.
- **Memory**: the weights exceed the free RAM with the usual apps open; decode survives paging, but the first answer
  after other heavy apps is slower while experts page back in.
- **MTP at depth**: at 32k, verification is dominated by the experts and the sliding-window layers still read their
  cache once per verified token, so MTP gains ~10% over plain decoding there (×1.5 at short context).
- **2-bit expert gate/up** kernels are compute bound (IQ2_XS at 40 GB/s; the final model's IQ2_K decodes ~4% faster);
  they are the largest remaining kernel cost in decode.
- **Heat during benchmarks**: MTP loses the most when the chip is hot; the final run measured it at ×1.39 llama.cpp
  at the end of a long session, against ×1.86 cool (P6.6).
- **Server**: one request at a time. A follow-up turn prefills only the new message; with thinking on, only when the
  client asks to keep the reasoning in the history (`chat_template_kwargs.keep_reasoning`). Otherwise the template
  drops it: the previous answer is prefilled again, and past ~500 tokens of reasoning and answer, the whole
  conversation.

## Reproducing

```powershell
python tools\final_bench.py              # tokenizer, G2, G3, G4 prefill, 32k on UD-Q2_K_XL; about an hour
python tools\final_bench.py --only G3    # one step
python tools\final_bench.py --model models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ `
    --ref models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ-q6k.gguf   # the final model (P6.6)
```

Power plan "PureSurface Bench" (P0.2), AC power, nothing else running. The script writes a markdown summary to
`bench/raw/`.
