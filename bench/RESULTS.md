# Measured results

Every number used to pass a gate lives here, with date, conditions and the command that produced it.

## Phase 0

### P0.1 — CPU memory bandwidth (2026-11-30)

Conditions: **on battery** (84%), Windows "Balanced" plan with the "best performance" overlay, normal desktop apps open
(~4 GB of RAM free). Tool: [`bench/membw/membw.c`](membw/membw.c), MSVC ARM64 `/O2 /arch:armv8.2`, 1024 MiB buffers,
best of 5 reps, NEON 128-bit loads/stores, one contiguous slice per thread.

```
membw.exe 1024 5
```

| Threads | Read GB/s | Write GB/s | Copy GB/s (read+write) |
|---:|---:|---:|---:|
| 1 | 72.2 | 38.4 | 45.3 |
| 2 | 110.7 | 44.1 | 59.4 |
| 3 | 111.9 | 43.7 | 58.0 |
| 4 | **118.7** | 44.6 | 61.7 |
| 5 | 113.3 | 43.1 | 59.5 |
| 6 | 102.6 | 41.8 | 61.8 |
| 7 | 112.6 | 42.6 | 58.8 |
| 8 | 103.8 | 41.7 | 61.0 |
| 9 | 111.3 | 43.1 | 60.4 |
| 10 | 114.3 | 43.4 | 60.9 |

Findings:
- **Read bandwidth: 110–119 GB/s, 82–88% of the 135 GB/s theoretical peak.** That is well above the ~95 GB/s
  estimated from llama.cpp numbers on the X Elite.
- **One core alone pulls 72 GB/s, and two cores saturate the bus.** For decode, the rest of the cores are free to
  spend on compute (unpacking ternary weights, LUTs), which is good news for a compute-heavier ternary GEMV.
- Writes are much slower (~44 GB/s, write-allocate). Decode is almost all reads, so this hardly matters; prefill and
  KV writes are small.
- Run-to-run noise is ±8% (102–119 at 6–10 threads). To repeat on AC power with apps closed.

Consequence for the estimates (Bonsai 2.5, ~5.6 GB per forward pass): **~19–21 passes/s** at the bandwidth limit,
i.e. **~35–40 t/s with MTP** (≈1.9×) if the kernel is not compute-bound.

Re-run on **AC power** with the benchmark power plan (P0.2) and EcoQoS disabled in-process, best of 7:
read 72.3 (1 thread) · 83.3 (2) · 105–114 (3–10) GB/s; write ~42–44; copy ~60. Same picture: the power plan does not
change DRAM bandwidth.

**Gate G0, bandwidth part: PASSED** (≥ 80 GB/s required).

### P0.2 — Power configuration for benchmarks (2026-11-30)

Windows already had the "Best performance" overlay on AC and DC. On top of that, a dedicated plan was created by
duplicating "Balanced", so the original is untouched:

| Setting (processor subgroup) | Balanced | PureSurface Bench |
|---|---|---|
| Minimum processor state | default | **100%** (AC/DC) |
| Maximum processor state | 100% | 100% |
| Energy performance preference (EPP), all classes | AC 33 / DC 50 | **0** |
| Core parking, minimum cores | 25% | **100%** (no parking) |
| Boost mode | default | **Aggressive** |

```powershell
powercfg /setactive 1e919f4d-467c-48a8-8df9-26bf55dfa74c   # PureSurface Bench
powercfg /setactive 381b4222-f694-41f0-9685-ff5bb260df2e   # back to Balanced
```

Our own binaries also opt out of EcoQoS (`SetProcessInformation(ProcessPowerThrottling)`) and raise priority.
ggml does the same per thread. All benchmarks below: AC power, bench plan, `--prio 2`.

### P0.3 — Stock llama.cpp baselines (2026-11-30)

llama.cpp `779b413` (2026-11-30), built with [`tools/build-llamacpp.ps1`](../tools/build-llamacpp.ps1) (clang 23,
`-march=armv8.7-a`, CPU + OpenCL, no Adreno binary kernels). "CPU" = `-dev none`. Raw tables in `bench/raw/`
(not versioned).

| Model | File | Backend | Threads | pp (t/s) | tg (t/s) | Effective BW in tg |
|---|---|---|---:|---:|---:|---:|
| Qwen3.5-9B Q4_K_M | 5.28 GiB | CPU, loaded in RAM | 4 | 46.9 | 12.5 | — |
| | | | 6 | 58.9 | **13.1** | ~74 GB/s (65%) |
| | | | 8 | 70.1 | 11.4 | |
| | | | 10 | **76.5** | 9.7 | |
| Qwen3.5-9B Q4_K_M | 5.28 GiB | **Adreno OpenCL**, ngl 99 | — | **106.8** | 8.6 | ~49 GB/s |
| Bonsai 2.5 27B Q2_0 (+MTP head, unused) | 7.36 GiB | CPU, mmap | 4 | 4.2 | 3.5 | |
| | | | 6 | 5.5 | 4.2 | |
| | | | 10 | 7.1 | **4.7** | ~37 GB/s (33%) |
| Gemma 4 26B-A4B UD-Q3_K_XL | 12.01 GiB | CPU, mmap, **larger than free RAM** (8.5 GB) | 6 | 39.0 | **9.7** | — |
| | | | 10 | **47.5** | 9.3 | |

pp = pp512 (Qwen) or pp256 (Bonsai, Gemma); tg = tg128 (Qwen) or tg64. 2–3 reps each.

Findings:
- **Decode on the CPU, prefill on the GPU is confirmed.** On the Adreno, Qwen prefill is +40% and decode −35% vs. the CPU.
- **Stock CPU decode gets worse with more threads** (13.1 → 9.7 t/s from 6 to 10 threads). Two cores already saturate
  the bus (P0.1), so extra threads only add contention and sync cost. Thread placement matters for our runtime.
- **Bonsai on stock llama.cpp is compute-bound**: tg scales with threads and uses only ~33% of the bandwidth; prefill
  is 7 t/s. This matches the independent 3.3 t/s report. Bandwidth alone would allow ~15 t/s for Q2_0 (7.9 GB) and
  ~19 t/s for PTQ1_0 (5.99 GB): **3–4× of headroom for our ternary kernels, before MTP.**
- **Gemma 4 26B-A4B runs while larger than free RAM** (12 GB of weights, 8.5 GB free), at ~9.7 t/s decode. The MoE +
  mmap story holds up. Its bandwidth limit is ~40 t/s, so it is far from saturated. Whether that is paging or kernels
  still has to be measured, with disk reads tracked during the run.
### P0.4 — Thermal behavior under sustained load (2026-11-30)

Qwen3.5-9B Q4_K_M, CPU, 10 threads, pp512 repeated 80 times back-to-back with no warm-up (~10 minutes of continuous
compute at full load).

| Window | pp512 mean (t/s) | min–max |
|---|---:|---:|
| 0–55 s | 76.0 | 63.7–102.8 |
| 55–171 s | 70.8 | 64.4–76.2 |
| 171–571 s (7 windows) | 71.0–72.1 | 68.4–78.7 |

**No meaningful throttling**: after a short initial burst, throughput settles ~6% lower and stays flat for 10 minutes.
We optimize for the steady state (~72 t/s here).

### P0.5 — NEON ternary GEMV microbenchmark (2026-11-30)

[`bench/ternary/tgemv.c`](ternary/tgemv.c): a first, straightforward kernel. 2 bits per trit in our own interleaved
layout (one 16-byte load → 4 × 16 weights with shift/mask), `SDOT` against int8 activations, the `dot(code,x) − sum(x)`
trick, and one fp16 scale per 128 weights. 1 GiB matrix (K = 5120, 838,860 rows), streamed from DRAM, rows split across
threads, best of 5. Correctness against a scalar reference: max relative error 4e-6. clang 23, `-O3 -march=armv8.7-a`.

| Threads | GB/s (weights + scales) | G weights/s | Weights/cycle/core |
|---:|---:|---:|---:|
| 1 | 16.1 | 60.5 | 17.8 |
| 2 | 30.0 | 112.9 | 16.6 |
| 4 | 63.5 | 239.0 | 17.6 |
| 5 | 79.6 | 299.5 | 17.6 |
| 6 | 84.3 | 317.4 | 15.6 |
| 7 | 97.6 | 367.3 | 15.4 |
| **8** | **109.2** | **411.0** | 15.1 |
| 9 | 106.5 | 401.0 | 13.1 |
| 10 | 93.6 | 352.3 | 10.4 |

Findings:
- **The ternary GEMV is not compute-bound on this CPU.** Each core does ~17.6 weights/cycle (the target was ~12), with
  linear scaling up to 5 threads, and **8 threads reach the measured DRAM bandwidth (109 GB/s)**. Even this first
  naive kernel moves 3× the effective bandwidth of stock llama.cpp on Bonsai (37 GB/s).
- Throughput drops past 8 threads (contention), consistent with P0.3. The runtime should use ~8 threads for decode
  GEMV, leaving 2 cores for the rest (activation quantization, Hadamard, sampling, MTP draft).
- Projection for Bonsai 2.5 (≈25.6 G weights per forward pass): at 2 bits, 411 G weights/s → **~16 forward passes/s
  → ~16 t/s plain, ~30 t/s with MTP**. With PTQ1_0 (1.76 bpw, 12% fewer bytes) the bandwidth ceiling becomes ~19
  passes/s, if the denser trit decoding stays within the ~5 weights/cycle/core of spare compute.
- Not yet included: the per-token overheads of a real model (≈450 smaller GEMVs per token, thread sync, activation
  quantization, the Hadamard transform, attention). These are Phase 2 work.

## Gate G0 — verdict (2026-11-30)

| Criterion | Required | Measured | Result |
|---|---|---|---|
| Effective CPU read bandwidth | ≥ 80 GB/s | 105–119 GB/s | **PASS** |
| Baselines recorded for the 3 candidate models | yes | P0.3 | **PASS** |
| Ternary GEMV keeps up with bandwidth | (decision input) | 109 GB/s at 8 threads | **PASS**: Bonsai is viable |
| Sustained performance (thermal) | (decision input) | −6% after 1 min, then flat | OK |

Deferred (not blocking G0):
- Long-context depth (16k/32k) baselines. On stock llama.cpp, Bonsai prefill runs at 7 t/s, so a 16k run would take
  ~40 minutes and tells us little. To be measured on our engine in Phase 4.
- PTQ1_0 on the PrismML fork: their CPU path is the generic one, which is no more informative than Q2_0 stock.
- Disk reads during the Gemma 4 paging run: needed only if model B stays in contention after Phase 1.

## Phase 1

### P1.1 — Pilot task evals on Kaggle 2×T4 (2026-11-30)

Harness: [`eval/harness.py`](../eval/harness.py) through llama-server (stock llama.cpp, CUDA sm_75, 8 slots × 16k
context), launched with [`tools/kaggle_job.py`](../tools/kaggle_job.py) and [`kaggle/phase1_eval.py`](../kaggle/phase1_eval.py),
one account per model. Thinking on, recommended sampling per model (`min_p 0`), only the final answer is scored.
Small samples (57 items per model): this run checks the pipeline and sizes the full run, it does not rank models.
Raw outputs in `bench/kaggle/` (not versioned).

| Model (file) | MMLU-Pro (14) | MATH-500 (10) | AIME 25 (3) | HumanEval (10) | IFEval (20) | Truncated | Median tokens per finished answer |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-9B Q4_K_M | 0.64 | 0.60 | 0.67 | 1.00 | 0.55 | 15 / 57 | 3909 |
| Ternary Bonsai 2.5 27B Q2_0 | 0.71 | **1.00** | 0.67 | 1.00 | **0.85** | 6 / 57 | **901** |
| Gemma 4 26B-A4B UD-Q3_K_XL | **0.86** | **1.00** | 0.67 | 1.00 | 0.70 | 6 / 57 | 1912 |

Budgets: 12288 tokens (MMLU-Pro, MATH-500), 16384 (AIME), 8192 (HumanEval), 6144 (IFEval). MATH-500 was re-scored
offline with [`tools/rescore_math.py`](../tools/rescore_math.py) after the scoring fix below.

Findings:
- **Scoring bug, fixed.** MATH-500 first came out at 0.0 for every model: `math_verify` guards its parser with a
  SIGALRM timeout, which raises outside the main thread, and the harness scores from worker threads. The timeout is
  now off (inputs are short) and a threaded test case covers it.
- **Almost every wrong answer is a truncation.** Of the answers that finished, Bonsai got 49/51 right,
  Gemma 48/51 and Qwen 38/42. With thinking on, a fixed budget measures verbosity as much as skill. The full run
  therefore uses budgets near the 32k device context and records the length of every answer, so accuracy at any
  smaller budget can be computed afterwards.
- **Token efficiency decides the on-device experience.** At the decode speeds from Phase 0 (Bonsai ~16 t/s projected,
  ~30 with MTP; Gemma ~10 t/s stock), a median answer costs ~30–60 s on Bonsai and ~3 min on Gemma; Qwen is the most
  verbose of the three despite being the smallest.
- **Bonsai Q2_0 on stock llama.cpp CUDA is slow** (5.5 t/s per slot, ~50 t/s prefill vs ~14 and >1000 for the other
  two), so these matmuls do not take a fast path on the T4. The full run uses the PTQ1_0 file (the format we target on
  the device) on PrismML's fork (`prism` branch), which has CUDA kernels for it.
- Building llama.cpp takes ~37 minutes per job. The full run reuses each account's pilot build (kernel output mounted
  as input); only the Bonsai fork is built again.

### P1.2 — Full task evals: setup (2026-12-01)

Per model, two shards on the same account: (a) MMLU-Pro 140 (10 per category), IFEval 150, HumanEval 82;
(b) MATH-500 100, AIME 25 (all 30). Budgets: 30720 tokens for MMLU-Pro, MATH-500 and AIME, 16384 for IFEval and
HumanEval, 8 slots × 32k context. A 10.5 h deadline stops new items before Kaggle's 12 h limit; items not started
are left for a resumed run. HumanEval is saturated (10/10 for all three in the pilot), so it stays only as a
sanity check. Not covered yet: GPQA-Diamond (gated dataset), LiveCodeBench, Italian prompts, thinking off, and the
KL divergence against Q8_0 reference logits.

### P1.3 — Full task evals: results (2026-12-01)

Six Kaggle jobs (two shards per model, ~4–7 h each) plus one Bonsai retry: 24 Bonsai answers had hit the old
one-hour client timeout (~7 t/s per slot on the T4) and were re-run with a four-hour limit, starting from the saved
results. Table from [`tools/phase1_report.py`](../tools/phase1_report.py). "Acc @8k/16k" counts an answer as correct
only if it also finished within that many tokens (see P1.2).

| Model | Task | n | Acc | Acc @8k | Acc @16k | Truncated | Errors | Median tokens | p90 tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| bonsai25-27b-ptq1_0 | mmlu_pro | 140 | 0.800 | 0.679 | 0.736 | 3 | 0 | 1349 | 17552 |
| bonsai25-27b-ptq1_0 | math500 | 100 | 0.970 | 0.880 | 0.950 | 1 | 0 | 721 | 8532 |
| bonsai25-27b-ptq1_0 | aime25 | 30 | 0.767 | 0.300 | 0.567 | 7 | 0 | 8925 | 23167 |
| bonsai25-27b-ptq1_0 | ifeval | 150 | 0.893 | 0.853 | 0.893 | 5 | 0 | 1143 | 4771 |
| bonsai25-27b-ptq1_0 | humaneval | 82 | 0.951 | 0.902 | 0.951 | 2 | 0 | 766 | 7293 |
| gemma4-26b-a4b-q3kxl | mmlu_pro | 140 | 0.857 | 0.671 | 0.779 | 0 | 0 | 4511 | 16017 |
| gemma4-26b-a4b-q3kxl | math500 | 100 | 0.980 | 0.780 | 0.960 | 1 | 0 | 2668 | 11038 |
| gemma4-26b-a4b-q3kxl | aime25 | 30 | 0.833 | 0.267 | 0.533 | 2 | 0 | 15209 | 22314 |
| gemma4-26b-a4b-q3kxl | ifeval | 150 | 0.960 | 0.920 | 0.960 | 0 | 0 | 2323 | 7004 |
| gemma4-26b-a4b-q3kxl | humaneval | 82 | 1.000 | 1.000 | 1.000 | 0 | 0 | 2032 | 4611 |
| qwen35-9b-q4km | mmlu_pro | 140 | 0.786 | 0.564 | 0.671 | 8 | 0 | 5426 | 18308 |
| qwen35-9b-q4km | math500 | 100 | 0.900 | 0.600 | 0.760 | 9 | 0 | 6378 | 20172 |
| qwen35-9b-q4km | aime25 | 30 | 0.433 | 0.033 | 0.167 | 17 | 0 | 17966 | 29911 |
| qwen35-9b-q4km | ifeval | 150 | 0.873 | 0.787 | 0.873 | 5 | 0 | 4348 | 8149 |
| qwen35-9b-q4km | humaneval | 82 | 0.939 | 0.927 | 0.939 | 0 | 0 | 748 | 1467 |

Pooled over the 502 items per model:

| Model | Accuracy (≤30k tokens) | @16k | @8k | Median tokens per finished answer | Weights on disk |
|---|---:|---:|---:|---:|---:|
| Gemma 4 26B-A4B UD-Q3_K_XL | **0.934** | **0.890** | **0.797** | 2963 | 12.9 GB |
| Ternary Bonsai 2.5 27B PTQ1_0 | 0.884 | 0.851 | 0.785 | **1028** | **6.0 GB** |
| Qwen3.5-9B Q4_K_M | 0.839 | 0.763 | 0.665 | 4299 | 5.7 GB |

Findings:
- **Gemma is the most accurate**, ahead of Bonsai on every task at the full budget: MMLU-Pro +5.7, AIME +6.7,
  IFEval +6.7, HumanEval +4.9 points; MATH-500 is a tie (0.98 vs 0.97). The gap narrows with the budget and is about
  one point at 8k.
- **Bonsai thinks about 3× less** (median 1028 tokens vs 2963). Its accuracy holds up for a 1.76 bpw model; we have
  not checked the "97% of FP16" claim directly (no FP16 run).
- **Qwen3.5-9B is out**: lowest accuracy, most verbose (17/30 AIME answers run past 30k tokens).
- Rough time to a median answer on the Surface, decode only: Bonsai 1028 tokens at ~16 t/s (our kernels, P0.5) ≈ 65 s,
  ≈ 35 s with MTP; Gemma 2963 tokens at 9.7 t/s (stock, paging) ≈ 5 min, ≈ 1.5–2 min if its active weights stay in RAM
  and our kernels reach ~25–35 t/s. Prefill favors Gemma by ~7× (3.8B active vs 27B dense parameters per token): a
  32k-token prompt is minutes on Gemma and tens of minutes on Bonsai, before any prefix cache.
- Not measured yet: KL divergence against Q8_0 reference logits, Italian prompts, thinking off, and a REAP-pruned or
  smaller Gemma mix.

## Gate G1 — verdict (2026-12-01)

Criteria from the plan: A (Bonsai) wins if its quality holds up and prefill with a prefix cache is acceptable for real
use; B (Gemma) wins if the quality gap is small and speed on long prompts is needed; C only if both fail.

- C (Qwen3.5-9B) is out: worse than both on quality and on tokens per answer.
- B is more accurate than A rather than slightly worse, and much faster on long prompts. A wins on memory (6 GB,
  fully resident with room for a 32k KV cache) and on decode time per answer, thanks to its shorter reasoning.
- **Proposed: B, Gemma 4 26B-A4B**, because the project's first requirement is a smart model with a usable 32k
  context. Its main risk is memory: 12.9 GB of weights on a 16 GB machine means expert paging. The next steps are a
  REAP-pruned / lighter mix evaluated on Kaggle the same way, and a decode and disk-read measurement on the Surface under
  real free-RAM conditions. If those fail, A is the fallback, and its ternary kernel is already validated (G0).

**Signed off (2026-12-01): B, Gemma 4 26B-A4B.** Still open before Phase 2: pick the final mix (REAP-pruned or lighter
quantization, same evals) and confirm decode speed under real free-RAM conditions on the Surface.

### P1.4 — Gemma 4 26B-A4B decode under memory pressure on the Surface (2026-12-01)

Stock llama.cpp `779b413`, CPU (`-dev none`), 6 threads, tg128 × 2, UD-Q3_K_XL (12.0 GiB) with mmap, while the desktop
apps in use left only **3.9 GB available**. Sampled once per second with [`tools/run-with-io.ps1`](../tools/run-with-io.ps1)
(WMI perf counters; raw CSV in `bench/raw/`).

| Condition | Available RAM before → during decode | Disk reads during decode | tg (t/s) |
|---|---|---|---:|
| P0.3: 8.5 GB available | — | not measured | 9.7 |
| Now: 3.9 GB available | 3.9 GB → 0.1–0.6 GB | ~200–600 MB/s sustained (16 GB in 57 s, load included) | **8.7 ± 2.1** |

Findings:
- **Expert paging degrades gracefully.** With a third of the weights fitting in free RAM, decode loses only ~10% vs
  P0.3, with more variance. At 8.7 t/s and ~400 MB/s, about 45 MB per token comes from the SSD, against 3.2 GB of
  weights read per token (2.6 GB of them always-read tensors, see [docs/05-runtime.md](../docs/05-runtime.md)): ~99% of
  the accesses hit RAM, and the paged part is the cold experts.
- Windows trims other processes hard to make room (available RAM fell to a few MB at times). That is acceptable for
  a foreground assistant, but a ~10 GB mix (P1.5) leaves more room for the rest of the system and the KV cache.

### P1.5 — Lighter Gemma 4 mixes: task evals (2026-12-01)

Same setup as P1.2/P1.3 (502 items, thinking on, budgets near 32k, Kaggle 2×T4, llama.cpp server, 8 slots), jobs
`jobs/phase1-mix-*`. Reference: UD-Q3_K_XL from P1.3.

| Model | File | MMLU-Pro (140) | MATH-500 (100) | AIME 25 (30) | IFEval (150) | HumanEval (82) | Pooled | @16k | @8k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 26B-A4B UD-Q3_K_XL (P1.3) | 12.89 GB | 0.857 | 0.980 | 0.833 | 0.960 | 1.000 | **0.934** | 0.890 | 0.797 |
| 26B-A4B UD-Q2_K_XL (unsloth) | 10.55 GB | 0.829 | 0.970 | 0.833 | 0.947 | 1.000 | **0.920** | 0.886 | 0.769 |
| REAP-21B (20% experts pruned) Q3_K_M | 10.98 GB | 0.750 | 0.930 | 0.533 | 0.767 | 0.927 | 0.807 | 0.781 | 0.701 |
| REAP-19B (30% experts pruned) i1-IQ4_XS | 10.23 GB | 0.664 | 0.750 | 0.600 | 0.653 | 0.927 | 0.717 | 0.661 | 0.590 |

Paired against UD-Q3_K_XL on the same 502 items (items only one of the two gets right, exact sign test):

| Variant | Only Q3_K_XL right | Only variant right | p |
|---|---:|---:|---:|
| UD-Q2_K_XL | 13 | 6 | 0.17 |
| REAP-21B Q3_K_M | 68 | 4 | < 0.001 |
| REAP-19B i1-IQ4_XS | 118 | 9 | < 0.001 |

Findings:
- **UD-Q2_K_XL is statistically indistinguishable from UD-Q3_K_XL** on this set (−1.4 points pooled, p = 0.17; the
  same at a 16k budget) and is 2.3 GB smaller. Its token lengths are the same (median 2523 vs 2668 on MATH-500).
- **REAP is ruled out.** Pruning 20–30% of the experts costs 13–22 points pooled and 23–30 points on AIME, far more
  than lowering the bit width of all 128 experts, for a similar file size.
- The REAP models also break the output format. REAP-19B often answers with the bare word `thought` and no reasoning
  (18 of the wrong MATH-500 answers), and loops to the budget on 129 of 502 items. REAP-21B made the server fail with
  HTTP 500 on 8 items (counted as wrong; even counted right it would stay far behind).

**Decision: UD-Q2_K_XL is the Phase 2 target mix**, with UD-Q3_K_XL kept as the quality reference. Its per-token
byte budget and its decode speed under memory pressure on the Surface are measured next (P1.6).

### P1.6 — UD-Q2_K_XL on the Surface: byte budget and decode (2026-12-01)

Byte budget from [`tools/gguf_budget.py`](../tools/gguf_budget.py), 105 GB/s:

| Group | UD-Q3_K_XL resident / per token | UD-Q2_K_XL resident / per token | UD-Q2_K_XL types |
|---|---:|---:|---|
| Experts | 10.31 / 0.64 GB | 8.73 / 0.55 GB | IQ2_XS gate/up, IQ4_NL down (a few IQ3_XXS) |
| Attention | 1.18 / 1.18 GB | 0.81 / 0.81 GB | Q5_K, Q6_K |
| Embedding = LM head | 0.78 / 0.78 GB | 0.51 / 0.51 GB | Q5_K |
| Dense MLP | 0.57 / 0.57 GB | 0.44 / 0.44 GB | Q5_K, Q8_0 |
| Router, norms, scales | 0.05 / 0.05 GB | 0.05 / 0.05 GB | F32 |
| **Total** | **12.89 / 3.22 GB** | **10.53 / 2.35 GB** | |
| Decode ceiling | 32.6 t/s | **44.8 t/s** | |

UD-Q2_K_XL already stores the always-read tensors at Q5_K/Q6_K instead of Q8_0. That is the requantization proposed in
[docs/05-runtime.md](../docs/05-runtime.md), and P1.5 shows it costs no measurable quality.

Decode, stock llama.cpp `779b413`, CPU (`-dev none`), 6 threads, tg128 × 5, mmap, run back to back with the usual
desktop apps open (4.4–7.9 GB available before the runs, down to ~0.1 GB during them). Raw files:
`bench/raw/gemma-q{2,3}kxl-paging-r5.*`.

| Mix | Runs (t/s) | Mean ± sd | Effective bandwidth |
|---|---|---:|---:|
| UD-Q3_K_XL | 6.1, 10.5, 9.4, 9.0, 9.5 | 8.9 ± 1.7 | ~29 GB/s |
| UD-Q2_K_XL | 8.3, 14.8, 15.2, 13.0, 12.6 | **12.8 ± 2.7** | ~30 GB/s |

Findings:
- **UD-Q2_K_XL decodes ~1.4× faster**, as the byte budget predicts (3.22 / 2.35 = 1.37). The first run of each is the
  cold one (weights paged in).
- **Stock llama.cpp reaches only ~30 GB/s of the ~105 GB/s the CPU can read** (P0.1). That gap, not the model, is
  what the Phase 2–3 kernels have to close. At 70–80% of the bandwidth UD-Q2_K_XL would decode at ~30–35 t/s before
  MTP.
