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

**Revised in P3.3**: this holds for compute-bound work only. Under sustained decode, which is bandwidth bound, the
memory bandwidth halves after a few minutes (112 → 51 GB/s).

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

## Phase 2

### P2.1 — Engine v0: correctness against llama.cpp (2026-12-02)

The engine (`engine/`, `build\psl.exe`) runs Gemma 4 26B-A4B UD-Q2_K_XL from a `.psw` file converted losslessly from
the GGUF. The reference is llama.cpp `779b413`, CPU only, one token per decode call (`tools/llama-dump`).

Method:
1. **Tensor by tensor, position 0**: every intermediate tensor of every layer, dumped by both engines, compared with
   `tools/compare_dump.py`. With the activation quantization done the ggml way (Q8_0 / Q8_K blocks) and GELU through
   ggml's f16 table, all kernels match to ~1e-7 relative error.
2. **Top-1 agreement over long sequences** (`tools/g2_agree.py`). Both engines are fed the same token ids and the
   argmax of the logits is compared at each position. Two sequences:
   - *generated*: a 21-token prompt plus 701 tokens generated greedily by psl (`tools/g2_sequence.py`), 722 positions;
   - *document*: a 2510-token prompt of human-written text, where the model predicts text it did not write.
3. **Noise floor**: llama.cpp with flash attention (its CPU default) against llama.cpp without it. Both are "correct";
   they differ only in the order of floating-point operations.

Top-1 agreement, reference llama.cpp with flash attention. Raw logs in `ref/` (not committed, regenerated by the tools).

| Sequence | Comparison | All positions | Margin > 0.5 | Margin > 1 | Margin > 2 |
|---|---|---:|---:|---:|---:|
| generated (722) | llama.cpp no-FA (noise floor) | 97.8% | 99.0% | 99.4% | 99.8% |
| generated (722) | **psl** | **97.6%** | **99.3%** | **99.6%** | **99.8%** |
| document (2510) | llama.cpp no-FA (noise floor) | 75.4% | 81.2% | 86.0% | 91.6% |
| document (2510) | **psl** | **76.1%** | **82.0%** | **86.6%** | **92.2%** |

Margin is the gap between the top two logits of the reference.

Findings:
- **psl agrees with llama.cpp as well as llama.cpp agrees with itself.** The 2-bit MoE is chaotic: a 1e-7 difference in
  one layer changes an expert choice a few layers later, and positions where the top two tokens are close flip.
- **The "≥ 99% top-1" of gate G2 cannot be met by any implementation**, llama.cpp included (97.8% on generated text,
  75% on human text). Proposed criterion: top-1 agreement at least the llama.cpp FA / no-FA agreement on both
  sequences, and ≥ 99% on positions with margin > 0.5. psl meets it.

### P2.2 — Engine v0: decode speed (2026-12-02)

8 threads, UD-Q2_K_XL, "PureSurface Bench" power plan, ~8–9 GB of RAM available. Raw files: `bench/raw/p2-*`.

Kernel throughput on large weight sets (`psl --bench`, matrix-vector products, GB/s of weights read):

| Weights | Type | GB/s |
|---|---|---:|
| LM head | Q5_K | 112 |
| attn_q + attn_output | Q5_K | 113 |
| attn_k | Q6_K | 111 |
| dense ffn_down | Q8_0 | 114 |
| expert down | IQ4_NL | 107 |
| expert gate_up | IQ2_XS | 40 |

All types but IQ2_XS read at the full bandwidth (P0.1: ~105–115 GB/s). IQ2_XS is compute bound: decoding 8 weights
takes two gathered table loads (grid, signs) and a multiply. Restructuring it (one MLA per 64 weights, 8-byte multiplies,
two rows at once) took it from 31 to 40 GB/s; a 64K-entry table of whole codes was slower (25 GB/s, L2 bound).

Decode, tg128 after a 21-token prompt. llama.cpp's `llama-bench` repeats the run in one process; `psl -r 6` does the
same. The first run of each process pays the soft page faults of the memory-mapped weights (4267 per token on a
fresh process, 0 once warm).

| Engine | Runs (t/s) | Warm mean |
|---|---|---:|
| llama.cpp `llama-bench -n 128 -r 5` | 13.3, 21.0, 22.7, 22.1, 22.8 | 22.2 |
| psl `-n 128 -r 6` | 22.8, 25.8, 25.4, 25.4, 24.9, 25.5 | **25.4** |

**psl decodes ~15% faster than llama.cpp** (warm), 25.4 × 2.35 GB ≈ 60 GB/s effective, 57% of the bandwidth.

Where the time goes, 512 generated tokens, warm (`psl --profile -r 2`, 38.8 ms per token, 25.0 t/s):

| Phase | ms / token | Bytes / token | Effective GB/s |
|---|---:|---:|---:|
| gate/up (dense Q5_K + experts IQ2_XS) | 12.75 | 0.51 GB | 40 |
| geglu + down (dense Q8_0 + experts IQ4_NL) | 6.04 | 0.46 GB | 76 |
| qkv matvec (Q5_K, Q6_K) | 6.60 | 0.51 GB | 77 |
| attn output matvec (Q5_K) | 3.72 | 0.26 GB | 70 |
| LM head (Q5_K) | 5.31 | 0.51 GB | 96 |
| attention (f16 KV, ~280 positions on average) | 2.58 | | |
| router, norms, rope, top-k | 1.78 | | |

What changed during the phase:
- **Attention, flash-decoding style**: a task is one KV head × one block of cache rows; it reads each K/V row once
  for all the query heads of the group, keeps a partial softmax, and the partials are merged. QK and PV run on
  register tiles (8 dot products side by side). 5.0 → 2.5 ms per token at ~280 positions.
- **Work split by bytes, not rows**: one atomic counter hands out chunks of ~equal bytes across all the matrices of a
  step (q/k/v together, the 8 experts together), so a dense Q8_0 row does not leave threads waiting on IQ2_XS rows.
- **Expert prefetch with `PrefetchVirtualMemory` slows decode** (15.7 vs 21.3 t/s) and stays off. Touching every page
  at load (`--warm`) only helps when the whole file fits in RAM, which it does not with the usual apps open.

Not yet done, in order of expected gain:
1. The per-layer matrix-vector products (qkv, attn output, dense MLP) reach only 70–77 GB/s against 110 on large sets:
   each is 9–26 MB, so ramp-up and the final wait weigh. Fusing more of a layer into one parallel region should help.
2. IQ2_XS at 40 GB/s: ~5 ms per token left on the table.
3. Attention at long context: in f32 it costs ~1 µs per cached position per layer on one core, which at 32k would be
   ~40 ms per token on the 5 global layers. Q8 KV with SDOT (Phase 3–4) is needed for the 32k target.

## Gate G2 — status (2026-12-02)

- **Correctness: met on the proposed criterion** (P2.1). The original "≥ 99% top-1" is below llama.cpp's own noise
  floor and needs to be restated; awaiting sign-off.
- **Decode ≥ the llama.cpp baseline: met**, +15% warm (P2.2).
- **≥ 85% of the bandwidth: not met** (57%). Remaining work listed in P2.2; MTP (Phase 3) multiplies whatever this
  reaches.

## Phase 3

### P3.1 — Batched forward pass and multi-token kernels (2026-12-02)

`model_forward_batch` runs n consecutive tokens as one batch: each weight matrix is read once for all of them, and the
experts take the tokens routed to them, grouped by expert (the activations are quantized once per token and the
expert kernels read them through a row index, no copies). It serves prompt prefill and MTP verification. The per-token
arithmetic is the same as the one-token path: on the 722-position G2 sequence fed in batches of 8, every argmax and
every printed logit matches the one-token run exactly (721/721 lines).

The row kernels decode each weight block once and use it for up to 4 tokens. Weight-read time for 1–4 tokens
(`psl --bench`, 10 threads, cool machine, large weight sets, ms):

| Weights | Type | 1 token | 2 | 3 | 4 |
|---|---|---:|---:|---:|---:|
| LM head | Q5_K | 4.5 | 4.6 | 5.0 | 7.1 |
| attn_q + attn_output | Q5_K | 5.0 | 5.2 | 5.8 | 8.0 |
| attn_k | Q6_K | 1.1 | 1.2 | 1.4 | 1.8 |
| dense ffn_down | Q8_0 | 1.7 | 1.7 | 1.7 | 1.7 |
| expert gate_up | IQ2_XS | 11.1 | 14.7 | 17.9 | 20.7 |
| expert down | IQ4_NL | 5.3 | 6.6 | 6.7 | 7.9 |

Up to 3 tokens cost about the same as one for every type but IQ2_XS, whose decoding is compute bound (P2.2). Getting
there took: the Q8_0 activation scales precomputed as floats (one vector multiply gives every token's scale), the Q5_K
scales and mins unpacked with 32-bit masks, and the mins applied with one vector dot over the activation sums. The
first version cost 3× for 4 tokens on Q5_K.

Other findings:
- **10 threads beat 8 now**: decode 28.7 vs 25.8 t/s (cool). With the kernels reading at full bandwidth the bus is no
  longer the only limit, and IQ2_XS (compute bound) scales with cores. The process also opts out of Windows power
  throttling (EcoQoS) and runs above normal priority: every parallel region waits for its slowest thread.
- The final softcap (`tanh` over 262,144 logits) took ~2 ms per row; with only the argmax needed (it is monotonic) it is
  skipped.
- The decode gate/up step (dense Q5_K + 8 IQ2_XS experts per layer, one dispatch) costs the sum of its parts: 8.2 ms
  = 5.8 (experts) + 2.6 (dense) per token over 30 layers. Mixing types in a dispatch costs nothing; IQ2_XS compute is
  the limit.
- A 64K-entry IQ2_XS table (grid and signs of every 16-bit code) was tried again: 36 vs 52 GB/s. Two loads from L1
  beat one load from L2.

### P3.2 — MTP speculative decoding (2026-12-02)

The draft head is Gemma 4 26B-A4B's assistant model (`gemma4-assistant`, 4 layers, hidden 1024, Q4_0, 236 MB),
converted to `.psw` like the main model. It has no KV cache: its query-only attention reads the main model's cache
(its sliding-window layers read layer 28, its global layer reads layer 29). A step:
1. draft up to K tokens with the head: the first from the main model's post-norm hidden state at the last position,
   the next ones from the head's own output state, all at the same position; stop early when the head's probability
   of its token is below P;
2. verify the last token + the drafts in one batched forward pass of the main model;
3. accept the drafts up to the first mismatch with the main model's argmax, plus the main model's own next token.

The output is exactly the main model's greedy output: checked on every benchmark run below (`tools/mtp_bench.py`
fails if one byte differs between the plain and the MTP runs).

Verification cost by batch size (`psl --verify-bench`, 16 positions × 3 rounds, sizes interleaved, ms; the second row
after the expert kernels read the activations through a row index instead of copies, on a warmer machine):

| Tokens verified | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| copies | 35.0 | 46.8 | 61.3 | 77.7 | 99.3 | 113.9 | 128.6 | 148.2 |
| row index | 39.7 | 48.7 | 58.5 | 69.6 | 87.2 | 98.9 | 111.0 | 126.1 |

Each extra token costs ~25% of a single token (it was ~40%): the dense weights are nearly free, the experts are not
(each token brings ~5 experts per layer the others did not pick) and IQ2_XS is compute bound. A draft step costs
~2.9 ms; the head's 262,144-token LM head is 151 of its 236 MB.

Speedup on 5 chat prompts (Italian, English, code; no thinking; 256 tokens), `tools/mtp_bench.py --pairs 3`. Each
prompt runs in one process whose repetitions alternate plain and MTP decoding (the first pair is a warm-up), so both
are measured in the same thermal state (P3.3); the speedup is the mean ratio over the pairs. K:P = up to K drafts,
stop below head probability P.

| Prompt | 2:0.8 plain → MTP t/s (×), accepted, tokens/step | 3:0.85 plain → MTP t/s (×), accepted, tokens/step |
|---|---:|---:|
| Spiegami in modo semplice come funziona la fotosintesi. | 23.2 → 27.4 (×1.19), 83%, 1.87 | 19.7 → 26.4 (×1.35), 80%, 2.03 |
| Scrivi una breve email al mio capo per chiedere un giorno di ferie… | 16.8 → 21.4 (×1.27), 76%, 1.74 | 16.4 → 20.7 (×1.27), 69%, 1.84 |
| Write a Python function that reads a CSV file… | 16.9 → 26.7 (×1.58), 82%, 2.39 | 16.8 → 26.4 (×1.58), 83%, 2.75 |
| Quali sono le differenze principali tra TCP e UDP?… | 17.6 → 26.3 (×1.50), 86%, 2.13 | 17.5 → 27.4 (×1.56), 83%, 2.44 |
| Implement binary search in C and explain its complexity. | 17.7 → 29.0 (×1.64), 87%, 2.46 | 17.6 → 29.6 (×1.68), 80%, 2.84 |
| **all** | **×1.43** (18.2 → 25.9), 83% | **×1.49** (17.5 → 25.7), 79% |

Raw: `bench/raw/p3-mtp-ab-2_0.8-3_0.85.md`. The machine was hot for most of the run (plain decode ~17 t/s instead of
~28, P3.3), so these ratios are the hot ones; cool, MTP gains less on prose (P3.3). **3:0.85 is the default**
(`psl --mtp head.psw`). Prose gains least (×1.3: the head guesses wording less well), code most (×1.6–1.7, up to 2.8
tokens per step). On a cool machine the CSV prompt decodes at 45 t/s with MTP.

### P3.3 — Sustained decode: the memory bandwidth halves when hot (2026-12-02)

During Phase 3 the same benchmark gave very different speeds from one run to the next. The cause is thermal: under
sustained decode the Surface's memory bandwidth drops by half and stays there. P0.4 saw no throttling because it
measured prefill on a smaller model, which is compute bound; decode is bandwidth bound and is hit fully.

Measurement: after 5 minutes idle, one `psl --ab` process alternating plain and MTP decoding (Italian prose prompt,
256 tokens per run, MTP 3:0.85 with the 32k draft vocabulary) for 12 minutes, with the kernel benchmark before and
after. Raw: `bench/raw/p3-thermal-sustained-ab.txt`.

| Time | Plain t/s, mean (min–max) | MTP t/s, mean (min–max) | MTP / plain |
|---|---:|---:|---:|
| 0–65 s | 32.1 (32.0–32.2) | 40.3 (38.4–41.7) | ×1.26 |
| 65–240 s | 19.5 (17.4–25.9) | 31.6 (25.5–34.8) | ×1.62 |
| 240–460 s | 21.2 (17.1–24.1) | 32.1 (25.0–39.1) | ×1.51 |
| 460–750 s | **17.2** (16.4–17.5) | **24.7** (24.2–25.0) | ×1.44 |

LM head kernel (Q5_K, 508 MB): 112.3 GB/s before, **50.7 GB/s** after. After 5 minutes idle it is back to ~114 GB/s.
No page faults are involved (the counters stay at 0 in the warm runs).

Findings:
- **Three regimes**: about a minute at full speed, then several minutes of oscillation, then a steady state at
  ~55% of the cool speed after ~8 minutes.
- **A chat answer lives in the first regime**: 500 tokens take 12–20 s, and the pauses between turns let the chip
  cool. Continuous generation for minutes (long documents, batch jobs) runs at the steady-state speed.
- **MTP gains more when hot** (×1.44–1.6 vs ×1.26): cool, the verification of extra tokens is limited by IQ2_XS
  compute (P3.1); hot, everything waits on the bus, and a verified token reuses bytes already read.
- Benchmarks of separate runs are not comparable on this machine. `tools/mtp_bench.py` and `tools/g3_bench.py` compare
  engines and settings inside the same thermal state.

### P3.4 — Reduced draft vocabulary (FR-Spec) (2026-12-02)

Where a draft step goes (cool, full vocabulary, ms per step): LM head + post-projection 1.5, the 4 FFNs 0.8, attention
projections and norms 0.4, attention over the main model's cache 0.1, pre-projection 0.06; then ~0.7 more in
`psl` for the argmax and the probability (softmax) over 262,144 logits. The LM head and the work over its output are
two thirds of the step.

`tools/draft_vocab.py` runs the main model on 40 chat prompts (Italian, English, code; some with thinking; disjoint from
the benchmark prompts) and ranks the token ids it generates by count: 12,387 tokens, 3,642 distinct. Ids never seen
follow in id order. `psl --draft-vocab data/gemma4-draft-vocab.txt --draft-n N` keeps the head's LM head rows of the
first N ids only (Q4_0 rows copied at load: 18.9 MB for 32k instead of 151 MB). The output does not change: every
draft is still verified by the main model.

Same benchmark as P3.2 (2 pairs per prompt, hot machine). Raw: `bench/raw/p3-mtp-ab-draft-vocab.md`.

| Prompt | 3:0.85, full vocabulary | 16k | 32k |
|---|---:|---:|---:|
| Spiegami in modo semplice come funziona la fotosintesi. | ×1.45, 80% | ×1.44, 72% | ×1.44, 73% |
| Scrivi una breve email al mio capo… | ×1.31, 69% | ×1.33, 72% | ×1.32, 73% |
| Write a Python function that reads a CSV file… | ×1.68, 83% | ×1.81, 85% | ×1.81, 83% |
| Quali sono le differenze principali tra TCP e UDP?… | ×1.57, 83% | ×1.48, 73% | ×1.52, 79% |
| Implement binary search in C… | ×1.71, 80% | ×1.78, 78% | ×1.83, 80% |
| **all** | **×1.54**, 79% | **×1.57**, 76% | **×1.58**, 78% |

32k ids gain ~3% overall and are the default in `tools/psl.ps1`. Code gains most (×1.68 → ×1.81); Italian prose loses
a little acceptance on the list prompt: the 40-prompt corpus is small, and the id-order fill is a poor guess for
Italian. A larger generated corpus would close that. A first try with the plain first 32k ids (no counts) dropped
acceptance from 80% to 58% on the code prompt.

### P3.5 — Against the llama.cpp baseline, same thermal state (2026-12-02)

`tools/g3_bench.py`: 10 rounds, each one llama.cpp `llama-bench` tg128 (stock, CPU, 8 threads as in P2.2; warm-up + 5
repetitions, the last 3 kept) followed at once by psl on one of the 5 chat prompts (plain, MTP, plain, MTP; the
second pair kept; MTP with 3:0.85 and the 32k draft vocabulary). The two engines read different files (`.gguf`,
`.psw`) that do not both fit in RAM, so each process first pages its weights back in; the kept runs are past that.
Raw: `bench/raw/p3-g3-llama-vs-psl.md`.

| Round | Prompt | llama.cpp tg128 | psl plain | psl MTP | MTP / llama.cpp |
|---:|---|---:|---:|---:|---:|
| 1 | Spiegami in modo semplice come funziona la fotosintesi. | 22.1 | 14.3 | 22.5 | ×1.02 |
| 2 | Scrivi una breve email al mio capo… | 14.4 | 16.7 | 22.8 | ×1.58 |
| 3 | Write a Python function that reads a CSV file… | 15.3 | 16.8 | 29.4 | ×1.92 |
| 4 | Quali sono le differenze principali tra TCP e UDP?… | 16.3 | 16.9 | 24.9 | ×1.53 |
| 5 | Implement binary search in C… | 17.3 | 16.6 | 29.3 | ×1.70 |
| 6 | Spiegami in modo semplice come funziona la fotosintesi. | 16.2 | 16.9 | 23.7 | ×1.47 |
| 7 | Scrivi una breve email al mio capo… | 17.4 | 16.9 | 22.6 | ×1.30 |
| 8 | Write a Python function that reads a CSV file… | 14.5 | 16.9 | 30.2 | ×2.08 |
| 9 | Quali sono le differenze principali tra TCP e UDP?… | 15.8 | 17.0 | 25.2 | ×1.60 |
| 10 | Implement binary search in C… | 17.3 | 16.5 | 28.1 | ×1.62 |
| | **mean** | | | | **×1.58** (plain ×1.01) |

Round 1 caught llama.cpp on a still cool machine and psl after it had heated it; from round 2 on both run hot.
**Hot, psl's plain decode is no faster than llama.cpp** (×1.01). Both slow down (llama.cpp 22.2 → ~16 t/s, psl
28.7 → ~17); psl, which used more of the bus when cool, loses more, and its +29% lead disappears. MTP is what remains:
**×1.58 over llama.cpp in the same thermal state**, from ×1.30 (an e-mail in Italian) to ×2.08 (Python).

## Gate G3 — status (2026-12-02)

Criterion: on real Italian chats and code, effective speed ≥ 1.5× the G0 baseline, with output identical to
non-speculative (greedy) decoding.

- **Output identical: met.** Every MTP run in P3.2–P3.5 produced the same bytes as plain decoding.
- **≥ 1.5× the baseline, same thermal state: met**, ×1.58 over stock llama.cpp over 10 rounds (P3.5); per prompt
  ×1.30–2.08, Italian prose lowest.
- **Against the G0 number itself** (llama.cpp 22.2 t/s, measured cool): psl with MTP decodes at ~40 t/s cool (×1.8),
  which is the regime of a chat answer; in the steady state of continuous generation it decodes at 24.7 t/s (×1.11),
  because the bandwidth halves (P3.3) and the cool baseline does not account for that.

The thermal finding was not known when the gate was written. Proposed reading: compare in the same thermal state
(P3.5), as the speeds of different thermal states differ by up to 2×.

**Signed off (2026-12-02)** on that reading: with MTP ×1.86 llama.cpp cool (P5.2) and ×1.58 hot (P3.5), output
identical.

## Phase 4

### P4.1 — Prefill GEMM: where the time goes, and two fixes (2026-12-02)

Batches of 5 tokens or more run through an SMMLA GEMM (`engine/kernels.c`): 4 weight rows are decoded once into an
int8 panel laid out as SMMLA operands, then multiplied with the batch's tokens 4 (or 8) at a time. Batches of up to 4
tokens (MTP verification) keep the row kernels, so MTP output stays identical to plain decoding. `psl --gemm-check`
compares the GEMM with the row kernels on every weight type: relative error ≤ 1e-6.

Profile of a warm 512-token prefill (`--profile`, 10 threads, cool): 5.51 ms per token, of which activation
quantization 0.19 ms and threads waiting for the slowest one 0.09 ms; the rest is GEMM. Two costs inside it:

- **Integer scale multiplies.** Each 2 × 2 SMMLA result is multiplied by its sub-block scales (`MLA`), which
  competes with SMMLA for the same pipe: 4 MLA per 8 SMMLA with 16-weight sub-blocks. Q5_K scales are per 32 weights
  (the GEMM duplicated them per 16): with one MLA per 32 weights Q5_K went from ~797 to ~878 GMAC/s on 10 threads
  (`--gemm-bench`, ffn_gate and wq, 128 tokens).
- **Panel decoding.** Decoding alone (GEMM with the products skipped, `kernel_set_gemm(2)`) takes 20–26% of the time
  of 4 experts × 32 tokens. Panels are now decoded straight into the SMMLA operand layout (no separate interleave
  pass): IQ2_XS 0.168–0.197 → 0.138–0.153 ms for 4 experts.

8-token tiles (every weight operand feeds 8 SMMLA instead of 4) show ±3% in the microbenchmark and nothing measurable
in a real prefill (A/B in one process, `--ab-tile8`); they stay in, behind `--no-tile8`.

Warm and fault-free, the 512-token prefill now runs at 219 t/s (4.56 ms per token).

### P4.2 — Gate G4, prefill: against the llama.cpp baseline (2026-12-02)

Baseline: stock llama.cpp `llama-bench -p 512 -n 0 -t 10 -dev none` on the same file, cool: 76.0, 81.5, 75.3 t/s
(mean 77.6). `tools/g4_bench.py`: 6 rounds, each llama.cpp pp512 and psl on a 512-token prompt (the first 512 tokens of
`ref/g2gen-seq.txt`), alternating which goes first, 60 s idle before each.

The two engines read different files that do not both fit in RAM, and psl needs up to three passes over the prompt
to page its weights back in (page faults per repetition: 2.2 M, 0.97 M, 0.14 M, 0). Earlier runs that kept those
passes understated psl by up to 30% (`bench/raw/p4-g4-prefill.md`, runs A–C). The final run keeps only warm
repetitions on both sides: llama.cpp 5 repetitions, last 3 kept; psl 5, last 2 kept.

| Round | llama.cpp pp512 (t/s) | psl 512-token prompt (t/s) | psl / llama.cpp |
|---:|---:|---:|---:|
| 1 | 61.4 | 217.8 | ×3.55 |
| 2 | 68.4 | 208.5 | ×3.05 |
| 3 | 66.5 | 201.9 | ×3.04 |
| 4 | 73.1 | 217.2 | ×2.97 |
| 5 | 73.1 | 203.6 | ×2.79 |
| 6 | 71.4 | 221.3 | ×3.10 |
| | **68.9** | **211.7** | **×3.08** |

**Prefill is ×3.08 llama.cpp in the same thermal state, and ×2.73 the cool baseline number (77.6 t/s).** llama.cpp
itself loses ~10% between a cool machine and these rounds; psl, warm, holds 200–220 t/s.

### P4.3 — Attention for long contexts (2026-12-02)

Gemma 4 has 25 sliding-window layers (8 KV heads × 256, window 1024) and 5 global layers (2 KV heads × 512, the whole
context). The one-token attention splits the cache into blocks across threads (flash-decoding) and merges the partial
softmaxes. `psl --att-bench --ctx 32768` times it on filled caches: one layer alone (cache-resident), and one decode
step over all 30 layers (each with its own cache, as in real decoding).

Three fixes:

- **The weighted sum of the values went over a whole block once per 8- or 32-column slice of the output.** Blocks of
  long contexts do not fit in cache, so every slice re-read them from memory. It now goes by chunks of 64 positions.
  One global layer at 32k: 13.1 → 3.8 ms.
- **Cache layout `[position][KV head][dim]` → `[KV head][position][dim]`**, so each task reads contiguous memory
  instead of 512 bytes every 4 KB (a TLB miss per row).
- **Task count a multiple of the thread count** (tasks are dealt round robin): 40 tasks instead of 24 on
  sliding-window layers.

| One decode step, all 30 layers | Before | After |
|---|---:|---:|
| depth 1024: total (sliding-window layers) | 7.96 ms (7.34) | 4.33 ms (3.75) |
| depth 4096: total (global layers) | 9.30 ms (2.38) | 5.62 ms (1.78) |
| depth 32768: total (global layers) | 29.18 ms (21.71) | 17.27 ms (13.31) |

Beyond depth 1024 every token pays the sliding-window layers (~4 ms, 210 MB of f16 cache read per token), and at 32k
the global layers add ~13 ms (640 MB). Against a ~33 ms decode step at empty context, that is short of the gate's
80%: the next step is an 8-bit cache, which halves those bytes.

**Prefill attention by tiles.** In a prompt batch each token used to read its whole visible cache on its own. Now a
task is one KV head and a tile of consecutive tokens (32 query rows: 16 tokens on sliding-window layers, 4 on global
ones), reading each block of 64 cache rows once for all of them with an online softmax. `--att-check` runs both
versions on the same inputs: largest difference 6.1e-5 on outputs up to 22, through the sliding-window ring wrapping
around (3218-token prompt). On that prompt, attention went from 4.07–4.13 to 1.84–2.23 ms per token (A/B in one
process, `--ab-att`).

Checks after these changes: gate G2 sequence (722 positions, `--batch-check`) 98.3% top-1 agreement with llama.cpp FA
(llama.cpp's own FA vs no-FA: 97.8%); MTP output identical to plain decoding over 200 tokens after the 3218-token
prompt.

At that depth MTP is slower than plain decoding (16.3 vs 17.3 t/s, hot): verification runs attention once per
verified token, reading the cache each time. Next: one cache read for all the tokens of a verification batch.

### P4.4 — 8-bit KV cache, and gate G4 at 32k (2026-12-02)

**8-bit KV cache (llama.cpp's q8_0), now the default** (`--kv f16` keeps the f16 cache). Rows are int8 with one f16
scale per 32 values; the query is quantized the same way, so the scores are integer dot products (SDOT on
sliding-window layers, SMMLA on global layers, where 8 query heads share a KV head). The weighted sum of the values
runs in f16 over chunks of 64 positions, added into f32 outputs (llama.cpp's flash attention keeps the whole sum in
f16). The softmax uses a vector exp (Cephes polynomial, relative error ~1e-7).

| One decode step, all 30 layers (`--att-bench`) | f16 cache (P4.3) | 8-bit cache |
|---|---:|---:|
| depth 1024: total (sliding-window layers) | 4.33 ms (3.75) | 2.57 ms (2.18) |
| depth 32768: total (global layers) | 17.27 ms (13.31) | 8.92 ms (6.80) |

SMMLA instead of SDOT on the global layers: 7.98 → 7.52 ms at 32k before the vector exp (`--no-qk-mmla` for A/B).

Checks: gate G2 sequence (722 positions, `--batch-check`) 97.8% top-1 agreement with llama.cpp FA with the 8-bit
cache, 97.5% with f16 — llama.cpp's own FA vs no-FA is 97.8%. MTP output identical to plain decoding on a 34-token
and on a 3218-token prompt (200 tokens each).

**Prefill attention on the 8-bit cache.** Tiles (P4.3) now quantize their query rows and run the scores with SMMLA
on the int8 rows (8 query rows × 4 cache rows per call); the softmax weights go to f16 and the values are summed in
f16 per block of 64 rows. `--att-check`: largest difference from the one-token path 0.02–0.04 on outputs up to 22,
f16 rounding of the two paths' sums. Prefill of an 8k prompt: attention 3.07 → 1.28 ms per token, 106/95 → 116/117
t/s (A/B, two rounds each).

**MTP verification reads the cache once.** A verification batch (2–4 tokens) used to run the attention once per
token. On the global layers (and on sliding-window layers before the window fills) all its tokens now go through one
call: each chunk of cache rows is read once for all of them, while each token's arithmetic stays exactly the one-token
path's (the split-K blocks are multiples of 16 positions, so consecutive tokens share them). Output still identical
to plain decoding. On the 3218-token prompt MTP went from slower than plain decoding (16.3 vs 17.3 t/s, P4.3) to
faster (27.0 vs 22.7 t/s, hot).

**Gate G4 at 32k.** A 31,619-token prompt (`--ctx 32768`), then 128 generated tokens; then the same on a 20-token
prompt, straight after, in the same (hot) thermal state:

| | 32k context | empty context | ratio |
|---|---:|---:|---:|
| TTFT (31,619 tokens) | 339 s (93.2 t/s) | — | — |
| plain decode | 11.63 t/s | 12.60 t/s | **92%** |
| decode with MTP | 12.69 t/s | 22.66 t/s | 56% |

Before the prefill and verification changes above, the same run gave TTFT 448 s (70.5 t/s; prefill attention 7.62
ms per token, now 3.50) and plain decode 12.21 vs 14.00 t/s (87%). In real decoding the attention at 32k costs 14.6
ms per token, more than the 8.9 ms of the isolated benchmark: hot, the bandwidth halves (P3.3).

MTP at depth gains little: verification costs 164 ms per step (112 at empty context), as the sliding-window layers
still read their cache once per verified token.

### P4.5 — Prompt cache (2026-12-02)

`psl --prompt-cache FILE` saves the KV cache after the prompt (`model_state_save`) and, on the next run, reuses it
for a prompt that starts with the same tokens (`model_state_load`): only the rest is prefilled. Gemma 4 has no
recurrent state, so the KV cache is the whole state. The file holds the tokens and, per layer, the cache rows: all
positions on global layers, the last window + 512 on sliding-window layers (a saved state serves prompts that share
all but its last ~512 tokens or more). The last prompt token always runs, for its logits and the MTP head's input.
8-bit cache at 3218 positions: 202 MB, saved in 0.1–1.2 s, loaded in 0.03–0.11 s.

- 3218-token document, then a 33-token question after it: TTFT 23.6 s without the cache, 2.0 s with it.
- Exactness: a 3072-token prefix saved, then the 3105-token prompt continued from the file, against the same prompt
  prefilled in one run with the same batches: generated text bit-identical (64 tokens). From a reused state MTP output
  stays identical to plain decoding.
- A file from another model or cache type is ignored (0 tokens reused).

## Phase 5

### P5.1 — Tokenizer and HTTP server (2026-12-02)

**Tokenizer.** `engine/tokenizer.c` reproduces llama.cpp's Gemma 4 tokenizer: control tokens split out, spaces
escaped to U+2581, pieces cut at newline runs, BPE merges by rank (515k merges), `<0xNN>` byte fallback
(`tools/tok_export.py` exports the vocabulary and merges from the GGUF). Against llama.cpp on 16 texts — chat
template, Italian, code, emoji and scripts, control characters, whitespace runs, inline special tokens, a 3.2k- and a
31.6k-token document — the ids are identical. The 31.6k-token document takes 11 ms.

**Server.** `psl --serve PORT`: `POST /v1/chat/completions` (OpenAI format, streaming as server-sent events),
`GET /v1/models`, `GET /health`, `POST /tokenize`. The prompt follows the GGUF's chat template (system prompt, thinking
on request, tool declarations, tool calls and responses, earlier answers without their thinking). The output is split
into `reasoning_content`, `content` and `tool_calls` (Gemma's call syntax converted to JSON arguments). `temperature:
0` is greedy and exactly the plain decoding; otherwise temperature / top-k / top-p / min-p sampling (defaults 1.0, 64,
0.95, the model card's), with MTP drafts accepted with their probability under the target distribution (speculative
sampling with a deterministic draft, so the output distribution is the target's). The KV cache of the last
conversation stays in memory and the next request reuses the shared prefix.

Checks on the running server (MTP on, 10 threads):

| Request | Result |
|---|---|
| greedy, one question | "La capitale d'Italia è Roma." |
| second turn of a conversation | 31 of 75 prompt tokens reused, prompt 559 ms |
| streaming | 36 events, finish reason and usage in the last chunk |
| thinking on | 395 characters of reasoning, then "391" for 17 × 23 |
| tool call, then the tool's answer | `get_weather {"city":"Milano","unit":"celsius"}`, then "A Milano ci sono 7°C e c'è nebbia." (93 of 142 tokens reused) |
| sampling, seeds 1 and 2 | two different haiku |

Greedy MTP steps carried 2.2–3.7 tokens; with sampling 1.5 (drafts are accepted with their probability, not only when
they are the top token).

A follow-up turn re-runs the previous answer: the template writes earlier model turns without the empty thought
channel that ends the generation prompt, so the shared prefix stops there.

*Fixed 2026-12-03.* It was worse than that: the sliding-window layers keep only 512 positions beyond their window, so
once the previous answer was longer than ~500 tokens the reuse point was out of reach and the **whole conversation**
was prefilled again. With thinking off the server now writes earlier answers after the empty thought channel, as the
model saw them (a departure from the GGUF's template), and the prompt extends the cached tokens. Second turn after a
718-token answer: 750 of 776 prompt tokens reused, prompt 295 ms instead of 4,715 ms. Greedy answers from the reused
cache and from a fresh prefill agree up to rounding (the cache written token by token and the one written by the
batched prefill differ in the last bits; in one of two runs the 44-token answer differed by a token). With thinking
on the history drops the reasoning, as before, so the previous answer is still prefilled again (and past ~500
tokens of reasoning and answer, the whole conversation).

### P5.2 — Final numbers from one script (2026-12-02)

`tools/final_bench.py` runs every gate measurement in one go: tokenizer, G2 agreement, G3 decode, G4 prefill and
G4 long context (`--only` picks steps). Summaries in `bench/raw/final-*.md`.

**Tokenizer.** The 6 documents of `docs/` and the README (13,138 tokens): ids identical to llama.cpp's.

**G2, correctness.** The 722-position generated sequence of P2.1, top-1 agreement with llama.cpp FA:

| Comparison | All positions | Margin > 0.5 | Margin > 1 | Margin > 2 |
|---|---:|---:|---:|---:|
| llama.cpp no-FA (noise floor) | 97.8% (706) | 99.0% (688/695) | 99.4% | 99.8% |
| **psl** (8-bit KV cache) | **97.5%** (704) | **98.9%** (687/695) | **99.3%** | **99.5%** |

Two positions fewer than the noise floor overall and one fewer above margin 0.5, where psl is now just under the 99%
of the criterion proposed in P2.1 (llama.cpp's own no-FA run: 98.99%). llama.cpp's reference depends on its thread
count: a first run of the script let `llama-dump` use its default thread count, and on that reference psl scored
96.7% while its own output had not changed. The script now uses 8 threads, as P2.1.

**G3, decode, cool.** `tools/g3_bench.py --cool 90`: each engine starts after 90 s idle, and the order alternates
from round to round. The first run of the script did neither: llama.cpp's short `llama-bench` ran on a cool machine
and psl's longer run, straight after, on a hot one, which gave ×0.80 plain and ×1.14 MTP. The build of P4.2
(`c6945e8`) gave the same speeds as the current one in that setting, so that was the thermal state, not a regression.

| Round | Prompt | llama.cpp tg128 | psl plain | psl MTP | MTP / llama.cpp |
|---:|---|---:|---:|---:|---:|
| 1 | Spiegami in modo semplice come funziona la fotosintesi. | 23.3 | 33.1 | 40.9 | ×1.75 |
| 2 | Scrivi una breve email al mio capo… | 23.0 | 33.3 | 41.0 | ×1.78 |
| 3 | Write a Python function that reads a CSV file… | 23.5 | 33.4 | 50.5 | ×2.15 |
| 4 | Quali sono le differenze principali tra TCP e UDP?… | 23.7 | 33.3 | 41.6 | ×1.75 |
| | **mean** | | **×1.42** | | **×1.86** |

MTP output identical to plain decoding in every round. With P3.5 (hot, ×1.58 with MTP, ×1.01 plain), psl with MTP is
above 1.5× llama.cpp in both thermal states; plain decode leads by 42% cool and ties hot.

**G4, prefill.** Same method as P4.2, 4 rounds: llama.cpp pp512 74.6–75.0 t/s, psl 226–239 t/s (mean 231); **×3.09** (×3.04–3.20).

**G4, long context.** A 31,442-token prompt made of the repo's own documents and engine source: **TTFT 320 s**
(98.2 t/s; 318 s in the first run). Its KV state is then saved (`--prompt-cache`), and decode at 32k (state reloaded)
alternates with decode after a 20-token prompt, 60 s idle before each, 128 tokens, warm second repetition:

| Round | Decode at 32k (t/s) | Empty context (t/s) | Ratio |
|---:|---:|---:|---:|
| 1 | 25.8 | 29.1 | 89% |
| 2 | 25.4 | 32.0 | 79% |
| 3 | 25.9 | 33.8 | 77% |
| | **25.7** | **31.7** | **81%** |

Cool, decode at 32k is 81% of empty context; hot it was 92% (P4.4). Cool, the weights stream at full bandwidth, so the
~9 ms of attention at 32k (P4.4) weigh more against a ~31 ms step. The first run of the script measured the two
decodes once each, back to back after the prefill, and got 69% (10.7 vs 15.5 t/s): the empty-context run landed in a
faster moment of the oscillating hot regime (P3.3). Alternating rounds remove that.

### P5.3 — Server: thinking-on conversations and long system prompts (2026-12-03)

For an agent (OpenCode, `extras/opencode/`): ~7k tokens of system prompt and tool declarations, thinking on, many
short steps.

- `chat_template_kwargs.keep_reasoning`: earlier model turns keep the reasoning the client sends back, written as
  generated (the template adds a newline before `<channel|>` that the model does not write). Thinking on, second turn
  after a 1,255-token answer: without it 0 of 403 tokens reused (the reuse point fell outside the sliding-window
  cache, so everything was prefilled again); with it 1,283 of 1,304, prefill 441 ms instead of 3.3 s.
- `--prefix-cache DIR`: a first turn of 2,048 tokens or more is saved as the KV state at its end (one file per
  distinct first turn, 231 MB for 6,890 tokens, saved in 1.0 s) and loaded by later requests that start with it. A
  new OpenCode session sends a short title request first, which replaces the in-memory cache; its first step then
  reused 0 tokens (59 s of prefill) and now loads the 6,890-token prefix in 233 ms (prompt 0.7 s). Session of two
  tool steps: 87 s → 29 s.
- In a session every step reuses all but what the previous step added: 7–10k-token prompts prefilled in 0.3–3 s,
  13–20 tokens/s of generation at that depth.

## Gate G5 — verdict (2026-12-07)

**Signed off: working.** The server has been in daily use as the backend of the OpenCode coding agent since
2026-12-03 (OpenCode 1.19 and 2.4, real projects), with the IQ2_K GPTQ model of P6.5 since 2026-12-05. That is four
days rather than the planned week; the sign-off is the user's call on that use. No crash in that time. The use
found three server bugs, each fixed and documented: reasoning dropped from earlier turns (P5.3, `keep_reasoning`),
OpenCode 2's `reasoning_effort` overriding an explicit `enable_thinking`, and reasoning after a tool response
returned as answer text, which broke the cache reuse and could loop (`extras/opencode/README.md`). The final numbers
come from one script, `tools/final_bench.py` (P5.2).

## Phase 6

### P6.1 — IQ2_KS expert gate/up (2026-12-02)

The expert gate/up tensors are IQ2_XS in 29 of 30 layers of UD-Q2_K_XL, and that kernel is compute bound (P2, 40–53
GB/s): each 8 weights need two gathered loads from a 512-entry grid and a sign table. ik_llama.cpp's IQ2_KS
(2.19 bpw: a 4-value table per 32 weights, chosen from two, and a 5-bit scale per 32) decodes with one `TBL` per 16
weights. The test file keeps everything of UD-Q2_K_XL and replaces only those 29 tensors:

1. `gemma-4-26B-A4B-it-Q8_0.gguf` quantized with ik_llama.cpp's `llama-quantize` (commit `e7742f5`, built for
   Windows on ARM), `--custom-q "ffn_gate_up_exps=iq2_ks"`, with unsloth's importance matrix
   (`imatrix_unsloth.gguf_file`, converted by `tools/imatrix_to_dat.py`); 28 minutes on the Surface.
2. `tools/gguf_swap_experts.py` copies the 29 tensors into UD-Q2_K_XL byte for byte (the IQ3_XXS layer stays):
   **10.33 GB** instead of 10.55 (sha256 `8af3f8d6…`), converted to .psw as usual.

**Correctness.** The engine's IQ2_KS dequantization equals ik_llama.cpp's `to_float` exactly (rows from ik's
quantizer and random rows); the NEON row kernel equals ik's `vec_dot_iq2_ks_q8_k` on ik's Q8_K activations up to float
order (1e-4 on outputs of ~1e3); the 2–4-token kernels give the same bits as the one-token kernel; the GEMM matches the
row kernels to 1e-7 (`--gemm-check`). Greedy output with MTP is identical to plain decoding.

**Quality, KL divergence against Q8_0** (ik's `llama-perplexity`, 512-token chunks; raw: `bench/raw/p6-iq2ks-kl.md`). On a
chat-formatted corpus — UD-Q3_K_XL's answers to 24 varied prompts, written in Gemma 4's chat markup, special tokens
parsed (a local one-line change to `llama-perplexity`), 21 chunks, Q8_0 PPL 4.38:

| Expert gate/up | PPL / Q8_0 | Mean KLD | 99th pct KLD | Same top token |
|---|---:|---:|---:|---:|
| IQ2_XS (UD-Q2_K_XL) | 1.046 ± 0.023 | 0.467 ± 0.023 | 7.99 | 86.3 ± 0.5% |
| IQ2_KS | 1.087 ± 0.027 | 0.573 ± 0.027 | 9.84 | 84.7 ± 0.5% |

On raw text (llama.cpp documentation and Python source, 20 chunks), where the instruct model is far from its training
distribution (Q8_0 PPL 65; mainline llama.cpp gives the same PPL for UD-Q2_K_XL as ik_llama.cpp, so it is the text,
not the engine): mean KLD 1.73 vs 1.93, same top token 72.9% vs 70.8%. Both corpora agree: **IQ2_KS moves the model
about 20% further from Q8_0 than IQ2_XS** and changes the top token on 1.5–2 points more positions.

**Speed.** Kernels (`--bench`, 10 threads; raw: `bench/raw/p6-psl-kernel-bench-{xs,ks}.txt`):

| | IQ2_XS | IQ2_KS |
|---|---:|---:|
| expert gate/up, 4 layers, 1 token | 11.0 ms (53 GB/s) | 7.8 ms (71 GB/s) |
| same, 4 tokens (MTP verification) | 20.7 ms | 15.1 ms |
| decode gate/up step, 30 layers, experts only | 5.7 ms | 4.3 ms |
| decode gate/up step, dense + experts | 8.2 ms | 6.7 ms |

End to end, `tools/ab_models.py --rounds 6 --cool 60 --prefill` (each file after 60 s idle, order alternating, the
G3 prompts, 256 tokens; raw: `bench/raw/p6-iq2ks-ab.md`):

| | IQ2_XS | IQ2_KS | Ratio |
|---|---:|---:|---:|
| plain decode (t/s) | 32.9 | 35.1 | **×1.066** (×1.058–1.078) |
| MTP decode (t/s) | 42.3 | 47.4 | ×1.13 mean, ×1.07 median |
| 512-token prefill (t/s) | 230 | 247 | ×1.08 (×0.95–1.19) |

The plain-decode gain is steady across rounds. The MTP ratio is less clean: the two files generate different text, so
their acceptance rates differ (one round of IQ2_XS accepted few drafts, ×1.44); the median is the fair figure.

**Task evals** (Kaggle, 502 items as P1.5, ik_llama.cpp CUDA server, both files on the same build; jobs
`jobs/p6-iq2ks-*` and `jobs/p6-iq2xs-ik-*`): running. The Kaggle job downloads UD-Q2_K_XL from the hub and rebuilds the
mix from a private dataset holding only the 29 tensors (`--donor-only`, 4.05 GB); the rebuilt file has the local
sha256. A first run failed to start the server: ik_llama.cpp keeps a full-length KV cache for every Gemma 4 layer
(no smaller cache for the sliding-window layers) and puts all of it on the first GPU, 28.6 GB for 8 slots of 32k. The
jobs now run 4 slots with an 8-bit KV cache (`-ctk q8_0 -ctv q8_0`) and more of the weights on the second GPU, for both
files.

### P6.2 — IQ2_K expert gate/up (2026-12-03)

IQ2_K is IQ2_KS's larger sibling: the same 2-bit layout and tables, but an fp16 scale per block of 256 and a 4-bit
scale and a table choice per 16 weights (2.375 bpw, 76 bytes per 256 against IQ2_XS's 74). Same procedure as P6.1
(`--custom-q "ffn_gate_up_exps=iq2_k"`, 11 minutes): **10.66 GB**, sha256 `7d6c2d04…`. Its dequantization equals
ik_llama.cpp's exactly and its kernels match ik's `vec_dot` (9e-5) and each other as for IQ2_KS.

| Expert gate/up | File | KLD vs Q8_0 (chat) | Same top | Gate/up kernel, 4 layers, 1 / 4 tokens | Plain decode | MTP (median) |
|---|---:|---:|---:|---:|---:|---:|
| (UD-Q3_K_XL, reference) | 12.89 GB | 0.283 | 89.7% | | | |
| IQ2_XS | 10.55 GB | 0.467 | 86.3% | 11.0 / 20.7 ms | 1 | 1 |
| IQ2_K | 10.66 GB | **0.457** | 85.9% | 9.4 / 20.4 ms | ×1.041 | ×1.03 |
| IQ2_KS | 10.33 GB | 0.573 | 84.7% | 7.8 / 15.1 ms | **×1.066** | ×1.07 |

Decode ratios from `tools/ab_models.py --rounds 6 --cool 60` (raw: `bench/raw/p6-iq2k-ab.md`; plain ×1.030–1.059).
IQ2_K keeps IQ2_XS's fidelity to Q8_0 (KLD within the error) and decodes 4% faster; IQ2_KS is 6.6% faster and
measurably further from Q8_0. IQ2_K gains less because its per-16 scales need twice the reductions of IQ2_KS's
per-32 ones: with 4 tokens (MTP verification) the kernel is no faster than IQ2_XS. Its PPL ratio on the chat corpus
(1.109 ± 0.025) is higher than IQ2_XS's (1.046) while its KLD is lower; on 21 chunks the PPL ratio is the noisier of
the two measures.

For scale: UD-Q3_K_XL → UD-Q2_K_XL adds 0.184 to the KLD, a step P1.5 could not tell apart on the task evals (−1.4
points, p = 0.17); IQ2_XS → IQ2_KS adds 0.106, about 60% of that step, on top of it.

### P6.3 — Task evals: exact Q6_K rewrite for stock llama.cpp (2026-12-03, results 2026-12-06)

The P1.5 task evals (MMLU-Pro 140, IFEval 150, HumanEval 82 on Kaggle's 2×T4) need an engine that has the IQ2 types.
ik_llama.cpp has them but is impractical there: it keeps a full-length KV cache for every Gemma 4 layer, so even with
a q8_0 KV cache and `-ts 1,2` only 2 slots of 32k fit, and one MMLU-Pro item takes ~200 s (run `psl-p6-iq2ks-a2`: 20
of 140 items in 66 minutes before it failed).

Instead, `tools/iq2_to_q6k.py` rewrites the IQ2_KS / IQ2_K tensors as Q6_K, **exactly**. Both types store a weight as
d · s · v (d an fp16 scale per row or per 256, s an integer scale per 32 in −16..15 or per 16 in −8..7, v one of 8
values in −31..22); Q6_K stores d per 256, an int8 scale per 16 and a 6-bit value in −32..31, which holds the same
numbers. Checked on 1,500 random rows of every rewritten tensor: ik_llama.cpp's dequantization of the IQ2 rows and
gguf-py's Q6_K dequantization of the rewritten rows differ by **0.0**. The files grow to 18.4 GB (the GPUs only see
it as more VRAM), and stock llama.cpp runs them at P1.5's settings (8 slots × 32k). On the same local text stock
llama.cpp gives PPL 47.15 for the KS rewrite against ik's 49.34 for the IQ2_KS file: the weights are the same, the
difference is the two engines' attention and graph code, so the evals are compared against P1.5's UD-Q2_K_XL run on
the same stock build.

Jobs: `jobs/p6-iq2ks-q6k-{a,b}.json` (acct1) and `jobs/p6-iq2k-q6k-{a,b}.json` (acct3). The Kaggle script builds the
mix from the base model and the experts-only donor dataset, checks its sha256, rewrites it and checks the rewrite's
sha256 (`8af3f8d6…` → `bec5c0ab…` for IQ2_KS, `7d6c2d04…` → `993b9f76…` for IQ2_K). They ran on 2026-12-05, together
with the GPTQ file of P6.5 (`jobs/p6-iq2k-gptq-q6k-{a,b}.json`); all sha256 checks passed.

| Expert gate/up | MMLU-Pro (140) | MATH-500 (100) | AIME 25 (30) | IFEval (150) | HumanEval (82) | Pooled |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q3_K_XL (P1.3, all experts 3-bit) | 0.857 | 0.980 | 0.833 | 0.960 | 1.000 | 0.934 |
| IQ2_XS, UD-Q2_K_XL (P1.5) | 0.829 | 0.970 | 0.833 | 0.947 | 1.000 | 0.920 |
| IQ2_KS (P6.1) | 0.814 | 0.970 | 0.733 | 0.940 | 0.988 | 0.906 |
| IQ2_K, plain (P6.2) | 0.821 | 0.980 | 0.767 | 0.953 | 1.000 | 0.918 |
| **IQ2_K, GPTQ (P6.5)** | **0.857** | 0.980 | 0.800 | 0.947 | 1.000 | **0.928** |

Paired on the same 502 items (items only one of the two gets right, exact sign test):

| Variant | Against | Only the reference right | Only the variant right | p |
|---|---|---:|---:|---:|
| IQ2_KS | UD-Q2_K_XL | 15 | 8 | 0.21 |
| IQ2_K, plain | UD-Q2_K_XL | 10 | 9 | 1.00 |
| IQ2_K, GPTQ | UD-Q2_K_XL | 9 | 13 | 0.52 |
| IQ2_K, GPTQ | IQ2_K, plain | 10 | 15 | 0.42 |
| IQ2_KS | UD-Q3_K_XL | 19 | 5 | 0.007 |
| IQ2_K, plain | UD-Q3_K_XL | 12 | 4 | 0.08 |
| IQ2_K, GPTQ | UD-Q3_K_XL | 11 | 8 | 0.65 |

Findings:
- No 2-bit variant differs significantly from UD-Q2_K_XL on this set; the order follows the KL divergence of P6.1,
  P6.2 and P6.5 (IQ2_KS worst, GPTQ best).
- **IQ2_KS is ruled out.** It is the only variant significantly below UD-Q3_K_XL (p = 0.007), and it thinks longer:
  median 3,350 tokens on MATH-500 against 2,560–2,860 for the others, 12 answers cut at the budget against 4–7.
- **IQ2_K GPTQ is the closest to UD-Q3_K_XL** (−0.6 points pooled, p = 0.65; MMLU-Pro equal at 0.857), a 2.2 GB
  smaller file. Its gain over UD-Q2_K_XL (+0.8 points, 13 against 9 items) is in the direction the KL divergence
  predicts but within the noise of 502 items.
- AIME 25 (30 items) moves by one or two items between runs of the same file at this budget; its spread here is not
  evidence on its own.

**Decision: IQ2_K GPTQ (P6.5) is the final mix.** It is at least as good as UD-Q2_K_XL on every measure taken (KL
divergence significantly better, task evals not worse), 0.1 GB larger, and faster on the Surface (P6.2's kernels).

### P6.4 — Offline linear algebra on the 2-bit experts: Hadamard rotations and GPTQ (2026-12-04)

The only 2-bit tensors of UD-Q2_K_XL are the expert gate/up matrices (W: 1408 × 2816 per expert, input
x = the `ffn_norm_2` output of the routed tokens). Two offline ideas, both with zero runtime cost if they work, were
measured on the **relative output error** ‖(Q − W) x‖² / ‖W x‖² of single experts, quantized from the Q8_0 file with
ik_llama.cpp's own quantizers (`tools/quant_study/`), on tokens not used to calibrate.

Activations: `psl --dump` with `PSL_DUMP_ONLY=ffn_norm_2-3,ffn_moe_probs-3,...` (the filter now takes a name or a
name-layer), layers 3, 10, 17, 24: 4,096 tokens of the chat corpus of P6.1 and 32,768 tokens of code and docs (this
repo's and ik_llama.cpp's C, Python and Markdown, the OpenCode prompts; 8 chunks of 4,096, run at idle priority).

**Hadamard rotations: no.** W x = (W R)(Rᵀ x) for any orthogonal R, so W R could be quantized instead of W with the
rotation applied to x at runtime (Gemma's post-norms keep it from being folded into the previous layer). R: a 2816 =
64 × 44 Hadamard matrix (Sylvester ⊗ Paley, q = 43) or block-diagonal 256-point Hadamards, both with random signs. 16
experts (the 4 most used of each layer), calibration and test halves of the chat corpus
(raw: `bench/raw/p6-rotation-study.md`):

| Gate/up type | No rotation | Block 256 | Full 64 × 44 |
|---|---:|---:|---:|
| IQ2_XS | 0.0454 | ×1.048 | ×1.051 |
| IQ2_KS | 0.0514 | ×1.014 | ×1.014 |
| IQ2_K | 0.0411 | ×1.022 | ×1.022 |

Rotations help when weights have outliers; these do not (excess kurtosis 0.02–0.6, max/rms 3.7–4.5, against the
Gaussian's 0 and ~3.7 at this row length). What rotation does flatten is the input: E[x_j²] has max/mean 7–27 per layer
and 1% of the channels carry 4–8% of the energy. The importance matrix uses exactly that unevenness to spend precision
on the channels that matter; after the rotation every channel weighs the same and the information is gone.

**GPTQ (block LDLQ): yes.** With H = E[x xᵀ], the output error is tr(D H Dᵀ), D = Q − W. The columns are quantized in
blocks of 256 (IQ2_XS and IQ2_K superblocks are independent, so a block quantizes exactly as inside a full row), and
each block's error E₁ is pushed onto the columns not quantized yet with the least-squares optimum
W_rest −= E₁ · U₁₁⁻¹ U₁₂, where H⁻¹ = UᵀU (upper Cholesky factor). The importance passed to the quantizer for a block
is diag((U₁₁ᵀU₁₁)⁻¹), the diagonal of the Schur complement of H on that block: the error that compensation cannot
remove. The file format and the kernels do not change.

The catch is estimating H (2816 × 2816) for each expert. With the 2,048 chat tokens of the first half, H has rank
2,048: GPTQ cut the calibration error 4× (0.0287 → 0.0074) and doubled the test error (0.0314 → 0.0595), pushing the
error into directions the calibration never saw. With 26,624 calibration tokens (chat half + 6 code chunks) and
tests on the other chat half and on 2 held-out code chunks, 8 experts (2 per layer, the most used in both tests; raw:
`bench/raw/p6-gptq-study.md`):

| H of the expert | IQ2_XS chat | IQ2_XS code | IQ2_K chat | IQ2_K code |
|---|---:|---:|---:|---:|
| none (plain, importance matrix) | 0.0426 | 0.0471 | 0.0385 | 0.0426 |
| routed tokens' covariance, damping 0.3 | ×0.942 | ×0.854 | ×0.931 | ×0.847 |
| shrunk toward the layer's: (n H_e + d H_L)/(n + d), damping 0.1 | ×0.944 | ×0.809 | ×0.939 | ×0.805 |
| **layer correlation, expert diagonal: D_e C_L D_e, damping 0.3** | **×0.934** | **×0.813** | **×0.928** | **×0.802** |

- The gain follows the calibration: −19% on held-out code (most of the calibration is code), −7% on chat (2,048
  calibration tokens). With damping, no expert got worse.
- The last estimate needs only one correlation matrix per layer (30 × 2816², ~1 GB in float32) plus each expert's
  E[x_j²], which is what an importance matrix already stores. A full-model pass therefore needs one covariance
  accumulation over a large calibration set, not 3,840 per-expert matrices (121 GB).
- The gains add up with the format: IQ2_K with GPTQ is 16% (chat) and 27% (code) below today's IQ2_XS.

Not done yet: a calibration set that matches the real use (chat, Italian and English, agent sessions with tool calls,
code), on the order of 10⁵–10⁶ tokens; quantizing all 29 layers this way; and the measure that counts, KL divergence
against Q8_0 and the task evals.

### P6.5 — GPTQ on the whole model: IQ2_K gate/up with error compensation (2026-12-05)

P6.4's method applied to all 29 IQ2 gate/up tensors (`tools/quant_study/`), offline, from the Q8_0 file.

**Calibration**, 459,578 tokens, disjoint from both KL corpora:
- 242k tokens of chat: the model's own answers (UD-Q2_K_XL, thinking on, up to 2,048 tokens) to 138 prompts, about
  half of them in Italian (`calib_prompts.txt`). The prompts cover coding, agent tasks, reasoning, writing and general
  knowledge. 16 prompts close to the 24 of the KL chat corpus were removed.
- 217k tokens of code and docs: up to 1,024 tokens from each of 213 files (this repo, ik_llama.cpp's C/C++ sources, the
  Python standard library). No Markdown or Python from llama.cpp or ik_llama.cpp, the source of the raw KL corpus.
- Generated with `calib_gen.py` through a psl server at idle priority (MTP on, ~20 t/s, 2 hours).

**Statistics.** `psl --stats` (new) writes each layer's expert input (`ffn_norm_2`) and expert choices from the batched
prefill. `calib_stats.py` sums H_L = Σ x xᵀ per layer and Σ x_j² and the token count per expert. That is 1 GB for the
whole model, 85 minutes at idle priority. The median expert saw 16k tokens; 170 of 3,840 saw fewer than 500, and
their diagonal is shrunk toward the layer's (64 pseudo-tokens). The batched path's activations drift from the
one-token path's with depth (0.2% at layer 0, ~13% at layer 10, top-k routing amplifying the 2-bit differences), but
the covariances agree within sampling noise (8%).

**Quantization.** `gptq_quant.py` uses H_e = D_e (C_L + λI) D_e with λ = 0.3. The damping is relative to each
channel, so one Cholesky factorization per layer serves all 128 experts: (C + λI)⁻¹ = VᵀV gives U_e = V D_e⁻¹. The
block update E₁U₁₁⁻¹U₁₂ becomes (E₁D₁)(V₁₁⁻¹V₁₂)D₂⁻¹, with the middle matrix computed once per layer. The
quantizers are ik_llama.cpp's, called in process (`qlib.c`). A block of 256 columns quantizes to exactly the bytes it
has inside a full row (checked for IQ2_XS and IQ2_K), so the files keep the standard formats. The run takes 12 minutes
per type with 8 threads. On layer 10, against UD-Q2_K_XL's own bytes over all 128 experts, the output error drops by
6.6% on chat and 23% on code.

**KL divergence against Q8_0** (P6.1's setup and corpora: chat 21 chunks, raw text 20 chunks). Differences are
paired per chunk:

| Expert gate/up | Chat KLD | Same top | Raw-text KLD | Same top |
|---|---:|---:|---:|---:|
| IQ2_XS, UD-Q2_K_XL (unsloth) | 0.467 | 86.3% | 1.727 | 72.9% |
| IQ2_K, plain (P6.2) | 0.457 | 85.9% | 1.788 | 72.2% |
| **IQ2_K, GPTQ** | **0.403** | **87.0%** | **1.537** | 72.3% |

- IQ2_K GPTQ against plain IQ2_K: −0.054 on chat (better in 18 of 21 chunks, t = −3.4) and −0.25 on raw text (−14%,
  17 of 20, t = −4.2).
- Against UD-Q2_K_XL: −0.064 on chat (−14%, t = −3.8) and −0.19 on raw text (−11%, t = −2.9).
- Size: 10.66 GB; sha256 `6635cf7b…`.
- It decodes with P6.2's IQ2_K kernels, 4% faster than IQ2_XS.
- On the chat corpus that is a third of the distance from UD-Q2_K_XL to UD-Q3_K_XL (0.283), for 0.1 GB.
- The chat PPL ratio (1.13) is the noisy measure P6.2 described.

IQ2_XS, all from the Q8_0 file (chat corpus):

| | Diagonal from this calibration | Diagonal from unsloth's imatrix |
|---|---:|---:|
| plain | 0.498 | 0.501 |
| GPTQ | 0.472 | 0.465 |

GPTQ gains 6–7% here too (t = −1.1 and −1.6, not significant on 21 chunks). It does not beat unsloth's own IQ2_XS file
(0.467), which starts better than any plain IQ2_XS made here: unsloth likely quantized from BF16 rather than Q8_0. For
IQ2_K, the diagonal from this calibration beats unsloth's (0.403 against 0.432, t = −2.0). Its tokens are per expert
and include chat with reasoning.

**Speed on the Surface**, measured with `tools/ab_models.py --rounds 6 --cool 60 --prefill` against UD-Q2_K_XL. Each
run is under the PureSurface Bench power plan, on AC (raw: `bench/raw/p6-iq2k-gptq-ab.md`):

| | Mean | Median |
|---|---:|---:|
| Plain decode | ×1.028 | ×1.030 |
| MTP decode | ×1.083 | ×1.09 |
| 512-token prefill | ×1.032 | ×1.008 |

These are P6.2's IQ2_K ratios (plain ×1.041), as expected: the kernels are the same. GPTQ costs nothing at run time.
Since 2026-12-05 it is the model `extras/opencode` starts.

Task evals (`jobs/p6-iq2k-gptq-q6k-{a,b}.json`, the P6.3 route: an exact Q6_K rewrite, sha256 `61e722af…`, rebuilt
from a donor dataset with the 29 tensors): pooled 0.928 on the 502 items, against 0.920 for UD-Q2_K_XL and 0.934 for
UD-Q3_K_XL, neither difference significant. The table and the paired tests are in P6.3.

### P6.6 — Final numbers on the final model (2026-12-07)

`tools/final_bench.py --model models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ --ref <its Q6_K rewrite>`, under the
PureSurface Bench plan, on AC (raw: `bench/raw/final-gptq-20261207.md`, `final-gptq-20261207-g3.md`). psl runs the
IQ2_K GPTQ model; llama.cpp's decode and prefill baseline stays UD-Q2_K_XL, the best file stock llama.cpp can run.
For G2, llama.cpp scores the exact Q6_K rewrite of the GPTQ file (sha256 `61e722af…`, the file of the task evals),
so both engines see the same weights.

| Gate | Measure | UD-Q2_K_XL (P5.2) | IQ2_K GPTQ |
|---|---|---:|---:|
| — | tokenizer, ids identical to llama.cpp's | 7/7 documents | 8/8 documents (18,486 tokens) |
| G2 | top-1 agreement with llama.cpp FA, all / margin > 0.5 | 97.5% / 98.9% | **97.1% / 99.0%** |
| G2 | llama.cpp's own no-FA agreement (noise floor) | 97.8% / 99.0% | 96.8% / 98.9% |
| G3 | plain decode / llama.cpp tg128 | ×1.42 | **×1.43** |
| G3 | MTP decode / llama.cpp tg128 | ×1.86 | ×1.39 (hot, see below) |
| G4 | prefill, 512 tokens / llama.cpp pp512 | ×3.09 | **×3.58** (psl 241–252 t/s) |
| G4 | TTFT, ~31.5k-token prompt | 320 s | **261 s** (120.6 t/s) |
| G4 | decode at 32k / empty context | 81% | 76% (26.0 / 34.0 t/s) |

- **G2**: psl agrees with llama.cpp more than llama.cpp agrees with itself across its two attention paths, on all
  positions and above every margin; at margin > 2 psl matches 586 of 586.
- **G3**: plain decode is P5.2's ratio (31–36 t/s against llama.cpp's 19–27). MTP decode came out at ×1.39, below
  P5.2's ×1.86, and the cause is the thermal state, not the model: the machine was charging after an hour and a
  half of benchmarks, and within one `--ab` process the MTP verification step slowed from 39 to 66 ms. The script
  takes the last, hottest repetition. A direct A/B straight after, from a cool start (60 s idle, same prompt), gave
  42.1 t/s with MTP for the GPTQ model against 38.8 for UD-Q2_K_XL (×1.08, as P6.5), with 66% of the drafts
  accepted for both.
- **G4**: llama.cpp's pp512 was 68–69 t/s here against 75 in P5.2 (warmer machine), which makes part of the ×3.58;
  P6.5's paired A/B put the GPTQ model's 512-token prefill at ×1.03 UD-Q2_K_XL's. The TTFT is psl alone: 261 s
  against 320 s, a larger gain than that A/B, not investigated further.
