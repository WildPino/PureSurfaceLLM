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
- Not run yet: long-context depth (16k/32k), PTQ1_0 on the PrismML fork, and the NEON ternary GEMV microbenchmark.
