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

**Gate G0, bandwidth part: PASSED** (≥ 80 GB/s required).
