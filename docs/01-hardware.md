# 01 — The machine (surveyed 2026-11-30)

| Component | Value | Source |
|---|---|---|
| System | Microsoft Surface Pro 11th Edition, Windows 11 Home ARM64 (26200) | WMI |
| CPU | Snapdragon X Plus **X1P-64-100**, 10 Oryon cores, 3.4 GHz | WMI |
| CPU ISA | NEON, FP16, **dotprod (SDOT)**, **i8mm (SMMLA)**, BF16. **No SVE/SVE2/SME** | `IsProcessorFeaturePresent` + `ID_AA64ISAR1` |
| GPU | Adreno **X1-85** (1536 FP32 ALUs, FP16 at double rate) | WMI, Chips and Cheese |
| GPU drivers | native Qualcomm Vulkan 1.3.295 + OpenCL (`OpenCL_adreno.dll` registered) | vulkaninfo, registry |
| NPU | Hexagon (45 INT8 TOPS claimed) | PnP |
| RAM | 16 GB LPDDR5x-**8448**, 128-bit bus → **135 GB/s theoretical** | WMI |
| Disk | Crucial P310 2 TB NVMe (PCIe 4) | Get-PhysicalDisk |
| Toolchain present | native MSVC ARM64 (VS 18), CMake, Python 3.12 ARM64, uv, git, Ollama (`gemma4:12b`) | — |
| Toolchain missing | clang/clang-cl ARM64 and Ninja. The MSYS2 gcc is **x64 under emulation**: do not use it. | — |

## Hard constraints found

1. **The GPU heap is 7.8 GB.** Windows gives the GPU half of system RAM as shared memory. If a model has to live
   entirely on the GPU, weights + KV + buffers must stay under ~7.5 GB.
2. **Vulkan limits: `maxStorageBufferRange` = 128 MB and `maxMemoryAllocationSize` = 1 GB.** Weights must be split
   into chunks. That is normal, but the on-disk format has to plan for it.
3. **Free RAM today is ~6.9 GB out of 16** with apps open. The realistic budget for the LLM is **≤ 8–9 GB in total**,
   with the browser and other heavy apps closed. This constraint decides the model.
4. **Decode is bandwidth-bound.** Every generated token re-reads all active weights:
   `tokens/s ≈ effective_bandwidth / bytes_read_per_token`.

## Bandwidth: known vs. still to measure

| Path | Known effective bandwidth | How it was derived |
|---|---|---|
| CPU (llama.cpp, 12-core X Elite) | **~95 GB/s** (~70% of peak) | Llama 7B Q4_0, 3.82 GB × 24.8 t/s (llama.cpp discussion #8336) |
| GPU OpenCL (llama.cpp, X Elite) | **~69 GB/s** | Llama-2 7B, 18 t/s (Qualcomm IWOCL 2025 slides) |
| GPU Vulkan | historically worse than the CPU | same discussion |
| SLC cache | 6 MB, ~211 GB/s | Chips and Cheese |

Our chip is a 10-core X **Plus** on the same memory bus. Estimate: 80–95 GB/s on the CPU, **to be confirmed in
Phase 0** (see `bench/RESULTS.md`).

**Key conclusion: on this machine the CPU beats the GPU for decode.** The GPU is for *prefill*, which is
compute-bound rather than bandwidth-bound, and the Adreno has more FLOPS.

## Compute peaks (estimates, to verify)

- CPU, i8mm: 10 cores × 4 NEON pipes × SMMLA (32 MACs/instr.) × 3.4 GHz ≈ **8 INT8 TOPS theoretical**.
  llama.cpp reaches ~180–200 t/s of prefill on a 7–8B model, about 30% of peak, so there is headroom.
- GPU: ~3.8 TFLOPS FP32 / ~7.6 TFLOPS FP16, with accelerated 4×8 INT8 dot products
  (`integerDotProduct4x8BitPacked*`). No cooperative matrix, neither in Vulkan nor in OpenCL on this driver.
- NPU: 45 TOPS claimed. On Windows it needs signed libraries and caps each session at ~3.5 GB of mapped memory.
  **Off the critical path** (see 03-kernels.md).
