# 01 — La macchina (misurata il 2026-11-30)

| Componente | Valore | Fonte |
|---|---|---|
| Sistema | Microsoft Surface Pro 11th Edition, Windows 11 Home ARM64 (26200) | WMI |
| CPU | Snapdragon X Plus **X1P-64-100**, 10 core Oryon, 3.4 GHz | WMI |
| ISA CPU | NEON, FP16, **dotprod (SDOT)**, **i8mm (SMMLA)**, BF16 — **niente SVE/SVE2/SME** | `IsProcessorFeaturePresent` + `ID_AA64ISAR1` |
| GPU | Adreno **X1-85** (1536 ALU FP32, FP16 a rate doppio) | WMI, Chips and Cheese |
| Driver GPU | Vulkan 1.3.295 nativo Qualcomm + OpenCL (`OpenCL_adreno.dll` registrato) | vulkaninfo, registro |
| NPU | Hexagon (45 TOPS INT8 dichiarati) | PnP |
| RAM | 16 GB LPDDR5x-**8448**, bus 128 bit → **135 GB/s teorici** | WMI |
| Disco | Crucial P310 2 TB NVMe (PCIe 4) | Get-PhysicalDisk |
| Toolchain presente | MSVC ARM64 nativo (VS 18), CMake, Python 3.12 ARM64, uv, git, Ollama (`gemma4:12b`) | — |
| Toolchain mancante | clang/clang-cl ARM64, Ninja (il gcc di MSYS2 è **x64 emulato**: non usarlo) | — |

## Vincoli concreti scoperti

1. **Heap GPU = 7,8 GB** (Windows dà alla GPU metà della RAM come memoria condivisa).
   Se un modello deve stare tutto sulla GPU, pesi + KV + buffer devono stare sotto ~7,5 GB.
2. **Vulkan: `maxStorageBufferRange` = 128 MB, `maxMemoryAllocationSize` = 1 GB.** I pesi vanno
   divisi in blocchi (cosa normale, ma va prevista nel formato su disco).
3. **RAM libera oggi: ~6,9 GB su 16** con le app aperte. Budget realistico per l'LLM: **≤ 8–9 GB
   in tutto**, chiudendo browser e altre app pesanti. È questo il vincolo che decide il modello.
4. **Il decode è limitato dalla banda.** Ogni token generato rilegge tutti i pesi attivi:
   `token/s ≈ banda_effettiva / byte_letti_per_token`.

## Banda: cosa sappiamo e cosa resta da misurare

| Percorso | Banda effettiva nota | Come è stata ricavata |
|---|---|---|
| CPU (llama.cpp, X Elite 12 core) | **~95 GB/s** (~70% del picco) | Llama 7B Q4_0, 3,82 GB × 24,8 t/s (discussione llama.cpp #8336) |
| GPU OpenCL (llama.cpp, X Elite) | **~69 GB/s** | Llama-2 7B, 18 t/s (slide Qualcomm IWOCL 2025) |
| GPU Vulkan | prestazioni storicamente peggiori di CPU | stessa discussione |
| Cache SLC | 6 MB, ~211 GB/s | Chips and Cheese |

Il nostro chip è un X **Plus** a 10 core con lo stesso bus di memoria. La stima è 80–95 GB/s su CPU,
**da confermare nella Fase 0**.

**Conclusione chiave:** sul decode la **CPU batte la GPU** su questa macchina. La GPU serve per il
*prefill* (che dipende dal calcolo, non dalla banda), dove l'Adreno ha più FLOPS.

## Picchi di calcolo (stime da verificare)

- CPU, i8mm: 10 core × 4 pipe NEON × SMMLA (32 MAC/istr.) × 3,4 GHz ≈ **8 TOPS INT8 teorici**.
  llama.cpp ottiene ~180–200 t/s di prefill su un 7–8B, cioè circa il 30% del picco: c'è margine.
- GPU: ~3,8 TFLOPS FP32 / ~7,6 TFLOPS FP16, dot-product INT8 4×8 accelerato (`integerDotProduct4x8BitPacked*`).
  Niente cooperative matrix (né in Vulkan né in OpenCL su questo driver).
- NPU: 45 TOPS dichiarati, ma su Windows servono librerie firmate e c'è un limite di ~3,5 GB di
  mappatura per sessione. **Fuori dal percorso critico** (vedi 03-kernel.md).
