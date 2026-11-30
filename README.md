# PureSurfaceLLM

Un LLM locale **intelligente** con contesto di 32k e un runtime scritto e ottimizzato **solo** per questa
macchina: Surface Pro 11, Snapdragon X Plus X1P-64-100, 16 GB LPDDR5x unificati. Il runtime non deve essere portabile.

## Stato: ricerca e pianificazione (2026-11-30)

| Documento | Contenuto |
|---|---|
| [docs/01-hardware.md](docs/01-hardware.md) | cosa c'è nella macchina, vincoli misurati, banda |
| [docs/02-modelli.md](docs/02-modelli.md) | candidati, conti di memoria e velocità, scelta |
| [docs/03-kernel.md](docs/03-kernel.md) | architettura del runtime, kernel, CPU/GPU/NPU |
| [docs/04-piano.md](docs/04-piano.md) | fasi, gate di validazione, budget Kaggle, rischi |

## In breve

Due candidati da confrontare con misure reali (Fase 0–1):

- **Ternary Bonsai 2.5 27B** (ternario, 5,9 GB, il più intelligente). Kernel da scrivere: GEMV ternario
  NEON + Hadamard. Oggi su CPU ARM non esiste niente di ottimizzato.
- **Gemma 4 26B-A4B** (MoE, 3,8B attivi). Più veloce, soprattutto sul prefill, ed elastico con la RAM grazie agli esperti su mmap.

Runtime C/C++ specializzato su un solo modello: decode su CPU (NEON), prefill su CPU i8mm o Adreno OpenCL,
pesi in un'unica copia in memoria unificata.

## Fonti principali

- Ternary Bonsai 2.5 27B: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- openset-llm (Bonsai su CPU x86, 17–20 t/s con MTP): https://github.com/opensetlabs/openset-llm
- CAT-Q (ternario post-training): https://arxiv.org/abs/2606.26650 · ScaleQ-1.58: https://arxiv.org/abs/2608.01078
- Qwen3.5-9B model card e config: https://huggingface.co/Qwen/Qwen3.5-9B
- Gemma 4 model card: https://gemma.ai/models/gemma-4/model-card/
- REAP (potatura esperti MoE, ICLR 2026): https://arxiv.org/abs/2510.13999
- llama.cpp su Snapdragon X, benchmark della community: https://github.com/ggml-org/llama.cpp/discussions/8336
- Qualcomm, backend OpenCL Adreno (IWOCL 2025/2026): https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf
- Chips and Cheese, Adreno X1: https://old.chipsandcheese.com/2024/07/04/the-snapdragon-x-elites-adreno-igpu/
- Backend Hexagon NPU di llama.cpp: https://github.com/ggml-org/llama.cpp/tree/master/docs/backend/snapdragon
- Qualcomm QMX (SME): https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx — **non applicabile**: il nostro Oryon v1 non ha SME
