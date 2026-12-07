# PureSurfaceLLM

A **smart** local LLM with 32k context and a runtime written and tuned for **one** machine only: Surface Pro 11,
Snapdragon X Plus X1P-64-100, 16 GB unified LPDDR5x. Portability is an explicit non-goal.

## Status: Phase 5 — own engine on Gemma 4 26B-A4B (UD-Q2_K_XL): decode with MTP ×1.86 llama.cpp cool, ×1.58 hot (G3 signed off); prefill ×3.09 llama.cpp; 32k context with an 8-bit KV cache (TTFT 320 s, decode at 32k 81–92% of empty context); OpenAI-compatible server. Gate G5 (daily use) signed off. Summary: [docs/06-report.md](docs/06-report.md)

| Document | Contents |
|---|---|
| [docs/01-hardware.md](docs/01-hardware.md) | what is in the machine, measured constraints, memory bandwidth |
| [docs/02-models.md](docs/02-models.md) | candidates, memory/speed math, ternary research, choice |
| [docs/03-kernels.md](docs/03-kernels.md) | runtime architecture, kernels, CPU/GPU/NPU |
| [docs/04-plan.md](docs/04-plan.md) | phases, validation gates, Kaggle budget, risks |
| [docs/05-runtime.md](docs/05-runtime.md) | Gemma 4 26B-A4B forward pass, per-token byte budget, engine plan |
| [docs/06-report.md](docs/06-report.md) | final report: baseline → v0 → MTP → prefill → 32k, quality at every step, gates |

## Running the engine

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1 all          # build\psl.exe and build\llama-dump.exe
$env:PYTHONPATH = "C:\Develop\ext\llama.cpp\gguf-py"
python tools\psw_convert.py models\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf models\gemma-4-26B-A4B-it-UD-Q2_K_XL.psw
python tools\psw_convert.py models\mtp-gemma-4-26B-A4B-it-Q4_0.gguf models\mtp-gemma-4-26B-A4B-it-Q4_0.psw   # MTP draft head
python tools\tok_export.py models\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf models\gemma-4-26B-A4B-it-UD-Q2_K_XL.tok   # tokenizer
powershell -File tools\psl.ps1 -Prompt "What is the capital of Italy?" -N 256
```

OpenAI-compatible server (`POST /v1/chat/completions`, streaming, tools, thinking via
`chat_template_kwargs.enable_thinking`; `temperature: 0` is greedy and exact):

```powershell
build\psl.exe -m models\gemma-4-26B-A4B-it-UD-Q2_K_XL.psw --ctx 32768 --serve 8080 `
    --mtp models\mtp-gemma-4-26B-A4B-it-Q4_0.psw --draft-vocab data\gemma4-draft-vocab.txt --draft-n 32768
```

(`extras/opencode/` holds a personal setup that runs the OpenCode coding agent on this server.)

- `engine/`: the C engine (`psl.exe`): `.psw` loader, Gemma 4 forward pass (one token or a batch), NEON kernels,
  thread pool, MTP draft head (`mtp.c`).
- Greedy decoding with speculative drafts from Gemma 4's MTP head (`gemma4-assistant`): the head drafts a few tokens,
  the main model verifies them in one batched pass. The text is exactly the plain greedy output, only faster;
  `tools/psl.ps1` uses the head when its `.psw` is in `models/` (`-NoMtp` turns it off), and `tools/mtp_bench.py`
  measures the speedup.
- `tools/llama-dump`: runs llama.cpp as the reference and dumps every intermediate tensor; `tools/compare_dump.py`
  and `tools/g2_agree.py` compare it with the engine (gate G2).
- `engine/tokenizer.c`: Gemma 4's tokenizer, the same ids as llama.cpp's (`psl --tokenize FILE`); `engine/server.c`:
  the HTTP server, with the chat template, tool-call parsing, sampling (speculative with the MTP head) and the KV cache
  of the last conversation reused for the next turn. `--prompt-cache FILE` keeps a prompt's KV state on disk.
- Measuring: `psl -m model.psw --tokens-file ids.txt -n 128 -q -r 6 --profile` runs prompt + generation six times in one
  process and prints the time per phase; `psl -m model.psw --bench` prints the kernel throughput per weight type.
  Current numbers are in [bench/RESULTS.md](bench/RESULTS.md); `python tools/final_bench.py` re-measures every gate
  number in one run (about an hour, `--only G3` for one step).

## In short

Two candidates were compared with real measurements (Phases 0–1); gate G1 chose Gemma 4 26B-A4B:

- **Ternary Bonsai 2.5 27B**: ternary, 5.9 GB, the smartest option. Kernels to write: ternary GEMV on NEON plus a
  Hadamard transform. Nothing optimized exists for ARM CPUs today.
- **Gemma 4 26B-A4B**: MoE with 3.8B active parameters. Faster, especially on prefill, and elastic with RAM thanks to
  mmap'd experts.

The runtime is C/C++ and specialized for a single model. Decode runs on the CPU (NEON); prefill runs on the CPU (i8mm)
or on the Adreno GPU via OpenCL. Weights are kept as one copy in unified memory.

## Main sources

- Ternary Bonsai 2.5 27B: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- openset-llm (Bonsai on x86 CPUs, 17–20 t/s with MTP): https://github.com/opensetlabs/openset-llm
- CAT-Q (post-training ternary): https://arxiv.org/abs/2606.26650 · ScaleQ-1.58: https://arxiv.org/abs/2608.01078
- Qwen3.5-9B model card and config: https://huggingface.co/Qwen/Qwen3.5-9B
- Gemma 4 model card: https://gemma.ai/models/gemma-4/model-card/
- REAP (MoE expert pruning, ICLR 2026): https://arxiv.org/abs/2510.13999
- llama.cpp on Snapdragon X, community benchmarks: https://github.com/ggml-org/llama.cpp/discussions/8336
- Qualcomm, Adreno OpenCL backend (IWOCL 2025/2026): https://www.iwocl.org/wp-content/uploads/IWOCL-2026-Wang-Llamacpp.pdf
- Chips and Cheese, Adreno X1: https://old.chipsandcheese.com/2024/07/04/the-snapdragon-x-elites-adreno-igpu/
- llama.cpp Hexagon NPU backend: https://github.com/ggml-org/llama.cpp/tree/master/docs/backend/snapdragon
- Qualcomm QMX (SME): https://www.qualcomm.com/developer/blog/2026/04/llama-models-acceleration-on-cpu-qmx.
  **Not applicable**: our Oryon v1 has no SME.

## License

The code is MIT licensed ([LICENSE](LICENSE)); parts derived from other projects are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository: Gemma 4 and its
MTP head are Google's, under the Apache 2.0 license.
