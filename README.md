# PureSurfaceLLM

Gemma 4 26B-A4B, a 26-billion-parameter mixture-of-experts model, running locally on a Surface Pro 11 (Snapdragon X
Plus, 16 GB of RAM shared with Windows), with a 32k-token context and an inference engine written in C for this one
machine. Portability was never a goal: the kernels, the memory layout and every benchmark target this laptop.

The project is finished. Each step was measured against stock llama.cpp on the same machine, and the quality checked
at each step. The numbers below come from [bench/RESULTS.md](bench/RESULTS.md); the summary is in
[docs/06-report.md](docs/06-report.md).

## Results

Final model, CPU only, against stock llama.cpp on the same laptop in the same thermal state (P5.2, P6.6):

| | psl | stock llama.cpp |
|---|---:|---:|
| Decode | 31–36 tokens/s | 19–27 tokens/s |
| Decode with MTP speculative decoding, cool | ~42 tokens/s | — |
| Prefill, 512 tokens | ~245 tokens/s | 68–75 tokens/s |
| 31.5k-token prompt, time to first token | 261 s | — |
| Decode with 32k of context | 26 tokens/s | — |
| Model file | 10.66 GB | 10.55 GB |

On quality:
- **Task evals** (502 items: MMLU-Pro, MATH-500, AIME 25, IFEval, HumanEval, thinking on): 0.928. The 3-bit
  UD-Q3_K_XL (12.9 GB) scores 0.934, and the difference is not significant.
- **Agreement with llama.cpp**: psl picks the same next token as llama.cpp on 97.1% of a generated sequence.
  llama.cpp agrees with itself across its two attention paths on 96.8%: the 2-bit model is that sensitive to rounding.
- **Speculative decoding** changes the speed, never the text: the output is byte-identical to plain greedy decoding.

The machine sets the limits. Under sustained load the memory bandwidth halves (112 → 51 GB/s), so a long generation
settles at about half the cool speed. And the 10.66 GB of weights do not fit in the RAM Windows leaves free, so rarely
used experts are paged in from the SSD.

## How it got there

1. **Measuring the machine** (Phase 0): 105–119 GB/s of CPU memory bandwidth, the stock llama.cpp baselines, and the
   thermal behaviour.
2. **Choosing the model** on Kaggle GPUs (Phase 1). Gemma 4 26B-A4B won over Ternary Bonsai 2.5 27B and Qwen3.5-9B on
   quality and on prefill speed: it has only 3.8B active parameters per token. Pruning experts (REAP) cost 13–22
   points and was dropped. The 2-bit UD-Q2_K_XL mix scored like the 3-bit one.
3. **The engine** (Phases 2–4):
   - NEON kernels for every weight type of the file;
   - speculative decoding with Gemma 4's own MTP draft head;
   - an int8 matrix-multiply prefill;
   - attention for 32k with an 8-bit KV cache.
4. **Serving** (Phase 5): Gemma 4's tokenizer, the chat template with thinking and tool calls, and an
   OpenAI-compatible HTTP server. It was then used daily as the backend of the OpenCode coding agent.
5. **A better 2-bit model** (Phase 6). The experts' 2-bit weights were re-quantized offline, with error compensation
   (GPTQ) on a calibration set of chats and code. The KL divergence to the 8-bit model dropped 14% at the same size,
   and decode got a little faster.

What did not work, or was left out:
- **Memory bandwidth**: the decode kernels reach 57% of the bandwidth, not the 85% planned. The 2-bit expert kernels
  are compute bound.
- **MTP at long context** gains only ~10% at 32k.
- **Rotating the expert weights** (Hadamard) did not lower their quantization error.
- **The cheaper IQ2_KS type** lost quality on the evals.
- **Not used**: the Adreno GPU and the Hexagon NPU; everything runs on the CPU cores.
- **Not tried**: abliteration and fine-tuning.

## Running it

Requirements: Windows on ARM64, LLVM clang and the MSVC ARM64 libraries, Python 3.12 with numpy and llama.cpp's
`gguf-py`. The model and Gemma 4's MTP head are on Hugging Face,
[SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF](https://huggingface.co/SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF);
put both GGUF files in `models\`. [docs/07-model.md](docs/07-model.md) says how the model was made and how to rebuild
it.

```powershell
powershell -ExecutionPolicy Bypass -File build.ps1          # build\psl.exe
$env:PYTHONPATH = "C:\Develop\ext\ik_llama.cpp\gguf-py"     # ik_llama.cpp's gguf-py knows the IQ2_K type
$m = "models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ"
python tools\psw_convert.py "$m.gguf" "$m.psw"              # the engine's file layout, lossless
python tools\tok_export.py "$m.gguf" "$m.tok"               # tokenizer
python tools\psw_convert.py models\mtp-gemma-4-26B-A4B-it-Q4_0.gguf models\mtp-gemma-4-26B-A4B-it-Q4_0.psw
```

An OpenAI-compatible server (`POST /v1/chat/completions`, streaming, tool calls, thinking through
`chat_template_kwargs.enable_thinking`):

```powershell
build\psl.exe -m "$m.psw" --ctx 32768 --serve 8080 --mtp models\mtp-gemma-4-26B-A4B-it-Q4_0.psw `
    --draft-vocab data\gemma4-draft-vocab.txt --draft-n 32768
```

Or one prompt from the command line: `powershell -File tools\psl.ps1 -Prompt "..." -N 256`.
[extras/opencode](extras/opencode) runs the OpenCode coding agent on the server.

## The repository

| Path | Contents |
|---|---|
| `engine/` | the engine, `psl.exe`: model loader, Gemma 4 forward pass, NEON kernels, MTP, tokenizer, HTTP server |
| `tools/` | model conversion, benchmarks (`final_bench.py` re-measures every number in about an hour), the quantization study (`quant_study/`) |
| `kaggle/`, `jobs/` | the task evals run on Kaggle |
| `bench/RESULTS.md` | every measurement, with its method and raw files |
| [docs/01-hardware.md](docs/01-hardware.md) | the machine and its measured limits |
| [docs/02-models.md](docs/02-models.md) | the candidate models and the choice |
| [docs/03-kernels.md](docs/03-kernels.md) | runtime architecture and kernels |
| [docs/04-plan.md](docs/04-plan.md) | the phases and their validation gates |
| [docs/05-runtime.md](docs/05-runtime.md) | Gemma 4's forward pass and per-token byte budget |
| [docs/06-report.md](docs/06-report.md) | final report |
| [docs/07-model.md](docs/07-model.md) | the final model and how to rebuild it |

## Main sources

- Gemma 4 model card: https://gemma.ai/models/gemma-4/model-card/
- unsloth's Gemma 4 GGUF files: https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF
- ik_llama.cpp (IQ2_K, IQ2_KS): https://github.com/ikawrakow/ik_llama.cpp
- Ternary Bonsai 2.5 27B: https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF
- Qwen3.5-9B: https://huggingface.co/Qwen/Qwen3.5-9B
- REAP (MoE expert pruning, ICLR 2026): https://arxiv.org/abs/2510.13999
- llama.cpp on Snapdragon X, community benchmarks: https://github.com/ggml-org/llama.cpp/discussions/8336
- Chips and Cheese, Adreno X1: https://old.chipsandcheese.com/2024/07/04/the-snapdragon-x-elites-adreno-igpu/

## License

The code is MIT licensed ([LICENSE](LICENSE)); parts derived from other projects are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The model weights are not part of this repository: Gemma 4 and its
MTP head are Google's, under the Apache 2.0 license, and so is the published model.
