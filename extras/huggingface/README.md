---
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
base_model: google/gemma-4-26B-A4B-it
base_model_relation: quantized
pipeline_tag: text-generation
tags:
  - gguf
  - gemma4
  - moe
  - gptq
  - ik_llama.cpp
---

# Gemma 4 26B-A4B-it, IQ2_K GPTQ experts (GGUF)

unsloth's UD-Q2_K_XL quantization of [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it),
with the 2-bit expert gate/up tensors re-quantized as IQ2_K using GPTQ error compensation on a 460k-token calibration
set. It is the same size as UD-Q2_K_XL plus 0.1 GB, with a 14% lower KL divergence to Q8_0 on chat.

It was made for [PureSurfaceLLM](https://github.com/WildPino/PureSurfaceLLM), a C inference engine written for one
laptop (Surface Pro 11, Snapdragon X Plus, 16 GB). The file is a standard GGUF and also runs on
[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp).

**Stock llama.cpp cannot load it**: IQ2_K is an ik_llama.cpp type. To run it on stock llama.cpp, rewrite it with
the repo's `tools/iq2_to_q6k.py`. The rewrite stores the same weights as Q6_K, with identical dequantized values,
in 18.4 GB.

## Files

| File | Size | sha256 |
|---|---:|---|
| `gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf` | 10.66 GB | `6635cf7b442487fd5e08fe83032590b5e65a51faff4d7644e1b1d92b5e673474` |
| `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` | 236 MB | Gemma 4's assistant model (MTP draft head), Q4_0, unchanged |

The draft head is only used by engines with Gemma 4 MTP speculative decoding, such as PureSurfaceLLM's `psl`.

## What changed

Everything is unsloth's UD-Q2_K_XL, byte for byte, except the expert gate/up tensors of 29 of the 30 layers. Those
are IQ2_XS in UD-Q2_K_XL; the one IQ3_XXS layer is kept. They are re-quantized from the Q8_0 weights:

- **Type**: IQ2_K, 2.375 bits per weight, against IQ2_XS's 2.31.
- **Method**: GPTQ (block LDLQ). The rounding error of each 256-column block is compensated in the columns not yet
  quantized, weighted by the covariance of the expert's inputs.
- **Covariance**: each layer's input correlation over all calibration tokens, scaled per expert by that expert's own
  input magnitudes. That gives one Cholesky factorization per layer for all 128 experts.
- **Calibration**: 460k tokens. 242k are chat: the model's own answers with reasoning, to 138 prompts in Italian and
  English. 217k are code and docs: C, C++ and Python sources and Markdown documents.

## Quality

KL divergence to Q8_0 (512-token chunks, a chat corpus of 21 chunks and a raw-text corpus of 20, both disjoint from
the calibration data):

| Expert gate/up | Chat KLD | Same top token | Raw-text KLD |
|---|---:|---:|---:|
| IQ2_XS (UD-Q2_K_XL) | 0.467 | 86.3% | 1.727 |
| IQ2_K, no GPTQ | 0.457 | 85.9% | 1.788 |
| **IQ2_K, GPTQ (this file)** | **0.403** | **87.0%** | **1.537** |
| (UD-Q3_K_XL, 12.9 GB, for scale) | 0.283 | 89.7% | |

Task evals with thinking on and budgets near 32k tokens: 502 items from MMLU-Pro, MATH-500, AIME 25, IFEval and
HumanEval. They ran on the exact Q6_K rewrite in stock llama.cpp.

| Model | MMLU-Pro | MATH-500 | AIME 25 | IFEval | HumanEval | All |
|---|---:|---:|---:|---:|---:|---:|
| UD-Q3_K_XL | 0.857 | 0.980 | 0.833 | 0.960 | 1.000 | 0.934 |
| UD-Q2_K_XL | 0.829 | 0.970 | 0.833 | 0.947 | 1.000 | 0.920 |
| **this file** | **0.857** | 0.980 | 0.800 | 0.947 | 1.000 | **0.928** |

On a paired sign test, neither difference is significant (p = 0.52 against UD-Q2_K_XL, 0.65 against UD-Q3_K_XL). The
KL divergence is the sharper measure.

## Speed

Measured on the Surface Pro 11 (CPU only, 16 GB) with `psl`:

- **Decode**: 31–36 tokens/s, about 3% faster than UD-Q2_K_XL, because IQ2_K decodes cheaper than IQ2_XS. With MTP
  speculative decoding it is 8% faster than UD-Q2_K_XL with MTP, about 42 tokens/s from a cool start.
- **Prefill**: about 245 tokens/s on 512 tokens.
- **Long context**: a 31.5k-token prompt is ready in 261 s.

Other engines will differ.

## Reproducing

The tools, the calibration chats and the step-by-step guide are in the PureSurfaceLLM repository:
[docs/07-model.md](https://github.com/WildPino/PureSurfaceLLM/blob/main/docs/07-model.md). The measurements are in
[bench/RESULTS.md](https://github.com/WildPino/PureSurfaceLLM/blob/main/bench/RESULTS.md), P6.1 to P6.6.

## License

Gemma 4 is released by Google under the Apache 2.0 license ([terms](https://ai.google.dev/gemma/docs/gemma_4_license)),
and so is this derivative. The weights were modified: 29 expert gate/up tensors were re-quantized as described above.
The other tensors come from [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF).
The draft head is Google's [gemma-4-26B-A4B-it-assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant),
quantized to Q4_0.
