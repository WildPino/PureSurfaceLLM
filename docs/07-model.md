# 07 — The final model and how to rebuild it

The model `psl` runs is **Gemma 4 26B-A4B-it, UD-Q2_K_XL with IQ2_K GPTQ expert gate/up**: unsloth's UD-Q2_K_XL
file with its 29 IQ2_XS expert gate/up tensors replaced by IQ2_K tensors quantized with GPTQ (error compensation)
on a 460k-token calibration set. Everything else (attention, shared expert, expert down, the one IQ3_XXS layer,
embeddings) is unsloth's, byte for byte.

| | |
|---|---|
| File | `gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf`, 10.66 GB, sha256 `6635cf7b442487fd5e08fe83032590b5e65a51faff4d7644e1b1d92b5e673474` |
| Download | [SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF](https://huggingface.co/SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF), with the MTP head |
| Quality | KL divergence to Q8_0 14% lower than UD-Q2_K_XL on chat, 11% on raw text (P6.5); 0.928 on the 502-item task evals, against 0.920 for UD-Q2_K_XL and 0.934 for UD-Q3_K_XL (P6.3) |
| Speed on the Surface | decode ×1.03 plain and ×1.08 with MTP, prefill ×1.03, against UD-Q2_K_XL (P6.5) |
| Engines | `psl` (after `tools/psw_convert.py`); ik_llama.cpp. Stock llama.cpp has no IQ2_K. |

The measurements are in [bench/RESULTS.md](../bench/RESULTS.md), P6.1–P6.5.

The steps below rebuild the file from unsloth's GGUFs; to just run the model, download it.

## What you need

- From [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF):
  `gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf` (the base) and `gemma-4-26B-A4B-it-Q8_0.gguf` (the weights GPTQ starts from).
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) at commit `e7742f5`. Its `gguf-py` provides the IQ2_K type, and a static CMake build of its `ggml`
  is needed for `qlib.dll`, which calls its quantizers.
- This repo's engine, built with `build.ps1`, and Python 3.12 with numpy.

About 3 hours on the Surface; the calibration statistics are the long step.

## Steps

Commands from the repo root, in a PowerShell with `$env:PYTHONPATH = "C:\Develop\ext\ik_llama.cpp\gguf-py"`
(adjust the paths).

**1. The quantizer library.** In a `vcvarsarm64` environment (see `tools/quant_study/qlib.c`):

```powershell
clang --target=arm64-pc-windows-msvc -O2 -D_CRT_SECURE_NO_WARNINGS -c tools\quant_study\qlib.c -I <ik>\ggml\include -o qlib.o
clang++ --target=arm64-pc-windows-msvc -shared qlib.o <ik>\build\ggml\src\ggml.lib -fuse-ld=lld -o tools\quant_study\qlib.dll
```

**2. The base model for psl**, which also computes the statistics:

```powershell
python tools\psw_convert.py models\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf models\gemma-4-26B-A4B-it-UD-Q2_K_XL.psw
python tools\tok_export.py models\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf models\gemma-4-26B-A4B-it-UD-Q2_K_XL.tok
```

**3. The calibration corpus.** `tools/quant_study/calib/chats.jsonl` holds the 138 conversations used for the
released model (the model's own answers, thinking on, to `calib_prompts.txt`), and `calib/files.txt` the 213 source
files (this repo, ik_llama.cpp's sources, the Python 3.12 standard library). Format the chats:

```powershell
python tools\quant_study\calib_gen.py --format tools\quant_study\calib_prompts.txt tools\quant_study\calib\chats.jsonl chats.txt
```

To generate new chats instead, start a psl server and run `calib_gen.py http://127.0.0.1:8091 calib_prompts.txt
chats.jsonl` (about 2 hours at idle priority).

**4. Statistics**: each layer's expert-input covariance and each expert's diagonal, 1 GB, about 85 minutes:

```powershell
python tools\quant_study\calib_stats.py build\psl.exe models\gemma-4-26B-A4B-it-UD-Q2_K_XL.psw `
    models\gemma-4-26B-A4B-it-UD-Q2_K_XL.tok chats.txt tools\quant_study\calib\files.txt stats.npz -t 10 `
    --root repo=. --root ik_llama.cpp=C:\Develop\ext\ik_llama.cpp --root python3.12=<Python 3.12 install folder>
```

The file list samples from the middle of each file, so a different checkout of ik_llama.cpp or Python gives slightly
different statistics; the chats are the larger half and are fixed.

**5. GPTQ.** The 29 IQ2_K tensors in a small donor file, about 12 minutes with 8 threads:

```powershell
python tools\quant_study\gptq_quant.py stats.npz models\gemma-4-26B-A4B-it-Q8_0.gguf `
    models\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf IQ2_K gptq-donor.gguf --lam 0.3 -j 8
```

**6. The model**: the donor's tensors copied into UD-Q2_K_XL, then converted for psl.

```powershell
python tools\gguf_swap_experts.py models\gemma-4-26B-A4B-it-UD-Q2_K_XL.gguf gptq-donor.gguf `
    models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf --only-type IQ2_XS
python tools\psw_convert.py models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.psw
python tools\tok_export.py models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.tok
```

## For engines without IQ2_K

`tools/iq2_to_q6k.py` rewrites the IQ2_K tensors as Q6_K, exactly: the dequantized weights are identical (P6.3).
The file grows to 18.4 GB, and stock llama.cpp runs it. This is how the task evals and the final correctness
check against llama.cpp were run.
