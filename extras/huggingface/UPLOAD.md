# Publishing the model on Hugging Face

`README.md` in this folder is the model card: Hugging Face shows it as the model's page, and its header sets the
license, the base model and the tags. The repository name below is a suggestion.

## Files

| Upload as | Local file | Size |
|---|---|---:|
| `README.md` | `extras/huggingface/README.md` | |
| `gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf` | `models/gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf` | 10.66 GB |
| `mtp-gemma-4-26B-A4B-it-Q4_0.gguf` | `models/mtp-gemma-4-26B-A4B-it-Q4_0.gguf` | 236 MB |

The `.psw` files are not uploaded: `tools/psw_convert.py` makes them from the GGUF in a minute. Check the main file
before uploading:

```powershell
(Get-FileHash models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf -Algorithm SHA256).Hash   # 6635CF7B4424...
```

## Steps

1. Create a write token at https://huggingface.co/settings/tokens.
2. Install the client (`hf` 2.x; the commands below were checked with 2.6.0) and log in (it asks for the token):

   ```powershell
   pip install -U huggingface_hub
   hf auth login
   ```

3. Create the repository and upload. The GGUF upload resumes if it is interrupted; run the same command again.

   ```powershell
   hf repos create SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF --repo-type model
   hf upload SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF extras\huggingface\README.md README.md
   hf upload SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF models\mtp-gemma-4-26B-A4B-it-Q4_0.gguf mtp-gemma-4-26B-A4B-it-Q4_0.gguf
   hf upload SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.gguf
   ```

4. Open the page and check that the card renders, the license reads Apache 2.0 and the base model links to
   `google/gemma-4-26B-A4B-it`.
5. Link the model from the repo's README and `docs/07-model.md`.

Published on 2026-12-07 as
[SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF](https://huggingface.co/SirWildPino/gemma-4-26B-A4B-it-IQ2_K-GPTQ-GGUF).

## License

Gemma 4 and its assistant (MTP) model are released by Google under Apache 2.0, which allows redistributing modified
weights: keep the license and say that the files were modified. The card does both. Unsloth's quantized tensors in
the file come from a repository under the same license.
