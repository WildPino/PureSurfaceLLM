# Text in, text out with the PureSurface engine. The prompt is wrapped in the Gemma 4 chat template and tokenized
# with llama.cpp's tokenizer (vocabulary only, read from the GGUF); generation runs in build\psl.exe.
#
#   powershell -File tools\psl.ps1 -Prompt "What is the capital of Italy?" [-N 512] [-NoThink] [-Threads 8]
param(
    [Parameter(Mandatory = $true)][string]$Prompt,
    [int]$N = 512,
    [int]$Threads = 8,
    [switch]$NoThink,
    [string]$Model = "models\gemma-4-26B-A4B-it-UD-Q2_K_XL"
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$text = "<|turn>user`n$Prompt<turn|>`n<|turn>model`n"
if ($NoThink) { $text += "<|channel>thought`n<channel|>" }
$ids = Join-Path $env:TEMP "psl-prompt-ids.txt"
& (Join-Path $root "build\llama-dump.exe") -m (Join-Path $root "$Model.gguf") -p $text --raw --tokens --tokens-out $ids 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { throw "tokenization failed" }
& (Join-Path $root "build\psl.exe") -m (Join-Path $root "$Model.psw") --tokens-file $ids -n $N -t $Threads --ctx 8192 --text
