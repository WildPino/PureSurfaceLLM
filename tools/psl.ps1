# Text in, text out with the PureSurface engine. The prompt is wrapped in the Gemma 4 chat template and tokenized
# with llama.cpp's tokenizer (vocabulary only, read from the GGUF); generation runs in build\psl.exe, with the MTP draft
# head when its .psw is there (the output is the same greedy text either way, only faster).
#
#   powershell -File tools\psl.ps1 -Prompt "What is the capital of Italy?" [-N 512] [-NoThink] [-Threads 10] [-NoMtp]
param(
    [Parameter(Mandatory = $true)][string]$Prompt,
    [int]$N = 512,
    [int]$Threads = 10,
    [switch]$NoThink,
    [switch]$NoMtp,
    [string]$Model = "models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ",
    [string]$Head = "models\mtp-gemma-4-26B-A4B-it-Q4_0.psw"
)
# not "Stop": Windows PowerShell 5.1 turns any stderr line of a native program into a terminating error
$ErrorActionPreference = "Continue"
$root = Split-Path $PSScriptRoot
$text = "<|turn>user`n$Prompt<turn|>`n<|turn>model`n"
if ($NoThink) { $text += "<|channel>thought`n<channel|>" }
$ids = Join-Path $env:TEMP "psl-prompt-ids.txt"
& (Join-Path $root "build\llama-dump.exe") -m (Join-Path $root "$Model.gguf") -p $text --raw --tokens --tokens-out $ids 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) { throw "tokenization failed" }
$mtp = @()
if (-not $NoMtp -and (Test-Path (Join-Path $root $Head))) {
    $mtp = @("--mtp", (Join-Path $root $Head))
    $vocab = Join-Path $root "data\gemma4-draft-vocab.txt"
    if (Test-Path $vocab) { $mtp += @("--draft-vocab", $vocab, "--draft-n", "32768") }  # P3.4
}
& (Join-Path $root "build\psl.exe") -m (Join-Path $root "$Model.psw") --tokens-file $ids -n $N -t $Threads --ctx 8192 --text @mtp
