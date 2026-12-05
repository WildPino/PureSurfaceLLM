# Starts the psl server if it is not running, then opens OpenCode in the current folder, wired to it.
#   psl-code.cmd            OpenCode in the current folder
#   psl-code.cmd <folder>   OpenCode in <folder>
#   psl-code.cmd stop       stop the server
param([string]$Target = "")

$here = $PSScriptRoot
$root = Split-Path (Split-Path $here -Parent) -Parent
$port = 8080
$exe = Join-Path $root "build\psl.exe"

function Test-Server {
    try { (Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$port/health").StatusCode -eq 200 }
    catch { $false }
}

if ($Target -eq "stop") {
    Get-Process psl -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe } | Stop-Process -Force
    Write-Host "psl server stopped."
    exit 0
}

if (-not (Get-Command opencode -ErrorAction SilentlyContinue)) {
    Write-Host "OpenCode is not installed: npm install -g opencode-ai"
    exit 1
}

if (-not (Test-Server)) {
    if (-not (Get-Process psl -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe })) {
        $srvArgs = @(
            "-m", "models\gemma-4-26B-A4B-it-UD-Q2_K_XL-K-GPTQ.psw", "--ctx", "32768", "--serve", "$port",
            "--mtp", "models\mtp-gemma-4-26B-A4B-it-Q4_0.psw",
            "--draft-vocab", "data\gemma4-draft-vocab.txt", "--draft-n", "32768",
            "--prefix-cache", (Join-Path $env:LOCALAPPDATA "psl\prefix-cache")
        )
        # its own minimized console: the server log is there, closing it stops the server
        Start-Process -FilePath $exe -ArgumentList $srvArgs -WorkingDirectory $root -WindowStyle Minimized
    }
    Write-Host -NoNewline "Waiting for the psl server"
    for ($i = 0; $i -lt 120 -and -not (Test-Server); $i++) {
        Write-Host -NoNewline "."
        Start-Sleep -Milliseconds 500
    }
    Write-Host ""
    if (-not (Test-Server)) {
        Write-Host "The psl server did not start: see its console window."
        exit 1
    }
}

$env:OPENCODE_CONFIG = Join-Path $here "opencode.json"
$env:OPENCODE_DISABLE_CLAUDE_CODE = "1"  # do not import ~/.claude instructions and skills (~4k tokens of prompt)
if ($Target) { opencode $Target } else { opencode }
