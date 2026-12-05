# Starts the psl server if it is not running, then opens OpenCode in the current folder, wired to it.
#   psl-code.cmd            OpenCode in the current folder
#   psl-code.cmd <folder>   OpenCode in <folder>
#   psl-code.cmd stop       stop the server
#   psl-code.cmd -V2 [...]  OpenCode 2 (opencode.v2.json) instead of 1.x: the binary from $env:PSL_OPENCODE2,
#                           else C:\Develop\ext\opencode2 (npm install --prefix <dir> @opencode/cli), else opencode2
param([string]$Target = "", [switch]$V2)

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

if ($V2) {
    $oc = $env:PSL_OPENCODE2
    if (-not $oc) { $oc = "C:\Develop\ext\opencode2\node_modules\@opencode\cli\bin\opencode.exe" }
    if (-not (Test-Path $oc)) { $oc = (Get-Command opencode2 -ErrorAction SilentlyContinue).Source }
    if (-not $oc) {
        Write-Host "OpenCode 2 is not installed: npm install --prefix C:\Develop\ext\opencode2 @opencode/cli"
        exit 1
    }
} elseif (-not (Get-Command opencode -ErrorAction SilentlyContinue)) {
    Write-Host "OpenCode is not installed: npm install -g opencode-ai"
    exit 1
}

if (-not (Test-Server)) {
    if (-not (Get-Process psl -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe })) {
        # optional personal script (local\slim.ps1, not in the repo): frees RAM before the model loads
        $slim = Join-Path $root "local\slim.ps1"
        if (Test-Path $slim) { & $slim | Out-Host }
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

$env:OPENCODE_DISABLE_CLAUDE_CODE = "1"  # do not import ~/.claude instructions and skills (~4k tokens of prompt)
if ($V2) {
    # --standalone: a private server that exits with the TUI, not the resident background service (RAM)
    $env:OPENCODE_CONFIG = Join-Path $here "opencode.v2.json"
    if ($Target) { & $oc --standalone $Target } else { & $oc --standalone }
} else {
    $env:OPENCODE_CONFIG = Join-Path $here "opencode.json"
    if ($Target) { opencode $Target } else { opencode }
}
