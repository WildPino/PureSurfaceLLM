# Runs the Kaggle CLI against ONE account whose kaggle.json lives outside the repo.
#
# The credentials folder is taken from $env:PSL_KAGGLE_DIR (a folder containing kaggle.json).
# HOME/USERPROFILE are pointed at an empty folder so no global token or OAuth file can
# override the chosen identity, and Python I/O is forced to UTF-8 (the CLI prints tqdm glyphs).
#
# Usage:  $env:PSL_KAGGLE_DIR = "C:\path\to\acct"; .\tools\kaggle.ps1 kernels list --mine

$dir = $env:PSL_KAGGLE_DIR
if (-not $dir -or -not (Test-Path (Join-Path $dir "kaggle.json"))) {
    Write-Error "Set PSL_KAGGLE_DIR to a folder containing kaggle.json"; exit 1
}
$neutral = Join-Path $env:LOCALAPPDATA "psl-kaggle-home"
New-Item -ItemType Directory -Force $neutral | Out-Null

$saved = @{}
foreach ($v in "HOME", "USERPROFILE", "KAGGLE_CONFIG_DIR", "KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY",
               "PYTHONUTF8", "PYTHONIOENCODING") {
    $saved[$v] = [Environment]::GetEnvironmentVariable($v, "Process")
}
try {
    $env:KAGGLE_CONFIG_DIR = $dir
    $env:HOME = $neutral
    $env:USERPROFILE = $neutral
    Remove-Item Env:KAGGLE_API_TOKEN, Env:KAGGLE_USERNAME, Env:KAGGLE_KEY -ErrorAction SilentlyContinue
    $env:PYTHONUTF8 = "1"
    $env:PYTHONIOENCODING = "utf-8"
    python -m kaggle.cli @args
    $code = $LASTEXITCODE
} finally {
    foreach ($v in $saved.Keys) { [Environment]::SetEnvironmentVariable($v, $saved[$v], "Process") }
}
exit $code
