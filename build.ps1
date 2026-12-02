# Builds the native tools of this repo with clang for Windows on ARM64 (MSVC ARM64 libraries and Windows SDK).
#
#   powershell -ExecutionPolicy Bypass -File build.ps1 [engine|dump|all] [-Ext C:\Develop\ext]
#
# engine: the PureSurface engine (engine\*.c) -> build\psl.exe
# dump:   the llama.cpp reference dumper (tools\llama-dump) -> build\llama-dump.exe, links the static llama.cpp
#         build made by tools\build-llamacpp.ps1
param(
    [string]$Target = "engine",
    [string]$Ext = "C:\Develop\ext",
    [switch]$Debug
)
$ErrorActionPreference = "Stop"

$vcvars = Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvarsarm64.bat" |
    Select-Object -First 1 -ExpandProperty FullName
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
$env:Path = "C:\Program Files\LLVM\bin;" + $env:Path

$root = $PSScriptRoot
$out = Join-Path $root "build"
New-Item -ItemType Directory -Force $out | Out-Null
$arch = @("--target=arm64-pc-windows-msvc", "-march=armv8.7-a+fp16+dotprod+i8mm", "-fms-runtime-lib=dll")
$opt = if ($Debug) { @("-O0", "-g") } else { @("-O3", "-g") }

function Invoke-Checked([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "$exe failed with exit code $LASTEXITCODE" }
}

if ($Target -in "engine", "all") {
    $src = Get-ChildItem (Join-Path $root "engine") -Filter *.c | ForEach-Object FullName
    Invoke-Checked "clang" ($arch + $opt + @("-std=c11", "-Wall", "-Wextra", "-Wno-unused-parameter", "-Wno-missing-field-initializers",
        "-D_CRT_SECURE_NO_WARNINGS", "-fuse-ld=lld") + $src + @("-o", (Join-Path $out "psl.exe")))
    Write-Host "built build\psl.exe"
}

if ($Target -in "dump", "all") {
    $llama = Join-Path $Ext "llama.cpp"
    $b = Join-Path $llama "build"
    $libs = @("src\llama.lib", "ggml\src\ggml.lib", "ggml\src\ggml-cpu.lib", "ggml\src\ggml-opencl\ggml-opencl.lib",
        "ggml\src\ggml-base.lib") | ForEach-Object { Join-Path $b $_ }
    $omp = Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Tools\MSVC\*\lib\arm64\libomp.lib" |
        Select-Object -First 1 -ExpandProperty FullName
    Invoke-Checked "clang++" ($arch + @("-O2", "-std=c++17", "-Wno-deprecated-declarations", "-D_CRT_SECURE_NO_WARNINGS", "-fuse-ld=lld",
        "-I", (Join-Path $llama "include"), "-I", (Join-Path $llama "ggml\include"),
        (Join-Path $root "tools\llama-dump\llama-dump.cpp"), "-o", (Join-Path $out "llama-dump.exe")) + $libs +
        @((Join-Path $Ext "opencl\lib\OpenCL.lib"), $omp, "-ladvapi32"))
    Copy-Item (Join-Path $b "bin\libomp140.aarch64.dll") $out -Force
    Write-Host "built build\llama-dump.exe"
}
