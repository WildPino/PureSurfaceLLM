# Builds the reference llama.cpp (CPU + Adreno OpenCL) natively for Windows on ARM64.
#
# Layout (outside this repo):  C:\Develop\ext\{llama.cpp, OpenCL-Headers, OpenCL-ICD-Loader, opencl}
# Requires: VS 2022+ (MSVC ARM64 libs), LLVM for woa64 (clang), CMake, Ninja.
#
# Usage:  powershell -ExecutionPolicy Bypass -File tools\build-llamacpp.ps1 [-Ext C:\Develop\ext] [-NoOpenCL]

param(
    [string]$Ext = "C:\Develop\ext",
    [switch]$NoOpenCL
)
$ErrorActionPreference = "Stop"

# Import the MSVC ARM64 environment so clang finds the Windows SDK and CRT.
$vcvars = Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvarsarm64.bat" |
    Select-Object -First 1 -ExpandProperty FullName
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
$env:Path = "C:\Program Files\LLVM\bin;" + $env:Path + ";" +
    [Environment]::GetEnvironmentVariable('Path', 'User')

$prefix = Join-Path $Ext "opencl"

if (-not $NoOpenCL) {
    foreach ($proj in "OpenCL-Headers", "OpenCL-ICD-Loader") {
        $src = Join-Path $Ext $proj
        $bld = Join-Path $src "build"
        $extra = @()
        if ($proj -eq "OpenCL-Headers") {
            $extra = "-DBUILD_TESTING=OFF", "-DOPENCL_HEADERS_BUILD_TESTING=OFF", "-DOPENCL_HEADERS_BUILD_CXX_TESTS=OFF"
        }
        cmake -S $src -B $bld -G Ninja -DCMAKE_BUILD_TYPE=Release `
            -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_INSTALL_PREFIX="$prefix" @extra
        cmake --build $bld --target install
    }
}

$llama = Join-Path $Ext "llama.cpp"
$build = Join-Path $llama "build"
$opencl = if ($NoOpenCL) { "OFF" } else { "ON" }
cmake -S $llama -B $build -G Ninja `
    -DCMAKE_TOOLCHAIN_FILE="$llama\cmake\arm64-windows-llvm.cmake" `
    -DCMAKE_BUILD_TYPE=Release `
    -DCMAKE_PREFIX_PATH="$prefix" `
    -DBUILD_SHARED_LIBS=OFF `
    -DGGML_OPENCL=$opencl `
    -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF `
    -DGGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF `
    -DLLAMA_CURL=OFF
cmake --build $build --target llama-bench llama-cli llama-perplexity llama-server

# clang links ggml's OpenMP against MSVC's LLVM OpenMP runtime; ship it next to the binaries.
$omp = Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\debug_nonredist\arm64" `
    -Recurse -Filter "libomp140.aarch64.dll" | Select-Object -First 1 -ExpandProperty FullName
Copy-Item $omp (Join-Path $build "bin") -Force
Write-Host "Built into $build\bin"
