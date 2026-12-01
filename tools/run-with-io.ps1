# Run a command while sampling available RAM, hard page reads and disk read throughput once per second.
# Uses the WMI perf classes, which have the same names on every Windows display language.
#
#   powershell -File tools\run-with-io.ps1 -Csv bench\raw\run.csv -Exe C:\path\llama-bench.exe -ArgList "-m model.gguf ..."
param(
    [Parameter(Mandatory = $true)][string]$Csv,
    [Parameter(Mandatory = $true)][string]$Exe,
    [string]$ArgList = ""
)

$exe = $Exe
$cmdArgs = $ArgList
$out = [IO.Path]::ChangeExtension($Csv, ".out.txt")
New-Item -ItemType Directory -Force (Split-Path $Csv) | Out-Null

$proc = Start-Process -FilePath $exe -ArgumentList $cmdArgs -NoNewWindow -PassThru -RedirectStandardOutput $out `
    -RedirectStandardError ([IO.Path]::ChangeExtension($Csv, ".err.txt"))
$t0 = Get-Date
$rows = @()
while (-not $proc.HasExited) {
    $mem = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $disk = Get-CimInstance Win32_PerfFormattedData_PerfDisk_PhysicalDisk -Filter "Name='_Total'"
    $rows += [pscustomobject]@{
        t_s          = [math]::Round(((Get-Date) - $t0).TotalSeconds, 1)
        avail_mb     = $mem.AvailableMBytes
        page_reads_s = $mem.PageReadsPersec
        disk_read_mb_s = [math]::Round($disk.DiskReadBytesPersec / 1MB, 1)
    }
    Start-Sleep -Milliseconds 1000
}
$rows | Export-Csv -NoTypeInformation -Path $Csv
$gb = ($rows | Measure-Object disk_read_mb_s -Sum).Sum / 1024
"exit={0} seconds={1:N0} samples={2} disk_read_total~{3:N1} GB min_avail_mb={4}" -f $proc.ExitCode,
    ((Get-Date) - $t0).TotalSeconds, $rows.Count, $gb, ($rows | Measure-Object avail_mb -Minimum).Minimum
