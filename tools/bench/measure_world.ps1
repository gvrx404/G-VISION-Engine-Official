param([ValidateRange(1,250)][int]$Side = 32, [ValidateRange(1,40)][int]$Laps = 3)

$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location $root
cargo build --locked --release -p gv-world --example traverse_world
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$directory = Join-Path $root ('target/measure-world/' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $directory -Force | Out-Null
$exe = Join-Path $root 'target/release/examples/traverse_world.exe'
$report = Join-Path $directory 'traversal.json'
$errors = Join-Path $directory 'stderr.log'
$process = Start-Process -FilePath $exe -ArgumentList @('--side', "$Side", '--laps', "$Laps", '--prefetch') -WindowStyle Hidden -RedirectStandardOutput $report -RedirectStandardError $errors -PassThru
$peakWorkingSet = 0L
$peakPrivate = 0L
while (-not $process.HasExited) {
    $process.Refresh()
    $peakWorkingSet = [Math]::Max($peakWorkingSet, $process.PeakWorkingSet64)
    $peakPrivate = [Math]::Max($peakPrivate, $process.PrivateMemorySize64)
    Start-Sleep -Milliseconds 250
}
$process.WaitForExit()
if ($process.ExitCode -ne 0) { throw "Traversal failed. See $errors" }
$result = [ordered]@{
    traversal = (Get-Content -Raw $report | ConvertFrom-Json)
    peak_working_set_bytes = $peakWorkingSet
    peak_sampled_private_bytes = $peakPrivate
    machine = 'local-windows'
    notes = 'Process memory sampled during pack generation and traversal. Other workloads may run concurrently.'
}
$result | ConvertTo-Json -Depth 5 | Set-Content -Encoding UTF8 (Join-Path $directory 'memory-report.json')
Write-Output (Join-Path $directory 'memory-report.json')
