$workspaceRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location $workspaceRoot
cargo build --locked --release -p gv-editor --features native --example delivery_route_profile
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$runDirectory = Join-Path $workspaceRoot ('target/delivery-route-profile/' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
New-Item -ItemType Directory -Path $runDirectory -Force | Out-Null
$profileExe = Join-Path $workspaceRoot 'target/release/examples/delivery_route_profile.exe'
$projectPath = Join-Path $workspaceRoot 'Game-engine/Delivery-Slice'
$profileOutput = Join-Path $runDirectory 'profile.txt'
$profileErrors = Join-Path $runDirectory 'stderr.log'
$profileProcess = Start-Process -FilePath $profileExe -ArgumentList @($projectPath) -WorkingDirectory $workspaceRoot `
    -WindowStyle Hidden -RedirectStandardOutput $profileOutput -RedirectStandardError $profileErrors -PassThru
$peakWorkingSet = 0L
$peakSampledPrivate = 0L
while (-not $profileProcess.HasExited) {
    $profileProcess.Refresh()
    $peakWorkingSet = [Math]::Max($peakWorkingSet, $profileProcess.PeakWorkingSet64)
    $peakSampledPrivate = [Math]::Max($peakSampledPrivate, $profileProcess.PrivateMemorySize64)
    Start-Sleep -Milliseconds 50
}
$profileProcess.WaitForExit()
$profileProcess.Refresh()
$peakWorkingSet = [Math]::Max($peakWorkingSet, $profileProcess.PeakWorkingSet64)
$peakSampledPrivate = [Math]::Max($peakSampledPrivate, $profileProcess.PrivateMemorySize64)
if ($profileProcess.ExitCode -ne 0) { throw "Route profile failed. See $profileErrors" }

$report = [ordered]@{
    route_profile = Get-Content -Raw $profileOutput
    peak_working_set_bytes = $peakWorkingSet
    peak_sampled_private_bytes = $peakSampledPrivate
    private_sample_interval_ms = 50
    machine = 'local-windows'
    notes = 'Working set is the OS process high-water mark; private bytes are sampled during the run. Other workloads may run concurrently.'
}
$reportPath = Join-Path $runDirectory 'memory-report.json'
$report | ConvertTo-Json -Depth 4 | Set-Content -Encoding UTF8 $reportPath
Write-Output $reportPath
Get-Content -Raw $profileOutput
Write-Output "Peak process working set: $peakWorkingSet bytes"
Write-Output "Peak sampled private bytes: $peakSampledPrivate bytes"
