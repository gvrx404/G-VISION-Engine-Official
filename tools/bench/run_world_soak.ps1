param(
    [int]$Laps = 35,
    [int]$WaitForProcessId = 0
)

if ($Laps -lt 1 -or $Laps -gt 40) { throw 'Laps must be between 1 and 40.' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location $root
if ($WaitForProcessId -gt 0) {
    Wait-Process -Id $WaitForProcessId -ErrorAction SilentlyContinue
}
cargo build --locked --release -p gv-world --example world_soak
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$directory = Join-Path $root "target/soak/$stamp"
New-Item -ItemType Directory -Path $directory -Force | Out-Null
Write-Output "Soak output: $directory"
$env:GV_TRAVERSAL_LOG = Join-Path $directory 'progress.log'
& (Join-Path $root 'target/release/examples/world_soak.exe') --prefetch --laps $Laps 1> (Join-Path $directory 'report.json') 2> (Join-Path $directory 'stderr.log')
exit $LASTEXITCODE
