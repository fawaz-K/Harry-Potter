# One-shot local pipeline. Never start two writers for the same experiment.
param([int]$WaitForIngest = 0)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$hp = (Resolve-Path .venv/Scripts/hp.exe).Path
$env:GEMINI_ENABLED = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:QDRANT_URL = 'http://127.0.0.1:6333'
$env:ROOT = 'data'
$env:OMP_NUM_THREADS = '6'
$env:TOKENIZERS_PARALLELISM = 'false'
if ($WaitForIngest) {
    $running = Get-Process -Id $WaitForIngest -ErrorAction SilentlyContinue
    if ($running) {
        if ($running.Path -ne $hp) { throw 'Unexpected process. Check the ingest job before continuing.' }
        Wait-Process -Id $WaitForIngest
    }
}
foreach ($experiment in 'A','B') {
    # Replaying an already completed ingest verifies it and records its manifest.
    & $hp ingest --experiment $experiment
    if ($LASTEXITCODE -ne 0) { throw "Index build failed for $experiment" }
    & $hp inspect --experiment $experiment
    if ($LASTEXITCODE -ne 0) { throw "Verification failed for $experiment" }
    & $hp benchmark evaluation/edition.json --experiment $experiment --split dev
    if ($LASTEXITCODE -ne 0) { Write-Warning "Benchmark failed for $experiment. See data/runs." }
}
