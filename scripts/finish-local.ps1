# One-shot local pipeline. Never start two writers for the same experiment.
param(
    [int]$WaitForIngest = 0,
    [ValidateSet('cpu','cuda:0')][string]$Device = 'cpu'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$venv = if ($Device -eq 'cuda:0') { '.venv-gpu' } else { '.venv' }
$hp = (Resolve-Path "$venv/Scripts/hp.exe").Path
$env:DEVICE = $Device
$env:GEMINI_ENABLED = 'false'
$env:HF_HUB_OFFLINE = '1'
$env:QDRANT_URL = 'http://127.0.0.1:6333'
$env:ROOT = 'data'
$env:OMP_NUM_THREADS = '6'
$env:TOKENIZERS_PARALLELISM = 'false'
if ($Device -eq 'cuda:0') {
    $python = (Resolve-Path "$venv/Scripts/python.exe").Path
    & $python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { throw 'CUDA preflight failed. No index changes made.' }
}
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
