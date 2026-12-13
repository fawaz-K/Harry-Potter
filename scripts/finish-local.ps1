# One-shot local pipeline. Run only one writer at a time.
[CmdletBinding()]
param(
    [int]$WaitForIngest = 0,
    [ValidateSet('cpu','cuda:0')][string]$Device = 'cpu'
)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$venv = if ($Device -eq 'cuda:0') { '.venv-gpu' } else { '.venv' }
$cli = (Resolve-Path "$venv/Scripts/hp-rag.exe").Path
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
        if ($running.Path -ne $cli) { throw 'Unexpected process. Check the ingest job before continuing.' }
        Wait-Process -Id $WaitForIngest
    }
}
& $cli ingest
if ($LASTEXITCODE -ne 0) { throw 'Semantic indexing failed.' }
& $cli inspect
if ($LASTEXITCODE -ne 0) { throw 'Index verification failed.' }
