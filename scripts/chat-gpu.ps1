# Use the GPU environment for this chat only. Leave .env and the parent shell alone.
[CmdletBinding()]
param([string]$Thread)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv-gpu\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Missing .venv-gpu. Follow the GPU setup in README.md.'
}
$cliArgs = @('chat')
if ($Thread) { $cliArgs += @('--thread', $Thread) }

# Keep the CUDA check and chat in one Python process so torch loads only once.
$startChat = @'
import os

os.environ['DEVICE'] = 'cuda:0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ.setdefault('OMP_NUM_THREADS', '6')
import torch

if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Check the NVIDIA driver and .venv-gpu PyTorch build.')
from hp_rag.cli import main

print('BGE encoder and reranker on', torch.cuda.get_device_name(0), '| Semantic parent-child')
main()
'@
Push-Location -LiteralPath $root
try {
    & $python -c $startChat @cliArgs
    if ($LASTEXITCODE -ne 0) { throw "GPU chat exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
}
