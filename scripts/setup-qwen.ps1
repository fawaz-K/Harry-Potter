[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
nvidia-smi
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    winget install --id Ollama.Ollama --exact --source winget
    if ($LASTEXITCODE) { throw 'Install Ollama from https://ollama.com/download/windows and retry.' }
    $env:Path += ";$env:LOCALAPPDATA\Programs\Ollama"
}
$env:OLLAMA_HOST = '127.0.0.1:11434'
try {
    Invoke-RestMethod http://127.0.0.1:11434/api/version -TimeoutSec 3
} catch {
    $env:OLLAMA_NO_CLOUD = '1'
    Start-Process -FilePath ollama -ArgumentList 'serve' -WindowStyle Hidden
    Start-Sleep -Seconds 5
    Invoke-RestMethod http://127.0.0.1:11434/api/version
}
$model = 'qwen3.5:4b-q4_K_M'
if ((Invoke-RestMethod http://127.0.0.1:11434/api/tags).models.name -notcontains $model) {
    ollama pull $model
    if ($LASTEXITCODE) { throw 'Ollama pull failed.' }
}
& .\.venv\Scripts\python.exe scripts/probe-ollama.py --model $model
if ($LASTEXITCODE) { throw 'Local benchmark failed.' }
