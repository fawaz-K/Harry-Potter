# Resume the seven-book build. This script never runs base ingestion.
[CmdletBinding()]
param([switch]$Background, [switch]$Benchmark)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv\Scripts\python.exe'
$logFolder = Join-Path $project 'data\runs'
New-Item -ItemType Directory -Force -Path $logFolder | Out-Null
$log = Join-Path $logFolder ('index-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
$arguments = @('-u', 'scripts/index_local.py')
if ($Benchmark) { $arguments += '--benchmark' }
Push-Location -LiteralPath $project
try {
    if ($Background) {
        $job = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $project -PassThru -WindowStyle Hidden -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.log"
        Write-Output "PID $($job.Id) | Progress $log.log | Results $log.out"
    } else {
        & $python @arguments
        if ($LASTEXITCODE) { throw 'Index interrupted. Review the error and rerun to resume.' }
    }
} finally {
    Pop-Location
}
