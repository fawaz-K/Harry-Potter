$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$binary = Join-Path $root '.runtime/server/qdrant.exe'
$storage = Join-Path $root '.runtime/local'
if (!(Test-Path -LiteralPath $binary)) { throw 'Place Qdrant 1.17.0 in .runtime/server/qdrant.exe. See README.md.' }
if (Get-NetTCPConnection -LocalPort 6333,6334 -State Listen -ErrorAction SilentlyContinue) {
    throw 'A service already occupies port 6333 or 6334. Check the existing Qdrant instance.'
}
New-Item -ItemType Directory -Force -Path $storage | Out-Null
$env:QDRANT__SERVICE__HOST = '127.0.0.1'
$env:QDRANT__SERVICE__HTTP_PORT = '6333'
$env:QDRANT__SERVICE__GRPC_PORT = '6334'
$env:QDRANT__TELEMETRY_DISABLED = 'true'
$server = Start-Process -FilePath $binary -WorkingDirectory $storage -WindowStyle Hidden -PassThru
Start-Sleep -Seconds 2
if ($server.HasExited) { throw 'Qdrant exited during startup.' }
Invoke-RestMethod http://127.0.0.1:6333
