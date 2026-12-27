param([switch]$ReuseExisting)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$binary = Join-Path $root '.runtime/server/qdrant.exe'
$storage = Join-Path $root '.runtime/local'
$ports = [System.Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners().Port
$server = $null
if ($ReuseExisting -and $ports -contains 6333) {
    Write-Output 'Checking the existing service on 127.0.0.1 port 6333.'
} elseif ($ports -contains 6333 -or $ports -contains 6334) {
    throw 'A service already occupies port 6333 or 6334. Check the existing Qdrant instance.'
} else {
    if (!(Test-Path -LiteralPath $binary)) { throw 'Place Qdrant 1.17.0 in .runtime/server/qdrant.exe. See README.md.' }
    if (Get-Process -Name qdrant -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $binary }) {
        throw 'Project Qdrant is already starting. Wait for it to listen before retrying.'
    }
    New-Item -ItemType Directory -Force -Path $storage | Out-Null
    $env:QDRANT__SERVICE__HOST = '127.0.0.1'
    $env:QDRANT__SERVICE__HTTP_PORT = '6333'
    $env:QDRANT__SERVICE__GRPC_PORT = '6334'
    $env:QDRANT__TELEMETRY_DISABLED = 'true'
    $server = Start-Process -FilePath $binary -WorkingDirectory $storage -WindowStyle Hidden -PassThru
    Write-Output "Waiting for Qdrant PID $($server.Id)"
}
$deadline = (Get-Date).AddSeconds(120)
do {
    if ($server -and $server.HasExited) { throw "Qdrant exited during startup with code $($server.ExitCode)." }
    try {
        $info = Invoke-RestMethod 'http://127.0.0.1:6333/' -TimeoutSec 3 -MaximumRedirection 0
        $null = Invoke-RestMethod 'http://127.0.0.1:6333/readyz' -TimeoutSec 3 -MaximumRedirection 0
    } catch {
        $failure = $_.Exception.Message
        Start-Sleep -Milliseconds 500
        continue
    }
    if ($info.version -ne '1.17.0' -or $info.title -notmatch 'qdrant') { throw 'Expected Qdrant 1.17.0 on port 6333.' }
    Write-Output $info
    return
} while ((Get-Date) -lt $deadline)
throw "Qdrant did not become ready within 120 seconds. $failure"
