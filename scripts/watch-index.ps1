# Read-only progress for the local seven-book pipeline. Ctrl+C stops this viewer.
[CmdletBinding()]
param(
    [ValidateRange(1,3600)][int]$Interval = 5,
    [switch]$Once
)
$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$python = Join-Path $project '.venv/Scripts/python.exe'
$base = 'http://127.0.0.1:6333'
$alias = 'hp_semantic'
$checkpoint = @'
import json, sqlite3, sys
with sqlite3.connect("file:data/parents.sqlite?mode=ro", uri=True, timeout=2) as db:
    done = {s for (s,) in db.execute("SELECT source FROM progress WHERE build=?", (sys.argv[1],))}
print(len(done))
'@
Push-Location -LiteralPath $project
try {
    if (!(Test-Path -LiteralPath 'data/parents.sqlite')) { throw 'No local indexing database found.' }
    $identify = @'
from hp_rag.config import Settings
from hp_rag.ingest import load
from hp_rag.storage import build_id
cfg = Settings()
print(build_id(cfg, load(cfg.root / "corpus/manifest.json")[0]))
'@
    $build = $identify | & $python -
    if ($LASTEXITCODE -ne 0) { throw 'Cannot identify the local build.' }
    $books = (Get-Content -LiteralPath data/corpus/manifest.json -Raw -Encoding utf8 | ConvertFrom-Json).books
    $total = ($books | ForEach-Object { $_.chapters.Count } | Measure-Object -Sum).Sum
    $target = if ($build -eq 'hp_semantic__a9093146867620cead3a') { 7530 } else { 0 }
    $samples = @()
    $lastChange = Get-Date
    $previous = -1
    do {
        try {
            $done = $checkpoint | & $python - $build
            if ($LASTEXITCODE -ne 0) { throw 'Could not read the local checkpoint.' }
            $done = [int]$done
            $now = Get-Date
            $collections = (Invoke-RestMethod "$base/collections" -TimeoutSec 5).result.collections
            $line = '{0:HH:mm:ss}  {1}  |  {2}/{3} sections' -f $now,'Semantic',$done,$total
            if ($collections.name -contains $build) {
                $count = (Invoke-RestMethod -Uri "$base/collections/$build/points/count" -Method Post -ContentType 'application/json' -Body '{"exact":true}' -TimeoutSec 10).result.count
                if ($null -eq $count) { throw 'No point count returned.' }
                if ($count -ne $previous) { $lastChange = $now }
                if ($count -lt $previous) { $samples = @() }
                $previous = $count
                $samples = @($samples | Where-Object { $_.Time -ge $now.AddMinutes(-10) })
                $samples += [pscustomobject]@{Time=$now; Count=$count}
                if ($target) {
                    $line += '  |  {0}/{1} chunks ({2:N1}%)' -f $count,$target,(100*$count/$target)
                } else {
                    $line += "  |  $count chunks"
                }
                if ($done -lt $total) {
                    $remaining = $done
                    foreach ($book in $books) {
                        if ($remaining -lt $book.chapters.Count) {
                            $line += '  |  Next checkpoint: book {0}, section {1}' -f $book.book_id,($remaining+1)
                            break
                        }
                        $remaining -= $book.chapters.Count
                    }
                    $elapsed = ($now - $samples[0].Time).TotalMinutes
                    if (($now - $lastChange).TotalMinutes -ge 2) {
                        $line += '  |  No new chunks for 2+ min'
                    } elseif ($elapsed -ge 1 -and $count -gt $samples[0].Count) {
                        $rate = ($count - $samples[0].Count)/$elapsed
                        $line += '  |  {0:N1} chunks/min' -f $rate
                        if ($target -gt $count) {
                            $line += '  |  ETA ~{0:ddd HH:mm}' -f $now.AddMinutes(($target-$count)/$rate)
                        }
                    }
                } else {
                    $published = (Invoke-RestMethod "$base/aliases" -TimeoutSec 5).result.aliases |
                        Where-Object { $_.alias_name -eq $alias -and $_.collection_name -eq $build }
                    if ($published) { Write-Output "$line  |  Verified and published"; break }
                    $line += '  |  Awaiting verification and publication'
                }
            } else {
                $line += '  |  Collection not created yet'
            }
            Write-Output $line
        } catch {
            if ($Once) { throw }
            Write-Warning "Cannot refresh monitor. $($_.Exception.Message)"
        }
        if (!$Once) { Start-Sleep -Seconds $Interval }
    } while (!$Once)
} finally {
    Pop-Location
}
