import { useEffect, useState } from 'react'

type Report = {
  bytes: Record<string, number>
  total: number
  free: number
  ram_available: number
  storage: string
  colbert_pool: number
  limits_mb: Record<string, number>
  timestamp: number
}

function bytes(n: number) {
  return n >= 2 ** 30 ? (n / 2 ** 30).toFixed(2) + ' GiB' : (n / 2 ** 20).toFixed(1) + ' MiB'
}

function label(key: string) {
  if (!key.startsWith('hp_semantic__')) return key.charAt(0).toUpperCase() + key.slice(1)
  const [, build, mode] = key.split('__')
  return 'Qdrant · ' + (mode || 'fp32').toUpperCase() + ' · ' + build.slice(0, 6)
}

export function Storage() {
  const [report, setReport] = useState<Report>()
  const [error, setError] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    let timer: ReturnType<typeof setTimeout>
    async function refresh() {
      try {
        const response = await fetch('/api/storage', {
          signal: controller.signal,
          cache: 'no-store',
        })
        if (!response.ok) throw Error()
        const next: Report = await response.json()
        if (!controller.signal.aborted) {
          setReport(next)
          setError(false)
        }
      } catch {
        if (!controller.signal.aborted) setError(true)
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(refresh, 30000)
      }
    }
    void refresh()
    return () => {
      controller.abort()
      clearTimeout(timer)
    }
  }, [])
  return (
    <section className="storage-report">
      <h3>Local storage</h3>
      {error && <p>Could not refresh storage usage.</p>}
      {!error && !report && <p>Measuring local files…</p>}
      {report && (
        <>
          <div>
            <strong>{bytes(report.total)} tracked</strong>
            <span>{bytes(report.free)} free</span>
          </div>
          <p>
            {report.storage.toUpperCase()} ·{' '}
            {report.colbert_pool ? 'ColBERT on top ' + report.colbert_pool : 'Full ColBERT search'}{' '}
            · {bytes(report.ram_available)} RAM available
          </p>
          {Object.entries(report.bytes)
            .filter(([, value]) => value > 0)
            .sort((a, b) => b[1] - a[1])
            .map(([name, value]) => (
              <div key={name}>
                <span>{label(name)}</span>
                <span>{bytes(value)}</span>
                <meter min={0} max={report.total || 1} value={value} aria-label={label(name)} />
              </div>
            ))}
          <p>
            Cache limits ·{' '}
            {Object.entries(report.limits_mb)
              .map(([name, value]) => name + ' ' + value + ' MiB')
              .join(' · ')}
          </p>
          <small>
            Local file sizes as of {new Date(report.timestamp * 1000).toLocaleTimeString()}.
            Refreshes every 30 seconds.
          </small>
        </>
      )}
    </section>
  )
}
