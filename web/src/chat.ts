export const providers = {
  colab: 'Free Colab',
  qwen: 'Local Qwen',
  ollama: 'Ollama',
  gemini: 'Google Gemini',
  openai: 'OpenAI',
  groq: 'Groq',
  nvidia: 'NVIDIA Nemotron',
}
export const modes = {
  auto: 'Automatic routing',
  hybrid: 'Hybrid only',
  raptor: 'Hybrid + RAPTOR',
  graph: 'Hybrid + GraphRAG',
  both: 'Hybrid + RAPTOR + GraphRAG',
}
export type Provider = keyof typeof providers
export type Mode = keyof typeof modes
export type Config = {
  performance_profile: string
  profiles: Record<Provider, { model: string; enabled: boolean }>
  default: Provider
  graph: boolean
  raptor: boolean
  sample: number
  overrides: Record<string, string>
  speech?: boolean
}
export type Status = 'running' | 'pending' | 'completed' | 'skipped' | 'failed'
export type Source = {
  id: string
  book_title: string
  book_id: number
  chapter_title: string
  chapter_number: number
  start: number
  end: number
  text: string
}
type Result = {
  answer: string
  failure?: string
  verified: boolean
  insufficient_evidence: boolean
  sources: Source[]
  evidence: Source[]
}
type Summary = {
  performance?: {
    profile?: string
    answered_by?: string
    llm_requests?: { stage: string; provider: string }[]
    resource_wait_s?: number
    embed_device?: string
    embed_precision?: string
    rerank_device?: string
    rerank_precision?: string
    raptor_lookup_s?: number
    graph_lookup_s?: number
    native_query_s?: number
    selected?: string[]
    cited?: string[]
    pair_hits?: number
    answer_hits?: number
    search_hits?: number
    pairs_evaluated?: number
    llm_load_s?: number
    llm_decode_s?: number
    llm_prompt_s?: number
    embed_compute_s?: number
    rerank_compute_s?: number
  }
  passages: number
  strategies: string[]
  retrieve: number | null
  rerank: number | null
  generate: number | null
  first_token: number | null
}
export type TraceEvent = {
  request_id: string
  conversation_id: string
  stage: string
  event: string
  status: Status
  timestamp: string
  duration: number
  metadata: Record<string, unknown> & {
    result?: Result
    summary?: Summary
    draft?: string
  }
}
export type Turn = {
  id: string
  question: string
  time: number
  provider: Provider
  model: string
  events: TraceEvent[]
  draft?: string
  error?: string
}
export type Conversation = { id: string; turns: Turn[] }

// Reuse only the last prepared context. Never export the entire event stream or history.
export function colabBatch(turn: Turn) {
  const rows = turn.events.findLast((e) => e.stage === 'optimize' && e.status === 'completed')
    ?.metadata.passages
  if (!Array.isArray(rows) || !rows.length) return
  // Context is grouped by source. Give each book a slot before repeating a book.
  const groups = new Map<number, Source[]>()
  for (const row of rows as Source[]) {
    if (!row?.text || !row.book_id || !row.chapter_number) continue
    if (!groups.has(row.book_id)) groups.set(row.book_id, [])
    groups.get(row.book_id)!.push(row)
  }
  const evidence = []
  while (groups.size && evidence.length < 8) {
    for (const [book, group] of groups) {
      const { chapter_number, start, end, text } = group.shift()!
      evidence.push({
        id: 'E' + (evidence.length + 1),
        source: `b${book}:c${chapter_number}`,
        start,
        end,
        text,
      })
      if (!group.length) groups.delete(book)
      if (evidence.length === 8) break
    }
  }
  if (evidence.length) return { question: turn.question, evidence }
}

export function downloadBatch(batch: NonNullable<ReturnType<typeof colabBatch>>, id: string) {
  const link = document.createElement('a')
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(batch, null, 2)], { type: 'application/json' }),
  )
  link.download = `evidence-${id.slice(0, 8)}.json`
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

export function colabText(batch: NonNullable<ReturnType<typeof colabBatch>>) {
  return 'HP-RAG/1 ' + JSON.stringify(batch)
}

export async function copyForColab(turn: Turn | Promise<Turn>) {
  try {
    if (turn instanceof Promise) {
      // Start the write during Send's user gesture. Resolve its data after retrieval.
      if (!window.ClipboardItem || !navigator.clipboard?.write) return false
      const data = turn.then((ready) => {
        const batch = colabBatch(ready)
        if (!document.hasFocus() || !batch || ready.events.at(-1)?.metadata.result?.failure)
          throw Error('No active Colab transfer')
        return new Blob([colabText(batch)], { type: 'text/plain' })
      })
      // Some browsers reject write() before consuming the deferred item.
      data.catch(() => {})
      await navigator.clipboard.write([new ClipboardItem({ 'text/plain': data })])
    } else {
      const batch = colabBatch(turn)
      if (!batch) return false
      await navigator.clipboard.writeText(colabText(batch))
    }
    return true
  } catch {
    return false
  }
}

export const seconds = (v: number | null) =>
  v == null ? '—' : v < 0.01 ? '<0.01 s' : v.toFixed(2) + ' s'
export const strategyName = (key: string) =>
  ({ hybrid: 'Hybrid', graph: 'GraphRAG', raptor: 'RAPTOR' })[key] || key

export async function ask(
  turn: Turn,
  conversation_id: string,
  strategy: Mode,
  update: (t: Turn) => void,
  performance_profile?: string,
) {
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      conversation_id,
      question: turn.question,
      provider: turn.provider,
      strategy,
      performance_profile,
    }),
  })
  if (!response.ok || !response.body) {
    const data = await response.json().catch(() => ({}))
    throw Error(
      typeof data.detail === 'string'
        ? data.detail
        : 'Unable to start the request. Check the backend.',
    )
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let buffer = '',
    request = ''
  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += value
    const lines = buffer.split('\n')
    buffer = lines.pop()!
    for (const line of lines) {
      if (!line.startsWith('data:')) continue
      const e: TraceEvent = JSON.parse(line.slice(5))
      if (e.conversation_id !== conversation_id) continue
      if (!request && e.event === 'pipeline_started') request = e.request_id
      if (e.request_id !== request) continue
      if (e.event === 'answer_token') turn = { ...turn, draft: e.metadata.draft }
      else {
        const clear =
          (e.stage === 'generate' && e.event === 'stage_started') ||
          (e.stage === 'verify' && e.metadata.verified === false) ||
          e.stage === 'pipeline'
        turn = {
          ...turn,
          time: e.event === 'pipeline_started' ? Date.parse(e.timestamp) : turn.time,
          events: [...turn.events, e],
          draft: clear ? undefined : turn.draft,
        }
      }
      update(turn)
      if (e.metadata.result) return
    }
  }
  throw Error('Connection lost before the final answer. Check the server and retry.')
}
