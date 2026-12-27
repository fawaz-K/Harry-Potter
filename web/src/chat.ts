export const providers = {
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
