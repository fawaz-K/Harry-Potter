import { useEffect, useRef, useState, type Dispatch, type SetStateAction } from 'react'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {
  AlertCircle,
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  Clock3,
  Copy,
  Download,
  GitFork,
  History,
  LoaderCircle,
  MessageSquareText,
  Network,
  PanelRightOpen,
  ScrollText,
  SendHorizontal,
  UserRound,
  Workflow,
  Volume2,
  Mic as Mic2,
  Square,
} from 'lucide-react'
import {
  colabBatch,
  colabText,
  copyForColab,
  downloadBatch,
  modes,
  seconds,
  strategyName,
  type Mode,
  type Source,
  type Turn,
} from './chat'
import { Archivist, poseOf } from './Archivist'
import { Grounds } from './Grounds'
import { spoken, VoiceChat } from './VoiceChat'

export function ModeSelector({
  mode,
  change,
  disabled,
}: {
  mode: Mode
  change: (m: Mode) => void
  disabled: boolean
}) {
  return (
    <label className="mode">
      <GitFork size={16} />
      {modes[mode]}
      <ChevronDown size={15} />
      <select
        aria-label="Retrieval strategy"
        disabled={disabled}
        value={mode}
        onChange={(e) => change(e.target.value as Mode)}
      >
        {Object.entries(modes).map(([k, v]) => (
          <option value={k} key={k}>
            {v}
          </option>
        ))}
      </select>
    </label>
  )
}

function Mic({ add }: { add: (text: string) => void }) {
  const [state, setState] = useState<'idle' | 'starting' | 'recording' | 'transcribing'>('idle')
  const [failed, setFailed] = useState('')
  const recorder = useRef<MediaRecorder>(null)
  const alive = useRef(true)
  function release() {
    recorder.current?.stream.getTracks().forEach((t) => t.stop())
  }
  useEffect(() => {
    alive.current = true
    return () => {
      alive.current = false
      release()
    }
  }, [])
  async function transcribe(audio: Blob) {
    setState('transcribing')
    try {
      const response = await fetch('/api/transcribe', {
        method: 'POST',
        headers: { 'Content-Type': audio.type },
        body: audio,
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail)
      if (!data.text) throw new Error('No speech heard.')
      add(data.text)
    } catch (err) {
      setFailed((err as Error).message || 'Could not transcribe.')
    } finally {
      setState('idle')
    }
  }
  async function start() {
    setFailed('')
    // Disables the button while the permission prompt is open: one recorder at a time.
    setState('starting')
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      if (!alive.current) return stream.getTracks().forEach((t) => t.stop())
      const media = new MediaRecorder(stream)
      const chunks: Blob[] = []
      // A forgotten microphone must not record, or bill, forever.
      const limit = setTimeout(() => media.stop(), 60_000)
      media.ondataavailable = (e) => chunks.push(e.data)
      media.onstop = () => {
        clearTimeout(limit)
        release()
        // Leaving the chat discards the recording instead of uploading it.
        if (alive.current) transcribe(new Blob(chunks, { type: media.mimeType }))
      }
      recorder.current = media
      media.start()
      setState('recording')
    } catch {
      setState('idle')
      setFailed('Microphone unavailable. Allow access and retry.')
    }
  }
  const recording = state === 'recording'
  return (
    <>
      {failed && <span role="status">{failed}</span>}
      <button
        type="button"
        className={recording ? 'recording' : ''}
        aria-pressed={recording}
        disabled={state === 'starting' || state === 'transcribing'}
        onClick={recording ? () => recorder.current?.stop() : start}
        title={recording ? 'Stop recording' : 'Speak a question (sends audio to ElevenLabs)'}
      >
        {state === 'transcribing' ? (
          <LoaderCircle className="spin" />
        ) : recording ? (
          <Square />
        ) : (
          <Mic2 />
        )}
      </button>
    </>
  )
}

export function Composer({
  speech,
  speak,
  send,
  busy,
  mode,
  change,
  value,
  setValue,
}: {
  speech?: boolean
  speak: (text: string) => Promise<Turn | undefined>
  send: (text: string) => void
  busy: boolean
  mode: Mode
  change: (m: Mode) => void
  value: string
  setValue: Dispatch<SetStateAction<string>>
}) {
  const ref = useRef<HTMLTextAreaElement>(null)
  const [talking, setTalking] = useState(false)
  useEffect(() => {
    if (ref.current) {
      ref.current.style.height = 'auto'
      ref.current.style.height = ref.current.scrollHeight + 'px'
    }
  }, [value])
  useEffect(() => {
    if (value) ref.current?.focus()
  }, [value])
  return (
    <form
      className="composer"
      onSubmit={(e) => {
        e.preventDefault()
        if (!busy && value.trim()) {
          send(value.trim())
          setValue('')
        }
      }}
    >
      <textarea
        rows={1}
        ref={ref}
        aria-label="Question"
        value={value}
        onChange={(e) => setValue(e.target.value)}
        maxLength={4000}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault()
            e.currentTarget.form?.requestSubmit()
          }
        }}
        placeholder="Ask about the Harry Potter books…"
      />
      <div className="bar">
        <ModeSelector mode={mode} change={change} disabled={busy} />
        {speech && <VoiceChat on={talking} toggle={setTalking} busy={busy} send={speak} />}
        {speech && !talking && (
          <Mic add={(text) => setValue((v) => (v ? v + ' ' + text : text).slice(0, 4000))} />
        )}
        <button
          type="submit"
          className={speech ? 'primary' : 'primary push'}
          disabled={busy || !value.trim()}
          title="Send question"
        >
          {busy ? <LoaderCircle className="spin" /> : <SendHorizontal />}
        </button>
      </div>
    </form>
  )
}

// The companion on the composer: watches typing, thinks while searching, talks while answering.
function Companion({ turn, typed, busy }: { turn?: Turn; typed: string; busy: boolean }) {
  const done = !!(turn?.error || turn?.events.at(-1)?.metadata.result)
  const waiting = useRef('')
  const [speaking, speak] = useState(false)
  useEffect(() => {
    if (!turn) return
    if (!done) waiting.current = turn.id
    if (!done || waiting.current !== turn.id) return speak(false)
    speak(true)
    const timer = setTimeout(() => speak(false), 5000)
    return () => clearTimeout(timer)
  }, [turn?.id, done])
  const working = busy && !!turn && !done
  const face =
    speaking || (working && turn.draft) ? 'talk' : working ? 'think' : typed ? 'watch' : undefined
  return (
    <div className="stage" aria-hidden="true">
      <div className={'buddy ' + (face || 'rest')}>
        {face === 'think' && <span className="thought">…</span>}
        <Archivist
          face={face}
          look={(Math.floor(typed.length / 12) % 3) - 1}
          pose={face ? 'idle' : poseOf(turn)}
        />
      </div>
    </div>
  )
}
const suggestions = [
  [UserRound, 'In book 3, who teaches Harry the Patronus Charm?'],
  [Network, 'How are Snape, Lily and Harry connected?'],
  [ScrollText, 'Compare the opening settings of books 1 and 5.'],
] as const
function Welcome({ choose }: { choose: (s: string) => void }) {
  return (
    <div className="welcome">
      <Grounds className="hero" />
      <h1>Explore the seven books</h1>
      <p>Ask a question to see the answer, its sources and the live workflow.</p>
      <div className="suggestions">
        {suggestions.map(([Icon, text]) => (
          <button key={text} onClick={() => choose(text)}>
            <Icon />
            <span>{text}</span>
            <ArrowUpRight />
          </button>
        ))}
      </div>
    </div>
  )
}
const time = (ms: number) =>
  new Date(ms).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })
const working: Record<string, string> = {
  question: 'Opening the index',
  analyze: 'Understanding your question',
  route: 'Choosing a search',
  encode: 'Encoding queries',
  hybrid: 'Searching the books',
  raptor: 'Searching summaries',
  graph: 'Exploring connections',
  aggregate: 'Combining passages',
  rerank: 'Reranking passages',
  optimize: 'Building context',
  assess: 'Checking evidence',
  generate: 'Drafting an answer',
  verify: 'Verifying citations',
  correct: 'Refining the search',
}

type RetrievedChunk = {
  id?: string
  query?: string
  book?: number
  chapter?: number
  title?: string
  excerpt?: string
  score?: number
  rerank?: number
}

function EvidenceReview({ turn }: { turn: Turn }) {
  const selected = new Map<string, Source>()
  const searches: { stage: string; chunks: RetrievedChunk[] }[] = []
  const assessments: unknown[] = []
  const rejections: unknown[] = []
  for (const event of turn.events) {
    if (event.event !== 'stage_completed') continue
    if (event.stage === 'optimize' && Array.isArray(event.metadata.passages)) {
      for (const row of event.metadata.passages as Source[]) selected.set(row.id, row)
    }
    if (
      ['hybrid', 'raptor', 'graph'].includes(event.stage) &&
      Array.isArray(event.metadata.candidates)
    ) {
      searches.push({
        stage: event.stage,
        chunks: event.metadata.candidates as RetrievedChunk[],
      })
    }
    if (event.stage === 'assess' && event.metadata.assessments) {
      assessments.push(event.metadata.assessments)
    }
    if (event.stage === 'verify' && Array.isArray(event.metadata.rejections)) {
      rejections.push(...event.metadata.rejections)
    }
  }
  if (!selected.size && !searches.length && !assessments.length && !rejections.length) return null
  return (
    <details className="source">
      <summary>
        <BookOpen /> Retrieved evidence · {selected.size} selected passages <ChevronDown />
      </summary>
      <p>
        Selected passages are the context given to the model. Search candidates may include passages
        that were not selected or verified.
      </p>
      {[...selected.values()].map((row) => (
        <details className="source" key={row.id}>
          <summary>
            {row.book_title} · Ch. {row.chapter_number} · {row.id} <ChevronDown />
          </summary>
          <blockquote>{row.text}</blockquote>
          <small>
            Characters {row.start}–{row.end}
          </small>
        </details>
      ))}
      {searches.map(({ stage, chunks }, index) => (
        <details className="source" key={stage + index}>
          <summary>
            {strategyName(stage)} search · {chunks.length} candidates <ChevronDown />
          </summary>
          {chunks.map((chunk, i) => (
            <blockquote key={i}>
              <strong>
                Book {chunk.book} · Ch. {chunk.chapter} · {chunk.id || 'candidate'}
              </strong>
              <p>{chunk.excerpt}</p>
              {chunk.score != null && <small>Score {chunk.score.toFixed(3)}</small>}
            </blockquote>
          ))}
        </details>
      ))}
      {!!assessments.length && (
        <details className="source">
          <summary>
            Evidence assessments <ChevronDown />
          </summary>
          <pre>{JSON.stringify(assessments, null, 2)}</pre>
        </details>
      )}
      {!!rejections.length && (
        <details className="source">
          <summary>
            Verification rejections <ChevronDown />
          </summary>
          <pre>{JSON.stringify(rejections, null, 2)}</pre>
        </details>
      )}
    </details>
  )
}

function Speak({ text }: { text: string }) {
  const [url, setUrl] = useState('')
  const [loading, setLoading] = useState(false)
  const [failed, setFailed] = useState('')
  useEffect(() => () => URL.revokeObjectURL(url), [url])
  async function load() {
    setLoading(true)
    setFailed('')
    try {
      const response = await fetch('/api/speech', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: spoken(text) }),
      })
      if (!response.ok) throw new Error((await response.json()).detail)
      setUrl(URL.createObjectURL(await response.blob()))
    } catch (err) {
      setFailed((err as Error).message || 'Could not play this answer.')
    } finally {
      setLoading(false)
    }
  }
  // The fetched audio is kept, so replaying costs no credits.
  if (url) return <audio controls autoPlay src={url} aria-label="Spoken answer" />
  return (
    <>
      <button onClick={load} disabled={loading} title="Sends this answer to ElevenLabs">
        {loading ? <LoaderCircle className="spin" /> : <Volume2 />} Listen
      </button>
      {failed && <span role="status">{failed}</span>}
    </>
  )
}

function Reply({
  speech,
  turn,
  copied,
  onCopy,
  inspect,
  selected,
  retry,
}: {
  speech?: boolean
  turn: Turn
  copied: boolean
  onCopy: (id: string) => void
  inspect: () => void
  selected: boolean
  retry: () => void
}) {
  const latest = turn.events.at(-1)
  const result = latest?.metadata.result
  const summary = latest?.metadata.summary
  const batch = colabBatch(turn)
  const [blocked, setBlocked] = useState(false)
  const error = turn.error || (result?.failure && result.answer)
  const stage = turn.events.findLast((e) => e.event === 'stage_started')?.stage
  return (
    <article>
      <div className="userBubble">
        {turn.question}
        <time>{time(turn.time)}</time>
      </div>
      <div className="answerRow">
        <div className={'avatar' + (!result && !error ? ' live' : '')}>
          <Archivist pose={poseOf(turn)} />
        </div>
        <div className="reply">
          <div className={'bubble' + (error ? ' problem' : '')}>
            {error ? (
              <>
                <AlertCircle />
                {error}
                <button onClick={retry}>Edit question</button>
              </>
            ) : result && turn.provider === 'colab' && batch ? (
              <div aria-live="polite">
                <strong>{copied ? 'Copied for Colab' : 'Ready for Colab'}</strong>
                <p>
                  {copied ? '' : 'Choose Copy for Colab below. '}
                  Paste into the notebook’s “Paste to generate” box to run Qwen.
                </p>
                <details className="source">
                  <summary>
                    <BookOpen />
                    Review {batch.evidence.length} excerpts
                    <ChevronDown />
                  </summary>
                  {batch.evidence.map((row) => (
                    <blockquote key={row.id}>
                      <strong>
                        {row.id} · {row.source}
                      </strong>{' '}
                      {row.text}
                    </blockquote>
                  ))}
                </details>
              </div>
            ) : result ? (
              <Markdown remarkPlugins={[remarkGfm]} skipHtml disallowedElements={['img']}>
                {result.answer}
              </Markdown>
            ) : (
              <>
                <div className="working">
                  <LoaderCircle className="spin" />
                  {(stage && working[stage]) || 'Processing'}…{turn.draft && ' · Unverified draft'}
                </div>
                {turn.draft && <p>{turn.draft}</p>}
              </>
            )}
            {result?.verified &&
              result.sources.map((source, index) => (
                <details key={source.id} className="source">
                  <summary>
                    <BookOpen />
                    {result.sources.length > 1 && '[' + (index + 1) + '] '}
                    {source.book_title} · Ch. {source.chapter_number}
                    <ChevronDown />
                  </summary>
                  <strong>{source.chapter_title}</strong>
                  <blockquote>
                    {result.evidence.find((row) => row.id === source.id)?.text}
                  </blockquote>
                  <small>
                    Characters {source.start}–{source.end} · {source.id}
                  </small>
                </details>
              ))}
            <EvidenceReview turn={turn} />
          </div>
          <div className="bar metadata">
            {result && <time>{time(Date.parse(latest.timestamp))}</time>}
            {summary && (
              <details className="metrics">
                <summary>
                  <Clock3 />
                  {seconds(latest.duration)} · {summary.passages} passages
                  <ChevronDown />
                </summary>
                <dl>
                  {[
                    ['Retrieval', seconds(summary.retrieve)],
                    ['Reranking', seconds(summary.rerank)],
                    ['Generation', seconds(summary.generate)],
                    ['First token', seconds(summary.first_token)],
                    ['Search', summary.strategies.map(strategyName).join(' + ') || 'Skipped'],
                    ['Profile', summary.performance?.profile || '—'],
                    ['Resource queue', seconds(summary.performance?.resource_wait_s ?? null)],
                    ['Qdrant queries', seconds(summary.performance?.native_query_s ?? null)],
                    ['RAPTOR lookup', seconds(summary.performance?.raptor_lookup_s ?? null)],
                    ['GraphRAG lookup', seconds(summary.performance?.graph_lookup_s ?? null)],
                    [
                      'Encoder',
                      [summary.performance?.embed_device, summary.performance?.embed_precision]
                        .filter(Boolean)
                        .join(' ') || '—',
                    ],
                    [
                      'Reranker',
                      [summary.performance?.rerank_device, summary.performance?.rerank_precision]
                        .filter(Boolean)
                        .join(' ') || '—',
                    ],
                    [
                      'Selected',
                      summary.performance?.selected?.map(strategyName).join(' + ') || '—',
                    ],
                    ['Cited', summary.performance?.cited?.map(strategyName).join(' + ') || '—'],
                    ['Cached searches', String(summary.performance?.search_hits ?? 0)],
                    [
                      'Pairs computed / reused',
                      (summary.performance?.pairs_evaluated ?? 0) +
                        ' / ' +
                        (summary.performance?.pair_hits ?? 0),
                    ],
                    ['Cached answer', summary.performance?.answer_hits ? 'Yes' : 'No'],
                    ['Embedding', seconds(summary.performance?.embed_compute_s ?? null)],
                    ['Reranker compute', seconds(summary.performance?.rerank_compute_s ?? null)],
                    ['LLM loading', seconds(summary.performance?.llm_load_s ?? null)],
                    ['Prompt processing', seconds(summary.performance?.llm_prompt_s ?? null)],
                    ['Decoding', seconds(summary.performance?.llm_decode_s ?? null)],
                    ['Selected model', turn.model],
                    ['Answered by', summary.performance?.answered_by || '—'],
                    [
                      'Requests sent to',
                      [...new Set(summary.performance?.llm_requests?.map((r) => r.provider))].join(
                        ', ',
                      ) || '—',
                    ],
                  ].map(([k, v]) => (
                    <div key={k}>
                      <dt>{k}</dt>
                      <dd>{v}</dd>
                    </div>
                  ))}
                </dl>
              </details>
            )}
            {speech && result?.verified && <Speak text={result.answer} />}
            {batch && (
              <button
                onClick={async () => {
                  const ok = await copyForColab(turn)
                  setBlocked(!ok)
                  onCopy(ok ? turn.id : '')
                }}
                title="Copy just this question and its excerpts. Paste in Colab to generate."
              >
                <Copy /> {copied ? 'Copy again' : 'Copy for Colab'}
              </button>
            )}
            {copied && turn.provider !== 'colab' && (
              <span role="status">Copied. Paste in Colab.</span>
            )}
            {blocked && batch && !copied && (
              <label>
                Clipboard blocked. Select this text and press Ctrl+C.
                <textarea
                  aria-label="Colab transfer text"
                  readOnly
                  onFocus={(e) => e.target.select()}
                  value={colabText(batch)}
                />
              </label>
            )}
            {batch && (
              <button
                onClick={() => downloadBatch(batch, turn.id)}
                title={`Save this question and ${batch.evidence.length} excerpts locally. Review the JSON before choosing it in the Colab upload cell.`}
              >
                <Download /> Colab JSON
              </button>
            )}
            {turn.events.length > 0 && (
              <button className={selected ? 'accent' : ''} onClick={inspect}>
                <Workflow /> {selected ? 'Viewing trace' : 'View trace'}
              </button>
            )}
          </div>
        </div>
      </div>
    </article>
  )
}

type Props = {
  copied: string
  onCopy: (id: string) => void
  turns: Turn[]
  speech?: boolean
  busy: boolean
  inspect: (t: Turn) => void
  selected?: string
  openHistory: () => void
  show?: () => void
  send: (s: string) => Promise<Turn | undefined>
  mode: Mode
  change: (m: Mode) => void
  notice?: string
}
export function Conversation({
  copied,
  onCopy,
  turns,
  speech,
  busy,
  inspect,
  selected,
  openHistory,
  show,
  send,
  mode,
  change,
  notice,
}: Props) {
  const [value, setValue] = useState('')
  const log = useRef<HTMLDivElement>(null)
  const stick = useRef(true)
  useEffect(() => {
    if (turns.length && stick.current && log.current)
      log.current.scrollTop = log.current.scrollHeight
  }, [turns])
  return (
    <section className="panel chat">
      <div className="bar panelHead">
        <MessageSquareText className="accent" />
        <h2>Conversation</h2>
        <button className="push" title="Chat history" onClick={openHistory}>
          <History />
          History
        </button>
        {show && (
          <button className="collapse" title="Show workflow" onClick={show}>
            <PanelRightOpen />
          </button>
        )}
      </div>
      <div
        className="log"
        ref={log}
        onScroll={(e) => {
          const el = e.currentTarget
          stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
        }}
      >
        {!turns.length ? (
          <Welcome choose={setValue} />
        ) : (
          turns.map((t) => (
            <Reply
              speech={speech}
              copied={copied === t.id}
              onCopy={onCopy}
              key={t.id}
              turn={t}
              selected={t.id === selected}
              inspect={() => inspect(t)}
              retry={() => setValue(t.question)}
            />
          ))
        )}
      </div>
      {notice && <div className="notice">{notice}</div>}
      <Companion turn={turns.at(-1)} typed={value} busy={busy} />
      <Composer
        speech={speech}
        speak={(q) => {
          stick.current = true
          return send(q)
        }}
        busy={busy}
        mode={mode}
        change={change}
        value={value}
        setValue={setValue}
        send={(q) => {
          stick.current = true
          send(q)
        }}
      />
    </section>
  )
}
