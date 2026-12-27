import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { get, set, values } from 'idb-keyval'
import { ChevronDown, Moon, Plus, Settings, Sun, X } from 'lucide-react'
import {
  ask,
  copyForColab,
  providers,
  type Config,
  type Conversation as Thread,
  type Provider,
  type Mode,
  type Turn,
} from './chat'
import { Conversation, ModeSelector } from './Conversation'
import { Storage } from './Storage'
import { Grounds } from './Grounds'
import '@fontsource-variable/inter'
import '@fontsource/im-fell-english'
import '@xyflow/react/dist/style.css'
import './styles.css'

const Workflow = lazy(() => import('./Workflow').then((module) => ({ default: module.Workflow })))
function fresh(): Thread {
  return { id: crypto.randomUUID(), turns: [] }
}
function App() {
  const [cfg, configure] = useState<Config>()
  const [provider, choose] = useState<Provider>('qwen')
  const [mode, change] = useState<Mode>('auto')
  const [dark, theme] = useState(localStorage.theme !== 'light')
  const [thread, load] = useState(fresh)
  const [history, list] = useState<Thread[]>([])
  const [selected, select] = useState('')
  const [busy, working] = useState(false)
  const [performanceProfile, setPerformanceProfile] = useState('accuracy')
  const [notice, warn] = useState('')
  const [copied, setCopied] = useState('')
  const [hide, collapse] = useState(false)
  const [right, show] = useState(false)
  const [full, maximize] = useState(false)
  const [ratio, resize] = useState(55)
  const [modal, open] = useState('')
  const [still, freeze] = useState(localStorage.motion === 'paused')
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    fetch('/api/config')
      .then((r) => r.json())
      .then((c: Config) => {
        configure(c)
        setPerformanceProfile(c.performance_profile || 'accuracy')
        choose(c.profiles[c.default].enabled ? c.default : 'qwen')
      })
      .catch(() => warn('Cannot load profiles. Start the Python server and reload.'))
    if (sessionStorage.thread)
      get<Thread>(sessionStorage.thread)
        .then((t) => {
          if (t) load(t)
        })
        .catch(() => warn('Chat history unavailable.'))
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') maximize(false)
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [])
  useEffect(() => {
    // Speeds the backdrop up without the jump that changing animation-duration causes.
    document
      .querySelector('.backdrop')
      ?.getAnimations?.({ subtree: true })
      .forEach((a) => a.updatePlaybackRate(busy ? 2.4 : 1))
  }, [busy])
  useEffect(() => {
    if (modal) dialog.current?.showModal()
    else dialog.current?.close()
  }, [modal])
  function switchTo(t: Thread) {
    setCopied('')
    sessionStorage.thread = t.id
    load(t)
    select('')
    open('')
    show(false)
    maximize(false)
  }
  async function openHistory() {
    try {
      const rows = await values<Thread>()
      list(rows.sort((a, b) => b.turns.at(-1)!.time - a.turns.at(-1)!.time))
      open('History')
    } catch {
      warn('Unable to read local history.')
    }
  }
  const model = cfg?.profiles[provider].model || ''
  const active = thread.turns.find((t) => t.id === selected) || thread.turns.at(-1)
  async function send(question: string) {
    if (!cfg || busy) return
    working(true)
    setCopied('')
    select('')
    warn('')
    const turn: Turn = {
      id: crypto.randomUUID(),
      time: Date.now(),
      question,
      provider,
      model,
      events: [],
    }
    let current = turn
    const update = (t: Turn) => {
      current = t
      load({ ...thread, turns: [...thread.turns, t] })
    }
    update(turn)
    try {
      const request = ask(turn, thread.id, mode, update, performanceProfile)
      if (
        provider === 'colab' &&
        typeof ClipboardItem !== 'undefined' &&
        typeof navigator.clipboard?.write === 'function'
      ) {
        const copying = copyForColab(request.then(() => current))
        await request
        if (await copying) setCopied(turn.id)
      } else await request
    } catch (err) {
      update({ ...current, draft: undefined, error: (err as Error).message })
    } finally {
      working(false)
    }
    try {
      sessionStorage.thread = thread.id
      await set(thread.id, { ...thread, turns: [...thread.turns, current] })
    } catch {
      warn('Unable to save this conversation in this browser.')
    }
    return current
  }
  const profile = providers[provider] + ' · ' + model
  const clamp = (n: number) => resize(Math.min(69, Math.max(32, n)))
  const remote = ['openai', 'gemini', 'groq', 'nvidia']
  const cloud =
    remote.includes(provider) ||
    Object.entries(cfg?.overrides || {}).some(
      ([task, k]) => task !== 'answer' && remote.includes(k),
    )
  return (
    <div className={'app' + (dark ? ' dark' : '') + (still ? ' still' : '')}>
      <Grounds className="backdrop" />
      <header className="bar">
        <div className="brand">
          <img src="/book.svg?v=2" alt="" />
          Harry Potter RAG
        </div>
        <label className="profile push" title={profile}>
          <span>{profile}</span>
          <ChevronDown />
          <select
            aria-label="Provider and model"
            value={provider}
            disabled={busy || !cfg}
            onChange={(e) => choose(e.target.value as Provider)}
          >
            {cfg &&
              Object.entries(cfg.profiles).map(([k, p]) => (
                <option key={k} value={k} disabled={!p.enabled}>
                  {providers[k as Provider]} · {p.model}
                  {p.enabled ? '' : ' (disabled)'}
                </option>
              ))}
          </select>
        </label>
        <button className="outlined" title="Settings" onClick={() => open('Settings')}>
          <Settings />
          <span>Settings</span>
        </button>
        <button
          className="primary"
          title="New chat"
          disabled={busy}
          onClick={() => switchTo(fresh())}
        >
          <Plus />
          <span>New chat</span>
        </button>
      </header>
      <nav>
        <button aria-pressed={!right} onClick={() => show(false)}>
          Conversation
        </button>
        <button
          aria-pressed={right}
          onClick={() => {
            collapse(false)
            show(true)
          }}
        >
          Workflow
        </button>
      </nav>
      <main
        className={(hide ? 'hiddenFlow ' : '') + (right ? 'showFlow' : '')}
        style={{
          gridTemplateColumns: hide ? '1fr' : ratio + 'fr 16px ' + (100 - ratio) + 'fr',
        }}
      >
        <Conversation
          copied={copied}
          onCopy={setCopied}
          turns={thread.turns}
          speech={cfg?.speech}
          key={thread.id}
          busy={busy || !cfg}
          mode={mode}
          change={change}
          send={send}
          openHistory={openHistory}
          show={hide ? () => collapse(false) : undefined}
          selected={active?.id}
          inspect={(t) => {
            select(t.id)
            collapse(false)
            show(true)
          }}
          notice={
            notice ||
            (provider === 'colab'
              ? 'Send copies your question and excerpts to the clipboard when ready. Paste in Colab to generate. Ask a self-contained question.'
              : cloud
                ? 'Cloud profiles may receive your questions, chat history and book passages.'
                : '')
          }
        />
        {!hide && (
          <>
            <div
              role="separator"
              tabIndex={0}
              aria-label="Resize panels"
              aria-orientation="vertical"
              aria-valuenow={ratio}
              aria-valuemin={32}
              aria-valuemax={69}
              onKeyDown={(e) => {
                if (e.key === 'ArrowLeft') clamp(ratio - 2)
                if (e.key === 'ArrowRight') clamp(ratio + 2)
              }}
              onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
              onPointerMove={(e) => {
                if (e.currentTarget.hasPointerCapture(e.pointerId)) {
                  const r = e.currentTarget.parentElement!.getBoundingClientRect()
                  clamp(((e.clientX - r.left) * 100) / r.width)
                }
              }}
            />
            <Suspense fallback={<section className="panel" />}>
              <Workflow
                turn={active}
                profile={profile}
                full={full}
                toggle={() => maximize(!full)}
                collapse={() => collapse(true)}
              />
            </Suspense>
          </>
        )}
      </main>
      <dialog
        ref={dialog}
        onCancel={() => open('')}
        onClick={(e) => {
          if (e.target === e.currentTarget) open('')
        }}
      >
        <div className="sheet">
          <div className="bar">
            <h2>{modal}</h2>
            <button title="Close" className="push" onClick={() => open('')}>
              <X />
            </button>
          </div>
          {modal === 'Settings' && (
            <>
              <h3>Retrieval strategy</h3>
              <ModeSelector mode={mode} change={change} disabled={busy} />
              <p>
                Hybrid runs on every search. Automatic routing can add{' '}
                {cfg?.raptor && cfg?.graph
                  ? 'RAPTOR and GraphRAG'
                  : cfg?.raptor
                    ? 'RAPTOR'
                    : cfg?.graph
                      ? 'GraphRAG'
                      : 'no other branches with current settings'}
                . Manual selections require matching published indexes.
              </p>
              {!!cfg?.sample && <p>Auxiliary pilot · {cfg.sample} passages per book</p>}
              {Object.entries(cfg?.overrides || {})
                .filter(([k]) => k !== 'answer')
                .map(([k, v]) => (
                  <p key={k}>
                    {k} uses {v}
                  </p>
                ))}
              <h3>Performance</h3>
              <select
                className="outlined"
                aria-label="Performance profile"
                value={performanceProfile}
                disabled={busy}
                onChange={(e) => setPerformanceProfile(e.target.value)}
              >
                <option value="accuracy">Accuracy · full reranking</option>
                <option value="balanced">Balanced · adaptive reranking</option>
                <option value="fast">Fast · fewer checks before generation</option>
                <option value="benchmark">Benchmark · uncached local retrieval</option>
              </select>
              <p>
                Balanced and Fast are experimental. New answers still require citation verification.
              </p>
              <Storage />
              <h3>Appearance</h3>
              <button
                className="outlined"
                onClick={() => {
                  theme(!dark)
                  localStorage.theme = dark ? 'light' : 'dark'
                }}
              >
                {dark ? <Sun /> : <Moon />}Use {dark ? 'light' : 'dark'} theme
              </button>
              <button
                className="outlined"
                aria-pressed={still}
                onClick={() => {
                  freeze(!still)
                  localStorage.motion = still ? 'on' : 'paused'
                }}
              >
                Pause motion
              </button>
              <p>
                Conversations and traces are saved in this browser. The local Python server also
                keeps thread memory in SQLite.
              </p>
            </>
          )}
          {modal === 'History' && (
            <>
              {!history.length && <p>No saved conversations yet.</p>}
              {history.map((t) => (
                <button className="history" key={t.id} disabled={busy} onClick={() => switchTo(t)}>
                  {t.turns[0].question}
                  <small>
                    {new Date(t.turns.at(-1)!.time).toLocaleString()} · {t.turns.length} turns
                  </small>
                </button>
              ))}
            </>
          )}
        </div>
      </dialog>
    </div>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
