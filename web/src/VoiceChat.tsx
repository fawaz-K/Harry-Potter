import { useEffect, useRef, useState } from 'react'
import { AudioLines, SkipForward, Square } from 'lucide-react'
import type { Turn } from './chat'

// Bracketed passage IDs and Markdown symbols must not be read aloud.
export const spoken = (text: string) =>
  text.replace(/\s*\[[^\]]*\d[^\]]*\]|[*_`#>|]/g, '').slice(0, 5000)

async function failed(response: Response) {
  const data = await response.json().catch(() => ({}))
  return new Error(typeof data.detail === 'string' ? data.detail : 'Voice request failed.')
}

/** Record one utterance: stops after a pause, resolves null if nobody spoke. */
function listen(stream: MediaStream, context: AudioContext, signal: AbortSignal) {
  return new Promise<Blob | null>((resolve) => {
    const source = context.createMediaStreamSource(stream)
    const analyser = context.createAnalyser()
    source.connect(analyser)
    const samples = new Float32Array(analyser.fftSize)
    const media = new MediaRecorder(stream)
    const chunks: Blob[] = []
    let floor = Infinity
    let waited = 0
    let loud = 0
    let quiet = 0
    let heard = false
    // shortcut: volume threshold, not real speech detection; use a VAD model if rooms are noisy.
    const tick = setInterval(() => {
      analyser.getFloatTimeDomainData(samples)
      const level = Math.sqrt(samples.reduce((sum, x) => sum + x * x, 0) / samples.length)
      waited += 100
      // The first readings are empty buffers and would set the background noise to zero.
      if (waited > 200) floor = Math.min(floor, level)
      if (level > Math.min(0.05, Math.max(0.015, floor * 3))) {
        loud += 100
        quiet = 0
        if (loud >= 300) heard = true
      } else {
        quiet += 100
        if (!heard) loud = 0
      }
      if ((heard && quiet >= 1500) || (!heard && waited >= 30_000) || waited >= 60_000) finish()
    }, 100)
    function finish() {
      clearInterval(tick)
      signal.removeEventListener('abort', finish)
      source.disconnect()
      media.stop()
    }
    media.ondataavailable = (e) => chunks.push(e.data)
    media.onstop = () =>
      resolve(heard && !signal.aborted ? new Blob(chunks, { type: media.mimeType }) : null)
    signal.addEventListener('abort', finish)
    media.start()
  })
}

function play(url: string, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    const audio = new Audio(url)
    const stop = () => {
      audio.pause()
      resolve()
    }
    if (signal.aborted) return resolve()
    signal.addEventListener('abort', stop, { once: true })
    audio.onended = () => resolve()
    audio.onerror = () => reject(new Error('Could not play the answer.'))
    audio.play().catch(reject)
  })
}

export function VoiceChat({
  on,
  toggle,
  busy,
  send,
}: {
  on: boolean
  toggle: (on: boolean) => void
  busy: boolean
  send: (text: string) => Promise<Turn | undefined>
}) {
  const [phase, setPhase] = useState('')
  const [notice, setNotice] = useState('')
  const skip = useRef<AbortController>(null)
  // The loop outlives renders, so it must call the newest send.
  const latest = useRef(send)
  latest.current = send

  useEffect(() => {
    if (!on) return
    const session = new AbortController()
    const { signal } = session
    const context = new AudioContext()
    async function converse() {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      try {
        let empty = 0
        while (!signal.aborted) {
          setPhase('Listening…')
          const audio = await listen(stream, context, signal)
          if (signal.aborted) return
          if (!audio) return 'No speech heard, so voice chat ended.'
          setPhase('Transcribing…')
          const heard = await fetch('/api/transcribe', {
            method: 'POST',
            headers: { 'Content-Type': audio.type },
            body: audio,
            signal,
          })
          if (!heard.ok) throw await failed(heard)
          const { text } = await heard.json()
          if (!text) {
            if (++empty >= 3) return 'Could not make out any words.'
            continue
          }
          empty = 0
          setPhase('Searching the books…')
          const turn = await latest.current(text.slice(0, 4000))
          if (signal.aborted) return
          const result = turn?.events.at(-1)?.metadata.result
          if (turn?.error || !result || result.failure)
            return turn?.error || result?.answer || 'The question could not be sent.'
          if (turn?.provider === 'colab') return 'Voice chat needs a model that answers here.'
          setPhase('Speaking…')
          const reply = await fetch('/api/speech', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: spoken(result.answer) }),
            signal,
          })
          if (!reply.ok) throw await failed(reply)
          const url = URL.createObjectURL(await reply.blob())
          skip.current = new AbortController()
          try {
            await play(url, AbortSignal.any([signal, skip.current.signal]))
          } finally {
            URL.revokeObjectURL(url)
          }
        }
      } finally {
        stream.getTracks().forEach((t) => t.stop())
      }
    }
    setNotice('')
    converse()
      .then((reason) => {
        if (signal.aborted) return
        setNotice(reason || '')
        toggle(false)
      })
      .catch((err: Error) => {
        if (signal.aborted) return
        setNotice(
          err.name === 'NotAllowedError' ? 'Allow microphone access and retry.' : err.message,
        )
        toggle(false)
      })
    return () => {
      session.abort()
      context.close()
    }
  }, [on])

  if (!on)
    return (
      <>
        {notice && <span role="status">{notice}</span>}
        <button
          type="button"
          className="push"
          disabled={busy}
          onClick={() => toggle(true)}
          title="Voice chat: talk with the books, no clicking between questions"
        >
          <AudioLines />
        </button>
      </>
    )
  return (
    <>
      <span role="status" className="push">
        {phase}
      </span>
      {phase === 'Speaking…' && (
        <button type="button" onClick={() => skip.current?.abort()} title="Skip and listen">
          <SkipForward />
        </button>
      )}
      <button
        type="button"
        className="recording"
        onClick={() => toggle(false)}
        title="End voice chat"
      >
        <Square />
      </button>
    </>
  )
}
