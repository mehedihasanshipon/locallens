import { useState, useRef, useEffect } from 'react'
import './App.css'

const API_BASE = 'http://localhost:8000'

type Intent = {
  category: string
  count: number
  location: string
  radius_km: number
  sort_by: string
  filters: string[]
}

type Listing = {
  name: string
  address: string
  source: string
  rating: number | null
  review_count: number
  sentiment_score: number | null
  composite_score: number
  low_confidence: boolean
  summary: string
  hours: string | null
}

type Stage =
  | { event: 'session'; data: { id: string; has_prior: boolean } }
  | { event: 'intent'; data: Intent }
  | { event: 'location'; data: { label: string; lat: number; lng: number } }
  | { event: 'candidates'; data: Listing[] }
  | { event: 'enriched'; data: Listing[] }
  | { event: 'ranked'; data: Listing[] }
  | { event: 'result'; data: Listing }
  | { event: 'error'; data: { stage: string; message: string } }
  | { event: 'done'; data: { elapsed_ms: number } }

export default function App() {
  const [query, setQuery] = useState('best 3 sushi restaurants in Irvine CA')
  const [streaming, setStreaming] = useState(false)
  const [stages, setStages] = useState<Stage[]>([])
  const [results, setResults] = useState<Listing[]>([])
  const [error, setError] = useState<string | null>(null)
  const [sessionId, setSessionId] = useState<string | null>(null)
  const [history, setHistory] = useState<string[]>([])
  const [recording, setRecording] = useState(false)
  const [transcribing, setTranscribing] = useState(false)
  const sourceRef = useRef<EventSource | null>(null)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const resultsEndRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    return () => sourceRef.current?.close()
  }, [])

  useEffect(() => {
    resultsEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [results.length, stages.length])

  function start() {
    sourceRef.current?.close()
    setStages([])
    setResults([])
    setError(null)
    setStreaming(true)

    let url = `${API_BASE}/search/stream?q=${encodeURIComponent(query)}`
    if (sessionId) url += `&session=${sessionId}`
    const src = new EventSource(url)
    sourceRef.current = src
    setHistory(prev => [query, ...prev].slice(0, 10))

    const handle = (eventName: Stage['event']) => (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data)
        setStages(prev => [...prev, { event: eventName, data } as Stage])
        if (eventName === 'session') setSessionId(data.id)
        if (eventName === 'result') setResults(prev => [...prev, data])
        if (eventName === 'error') {
          setError(`Pipeline failed at ${data.stage}: ${data.message}`)
          setStreaming(false)
          src.close()
        }
        if (eventName === 'done') {
          setStreaming(false)
          src.close()
        }
      } catch (err) {
        console.error('parse failed', err, e.data)
      }
    }

    src.addEventListener('session', handle('session'))
    src.addEventListener('intent', handle('intent'))
    src.addEventListener('location', handle('location'))
    src.addEventListener('candidates', handle('candidates'))
    src.addEventListener('enriched', handle('enriched'))
    src.addEventListener('ranked', handle('ranked'))
    src.addEventListener('result', handle('result'))
    src.addEventListener('error', handle('error'))
    src.addEventListener('done', handle('done'))

    src.onerror = () => {
      if (streaming) {
        setError('Stream error. Is the backend running on port 8000?')
        setStreaming(false)
      }
      src.close()
    }
  }

  async function toggleRecord() {
    if (recording) {
      recorderRef.current?.stop()
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
      const rec = new MediaRecorder(stream)
      chunksRef.current = []
      rec.ondataavailable = (e) => { if (e.data.size > 0) chunksRef.current.push(e.data) }
      rec.onstop = async () => {
        stream.getTracks().forEach(t => t.stop())
        setRecording(false)
        setTranscribing(true)
        try {
          const blob = new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' })
          const form = new FormData()
          form.append('audio', blob, 'speech.webm')
          const r = await fetch(`${API_BASE}/transcribe`, { method: 'POST', body: form })
          const data: { text: string } = await r.json()
          if (data.text) {
            setQuery(data.text)
            setTimeout(() => start(), 100)
          } else {
            setError('Could not transcribe audio.')
          }
        } catch (err) {
          setError(`Transcription failed: ${err}`)
        } finally {
          setTranscribing(false)
        }
      }
      recorderRef.current = rec
      rec.start()
      setRecording(true)
    } catch (err) {
      setError(`Microphone access denied: ${err}`)
    }
  }

  function stageLabel(s: Stage): string {
    switch (s.event) {
      case 'session':
        return s.data.has_prior ? `session ${s.data.id} (follow-up)` : `session ${s.data.id}`
      case 'intent':
        return `parsed → ${s.data.category} × ${s.data.count} in ${s.data.location}`
      case 'location':
        return `resolved → ${s.data.label}`
      case 'candidates':
        return `found ${(s.data as Listing[]).length} candidates from OSM`
      case 'enriched':
        return `enriched with reviews + sentiment`
      case 'ranked':
        return `scored & ranked top ${(s.data as Listing[]).length}`
      case 'result':
        return `summary ready → ${(s.data as Listing).name}`
      case 'error':
        return `failed at ${s.data.stage}: ${s.data.message}`
      case 'done':
        return `done in ${(s.data as { elapsed_ms: number }).elapsed_ms}ms`
    }
  }

  return (
    <div className="app">
      <header>
        <h1>LocalLens</h1>
        <p className="tagline">Ask in plain English. Get ranked local results.</p>
      </header>

      <form onSubmit={(e) => { e.preventDefault(); if (!streaming) start() }}>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="best 3 cafes in Austin TX"
          disabled={streaming}
        />
        <button
          type="button"
          className={recording ? 'mic recording' : 'mic'}
          onClick={toggleRecord}
          disabled={streaming || transcribing}
          title={recording ? 'Stop recording' : 'Voice input'}
        >
          {transcribing ? '…' : recording ? '■' : '🎤'}
        </button>
        <button type="submit" disabled={streaming || !query.trim()}>
          {streaming ? 'Searching…' : 'Search'}
        </button>
        {sessionId && (
          <button type="button" className="reset" onClick={() => {
            setSessionId(null); setResults([]); setStages([]); setHistory([])
          }}>
            New conversation
          </button>
        )}
      </form>
      {sessionId && (
        <div className="session-info">
          Conversation active. Try follow-ups: <em>"cheaper ones"</em>, <em>"open now"</em>, <em>"in Brooklyn instead"</em>
        </div>
      )}
      {history.length > 1 && (
        <div className="history">
          History: {history.slice(1).map((h, i) => (
            <button key={i} type="button" className="hist-chip" onClick={() => setQuery(h)} disabled={streaming}>
              {h.length > 40 ? h.slice(0, 40) + '…' : h}
            </button>
          ))}
        </div>
      )}

      {error && <div className="error">{error}</div>}

      <div className="layout">
        <aside className="stages">
          <h3>Pipeline progress</h3>
          {stages.length === 0 && <p className="muted">No activity yet.</p>}
          <ol>
            {stages.map((s, i) => (
              <li key={i} className={s.event}>
                <span className="stage-name">{s.event}</span>
                <span className="stage-detail">{stageLabel(s)}</span>
              </li>
            ))}
          </ol>
        </aside>

        <main className="results">
          <h3>Results</h3>
          {results.length === 0 && !streaming && <p className="muted">Run a search above.</p>}
          {results.map((r, i) => (
            <article key={i} className={r.low_confidence ? 'card low-conf' : 'card'}>
              <div className="card-head">
                <h2>{r.name}</h2>
                <span className="score">{r.composite_score.toFixed(1)}</span>
              </div>
              {r.address && <div className="address">{r.address}</div>}
              <div className="meta">
                {r.rating !== null && <span>★ {r.rating.toFixed(1)}</span>}
                <span>{r.review_count} reviews</span>
                {r.sentiment_score !== null && <span>sentiment {r.sentiment_score.toFixed(2)}</span>}
                <span className="source">via {r.source}</span>
                {r.low_confidence && <span className="warn">low confidence</span>}
              </div>
              {r.hours && <div className="hours">Hours: {r.hours}</div>}
              <p className="summary">{r.summary}</p>
            </article>
          ))}
          <div ref={resultsEndRef} />
        </main>
      </div>
    </div>
  )
}
