import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'
import { Board } from './Board'
import type { Frame, Meta, StateMsg } from './types'
import { DEV, RES, SEAT_COLORS } from './types'

type View = 'lobby' | 'game' | 'replays'

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [view, setView] = useState<View>('lobby')
  const [seats, setSeats] = useState(['Human', 'Hard', 'Medium', 'Easy'])
  const [hints, setHints] = useState(true)
  const [delay, setDelay] = useState(0.35)
  const [msg, setMsg] = useState<StateMsg | null>(null)
  const [winHist, setWinHist] = useState<number[][]>([])
  const [error, setError] = useState('')
  const ws = useRef<WebSocket | null>(null)

  useEffect(() => {
    fetch('/api/meta').then((r) => r.json()).then(setMeta).catch(() => setError('server not reachable on /api'))
  }, [])

  const start = () => {
    ws.current?.close()
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const sock = new WebSocket(`${proto}://${location.host}/ws/game`)
    sock.onopen = () => sock.send(JSON.stringify({ type: 'new', seats, hints, delay }))
    setWinHist([])
    sock.onmessage = (ev) => {
      const m = JSON.parse(ev.data)
      if (m.type === 'state') {
        setMsg(m)
        setWinHist((h) => [...h, m.hud.win])
      } else if (m.type === 'error') setError(m.message)
    }
    ws.current = sock
    setView('game')
  }
  const act = (a: number) => {
    setError('')
    ws.current?.send(JSON.stringify({ type: 'act', action: a }))
  }

  if (!meta) return <div className="app"><h1>Colonist RL</h1><p>{error || 'Loading…'}</p></div>

  return (
    <div className="app">
      <header>
        <h1>Colonist RL</h1>
        <nav>
          <button className={view === 'lobby' ? 'on' : ''} onClick={() => setView('lobby')}>New game</button>
          {msg && <button className={view === 'game' ? 'on' : ''} onClick={() => setView('game')}>Current game</button>}
          <button className={view === 'replays' ? 'on' : ''} onClick={() => setView('replays')}>Replays</button>
        </nav>
        <span className="model">model: {meta.model ?? 'none (Hard and Grandmaster use the Medium bot)'}</span>
      </header>
      {view === 'lobby' && (
        <Lobby meta={meta} seats={seats} setSeats={setSeats} hints={hints} setHints={setHints} delay={delay} setDelay={setDelay} start={start} />
      )}
      {view === 'game' && msg && <GameView meta={meta} msg={msg} act={act} error={error} winHist={winHist} />}
      {view === 'replays' && <Replays meta={meta} />}
    </div>
  )
}

function Lobby(p: {
  meta: Meta; seats: string[]; setSeats: (s: string[]) => void; hints: boolean; setHints: (b: boolean) => void
  delay: number; setDelay: (d: number) => void; start: () => void
}) {
  const options = Array.from(new Set(['Human', ...p.meta.tiers, ...p.meta.bots.filter((b) => !['Random'].includes(b))]))
  return (
    <section className="lobby">
      <h2>Seats</h2>
      <p>Seat 1 plays first. Medium is the tuned {p.meta.medium} bot. Hard is the trained network. Grandmaster adds look-ahead search.</p>
      {p.seats.map((s, i) => (
        <label key={i} className="seat-pick">
          <span className="dot" style={{ background: SEAT_COLORS[i] }} /> Seat {i + 1}
          <select value={s} onChange={(e) => p.setSeats(p.seats.map((x, j) => (j === i ? e.target.value : x)))}>
            {options.map((o) => <option key={o}>{o}</option>)}
          </select>
        </label>
      ))}
      <label><input type="checkbox" checked={p.hints} onChange={(e) => p.setHints(e.target.checked)} /> Show top-3 move hints</label>
      <label>NPC delay (s) <input type="number" step={0.05} min={0} value={p.delay} onChange={(e) => p.setDelay(+e.target.value)} /></label>
      <button className="primary" onClick={p.start}>Start</button>
    </section>
  )
}

function WinGraph({ series, seats }: { series: number[][]; seats: string[] }) {
  const w = 420
  const h = 88
  const n = Math.max(series.length, 2)
  const x = (i: number) => (i / (n - 1)) * w
  const y = (p: number) => h - 4 - p * (h - 8)
  return (
    <svg className="wingraph" viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Win chance over the game">
      <line x1={0} y1={y(0.25)} x2={w} y2={y(0.25)} stroke="#ccc" strokeDasharray="4 3" />
      {seats.map((_, s) => {
        const d = series.map((row, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(row[s] ?? 0.25).toFixed(1)}`).join(' ')
        return <path key={s} d={d} fill="none" stroke={SEAT_COLORS[s]} strokeWidth={2} />
      })}
    </svg>
  )
}

function WinBar({ win, seats }: { win: number[]; seats: string[] }) {
  return (
    <div className="winbar">
      {win.map((w, i) => (
        <div key={i} style={{ width: `${Math.max(2, w * 100)}%`, background: SEAT_COLORS[i] }} title={`${seats[i]} ${(w * 100).toFixed(1)}%`}>
          {w > 0.08 ? `${(w * 100).toFixed(0)}%` : ''}
        </div>
      ))}
    </div>
  )
}

function Players({ state, seats, acting }: { state: Frame['state']; seats: string[]; acting: number }) {
  return (
    <div className="players">
      {state.players.map((pl, i) => (
        <div key={i} className={`player ${i === acting ? 'acting' : ''}`} style={{ borderColor: SEAT_COLORS[i] }}>
          <div className="pname"><span className="dot" style={{ background: SEAT_COLORS[i] }} />{seats[i]}</div>
          <div>VP {pl.vp ?? pl.public_vp}{pl.vp == null ? '+?' : ''} · cards {pl.cards} · dev {pl.dev_cards}</div>
          <div>knights {pl.knights} · road {pl.road_len}{state.longest_road === i ? ' · LR' : ''}{state.largest_army === i ? ' · LA' : ''}</div>
          {pl.hand && <div className="hand">{pl.hand.map((n, r) => n > 0 && <span key={r} className={`res r${r}`}>{RES[r]} {n}</span>)}</div>}
          {pl.dev_hand && pl.dev_cards > 0 && <div className="hand">{pl.dev_hand.map((n, d) => n > 0 && <span key={d} className="dev">{DEV[d]} {n}</span>)}</div>}
        </div>
      ))}
    </div>
  )
}

function bagLabel(bag: number[]) {
  const parts = bag.map((n, i) => (n > 0 ? `${n} ${RES[i]}` : null)).filter(Boolean)
  return parts.length ? parts.join(', ') : 'nothing'
}

function TradePanel({ meta, msg, act }: { meta: Meta; msg: StateMsg; act: (a: number) => void }) {
  const C = meta.constants
  const legal = msg.legal
  const phase = msg.state.phase
  const dom = msg.state.domestic
  const btn = (a: number, label: string) => legal.includes(a) && <button key={a} onClick={() => act(a)}>{label}</button>
  const trading = phase === 'TradeCompose' || phase === 'TradeRespond' || phase === 'TradeConfirm' || legal.includes(C.A_DOMESTIC)
  if (!trading) return null
  return (
    <div className="trade-panel">
      <div className="phase">Player trade</div>
      {phase === 'Main' && btn(C.A_DOMESTIC, 'Propose trade')}
      {dom && (phase === 'TradeRespond' || phase === 'TradeConfirm') && (
        <div className="trade-offer">
          Seat {dom.proposer + 1} offers {bagLabel(dom.offer_give)} for {bagLabel(dom.offer_want)}
          <div className="trade-replies">
            {dom.replies.map((r, i) => (
              i === dom.proposer ? null : (
                <span key={i} className={`reply ${r.kind}`}>
                  {msg.seats[i]}: {r.kind}{r.kind === 'counter' ? ` (${bagLabel(r.give || [])} for ${bagLabel(r.want || [])})` : ''}
                </span>
              )
            ))}
          </div>
        </div>
      )}
      {phase === 'TradeCompose' && dom && (
        <>
          <div className="trade-draft">
            You give: {bagLabel(dom.give)} · You want: {bagLabel(dom.want)}
            {dom.is_counter ? ' (counter-offer)' : ''}
          </div>
          <div className="row">Give: {RES.map((name, r) => (
            <span key={`g${r}`} className="trade-adj">
              {btn(C.A_TRADE_GIVE_DEC + r, `−${name}`)}
              {btn(C.A_TRADE_GIVE_INC + r, `+${name}`)}
            </span>
          ))}</div>
          <div className="row">Want: {RES.map((name, r) => (
            <span key={`w${r}`} className="trade-adj">
              {btn(C.A_TRADE_WANT_DEC + r, `−${name}`)}
              {btn(C.A_TRADE_WANT_INC + r, `+${name}`)}
            </span>
          ))}</div>
          <div className="row">
            {btn(C.A_TRADE_SUBMIT, 'Submit offer')}
            {btn(C.A_TRADE_CANCEL, 'Cancel')}
          </div>
        </>
      )}
      {phase === 'TradeRespond' && (
        <div className="row">
          {btn(C.A_TRADE_ACCEPT, 'Accept')}
          {btn(C.A_TRADE_REJECT, 'Reject')}
          {btn(C.A_DOMESTIC, 'Counter-offer')}
        </div>
      )}
      {phase === 'TradeConfirm' && (
        <div className="row">
          {[0, 1, 2].map((k) => {
            const a = C.A_TRADE_CONFIRM + k
            const partner = (msg.acting + k + 1) % 4
            return btn(a, `Confirm with ${msg.seats[partner]}`)
          })}
          {btn(C.A_TRADE_CANCEL, 'Cancel trade')}
        </div>
      )}
    </div>
  )
}

function ActionPanel({ meta, msg, act }: { meta: Meta; msg: StateMsg; act: (a: number) => void }) {
  const C = meta.constants
  const legal = msg.legal
  const btn = (a: number, label: string) => legal.includes(a) && <button key={a} onClick={() => act(a)}>{label}</button>
  const range = (lo: number, hi: number) => legal.filter((a) => a >= lo && a < hi)
  const seat = msg.acting
  const trades = range(C.A_TRADE, C.A_BUY_DEV)
  const phase = msg.state.phase
  const chooseLabel = phase === 'Monopoly' ? 'monopoly' : 'take'
  const inDomestic = phase === 'TradeCompose' || phase === 'TradeRespond' || phase === 'TradeConfirm'
  return (
    <div className="actions">
      <div className="phase">Your move · {phase}{phase === 'Discard' ? ` (${msg.state.discard_left[seat]} left)` : ''}</div>
      {!inDomestic && (
        <div className="row">
          {btn(C.A_ROLL, 'Roll dice')}
          {btn(C.A_BUY_DEV, 'Buy dev card')}
          {btn(C.A_KNIGHT, 'Play knight')}
          {btn(C.A_PLAY_ROAD_BUILDING, 'Play road building')}
          {btn(C.A_PLAY_YEAR_OF_PLENTY, 'Play year of plenty')}
          {btn(C.A_PLAY_MONOPOLY, 'Play monopoly')}
          {btn(C.A_END_TURN, 'End turn')}
        </div>
      )}
      <TradePanel meta={meta} msg={msg} act={act} />
      {range(C.A_DISCARD, C.A_TRADE).length > 0 && (
        <div className="row">Discard: {range(C.A_DISCARD, C.A_TRADE).map((a) => btn(a, RES[a - C.A_DISCARD]))}</div>
      )}
      {range(C.A_CHOOSE, C.A_ROLL).length > 0 && (
        <div className="row">Choose: {range(C.A_CHOOSE, C.A_ROLL).map((a) => btn(a, `${chooseLabel} ${RES[a - C.A_CHOOSE]}`))}</div>
      )}
      {range(C.A_STEAL, C.A_DISCARD).length > 0 && (
        <div className="row">Steal from: {range(C.A_STEAL, C.A_DISCARD).map((a) => btn(a, msg.seats[(seat + a - C.A_STEAL + 1) % 4] + ` (seat ${((seat + a - C.A_STEAL + 1) % 4) + 1})`))}</div>
      )}
      {trades.length > 0 && (
        <div className="row trades">Bank trade: {trades.map((a) => {
          const i = a - C.A_TRADE, g = Math.floor(i / 4), t0 = i % 4, t = t0 >= g ? t0 + 1 : t0
          return btn(a, `${RES[g]} → ${RES[t]}`)
        })}</div>
      )}
      {range(C.A_SETTLE, C.A_ROBBER).length > 0 && <div className="tip">Click a marked spot on the board to build.</div>}
      {range(C.A_ROBBER, C.A_STEAL).length > 0 && <div className="tip">Click a marked tile to move the robber.</div>}
    </div>
  )
}

function GameView({ meta, msg, act, error, winHist }: { meta: Meta; msg: StateMsg; act: (a: number) => void; error: string; winHist: number[][] }) {
  const legal = useMemo(() => new Set(msg.legal), [msg.legal])
  const st = msg.state
  return (
    <div className="game">
      <div className="left">
        <WinBar win={msg.hud.win} seats={msg.seats} />
        <WinGraph series={winHist.length ? winHist : [msg.hud.win]} seats={msg.seats} />
        <div className="hudnote">Win chance from the value network, using only what seat {msg.hud.from_seat + 1} can see. The dashed line is 25%.</div>
        <Board meta={meta} state={st} legal={legal} onAction={act} />
        <div className="status">
          Turn {st.turn} · {msg.over ? `Game over: ${msg.seats[msg.winner ?? 0]} (seat ${(msg.winner ?? 0) + 1}) wins` : `${msg.seats[msg.acting]} to act`}
          {st.last_roll && ` · last roll ${st.last_roll[0]}+${st.last_roll[1]}=${st.last_roll[0] + st.last_roll[1]}`}
          {` · bank ${st.bank.join('/')} · dev deck ${st.dev_deck_left}`}
        </div>
      </div>
      <div className="right">
        <Players state={st} seats={msg.seats} acting={msg.acting} />
        {msg.human_turn && <ActionPanel meta={meta} msg={msg} act={act} />}
        {error && <div className="error">{error}</div>}
        {msg.hints.length > 0 && (
          <div className="hints">
            <b>Network suggests</b>
            {msg.hints.map((h) => (
              <button key={h.action} onClick={() => act(h.action)}>{h.label} · {(h.prob * 100).toFixed(0)}%</button>
            ))}
          </div>
        )}
        {msg.search && (
          <div className="search">
            <b>Grandmaster search</b> ({msg.search.leaves} leaves, {msg.search.ms.toFixed(0)} ms)
            {msg.search.candidates.map(([a, label, prior, value]) => (
              <div key={a}>{label}: prior {(prior * 100).toFixed(0)}%, win {(value * 100).toFixed(1)}%</div>
            ))}
          </div>
        )}
        <Log entries={msg.log} seats={msg.seats} />
      </div>
    </div>
  )
}

function Log({ entries, seats }: { entries: StateMsg['log']; seats: string[] }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { ref.current?.scrollTo(0, ref.current.scrollHeight) }, [entries])
  return (
    <div className="log" ref={ref}>
      {entries.map((e, i) => (
        <div key={i}><span style={{ color: SEAT_COLORS[e.seat] }}>{seats[e.seat]}</span> {e.label}{e.roll ? ` (${e.roll[0] + e.roll[1]})` : ''}</div>
      ))}
    </div>
  )
}

function Replays({ meta }: { meta: Meta }) {
  const [list, setList] = useState<{ id: string; seats: string[]; winner: number | null; actions: number }[]>([])
  const [frames, setFrames] = useState<Frame[] | null>(null)
  const [seats, setSeats] = useState<string[]>([])
  const [i, setI] = useState(0)
  const [playing, setPlaying] = useState(false)
  useEffect(() => { fetch('/api/replays').then((r) => r.json()).then(setList) }, [])
  useEffect(() => {
    if (!playing || !frames) return
    const t = setInterval(() => setI((x) => (x + 1 < frames.length ? x + 1 : x)), 250)
    return () => clearInterval(t)
  }, [playing, frames])
  const open = (id: string) => {
    fetch(`/api/replays/${id}`).then((r) => r.json()).then((d) => { setFrames(d.frames); setSeats(d.seats); setI(0) })
  }
  if (!frames)
    return (
      <section className="replays">
        <h2>Replays</h2>
        {list.length === 0 && <p>No replays yet. Finished games are saved here.</p>}
        {list.map((r) => (
          <div key={r.id} className="replay-row" onClick={() => open(r.id)}>
            {r.id} · {r.seats.join(' / ')} · {r.actions} moves · winner {r.winner == null ? 'none' : `${r.seats[r.winner]} (seat ${r.winner + 1})`}
          </div>
        ))}
      </section>
    )
  const f = frames[i]
  return (
    <div className="game">
      <div className="left">
        <WinBar win={f.hud} seats={seats} />
        <WinGraph series={frames.slice(0, i + 1).map((fr) => fr.hud)} seats={seats} />
        <div className="hudnote">Each seat's own win estimate from its own view, scaled to 100%. The dashed line is 25%.</div>
        <Board meta={meta} state={f.state} legal={new Set()} />
        <div className="scrub">
          <button onClick={() => setFrames(null)}>Back</button>
          <button onClick={() => setI(Math.max(0, i - 1))}>‹</button>
          <button onClick={() => setPlaying(!playing)}>{playing ? 'Pause' : 'Play'}</button>
          <button onClick={() => setI(Math.min(frames.length - 1, i + 1))}>›</button>
          <input type="range" min={0} max={frames.length - 1} value={i} onChange={(e) => setI(+e.target.value)} />
          <span>{i}/{frames.length - 1}</span>
        </div>
      </div>
      <div className="right">
        <Players state={f.state} seats={seats} acting={f.state.current} />
        <div className="log">
          {frames.slice(Math.max(1, i - 30), i + 1).map((fr, k) => (
            <div key={k}>{fr.seat != null && <span style={{ color: SEAT_COLORS[fr.seat] }}>{seats[fr.seat]}</span>} {fr.label}</div>
          ))}
        </div>
      </div>
    </div>
  )
}
