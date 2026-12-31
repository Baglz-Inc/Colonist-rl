import { useEffect, useMemo, useRef, useState } from 'react'
import './App.css'
import { Board } from './Board'
import type { Frame, Insights, Meta, Player, StateMsg } from './types'
import { DEV, RES, RES_COLORS, SEAT_COLORS, SEAT_NAMES } from './types'

function bagText(bag: number[]) {
  const parts = bag.map((n, i) => (n > 0 ? `${n} ${RES[i]}` : null)).filter(Boolean)
  return parts.length ? parts.join(', ') : 'nothing'
}

type View = 'lobby' | 'game' | 'replays'

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [view, setView] = useState<View>('lobby')
  const [seats, setSeats] = useState(['Human', 'Hard', 'Medium', 'Easy'])
  const [hints, setHints] = useState(true)
  const [delay, setDelay] = useState(0.35)
  const [seed, setSeed] = useState('')
  const [friendly, setFriendly] = useState(false)
  const [msg, setMsg] = useState<StateMsg | null>(null)
  const [insights, setInsights] = useState<Insights | null>(null)
  const [winHist, setWinHist] = useState<number[][]>([])
  const [error, setError] = useState('')
  const [dismissOver, setDismissOver] = useState(false)
  const ws = useRef<WebSocket | null>(null)

  useEffect(() => {
    fetch('/api/meta').then((r) => r.json()).then(setMeta).catch(() => setError('Server not reachable on /api'))
  }, [])

  const start = () => {
    ws.current?.close()
    setDismissOver(false)
    setInsights(null)
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    const sock = new WebSocket(`${proto}://${location.host}/ws/game`)
    const payload: Record<string, unknown> = { type: 'new', seats, hints, delay, friendly_robber: friendly }
    if (seed.trim() !== '') payload.seed = Number(seed)
    const botSeat = seats.findIndex((s) => s !== 'Human')
    if (botSeat >= 0) payload.insight_seat = botSeat
    sock.onopen = () => sock.send(JSON.stringify(payload))
    setWinHist([])
    sock.onmessage = (ev) => {
      const m = JSON.parse(ev.data)
      if (m.type === 'state') {
        setMsg(m)
        if (m.win_hist?.length) setWinHist(m.win_hist)
        else setWinHist((h) => [...h, m.hud.win])
      } else if (m.type === 'insights') {
        setInsights(m.insights)
      } else if (m.type === 'error') setError(m.message)
    }
    ws.current = sock
    setView('game')
  }

  const act = (a: number) => {
    setError('')
    ws.current?.send(JSON.stringify({ type: 'act', action: a }))
  }

  const setInsightSeat = (seat: number) => {
    ws.current?.send(JSON.stringify({ type: 'insight_seat', seat }))
  }

  if (!meta) {
    return (
      <div className="app">
        <div className="brand"><h1>Colonist RL</h1><span className="tag">{error || 'Loading…'}</span></div>
      </div>
    )
  }

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <h1>Colonist RL</h1>
          <span className="tag">Catan vs heuristic and trained bots</span>
        </div>
        <nav>
          <button className={view === 'lobby' ? 'on' : ''} onClick={() => setView('lobby')}>New game</button>
          {msg && <button className={view === 'game' ? 'on' : ''} onClick={() => setView('game')}>Current game</button>}
          <button className={view === 'replays' ? 'on' : ''} onClick={() => setView('replays')}>Replays</button>
        </nav>
        <span className="model-chip">model: {meta.model ?? 'none — Hard / Grandmaster use Medium'}</span>
      </header>
      {view === 'lobby' && (
        <Lobby
          meta={meta}
          seats={seats}
          setSeats={setSeats}
          hints={hints}
          setHints={setHints}
          delay={delay}
          setDelay={setDelay}
          seed={seed}
          setSeed={setSeed}
          friendly={friendly}
          setFriendly={setFriendly}
          start={start}
        />
      )}
      {view === 'game' && msg && (
        <GameView
          meta={meta}
          msg={msg}
          act={act}
          error={error}
          winHist={winHist}
          insights={insights}
          setInsightSeat={setInsightSeat}
          dismissOver={dismissOver}
          setDismissOver={setDismissOver}
          onLobby={() => setView('lobby')}
          onRematch={start}
        />
      )}
      {view === 'replays' && <Replays meta={meta} />}
    </div>
  )
}

function Lobby(p: {
  meta: Meta
  seats: string[]
  setSeats: (s: string[]) => void
  hints: boolean
  setHints: (b: boolean) => void
  delay: number
  setDelay: (d: number) => void
  seed: string
  setSeed: (s: string) => void
  friendly: boolean
  setFriendly: (b: boolean) => void
  start: () => void
}) {
  const options = Array.from(new Set(['Human', ...p.meta.tiers, ...p.meta.bots.filter((b) => b !== 'Random')]))
  return (
    <section className="lobby">
      <h2>Set up a game</h2>
      <p>
        Seat 1 plays first. Medium is the tuned {p.meta.medium} bot. Hard is the trained network.
        Grandmaster adds look-ahead search. Without a model file, Hard and Grandmaster use Medium.
      </p>
      <div className="seat-grid">
        {p.seats.map((s, i) => (
          <label key={i} className="seat-pick">
            <span><span className="dot" style={{ background: SEAT_COLORS[i] }} />{SEAT_NAMES[i]}</span>
            <select value={s} onChange={(e) => p.setSeats(p.seats.map((x, j) => (j === i ? e.target.value : x)))}>
              {options.map((o) => <option key={o}>{o}</option>)}
            </select>
          </label>
        ))}
      </div>
      <div className="lobby-options">
        <label>Seed (empty = random)
          <input type="text" inputMode="numeric" value={p.seed} onChange={(e) => p.setSeed(e.target.value)} placeholder="optional" />
        </label>
        <label>Bot speed (seconds)
          <input type="number" step={0.05} min={0} value={p.delay} onChange={(e) => p.setDelay(+e.target.value)} />
        </label>
        <label className="check">
          <input type="checkbox" checked={p.hints} onChange={(e) => p.setHints(e.target.checked)} />
          Show top move hints
        </label>
        <label className="check">
          <input type="checkbox" checked={p.friendly} onChange={(e) => p.setFriendly(e.target.checked)} />
          Friendly robber
        </label>
      </div>
      <button className="primary" onClick={p.start}>Start game</button>
    </section>
  )
}

function WinGraph({ series, seats }: { series: number[][]; seats: string[] }) {
  const w = 420
  const h = 72
  const n = Math.max(series.length, 2)
  const x = (i: number) => (i / (n - 1)) * w
  const y = (p: number) => h - 4 - p * (h - 8)
  return (
    <svg className="wingraph" viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Win chance over the game">
      <line x1={0} y1={y(0.25)} x2={w} y2={y(0.25)} stroke="#b8aa96" strokeDasharray="4 3" />
      {seats.map((_, s) => {
        const d = series.map((row, i) => `${i === 0 ? 'M' : 'L'}${x(i).toFixed(1)},${y(row[s] ?? 0.25).toFixed(1)}`).join(' ')
        return <path key={s} d={d} fill="none" stroke={SEAT_COLORS[s]} strokeWidth={2.2} />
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

const COST_ROAD = [1, 1, 0, 0, 0]
const COST_SETTLEMENT = [1, 1, 1, 1, 0]
const COST_CITY = [0, 0, 0, 2, 3]
const COST_DEV = [0, 0, 1, 1, 1]
const BUILD_COSTS: { key: string; label: string; cost: number[] }[] = [
  { key: 'road', label: 'Road', cost: COST_ROAD },
  { key: 'settlement', label: 'Settlement', cost: COST_SETTLEMENT },
  { key: 'city', label: 'City', cost: COST_CITY },
  { key: 'dev', label: 'Dev card', cost: COST_DEV },
]

function canAfford(hand: number[], cost: number[]) {
  return cost.every((c, i) => (hand[i] ?? 0) >= c)
}

function ResIcon({ res }: { res: number }) {
  const common = { width: 22, height: 22, viewBox: '0 0 24 24', 'aria-hidden': true as const }
  if (res === 0) {
    return (
      <svg {...common}>
        <path d="M7 20 L10 8 L13 14 L16 6 L19 20 Z" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
      </svg>
    )
  }
  if (res === 1) {
    return (
      <svg {...common}>
        <rect x="5" y="10" width="14" height="8" rx="1.5" fill="none" stroke="currentColor" strokeWidth="2" />
        <path d="M8 10 V8 H16 V10" fill="none" stroke="currentColor" strokeWidth="2" />
      </svg>
    )
  }
  if (res === 2) {
    return (
      <svg {...common}>
        <ellipse cx="12" cy="14" rx="6" ry="4.5" fill="none" stroke="currentColor" strokeWidth="2" />
        <circle cx="9.5" cy="13" r="1" fill="currentColor" />
        <circle cx="14.5" cy="13" r="1" fill="currentColor" />
        <path d="M12 9.5 C12 7 14 6 15 5" fill="none" stroke="currentColor" strokeWidth="2" />
      </svg>
    )
  }
  if (res === 3) {
    return (
      <svg {...common}>
        <circle cx="12" cy="13" r="5.5" fill="none" stroke="currentColor" strokeWidth="2" />
        <path d="M12 7.5 V5 M9 8.5 L7.5 6.5 M15 8.5 L16.5 6.5" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
      </svg>
    )
  }
  return (
    <svg {...common}>
      <path d="M6 16 L12 6 L18 16 Z" fill="none" stroke="currentColor" strokeWidth="2" strokeLinejoin="round" />
      <path d="M9 16 L12 11 L15 16" fill="none" stroke="currentColor" strokeWidth="2" />
    </svg>
  )
}

/** Seat whose private hand the tray should show (acting human in hotseat). */
function handFocusSeat(seats: string[], acting: number, players: Player[]): number | null {
  const humans = seats.map((s, i) => (s === 'Human' ? i : -1)).filter((i) => i >= 0)
  if (humans.length === 0) return null
  if (humans.includes(acting) && players[acting]?.hand) return acting
  const withHand = humans.find((i) => players[i]?.hand)
  return withHand ?? null
}

function Players({ state, seats, acting }: { state: Frame['state']; seats: string[]; acting: number }) {
  return (
    <div className="players">
      {state.players.map((pl, i) => (
        <div key={i} className={`player compact ${i === acting ? 'acting' : ''}`} style={{ borderColor: SEAT_COLORS[i] }}>
          <div className="pname">
            <span><span className="dot" style={{ background: SEAT_COLORS[i] }} />{SEAT_NAMES[i]}</span>
            <span className="tier">{seats[i]}</span>
          </div>
          <div className="pstats">
            VP {pl.vp ?? pl.public_vp}{pl.vp == null ? '?' : ''}
            {' · '}
            <span className="card-count" title="Resource cards">{pl.cards} cards</span>
            {' · '}
            <span title="Development cards">{pl.dev_cards} dev</span>
            {state.longest_road === i && <span className="badge">LR</span>}
            {state.largest_army === i && <span className="badge la">LA</span>}
          </div>
          <div className="pstats muted-row">knights {pl.knights} · road {pl.road_len}</div>
        </div>
      ))}
    </div>
  )
}

function YourHandTray({
  seat,
  seats,
  player,
  acting,
}: {
  seat: number
  seats: string[]
  player: Player
  acting: number
}) {
  const hand = player.hand ?? [0, 0, 0, 0, 0]
  const handKey = `${hand[0]},${hand[1]},${hand[2]},${hand[3]},${hand[4]}`
  const dev = player.dev_hand ?? [0, 0, 0, 0, 0]
  const bought = player.dev_bought_this_turn ?? [0, 0, 0, 0, 0]
  const ports = player.ports_owned ?? [false, false, false, false, false, false]
  const prev = useRef<number[] | null>(null)
  const [flash, setFlash] = useState<Record<number, { kind: 'gain' | 'loss'; delta: number }>>({})
  const [pulseTotal, setPulseTotal] = useState(false)

  useEffect(() => {
    const before = prev.current
    const now = handKey.split(',').map(Number)
    prev.current = now
    if (!before) return
    const next: Record<number, { kind: 'gain' | 'loss'; delta: number }> = {}
    let changed = false
    for (let r = 0; r < 5; r++) {
      const d = now[r] - before[r]
      if (d > 0) {
        next[r] = { kind: 'gain', delta: d }
        changed = true
      } else if (d < 0) {
        next[r] = { kind: 'loss', delta: d }
        changed = true
      }
    }
    if (!changed) return
    setFlash(next)
    setPulseTotal(true)
    const t = window.setTimeout(() => {
      setFlash({})
      setPulseTotal(false)
    }, 900)
    return () => window.clearTimeout(t)
  }, [handKey])

  const total = hand.reduce((a, b) => a + b, 0)
  const isYou = seats[seat] === 'Human'
  const title = isYou
    ? acting === seat
      ? 'Your hand'
      : `Your hand · ${SEAT_NAMES[seat]} (waiting)`
    : `${SEAT_NAMES[seat]} hand`

  const portBits: string[] = []
  if (ports[5]) portBits.push('3:1 any')
  RES.forEach((name, r) => {
    if (ports[r]) portBits.push(`2:1 ${name}`)
  })
  if (portBits.length === 0) portBits.push('4:1 bank only')

  return (
    <section className="your-hand" aria-label={title}>
      <header className="your-hand-head">
        <div>
          <h3>{title}</h3>
          <p className="your-hand-sub">
            <span className="dot" style={{ background: SEAT_COLORS[seat] }} />
            {SEAT_NAMES[seat]} · {seats[seat]}
          </p>
        </div>
        <div className={`total-pill ${pulseTotal ? 'pulse' : ''}`}>
          <span className="total-n">{total}</span>
          <span className="total-l">{total === 1 ? 'card' : 'cards'}</span>
        </div>
      </header>

      <div className="res-tray">
        {RES.map((name, r) => (
          <div
            key={name}
            className={`res-card r${r} ${flash[r]?.kind ?? ''} ${hand[r] === 0 ? 'empty' : ''}`}
            style={{ ['--res' as string]: RES_COLORS[r] }}
          >
            <span className="res-icon"><ResIcon res={r} /></span>
            <span className="res-name">{name}</span>
            <span className="res-count">{hand[r]}</span>
            {flash[r]?.kind === 'gain' && <span className="delta">+{flash[r].delta}</span>}
            {flash[r]?.kind === 'loss' && <span className="delta">{flash[r].delta}</span>}
          </div>
        ))}
      </div>

      <div className="hand-meta">
        <div className="afford-row">
          <span className="meta-label">You can afford</span>
          <div className="afford-chips">
            {BUILD_COSTS.map((b) => {
              const ok = canAfford(hand, b.cost)
              return (
                <span key={b.key} className={`afford ${ok ? 'yes' : 'no'}`} title={b.cost.map((c, i) => (c ? `${c} ${RES[i]}` : null)).filter(Boolean).join(', ')}>
                  {ok ? '✓' : '·'} {b.label}
                </span>
              )
            })}
          </div>
        </div>
        <div className="port-row">
          <span className="meta-label">Your ports</span>
          <div className="port-chips">
            {portBits.map((p) => (
              <span key={p} className="port-chip">{p}</span>
            ))}
          </div>
        </div>
      </div>

      <div className="dev-tray">
        <span className="meta-label">Development cards</span>
        <div className="dev-groups">
          <div className="dev-group">
            <span className="dev-group-title">Playable</span>
            <div className="dev-cards">
              {DEV.map((name, d) => {
                const n = Math.max(0, (dev[d] ?? 0) - (bought[d] ?? 0))
                if (d === 1) return null // VP never playable as an action
                if (n <= 0) return null
                return <span key={name} className="dcard big">{name}{n > 1 ? ` ×${n}` : ''}</span>
              })}
              {!DEV.some((__, d) => d !== 1 && (dev[d] ?? 0) - (bought[d] ?? 0) > 0) && (
                <span className="dev-empty">none</span>
              )}
            </div>
          </div>
          <div className="dev-group">
            <span className="dev-group-title">Bought this turn</span>
            <div className="dev-cards">
              {DEV.map((name, d) => {
                const n = bought[d] ?? 0
                if (n <= 0) return null
                return <span key={name} className="dcard big bought">{name}{n > 1 ? ` ×${n}` : ''}</span>
              })}
              {!bought.some((n) => n > 0) && <span className="dev-empty">none</span>}
            </div>
          </div>
          {(dev[1] ?? 0) > 0 && (
            <div className="dev-group">
              <span className="dev-group-title">Victory point</span>
              <div className="dev-cards">
                <span className="dcard big vp">VP ×{dev[1]}</span>
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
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
          {SEAT_NAMES[dom.proposer]} offers {bagLabel(dom.offer_give)} for {bagLabel(dom.offer_want)}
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
    <div className="actions panel">
      <div className="phase">Your move · {phase}{phase === 'Discard' ? ` (${msg.state.discard_left[seat]} left)` : ''}</div>
      {!inDomestic && (
        <div className="row">
          {btn(C.A_ROLL, 'Roll dice')}
          {btn(C.A_BUY_DEV, 'Buy development card')}
          {btn(C.A_KNIGHT, 'Play knight')}
          {btn(C.A_PLAY_ROAD_BUILDING, 'Play Road Building')}
          {btn(C.A_PLAY_YEAR_OF_PLENTY, 'Play Year of Plenty')}
          {btn(C.A_PLAY_MONOPOLY, 'Play Monopoly')}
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
        <div className="row">Steal from: {range(C.A_STEAL, C.A_DISCARD).map((a) => btn(a, SEAT_NAMES[(seat + a - C.A_STEAL + 1) % 4]))}</div>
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

function Dice({ roll }: { roll: [number, number] | null }) {
  if (!roll) return <span className="dice"><span className="die">?</span><span className="die">?</span></span>
  return (
    <span className="dice" key={`${roll[0]}-${roll[1]}-${roll[0] + roll[1]}`}>
      <span className="die">{roll[0]}</span>
      <span className="die">{roll[1]}</span>
      <span>= {roll[0] + roll[1]}</span>
    </span>
  )
}

function Log({ entries, seats }: { entries: StateMsg['log']; seats: string[] }) {
  const ref = useRef<HTMLDivElement>(null)
  useEffect(() => { ref.current?.scrollTo(0, ref.current.scrollHeight) }, [entries])
  return (
    <div className="log" ref={ref}>
      {entries.map((e, i) => (
        <div className="entry" key={i}>
          <span style={{ color: SEAT_COLORS[e.seat], fontWeight: 700 }}>{seats[e.seat]}</span>
          {' '}{e.label}{e.roll ? ` (${e.roll[0]}+${e.roll[1]}=${e.roll[0] + e.roll[1]})` : ''}
        </div>
      ))}
    </div>
  )
}

function pct(x: number) {
  return `${(x * 100).toFixed(0)}%`
}

function InsightsPanel({
  insights,
  seats,
  focus,
  onFocus,
  winHist,
  hud,
}: {
  insights: Insights | null
  seats: string[]
  focus: number
  onFocus: (s: number) => void
  winHist: number[][]
  hud: number[]
}) {
  return (
    <aside className="panel insights">
      <h3>Agent insights</h3>
      <div className="insight-tabs">
        {seats.map((_, i) => (
          <button key={i} className={focus === i ? 'on' : ''} onClick={() => onFocus(i)}>
            <span className="dot" style={{ background: SEAT_COLORS[i] }} />{SEAT_NAMES[i]}
          </button>
        ))}
      </div>
      <div className="insight-block">
        <h4>Win chance (value head)</h4>
        <WinBar win={hud} seats={seats} />
        <WinGraph series={winHist.length ? winHist : [hud]} seats={seats} />
        <div className="hudnote">Estimate from the value network when a model is loaded; otherwise flat 25%. Dashed line = 25%.</div>
      </div>
      {!insights && <div className="insight-method">Computing rollouts…</div>}
      {insights?.error && <div className="error">{insights.error}</div>}
      {insights && !insights.error && (
        <>
          <p className="insight-method">
            {insights.method}. Sample size {insights.samples}. All figures below are estimates ({insights.ms.toFixed(0)} ms).
            Source: {insights.source}{insights.model_loaded ? '' : ' (no model loaded)'}.
          </p>
          <div className="insight-block">
            <h4>Rollout win / LR / LA</h4>
            {seats.map((_, i) => (
              <div key={i}>
                <div className="rate-row">
                  <span><span className="dot" style={{ background: SEAT_COLORS[i] }} />win</span>
                  <div className="rate-bar"><span style={{ width: pct(insights.rollout.win_rate[i]), background: SEAT_COLORS[i] }} /></div>
                  <span>{pct(insights.rollout.win_rate[i])}</span>
                </div>
                <div className="rate-row">
                  <span>LR</span>
                  <div className="rate-bar"><span style={{ width: pct(insights.rollout.longest_road_rate[i]), background: SEAT_COLORS[i] }} /></div>
                  <span>{pct(insights.rollout.longest_road_rate[i])}</span>
                </div>
                <div className="rate-row">
                  <span>LA</span>
                  <div className="rate-bar"><span style={{ width: pct(insights.rollout.largest_army_rate[i]), background: SEAT_COLORS[i] }} /></div>
                  <span>{pct(insights.rollout.largest_army_rate[i])}</span>
                </div>
              </div>
            ))}
            <div className="hudnote">
              Expected turns to win (focus):{' '}
              {insights.rollout.expected_turns_to_win[focus] == null
                ? 'n/a (no wins in sample)'
                : insights.rollout.expected_turns_to_win[focus]!.toFixed(1)}
              {insights.rollout.no_winner_rate > 0 ? ` · no winner ${pct(insights.rollout.no_winner_rate)}` : ''}
            </div>
          </div>
          <div className="insight-block">
            <h4>Exit strategy (focus seat)</h4>
            <div className="hudnote">Mean VP mix in rollouts where {SEAT_NAMES[focus]} wins.</div>
            <div className="exit-grid">
              <span>Settlements {insights.rollout.exit[focus].settlements.toFixed(1)}</span>
              <span>Cities {insights.rollout.exit[focus].cities.toFixed(1)}</span>
              <span>Longest Road {insights.rollout.exit[focus].longest_road.toFixed(1)}</span>
              <span>Largest Army {insights.rollout.exit[focus].largest_army.toFixed(1)}</span>
              <span>VP cards {insights.rollout.exit[focus].vp_cards.toFixed(1)}</span>
            </div>
            {insights.plan && (
              <div className="hudnote" style={{ marginTop: 6 }}>
                Heuristic plan: {insights.plan.label} ({insights.plan.kind})
              </div>
            )}
          </div>
          {(insights.top_moves.length > 0 || insights.search) && (
            <div className="insight-block">
              <h4>Policy / search</h4>
              <div className="move-list">
                {insights.search
                  ? insights.search.candidates.map(([a, label, prior, value]) => (
                      <div className="mv" key={a}>
                        <span>{label}</span>
                        <span>prior {pct(prior)} · leaf {pct(value)}</span>
                      </div>
                    ))
                  : insights.top_moves.map((m) => (
                      <div className="mv" key={m.action}>
                        <span>{m.label}</span>
                        <span>{pct(m.prob)}</span>
                      </div>
                    ))}
              </div>
              {insights.search && (
                <div className="hudnote">{insights.search.leaves} leaves · {insights.search.ms.toFixed(0)} ms</div>
              )}
            </div>
          )}
          {insights.trade_advice && (
            <div className="insight-block">
              <h4>Trade advice</h4>
              <div className="hudnote">
                {SEAT_NAMES[insights.trade_advice.proposer]} offers {bagText(insights.trade_advice.offer_give)} for{' '}
                {bagText(insights.trade_advice.offer_want)}.
              </div>
              {!insights.trade_advice.model_loaded && (
                <div className="hudnote">{insights.trade_advice.note}</div>
              )}
              {insights.trade_advice.model_loaded && (
                <>
                  <div className="exit-grid">
                    <span>
                      Recommend:{' '}
                      {insights.trade_advice.recommend === 'reject'
                        ? 'reject (shut down)'
                        : insights.trade_advice.recommend === 'counter'
                          ? 'counter'
                          : insights.trade_advice.recommend}
                    </span>
                    {insights.trade_advice.delta_me_accept_vs_reject != null && (
                      <span>Δ you (accept−reject) {(insights.trade_advice.delta_me_accept_vs_reject * 100).toFixed(1)}%</span>
                    )}
                    {insights.trade_advice.delta_proposer_accept_vs_reject != null && (
                      <span>Δ offerer {(insights.trade_advice.delta_proposer_accept_vs_reject * 100).toFixed(1)}%</span>
                    )}
                    {insights.trade_advice.win_if_accept && (
                      <span>Your win if accept {(insights.trade_advice.win_if_accept[focus] * 100).toFixed(1)}%</span>
                    )}
                    {insights.trade_advice.win_if_reject && (
                      <span>Your win if reject {(insights.trade_advice.win_if_reject[focus] * 100).toFixed(1)}%</span>
                    )}
                    {!insights.trade_advice.legal?.accept && <span>Accept not legal (cards)</span>}
                  </div>
                  <div className="hudnote">{insights.trade_advice.method}</div>
                </>
              )}
            </div>
          )}
          <div className="insight-block">
            <h4>Production / ports</h4>
            <div className="hudnote">
              Expected income per roll (board math). Focus values <b>{insights.valued_resource}</b> most right now
              (heuristic priority{insights.model_loaded ? '; policy uses the network for moves' : ''}).
              Ports: {insights.ports.length ? insights.ports.join(', ') : 'none'}.
            </div>
            <table className="prod-table">
              <thead>
                <tr>
                  <th />
                  {RES.map((r) => <th key={r} style={{ color: RES_COLORS[RES.indexOf(r)] }}>{r.slice(0, 1)}</th>)}
                </tr>
              </thead>
              <tbody>
                {insights.production.map((row, i) => (
                  <tr key={i} style={{ fontWeight: i === focus ? 700 : 400 }}>
                    <td>{SEAT_NAMES[i]}</td>
                    {row.map((v, r) => <td key={r}>{v.toFixed(2)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </aside>
  )
}

function GameOver({
  seats,
  winner,
  onLobby,
  onRematch,
  onDismiss,
}: {
  seats: string[]
  winner: number | null
  onLobby: () => void
  onRematch: () => void
  onDismiss: () => void
}) {
  return (
    <div className="game-over">
      <div className="card">
        <h2>{winner == null ? 'No winner' : `${SEAT_NAMES[winner]} wins`}</h2>
        <p>{winner == null ? 'The game ended without a winner.' : `${seats[winner]} reached 10 victory points.`}</p>
        <div className="actions-row">
          <button className="primary" onClick={onRematch}>Play again</button>
          <button onClick={onLobby}>Lobby</button>
          <button onClick={onDismiss}>Keep viewing</button>
        </div>
      </div>
    </div>
  )
}

function GameView({
  meta, msg, act, error, winHist, insights, setInsightSeat, dismissOver, setDismissOver, onLobby, onRematch,
}: {
  meta: Meta
  msg: StateMsg
  act: (a: number) => void
  error: string
  winHist: number[][]
  insights: Insights | null
  setInsightSeat: (s: number) => void
  dismissOver: boolean
  setDismissOver: (b: boolean) => void
  onLobby: () => void
  onRematch: () => void
}) {
  const legal = useMemo(() => new Set(msg.legal), [msg.legal])
  const st = msg.state
  const focus = msg.insight_seat
  const traySeat = handFocusSeat(msg.seats, msg.acting, st.players)
  return (
    <>
      {msg.over && !dismissOver && (
        <GameOver seats={msg.seats} winner={msg.winner} onLobby={onLobby} onRematch={onRematch} onDismiss={() => setDismissOver(true)} />
      )}
      <div className="game-shell">
        <div className="panel">
          <h3>Players</h3>
          <Players state={st} seats={msg.seats} acting={msg.acting} />
          <h3 style={{ marginTop: 12 }}>Game log</h3>
          <Log entries={msg.log} seats={msg.seats} />
        </div>
        <div className="center-col">
          <div className="board-wrap">
            <div className="board-meta">
              <span>Turn {st.turn} · seed {msg.seed} · {msg.over ? 'game over' : `${msg.seats[msg.acting]} to act`}</span>
              <Dice roll={st.last_roll} />
            </div>
            <Board meta={meta} state={st} legal={legal} onAction={act} />
            <div className="board-meta">
              <span>Bank {st.bank.join('/')} · dev deck {st.dev_deck_left}</span>
            </div>
          </div>
          {traySeat != null && st.players[traySeat]?.hand && (
            <YourHandTray
              seat={traySeat}
              seats={msg.seats}
              player={st.players[traySeat]}
              acting={msg.acting}
            />
          )}
          {msg.human_turn && <ActionPanel meta={meta} msg={msg} act={act} />}
          {error && <div className="error panel">{error}</div>}
          {msg.hints.length > 0 && (
            <div className="hints panel">
              <b>Network suggests</b>
              {msg.hints.map((h) => (
                <button key={h.action} onClick={() => act(h.action)}>{h.label} · {(h.prob * 100).toFixed(0)}%</button>
              ))}
            </div>
          )}
        </div>
        <InsightsPanel
          insights={insights}
          seats={msg.seats}
          focus={focus}
          onFocus={setInsightSeat}
          winHist={winHist}
          hud={msg.hud.win}
        />
      </div>
    </>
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
  if (!frames) {
    return (
      <section className="replays">
        <h2>Replays</h2>
        {list.length === 0 && <p>No finished replays yet.</p>}
        {list.map((r) => (
          <div key={r.id} className="replay-row" onClick={() => open(r.id)}>
            {r.id} · {r.seats.join(' / ')} · {r.actions} moves · winner {r.winner == null ? 'none' : `${r.seats[r.winner]}`}
          </div>
        ))}
      </section>
    )
  }
  const f = frames[i]
  return (
    <div className="game-shell">
      <div className="panel">
        <h3>Players</h3>
        <Players state={f.state} seats={seats} acting={f.state.current} />
      </div>
      <div className="center-col">
        <div className="board-wrap">
          <WinBar win={f.hud} seats={seats} />
          <WinGraph series={frames.slice(0, i + 1).map((fr) => fr.hud)} seats={seats} />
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
      </div>
      <div className="panel">
        <h3>Log</h3>
        <div className="log">
          {frames.slice(Math.max(1, i - 30), i + 1).map((fr, k) => (
            <div className="entry" key={k}>{fr.seat != null && <span style={{ color: SEAT_COLORS[fr.seat], fontWeight: 700 }}>{seats[fr.seat]}</span>} {fr.label}</div>
          ))}
        </div>
      </div>
    </div>
  )
}
