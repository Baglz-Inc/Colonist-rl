import type { GameState, Meta } from './types'
import { RES, SEAT_COLORS, TILE_COLORS } from './types'

interface Props {
  meta: Meta
  state: GameState
  legal: Set<number>
  onAction?: (a: number) => void
}

const PIPS: Record<number, number> = { 2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1 }

export function Board({ meta, state, legal, onAction }: Props) {
  const C = meta.constants
  const { tile_xy, vertex_xy, edge_vertices, tile_vertices } = meta.topology
  const xs = vertex_xy.map((p) => p[0])
  const ys = vertex_xy.map((p) => p[1])
  const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys)
  const span = Math.max(maxX - minX, maxY - minY)
  const unit = span / 10
  const pad = unit * 1.85
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2
  const P = (p: [number, number]) => [p[0], -p[1]] as [number, number]
  const click = (a: number) => legal.has(a) && onAction?.(a)

  const hexes = tile_xy.map((c, t) => {
    const pts = tile_vertices[t]
      .map((v) => vertex_xy[v])
      .sort((a, b) => Math.atan2(a[1] - c[1], a[0] - c[0]) - Math.atan2(b[1] - c[1], b[0] - c[0]))
      .map((p) => P(p).join(','))
      .join(' ')
    const [x, y] = P(c)
    const num = state.tile_num[t]
    const res = state.tile_res[t]
    const robberAct = C.A_ROBBER + t
    const canRob = legal.has(robberAct)
    const fill = TILE_COLORS[res]
    return (
      <g key={`t${t}`} onClick={() => click(robberAct)} style={{ cursor: canRob ? 'pointer' : 'default' }}>
        <polygon points={pts} fill={fill} stroke="#1a3a42" strokeWidth={unit * 0.045} opacity={canRob ? 0.82 : 1} />
        <polygon points={pts} fill="url(#hexShine)" opacity={0.22} />
        {num > 0 && (
          <g>
            <circle cx={x} cy={y} r={unit * 0.34} fill="#f4efe3" stroke="#2a2a2a" strokeWidth={unit * 0.025} />
            <text x={x} y={y + unit * 0.02} textAnchor="middle" fontSize={unit * 0.32} fontWeight={800} fill={num === 6 || num === 8 ? '#b71c1c' : '#1c1c1c'} fontFamily="var(--font-display)">
              {num}
            </text>
            <text x={x} y={y + unit * 0.24} textAnchor="middle" fontSize={unit * 0.15} fill="#555" letterSpacing={1}>
              {'●'.repeat(PIPS[num] ?? 0)}
            </text>
          </g>
        )}
        {res === 5 && (
          <text x={x} y={y + unit * 0.08} textAnchor="middle" fontSize={unit * 0.22} fill="#6d5c45" opacity={0.7}>░░</text>
        )}
        {state.robber === t && (
          <g>
            <ellipse cx={x - unit * 0.38} cy={y - unit * 0.22} rx={unit * 0.2} ry={unit * 0.16} fill="#1a1a1a" stroke="#eee" strokeWidth={unit * 0.03} />
            <circle cx={x - unit * 0.38} cy={y - unit * 0.38} r={unit * 0.12} fill="#222" stroke="#eee" strokeWidth={unit * 0.025} />
          </g>
        )}
        {canRob && <circle cx={x} cy={y} r={unit * 0.55} fill="none" stroke="#fff8" strokeDasharray={`${unit * 0.08} ${unit * 0.06}`} strokeWidth={unit * 0.05} className="pulse-ring" />}
      </g>
    )
  })

  const ports = state.ports.map(([e, kind], i) => {
    const [a, b] = edge_vertices[e]
    const m: [number, number] = [(vertex_xy[a][0] + vertex_xy[b][0]) / 2, (vertex_xy[a][1] + vertex_xy[b][1]) / 2]
    const dx = m[0] - cx, dy = m[1] - cy
    const len = Math.hypot(dx, dy) || 1
    const o: [number, number] = [m[0] + (dx / len) * unit * 0.6, m[1] + (dy / len) * unit * 0.6]
    const [x, y] = P(o)
    return (
      <g key={`p${i}`}>
        <line x1={P(vertex_xy[a])[0]} y1={P(vertex_xy[a])[1]} x2={x} y2={y} stroke="#5c4030" strokeWidth={unit * 0.06} />
        <line x1={P(vertex_xy[b])[0]} y1={P(vertex_xy[b])[1]} x2={x} y2={y} stroke="#5c4030" strokeWidth={unit * 0.06} />
        <rect x={x - unit * 0.28} y={y - unit * 0.2} width={unit * 0.56} height={unit * 0.4} rx={unit * 0.06} fill={kind === 5 ? '#f7f2e8' : TILE_COLORS[kind]} stroke="#5c4030" strokeWidth={unit * 0.035} />
        <text x={x} y={y + unit * 0.08} textAnchor="middle" fontSize={unit * 0.18} fontWeight={700} fill="#1a1a1a">
          {kind === 5 ? '3:1' : '2:1'}
        </text>
        <title>{kind === 5 ? 'generic 3:1 harbor' : `${RES[kind]} 2:1 harbor`}</title>
      </g>
    )
  })

  const roads = edge_vertices.map(([a, b], e) => {
    const owner = state.roads[e]
    const act = C.A_ROAD + e
    const can = legal.has(act)
    if (owner === 255 && !can) return null
    const [x1, y1] = P(vertex_xy[a])
    const [x2, y2] = P(vertex_xy[b])
    return (
      <line
        key={`e${e}`}
        x1={x1 + (x2 - x1) * 0.14}
        y1={y1 + (y2 - y1) * 0.14}
        x2={x2 - (x2 - x1) * 0.14}
        y2={y2 - (y2 - y1) * 0.14}
        stroke={owner === 255 ? '#ffffffcc' : SEAT_COLORS[owner]}
        strokeWidth={unit * (owner === 255 ? 0.13 : 0.18)}
        strokeLinecap="round"
        strokeDasharray={owner === 255 ? `${unit * 0.1} ${unit * 0.08}` : undefined}
        style={{ cursor: can ? 'pointer' : 'default' }}
        onClick={() => click(act)}
      />
    )
  })

  const verts = vertex_xy.map((p, v) => {
    const b = state.buildings[v]
    const settleAct = C.A_SETTLE + v, cityAct = C.A_CITY + v
    const canS = legal.has(settleAct), canC = legal.has(cityAct)
    const [x, y] = P(p)
    if (b === 0 && !canS) return null
    if (b === 0)
      return <circle key={`v${v}`} cx={x} cy={y} r={unit * 0.15} fill="#ffffffdd" stroke="#222" strokeWidth={unit * 0.03} style={{ cursor: 'pointer' }} onClick={() => click(settleAct)} className="pulse-ring" />
    const seat = b <= 4 ? b - 1 : b - 5
    const city = b > 4
    const s = unit * (city ? 0.28 : 0.2)
    const color = SEAT_COLORS[seat]
    return (
      <g key={`v${v}`} onClick={() => click(cityAct)} style={{ cursor: canC ? 'pointer' : 'default' }}>
        {city ? (
          <>
            <rect x={x - s} y={y - s * 0.7} width={2 * s} height={s * 1.5} fill={color} stroke="#111" strokeWidth={unit * 0.04} />
            <polygon points={`${x - s},${y - s * 0.7} ${x},${y - s * 1.35} ${x + s},${y - s * 0.7}`} fill={color} stroke="#111" strokeWidth={unit * 0.04} />
          </>
        ) : (
          <polygon points={`${x},${y - s * 1.35} ${x + s},${y - s * 0.25} ${x + s},${y + s} ${x - s},${y + s} ${x - s},${y - s * 0.25}`} fill={color} stroke="#111" strokeWidth={unit * 0.04} />
        )}
        {canC && <circle cx={x} cy={y} r={s * 1.75} fill="none" stroke="#fff" strokeWidth={unit * 0.05} strokeDasharray="3 2" className="pulse-ring" />}
      </g>
    )
  })

  const [vx0, vy0] = [minX - pad, -(maxY + pad)]
  const w = maxX - minX + 2 * pad
  const h = maxY - minY + 2 * pad
  return (
    <svg className="board" viewBox={`${vx0} ${vy0} ${w} ${h}`}>
      <defs>
        <radialGradient id="seaGrad" cx="50%" cy="45%" r="65%">
          <stop offset="0%" stopColor="#2a7ea0" />
          <stop offset="55%" stopColor="#1a5f78" />
          <stop offset="100%" stopColor="#0e3d4f" />
        </radialGradient>
        <linearGradient id="hexShine" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#fff" />
          <stop offset="100%" stopColor="#0000" />
        </linearGradient>
      </defs>
      <rect x={vx0} y={vy0} width={w} height={h} fill="url(#seaGrad)" rx={unit * 0.35} />
      {ports}
      {hexes}
      {roads}
      {verts}
    </svg>
  )
}
