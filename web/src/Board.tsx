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
  const pad = unit * 1.6
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2
  // Engine y grows upward; SVG y grows downward.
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
    const robberAct = C.A_ROBBER + t
    const canRob = legal.has(robberAct)
    return (
      <g key={`t${t}`} onClick={() => click(robberAct)} style={{ cursor: canRob ? 'pointer' : 'default' }}>
        <polygon points={pts} fill={TILE_COLORS[state.tile_res[t]]} stroke="#f4ecd8" strokeWidth={unit * 0.06} opacity={canRob ? 0.75 : 1} />
        {num > 0 && (
          <>
            <circle cx={x} cy={y} r={unit * 0.32} fill="#f8f1dc" stroke="#333" strokeWidth={unit * 0.02} />
            <text x={x} y={y + unit * 0.05} textAnchor="middle" fontSize={unit * 0.3} fontWeight={700} fill={num === 6 || num === 8 ? '#c62828' : '#222'}>
              {num}
            </text>
            <text x={x} y={y + unit * 0.22} textAnchor="middle" fontSize={unit * 0.14} fill="#555">
              {'•'.repeat(PIPS[num] ?? 0)}
            </text>
          </>
        )}
        {state.robber === t && <circle cx={x - unit * 0.42} cy={y - unit * 0.3} r={unit * 0.17} fill="#222" stroke="#fff" strokeWidth={unit * 0.03} />}
        {canRob && <circle cx={x} cy={y} r={unit * 0.5} fill="none" stroke="#fff" strokeDasharray="4 3" strokeWidth={unit * 0.05} />}
      </g>
    )
  })

  const ports = state.ports.map(([e, kind], i) => {
    const [a, b] = edge_vertices[e]
    const m: [number, number] = [(vertex_xy[a][0] + vertex_xy[b][0]) / 2, (vertex_xy[a][1] + vertex_xy[b][1]) / 2]
    const dx = m[0] - cx, dy = m[1] - cy
    const len = Math.hypot(dx, dy) || 1
    const o: [number, number] = [m[0] + (dx / len) * unit * 0.55, m[1] + (dy / len) * unit * 0.55]
    const [x, y] = P(o)
    return (
      <g key={`p${i}`}>
        <line x1={P(vertex_xy[a])[0]} y1={P(vertex_xy[a])[1]} x2={x} y2={y} stroke="#7a5c3a" strokeWidth={unit * 0.05} />
        <line x1={P(vertex_xy[b])[0]} y1={P(vertex_xy[b])[1]} x2={x} y2={y} stroke="#7a5c3a" strokeWidth={unit * 0.05} />
        <circle cx={x} cy={y} r={unit * 0.27} fill={kind === 5 ? '#fff' : TILE_COLORS[kind]} stroke="#7a5c3a" strokeWidth={unit * 0.04} />
        <text x={x} y={y + unit * 0.07} textAnchor="middle" fontSize={unit * 0.17} fontWeight={700}>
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
        x1={x1 + (x2 - x1) * 0.15}
        y1={y1 + (y2 - y1) * 0.15}
        x2={x2 - (x2 - x1) * 0.15}
        y2={y2 - (y2 - y1) * 0.15}
        stroke={owner === 255 ? '#ffffffaa' : SEAT_COLORS[owner]}
        strokeWidth={unit * (owner === 255 ? 0.12 : 0.16)}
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
      return <circle key={`v${v}`} cx={x} cy={y} r={unit * 0.14} fill="#ffffffcc" stroke="#333" style={{ cursor: 'pointer' }} onClick={() => click(settleAct)} />
    const seat = b <= 4 ? b - 1 : b - 5
    const city = b > 4
    const s = unit * (city ? 0.26 : 0.19)
    return (
      <g key={`v${v}`} onClick={() => click(cityAct)} style={{ cursor: canC ? 'pointer' : 'default' }}>
        {city ? (
          <rect x={x - s} y={y - s} width={2 * s} height={2 * s} fill={SEAT_COLORS[seat]} stroke="#111" strokeWidth={unit * 0.04} />
        ) : (
          <polygon points={`${x},${y - s * 1.3} ${x + s},${y - s * 0.3} ${x + s},${y + s} ${x - s},${y + s} ${x - s},${y - s * 0.3}`} fill={SEAT_COLORS[seat]} stroke="#111" strokeWidth={unit * 0.04} />
        )}
        {canC && <circle cx={x} cy={y} r={s * 1.7} fill="none" stroke="#fff" strokeWidth={unit * 0.05} strokeDasharray="3 2" />}
      </g>
    )
  })

  const [vx0, vy0] = [minX - pad, -(maxY + pad)]
  return (
    <svg className="board" viewBox={`${vx0} ${vy0} ${maxX - minX + 2 * pad} ${maxY - minY + 2 * pad}`}>
      <rect x={vx0} y={vy0} width={maxX - minX + 2 * pad} height={maxY - minY + 2 * pad} fill="#3c7fb5" rx={unit * 0.4} />
      {ports}
      {hexes}
      {roads}
      {verts}
    </svg>
  )
}
