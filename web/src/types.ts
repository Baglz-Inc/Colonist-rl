export type Constants = Record<string, number>

export interface Meta {
  tiers: string[]
  bots: string[]
  medium: string
  model: string | null
  constants: Constants
  topology: {
    tile_xy: [number, number][]
    vertex_xy: [number, number][]
    edge_vertices: [number, number][]
    tile_vertices: number[][]
  }
}

export interface Player {
  cards: number
  hand: number[] | null
  dev_cards: number
  dev_hand: number[] | null
  knights: number
  road_len: number
  public_vp: number
  vp: number | null
}

export interface TradeReply {
  kind: 'none' | 'pending' | 'accept' | 'reject' | 'counter'
  give?: number[]
  want?: number[]
}

export interface DomesticTrade {
  proposer: number
  composer: number
  give: number[]
  want: number[]
  offer_give: number[]
  offer_want: number[]
  is_counter: boolean
  replies: TradeReply[]
}

export interface GameState {
  bank: number[]
  buildings: number[]
  roads: number[]
  robber: number
  turn: number
  current: number
  phase: string
  public_vp: number[]
  knights: number[]
  longest_road: number | null
  largest_army: number | null
  last_roll: [number, number] | null
  winner: number | null
  tile_res: number[]
  tile_num: number[]
  ports: [number, number][]
  dev_deck_left: number
  discard_left: number[]
  players: Player[]
  domestic_offers?: number
  domestic?: DomesticTrade | null
}

export interface LogEntry {
  seat: number
  action: number
  label: string
  roll?: [number, number]
}

export interface Hint {
  action: number
  label: string
  prob: number
}

export interface SearchInfo {
  candidates: [number, string, number, number][]
  ms: number
  leaves: number
}

export interface StateMsg {
  type: 'state'
  state: GameState
  seats: string[]
  acting: number
  human_turn: boolean
  legal: number[]
  hud: { win: number[]; from_seat: number }
  hints: Hint[]
  log: LogEntry[]
  over: boolean
  winner: number | null
  replay_id: string
  search: SearchInfo | null
}

export interface Frame {
  state: GameState
  action: number | null
  label: string
  seat: number | null
  hud: number[]
}

export const RES = ['wood', 'brick', 'sheep', 'wheat', 'ore']
export const DEV = ['knight', 'VP', 'road building', 'year of plenty', 'monopoly']
export const SEAT_COLORS = ['#d33c3c', '#2f6fd6', '#e8902a', '#3a9e5a']
export const TILE_COLORS = ['#2f7d32', '#b5532c', '#9ccc65', '#f2c744', '#8d8d99', '#d8c79a']
