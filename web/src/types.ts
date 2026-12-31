export type Constants = Record<string, number>

export interface Meta {
  tiers: string[]
  bots: string[]
  medium: string
  model: string | null
  constants: Constants
  insight_samples?: number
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
  /** Per-type counts bought this turn (visible seats only). */
  dev_bought_this_turn?: number[] | null
  /** Public: [wood2:1, brick2:1, sheep2:1, wheat2:1, ore2:1, generic3:1]. */
  ports_owned?: boolean[]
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
  root_value?: number[]
}

export interface ExitMix {
  settlements: number
  cities: number
  longest_road: number
  largest_army: number
  vp_cards: number
}

export interface Insights {
  focus: number
  source: string
  model_loaded: boolean
  method: string
  samples: number
  ms: number
  estimate: boolean
  rollout: {
    win_rate: number[]
    longest_road_rate: number[]
    largest_army_rate: number[]
    expected_turns_to_win: (number | null)[]
    exit: ExitMix[]
    no_winner_rate: number
  }
  net_win: number[] | null
  top_moves: Hint[]
  search: SearchInfo | null
  production: number[][]
  ports: string[]
  resource_priority: number[]
  valued_resource: string
  plan: { kind: string; action: number; label: string; value: number; cost: number[] } | null
  trade_advice?: {
    phase: string
    seat: number
    proposer: number
    offer_give: number[]
    offer_want: number[]
    model_loaded: boolean
    estimate: boolean
    method?: string
    note?: string
    win_now?: number[]
    win_if_accept?: number[]
    win_if_reject?: number[]
    delta_me_accept_vs_reject?: number
    delta_proposer_accept_vs_reject?: number
    recommend?: string
    legal?: { accept: boolean; reject: boolean; counter: boolean }
  } | null
  seats: string[]
  error?: string
}

export interface StateMsg {
  type: 'state'
  state: GameState
  seats: string[]
  acting: number
  human_turn: boolean
  legal: number[]
  hud: { win: number[]; from_seat: number }
  win_hist?: number[][]
  hints: Hint[]
  log: LogEntry[]
  over: boolean
  winner: number | null
  replay_id: string
  search: SearchInfo | null
  insight_seat: number
  seed: number
}

export interface Frame {
  state: GameState
  action: number | null
  label: string
  seat: number | null
  hud: number[]
}

export const RES = ['wood', 'brick', 'sheep', 'wheat', 'ore'] as const
export const DEV = ['knight', 'VP', 'road building', 'year of plenty', 'monopoly'] as const
export const SEAT_COLORS = ['#c23b2a', '#1f5fbf', '#d4891a', '#2a8f4e']
export const SEAT_NAMES = ['Red', 'Blue', 'Orange', 'Green']
export const TILE_COLORS = ['#2f7a38', '#a34a28', '#8fbf4a', '#e0b83a', '#7a7f88', '#cbb89a']
export const RES_COLORS = ['#3d8b48', '#c45c38', '#9ccc65', '#f0c93a', '#90a4ae']
