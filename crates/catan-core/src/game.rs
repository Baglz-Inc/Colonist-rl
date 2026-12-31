//! 4-player base Colonist rules: setup, dice, robber, building, dev cards, bank / harbor trades,
//! and domestic (player-to-player) trades.

use crate::action::*;
use crate::board::*;
use crate::rng::Rng;
use crate::topology::{topology, NUM_EDGES, NUM_TILES, NUM_VERTICES};
use crate::tracker::Tracker;
use crate::trade::{DomesticTrade, TradeReply};
use serde::{Deserialize, Serialize};

pub const KNIGHT: usize = 0;
pub const VP_CARD: usize = 1;
pub const ROAD_BUILDING: usize = 2;
pub const YEAR_OF_PLENTY: usize = 3;
pub const MONOPOLY: usize = 4;
pub const DEV_NAMES: [&str; 5] = ["knight", "victory point", "road building", "year of plenty", "monopoly"];
pub const DEV_DECK: [u8; 5] = [14, 5, 2, 2, 2];
/// Default cap on main-phase actions in one turn; it stops a weak policy from stalling a game.
pub const MAX_TURN_ACTIONS: u16 = 64;

pub const COST_ROAD: [u8; 5] = [1, 1, 0, 0, 0];
pub const COST_SETTLEMENT: [u8; 5] = [1, 1, 1, 1, 0];
pub const COST_CITY: [u8; 5] = [0, 0, 0, 2, 3];
pub const COST_DEV: [u8; 5] = [0, 0, 1, 1, 1];

pub const NO_OWNER: u8 = 255;
const SETUP_ORDER: [u8; 8] = [0, 1, 2, 3, 3, 2, 1, 0];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    SetupSettlement,
    SetupRoad,
    PreRoll,
    Main,
    Discard,
    MoveRobber,
    Steal,
    RoadBuilding,
    YearOfPlenty,
    Monopoly,
    /// Current composer edits give / want bags.
    TradeCompose,
    /// One opponent replies to the open offer (accept / reject / counter).
    TradeRespond,
    /// Proposer confirms with one accepting partner or cancels.
    TradeConfirm,
    GameOver,
}

/// Phases that the observation one-hot uses. Trade phases map to `Main`; open-trade detail
/// lives in the `TRADE_F` block at the end of the global vector.
pub const PHASES: [Phase; 11] = [
    Phase::SetupSettlement,
    Phase::SetupRoad,
    Phase::PreRoll,
    Phase::Main,
    Phase::Discard,
    Phase::MoveRobber,
    Phase::Steal,
    Phase::RoadBuilding,
    Phase::YearOfPlenty,
    Phase::Monopoly,
    Phase::GameOver,
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Config {
    /// The robber cannot block a hex next to an opponent with 2 or fewer public VP.
    pub friendly_robber: bool,
    /// Player turns after setup before the game stops with no winner.
    pub max_turns: u32,
    pub vp_to_win: u8,
    /// Main-phase actions allowed in one turn before only ending the turn stays legal (0 = no cap).
    #[serde(default = "default_turn_actions")]
    pub max_turn_actions: u16,
    /// Allow domestic player-to-player trades.
    #[serde(default = "default_player_trade")]
    pub player_trade: bool,
    /// Cap on give/want edit actions in one TradeCompose. Stops bots from thrashing.
    #[serde(default = "default_compose_edits")]
    pub max_compose_edits: u16,
}

fn default_turn_actions() -> u16 {
    MAX_TURN_ACTIONS
}

fn default_player_trade() -> bool {
    true
}

fn default_compose_edits() -> u16 {
    16
}

impl Default for Config {
    fn default() -> Self {
        Config {
            friendly_robber: false,
            max_turns: 1000,
            vp_to_win: 10,
            max_turn_actions: MAX_TURN_ACTIONS,
            player_trade: true,
            max_compose_edits: default_compose_edits(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Step {
    pub seat: u8,
    pub action: u16,
    pub roll: Option<(u8, u8)>,
    /// (victim, resource) for a steal.
    pub stolen: Option<(u8, u8)>,
    /// Production of each seat for a dice roll.
    pub gains: Option<[[u8; 5]; 4]>,
    pub auto: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Game {
    pub config: Config,
    pub seed: u64,
    pub board: Board,
    /// 0 = empty, 1..=4 = settlement of seat `b - 1`, 5..=8 = city of seat `b - 5`.
    pub buildings: Vec<u8>,
    pub roads: Vec<u8>,
    pub robber: u8,
    pub hands: [[u8; 5]; 4],
    pub bank: [u8; 5],
    pub dev_deck: Vec<u8>,
    pub dev_hand: [[u8; 5]; 4],
    pub dev_bought_this_turn: [u8; 5],
    pub dev_played_this_turn: bool,
    pub dev_bought: [u8; 4],
    pub dev_played: [[u8; 5]; 4],
    pub knights: [u8; 4],
    pub road_len: [u8; 4],
    pub longest_road: Option<u8>,
    pub largest_army: Option<u8>,
    pub settlements_left: [u8; 4],
    pub cities_left: [u8; 4],
    pub roads_left: [u8; 4],
    pub current: u8,
    pub turn: u32,
    pub phase: Phase,
    pub rolled: bool,
    pub setup_index: u8,
    pub setup_vertex: u8,
    pub discard_left: [u8; 4],
    pub discard_seat: u8,
    pub free_roads: u8,
    pub yop_left: u8,
    pub winner: Option<u8>,
    pub last_roll: Option<(u8, u8)>,
    pub tracker: Tracker,
    pub dice_rng: Rng,
    pub rng: Rng,
    /// Scripted outcomes for replaying recorded games (consumed from the front).
    pub forced_dice: Vec<(u8, u8)>,
    pub forced_steals: Vec<u8>,
    #[serde(default)]
    pub forced_devs: Vec<u8>,
    #[serde(default)]
    pub turn_actions: u16,
    pub record: bool,
    pub history: Vec<Step>,
    /// VP from settlements and cities, kept in step with `buildings`.
    pub building_vp: [u8; 4],
    /// Harbor kinds that each seat can use, kept in step with `buildings`.
    pub ports_owned: [[bool; 6]; 4],
    /// Open domestic trade, if any.
    #[serde(default)]
    pub domestic: Option<DomesticTrade>,
    /// Domestic offers opened by the current player this turn.
    #[serde(default)]
    pub domestic_offers: u8,
    /// Give/want edit count in the current TradeCompose (reset when compose starts).
    #[serde(default)]
    pub compose_edits: u16,
}

impl Game {
    pub fn new(seed: u64, config: Config) -> Game {
        let mut rng = Rng::new(seed);
        let board = Board::random(&mut rng);
        Game::with_board(board, seed, config)
    }

    pub fn with_board(board: Board, seed: u64, config: Config) -> Game {
        let mut rng = Rng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(17));
        let dice_rng = Rng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(3));
        let mut dev_deck = Vec::with_capacity(25);
        for (card, &n) in DEV_DECK.iter().enumerate() {
            dev_deck.extend(std::iter::repeat(card as u8).take(n as usize));
        }
        rng.shuffle(&mut dev_deck);
        let robber = board.desert() as u8;
        Game {
            config,
            seed,
            board,
            buildings: vec![0; NUM_VERTICES],
            roads: vec![NO_OWNER; NUM_EDGES],
            robber,
            hands: [[0; 5]; 4],
            bank: [19; 5],
            dev_deck,
            dev_hand: [[0; 5]; 4],
            dev_bought_this_turn: [0; 5],
            dev_played_this_turn: false,
            dev_bought: [0; 4],
            dev_played: [[0; 5]; 4],
            knights: [0; 4],
            road_len: [0; 4],
            longest_road: None,
            largest_army: None,
            settlements_left: [5; 4],
            cities_left: [4; 4],
            roads_left: [15; 4],
            current: 0,
            turn: 0,
            phase: Phase::SetupSettlement,
            rolled: false,
            setup_index: 0,
            setup_vertex: 0,
            discard_left: [0; 4],
            discard_seat: 0,
            free_roads: 0,
            yop_left: 0,
            winner: None,
            last_roll: None,
            tracker: Tracker::default(),
            dice_rng,
            rng,
            forced_dice: Vec::new(),
            forced_steals: Vec::new(),
            forced_devs: Vec::new(),
            turn_actions: 0,
            record: false,
            history: Vec::new(),
            building_vp: [0; 4],
            ports_owned: [[false; 6]; 4],
            domestic: None,
            domestic_offers: 0,
            compose_edits: 0,
        }
    }

    /// Recompute cached values after `buildings` or `roads` change outside the rules.
    pub fn recompute_derived(&mut self) {
        self.building_vp = [0; 4];
        self.ports_owned = [[false; 6]; 4];
        for v in 0..NUM_VERTICES {
            if let Some(o) = self.owner(v) {
                self.building_vp[o] += if self.is_city(v) { 2 } else { 1 };
                let p = self.board.vertex_port[v];
                if p != NO_PORT {
                    self.ports_owned[o][p as usize] = true;
                }
            }
        }
        self.update_longest_road();
    }

    // ----- Queries -----

    pub fn is_over(&self) -> bool {
        self.phase == Phase::GameOver
    }

    /// The seat that must choose the next action.
    pub fn acting_seat(&self) -> usize {
        match self.phase {
            Phase::Discard => self.discard_seat as usize,
            Phase::TradeCompose => self.domestic.as_ref().map(|d| d.composer as usize).unwrap_or(self.current as usize),
            Phase::TradeRespond => {
                let d = self.domestic.as_ref().expect("trade respond needs state");
                d.next_pending_after(d.proposer as usize).unwrap_or(d.proposer as usize)
            }
            Phase::TradeConfirm => self.domestic.as_ref().map(|d| d.proposer as usize).unwrap_or(self.current as usize),
            _ => self.current as usize,
        }
    }

    /// Phase index used in the public observation (trade phases count as Main).
    pub fn obs_phase(&self) -> Phase {
        match self.phase {
            Phase::TradeCompose | Phase::TradeRespond | Phase::TradeConfirm => Phase::Main,
            p => p,
        }
    }

    pub fn owner(&self, v: usize) -> Option<usize> {
        match self.buildings[v] {
            0 => None,
            b @ 1..=4 => Some(b as usize - 1),
            b => Some(b as usize - 5),
        }
    }

    pub fn is_city(&self, v: usize) -> bool {
        self.buildings[v] >= 5
    }

    pub fn hand_total(&self, seat: usize) -> u8 {
        self.hands[seat].iter().sum()
    }

    pub fn public_vp(&self, seat: usize) -> u8 {
        let mut vp = self.building_vp[seat];
        if self.longest_road == Some(seat as u8) {
            vp += 2;
        }
        if self.largest_army == Some(seat as u8) {
            vp += 2;
        }
        vp
    }

    pub fn vp(&self, seat: usize) -> u8 {
        self.public_vp(seat) + self.dev_hand[seat][VP_CARD]
    }

    pub fn can_afford(&self, seat: usize, cost: &[u8; 5]) -> bool {
        (0..5).all(|r| self.hands[seat][r] >= cost[r])
    }

    pub fn trade_rate(&self, seat: usize, res: usize) -> u8 {
        if self.ports_owned[seat][res] {
            2
        } else if self.ports_owned[seat][PORT_GENERIC as usize] {
            3
        } else {
            4
        }
    }

    pub fn playable_dev(&self, seat: usize, card: usize) -> bool {
        let bought = if seat == self.current as usize { self.dev_bought_this_turn[card] } else { 0 };
        self.dev_hand[seat][card] > bought
    }

    fn distance_ok(&self, v: usize) -> bool {
        self.buildings[v] == 0 && topology().vertex_neighbors[v].iter().all(|&n| self.buildings[n as usize] == 0)
    }

    pub fn settlement_legal(&self, seat: usize, v: usize) -> bool {
        self.settlements_left[seat] > 0
            && self.distance_ok(v)
            && topology().vertex_edges[v].iter().any(|&e| self.roads[e as usize] == seat as u8)
    }

    pub fn city_legal(&self, seat: usize, v: usize) -> bool {
        self.cities_left[seat] > 0 && self.buildings[v] == seat as u8 + 1
    }

    pub fn road_legal(&self, seat: usize, e: usize) -> bool {
        if self.roads[e] != NO_OWNER || self.roads_left[seat] == 0 {
            return false;
        }
        let topo = topology();
        topo.edge_vertices[e].iter().any(|&v| {
            let v = v as usize;
            match self.owner(v) {
                Some(o) if o == seat => true,
                Some(_) => false,
                None => topo.vertex_edges[v].iter().any(|&e2| e2 as usize != e && self.roads[e2 as usize] == seat as u8),
            }
        })
    }

    pub fn any_road_legal(&self, seat: usize) -> bool {
        (0..NUM_EDGES).any(|e| self.road_legal(seat, e))
    }

    pub fn robber_tiles(&self) -> Vec<usize> {
        let topo = topology();
        let seat = self.current as usize;
        let all: Vec<usize> = (0..NUM_TILES).filter(|&t| t != self.robber as usize).collect();
        if !self.config.friendly_robber {
            return all;
        }
        let ok: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&t| {
                topo.tile_vertices[t].iter().all(|&v| match self.owner(v as usize) {
                    Some(o) if o != seat => self.public_vp(o) > 2,
                    _ => true,
                })
            })
            .collect();
        if ok.is_empty() {
            all
        } else {
            ok
        }
    }

    /// Seats that the current player can steal from at `tile`.
    pub fn steal_victims(&self, tile: usize) -> Vec<usize> {
        let seat = self.current as usize;
        let mut out = Vec::new();
        for &v in &topology().tile_vertices[tile] {
            if let Some(o) = self.owner(v as usize) {
                if o != seat && self.hand_total(o) > 0 && !out.contains(&o) {
                    out.push(o);
                }
            }
        }
        out.sort_by_key(|&o| (o + 4 - seat) % 4);
        out
    }

    /// Fill a legal-action mask.
    ///
    /// - Length `NUM_ACTIONS` (239): core actions only; trade phases leave the mask empty
    ///   (legacy / heuristic candidate scoring).
    /// - Length `NUM_TOTAL_ACTIONS` (267): full policy mask including domestic trade actions.
    pub fn legal_mask(&self, mask: &mut [bool]) {
        debug_assert!(mask.len() == NUM_ACTIONS || mask.len() == NUM_TOTAL_ACTIONS);
        mask.iter_mut().for_each(|m| *m = false);
        let full = mask.len() == NUM_TOTAL_ACTIONS;
        if matches!(self.phase, Phase::TradeCompose | Phase::TradeRespond | Phase::TradeConfirm) {
            if full {
                let mut dom = Vec::new();
                self.push_domestic_legal(&mut dom);
                for a in dom {
                    mask[a] = true;
                }
            }
            return;
        }
        let seat = self.acting_seat();
        let topo = topology();
        if self.phase == Phase::Main && self.config.max_turn_actions > 0 && self.turn_actions >= self.config.max_turn_actions {
            mask[A_END_TURN] = true;
            return;
        }
        match self.phase {
            Phase::GameOver => {}
            Phase::SetupSettlement => {
                for v in 0..NUM_VERTICES {
                    if self.distance_ok(v) {
                        mask[A_SETTLE + v] = true;
                    }
                }
            }
            Phase::SetupRoad => {
                for &e in &topo.vertex_edges[self.setup_vertex as usize] {
                    if self.roads[e as usize] == NO_OWNER {
                        mask[A_ROAD + e as usize] = true;
                    }
                }
            }
            Phase::PreRoll => {
                mask[A_ROLL] = true;
                self.dev_mask(seat, mask);
            }
            Phase::Main => {
                mask[A_END_TURN] = true;
                if self.can_afford(seat, &COST_SETTLEMENT) {
                    for v in 0..NUM_VERTICES {
                        if self.settlement_legal(seat, v) {
                            mask[A_SETTLE + v] = true;
                        }
                    }
                }
                if self.can_afford(seat, &COST_CITY) {
                    for v in 0..NUM_VERTICES {
                        if self.city_legal(seat, v) {
                            mask[A_CITY + v] = true;
                        }
                    }
                }
                if self.can_afford(seat, &COST_ROAD) {
                    for e in 0..NUM_EDGES {
                        if self.road_legal(seat, e) {
                            mask[A_ROAD + e] = true;
                        }
                    }
                }
                if self.can_afford(seat, &COST_DEV) && !self.dev_deck.is_empty() {
                    mask[A_BUY_DEV] = true;
                }
                for g in 0..5 {
                    if self.hands[seat][g] >= self.trade_rate(seat, g) {
                        for t in 0..5 {
                            if t != g && self.bank[t] > 0 {
                                mask[trade_index(g, t)] = true;
                            }
                        }
                    }
                }
                self.dev_mask(seat, mask);
                if full {
                    let mut dom = Vec::new();
                    self.push_domestic_legal(&mut dom);
                    for a in dom {
                        mask[a] = true;
                    }
                }
            }
            Phase::Discard => {
                for r in 0..5 {
                    if self.hands[seat][r] > 0 {
                        mask[A_DISCARD + r] = true;
                    }
                }
            }
            Phase::MoveRobber => {
                for t in self.robber_tiles() {
                    mask[A_ROBBER + t] = true;
                }
            }
            Phase::Steal => {
                for o in self.steal_victims(self.robber as usize) {
                    mask[A_STEAL + (o + 4 - seat) % 4 - 1] = true;
                }
            }
            Phase::RoadBuilding => {
                for e in 0..NUM_EDGES {
                    if self.road_legal(seat, e) {
                        mask[A_ROAD + e] = true;
                    }
                }
            }
            Phase::YearOfPlenty => {
                for r in 0..5 {
                    if self.bank[r] > 0 {
                        mask[A_CHOOSE + r] = true;
                    }
                }
            }
            Phase::Monopoly => {
                for r in 0..5 {
                    mask[A_CHOOSE + r] = true;
                }
            }
            Phase::TradeCompose | Phase::TradeRespond | Phase::TradeConfirm => {}
        }
    }

    fn push_domestic_legal(&self, out: &mut Vec<usize>) {
        if !self.config.player_trade {
            return;
        }
        let seat = self.acting_seat();
        match self.phase {
            Phase::Main => {
                if self.domestic_offers < MAX_DOMESTIC_OFFERS
                    && self.hand_total(seat) > 0
                    && !(self.config.max_turn_actions > 0 && self.turn_actions >= self.config.max_turn_actions)
                {
                    out.push(A_DOMESTIC);
                }
            }
            Phase::TradeCompose => {
                let d = self.domestic.as_ref().expect("compose needs trade");
                out.push(A_TRADE_CANCEL);
                let edits_left = self.compose_edits < self.config.max_compose_edits;
                if edits_left {
                    for r in 0..5 {
                        if d.can_inc_give(&self.hands, r) {
                            out.push(A_TRADE_GIVE_INC + r);
                        }
                        if d.give[r] > 0 {
                            out.push(A_TRADE_GIVE_DEC + r);
                        }
                        if d.can_inc_want(r) {
                            out.push(A_TRADE_WANT_INC + r);
                        }
                        if d.want[r] > 0 {
                            out.push(A_TRADE_WANT_DEC + r);
                        }
                    }
                }
                if d.offer_ok() && d.can_hold_give(&self.hands) {
                    out.push(A_TRADE_SUBMIT);
                }
            }
            Phase::TradeRespond => {
                let d = self.domestic.as_ref().expect("respond needs trade");
                if (0..5).all(|r| self.hands[seat][r] >= d.offer_want[r]) {
                    out.push(A_TRADE_ACCEPT);
                }
                out.push(A_TRADE_REJECT);
                if self.hand_total(seat) > 0 && d.counter_count < MAX_TRADE_COUNTERS {
                    out.push(A_DOMESTIC); // start counter-offer
                }
            }
            Phase::TradeConfirm => {
                out.push(A_TRADE_CANCEL);
                let d = self.domestic.as_ref().expect("confirm needs trade");
                let partners = d.confirmable_partners(&self.hands);
                for &p in &partners {
                    let rel = (p + 4 - d.proposer as usize) % 4;
                    debug_assert!((1..=3).contains(&rel));
                    out.push(A_TRADE_CONFIRM + rel - 1);
                }
            }
            _ => {}
        }
    }

    fn dev_mask(&self, seat: usize, mask: &mut [bool]) {
        if self.dev_played_this_turn {
            return;
        }
        if self.playable_dev(seat, KNIGHT) {
            mask[A_KNIGHT] = true;
        }
        if self.playable_dev(seat, ROAD_BUILDING) && self.roads_left[seat] > 0 && self.any_road_legal(seat) {
            mask[A_PLAY_ROAD_BUILDING] = true;
        }
        if self.playable_dev(seat, YEAR_OF_PLENTY) && self.bank.iter().any(|&b| b > 0) {
            mask[A_PLAY_YEAR_OF_PLENTY] = true;
        }
        if self.playable_dev(seat, MONOPOLY) {
            mask[A_PLAY_MONOPOLY] = true;
        }
    }

    pub fn legal_actions(&self) -> Vec<usize> {
        let mut mask = [false; NUM_ACTIONS];
        self.legal_mask(&mut mask);
        let mut out: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
        self.push_domestic_legal(&mut out);
        out
    }

    pub fn is_legal(&self, action: usize) -> bool {
        if action < NUM_ACTIONS {
            let mut mask = [false; NUM_ACTIONS];
            self.legal_mask(&mut mask);
            return mask[action];
        }
        if action >= NUM_TOTAL_ACTIONS {
            return false;
        }
        let mut out = Vec::new();
        self.push_domestic_legal(&mut out);
        out.contains(&action)
    }

    // ----- Transitions -----

    /// Apply one action, then auto-apply every forced move (a move with only one legal option).
    pub fn step(&mut self, action: usize) -> Result<(), String> {
        self.apply(action, false)?;
        self.advance_forced();
        Ok(())
    }

    pub fn advance_forced(&mut self) {
        while !self.is_over() {
            let legal = self.legal_actions();
            if legal.len() != 1 {
                break;
            }
            self.apply(legal[0], true).expect("forced action must be legal");
        }
    }

    pub fn apply(&mut self, action: usize, auto: bool) -> Result<(), String> {
        if !self.is_legal(action) {
            return Err(format!("illegal action {} ({}) in phase {:?}", action, describe(action), self.phase));
        }
        let seat = self.acting_seat();
        if self.phase == Phase::Main {
            self.turn_actions = self.turn_actions.saturating_add(1);
        }
        let mut step = Step { seat: seat as u8, action: action as u16, roll: None, stolen: None, gains: None, auto };
        match self.phase {
            Phase::SetupSettlement => {
                let v = action - A_SETTLE;
                self.place_settlement(seat, v);
                self.setup_vertex = v as u8;
                if self.setup_index >= 4 {
                    for &t in &topology().vertex_tiles[v] {
                        let r = self.board.tile_res[t as usize];
                        if r != DESERT && self.bank[r as usize] > 0 {
                            self.receive(seat, r as usize, 1);
                        }
                    }
                }
                self.phase = Phase::SetupRoad;
            }
            Phase::SetupRoad => {
                self.place_road(seat, action - A_ROAD);
                self.setup_index += 1;
                if self.setup_index as usize == SETUP_ORDER.len() {
                    self.current = 0;
                    self.turn = 1;
                    self.phase = Phase::PreRoll;
                } else {
                    self.current = SETUP_ORDER[self.setup_index as usize];
                    self.phase = Phase::SetupSettlement;
                }
            }
            Phase::PreRoll | Phase::Main => match action {
                A_ROLL => {
                    let (roll, gains) = self.roll();
                    step.roll = Some(roll);
                    step.gains = gains;
                }
                A_END_TURN => self.end_turn(),
                A_BUY_DEV => {
                    self.pay(seat, &COST_DEV);
                    let forced = if self.forced_devs.is_empty() { None } else { Some(self.forced_devs.remove(0)) };
                    let card = match forced.and_then(|c| self.dev_deck.iter().position(|&d| d == c)) {
                        Some(i) => self.dev_deck.remove(i) as usize,
                        None => self.dev_deck.pop().unwrap() as usize,
                    };
                    self.dev_hand[seat][card] += 1;
                    self.dev_bought_this_turn[card] += 1;
                    self.dev_bought[seat] += 1;
                }
                A_KNIGHT | A_PLAY_ROAD_BUILDING | A_PLAY_YEAR_OF_PLENTY | A_PLAY_MONOPOLY => self.play_dev(seat, action),
                a if a < A_CITY => {
                    self.pay(seat, &COST_SETTLEMENT);
                    self.place_settlement(seat, a - A_SETTLE);
                }
                a if a < A_ROAD => {
                    self.pay(seat, &COST_CITY);
                    let v = a - A_CITY;
                    self.buildings[v] = seat as u8 + 5;
                    self.building_vp[seat] += 1;
                    self.cities_left[seat] -= 1;
                    self.settlements_left[seat] += 1;
                }
                a if a < A_ROBBER => {
                    self.pay(seat, &COST_ROAD);
                    self.place_road(seat, a - A_ROAD);
                }
                a if (A_TRADE..A_BUY_DEV).contains(&a) => {
                    let (give, get) = trade_parts(a);
                    let mut cost = [0u8; 5];
                    cost[give] = self.trade_rate(seat, give);
                    self.pay(seat, &cost);
                    self.receive(seat, get, 1);
                }
                A_DOMESTIC => {
                    self.domestic = Some(DomesticTrade::new_compose(seat as u8));
                    self.compose_edits = 0;
                    self.phase = Phase::TradeCompose;
                }
                _ => unreachable!(),
            },
            Phase::TradeCompose | Phase::TradeRespond | Phase::TradeConfirm => {
                self.apply_domestic(seat, action)?;
            }
            Phase::Discard => {
                let r = action - A_DISCARD;
                let mut cost = [0u8; 5];
                cost[r] = 1;
                self.pay(seat, &cost);
                self.discard_left[seat] -= 1;
                if self.discard_left[seat] == 0 {
                    self.next_discarder();
                }
            }
            Phase::MoveRobber => {
                self.robber = (action - A_ROBBER) as u8;
                if self.steal_victims(self.robber as usize).is_empty() {
                    self.finish_sub_phase();
                } else {
                    self.phase = Phase::Steal;
                }
            }
            Phase::Steal => {
                let victim = (seat + action - A_STEAL + 1) % 4;
                let res = self.steal(seat, victim);
                step.stolen = Some((victim as u8, res as u8));
                self.finish_sub_phase();
            }
            Phase::RoadBuilding => {
                self.place_road(seat, action - A_ROAD);
                self.free_roads -= 1;
                if self.free_roads == 0 || !self.any_road_legal(seat) {
                    self.finish_sub_phase();
                }
            }
            Phase::YearOfPlenty => {
                self.receive(seat, action - A_CHOOSE, 1);
                self.yop_left -= 1;
                if self.yop_left == 0 || self.bank.iter().all(|&b| b == 0) {
                    self.finish_sub_phase();
                }
            }
            Phase::Monopoly => {
                let r = action - A_CHOOSE;
                let mut taken = [0u8; 4];
                for o in 0..4 {
                    if o != seat {
                        taken[o] = self.hands[o][r];
                        self.hands[seat][r] += taken[o];
                        self.hands[o][r] = 0;
                    }
                }
                self.tracker.monopoly(seat, r, &taken);
                self.finish_sub_phase();
            }
            Phase::GameOver => unreachable!(),
        }
        if self.record {
            self.history.push(step);
        }
        self.check_win();
        Ok(())
    }

    fn apply_domestic(&mut self, seat: usize, action: usize) -> Result<(), String> {
        match action {
            A_TRADE_CANCEL => {
                self.domestic = None;
                self.phase = Phase::Main;
            }
            a if self.phase == Phase::TradeCompose && (A_TRADE_GIVE_INC..NUM_TOTAL_ACTIONS).contains(&a) => {
                if self.compose_edits >= self.config.max_compose_edits {
                    return Err("compose edit cap".into());
                }
                let d = self.domestic.as_mut().expect("compose");
                if (A_TRADE_GIVE_INC..A_TRADE_GIVE_DEC).contains(&a) {
                    d.give[a - A_TRADE_GIVE_INC] += 1;
                } else if (A_TRADE_GIVE_DEC..A_TRADE_WANT_INC).contains(&a) {
                    d.give[a - A_TRADE_GIVE_DEC] -= 1;
                } else if (A_TRADE_WANT_INC..A_TRADE_WANT_DEC).contains(&a) {
                    d.want[a - A_TRADE_WANT_INC] += 1;
                } else {
                    d.want[a - A_TRADE_WANT_DEC] -= 1;
                }
                self.compose_edits = self.compose_edits.saturating_add(1);
            }
            A_TRADE_SUBMIT if self.phase == Phase::TradeCompose => {
                let is_counter = self.domestic.as_ref().map(|d| d.is_counter).unwrap_or(false);
                if is_counter {
                    let (give, want) = {
                        let d = self.domestic.as_ref().unwrap();
                        (d.give, d.want)
                    };
                    let composer = seat;
                    let d = self.domestic.as_mut().unwrap();
                    d.replies[composer] = TradeReply::Counter { give, want };
                    d.composer = d.proposer;
                    d.give = [0; 5];
                    d.want = [0; 5];
                    d.is_counter = false;
                    if d.all_replied() {
                        self.phase = Phase::TradeConfirm;
                    } else {
                        self.phase = Phase::TradeRespond;
                    }
                } else {
                    {
                        let d = self.domestic.as_mut().unwrap();
                        d.offer_give = d.give;
                        d.offer_want = d.want;
                        for s in 0..4 {
                            d.replies[s] = if s == d.proposer as usize {
                                TradeReply::None
                            } else {
                                TradeReply::Pending
                            };
                        }
                    }
                    self.domestic_offers = self.domestic_offers.saturating_add(1);
                    self.phase = Phase::TradeRespond;
                }
            }
            A_TRADE_ACCEPT if self.phase == Phase::TradeRespond => {
                let want = self.domestic.as_ref().unwrap().offer_want;
                if !(0..5).all(|r| self.hands[seat][r] >= want[r]) {
                    return Err("accept without cards".into());
                }
                let d = self.domestic.as_mut().unwrap();
                d.replies[seat] = TradeReply::Accept;
                if d.all_replied() {
                    self.phase = Phase::TradeConfirm;
                }
            }
            A_TRADE_REJECT if self.phase == Phase::TradeRespond => {
                self.domestic.as_mut().unwrap().replies[seat] = TradeReply::Reject;
                let done = self.domestic.as_ref().unwrap().all_replied();
                if done {
                    let empty = self.domestic.as_ref().unwrap().confirmable_partners(&self.hands).is_empty();
                    if empty {
                        self.domestic = None;
                        self.phase = Phase::Main;
                    } else {
                        self.phase = Phase::TradeConfirm;
                    }
                }
            }
            A_DOMESTIC if self.phase == Phase::TradeRespond => {
                let d = self.domestic.as_mut().unwrap();
                d.start_counter(seat as u8);
                self.compose_edits = 0;
                self.phase = Phase::TradeCompose;
            }
            a if (A_TRADE_CONFIRM..A_TRADE_GIVE_INC).contains(&a) && self.phase == Phase::TradeConfirm => {
                let proposer = self.domestic.as_ref().unwrap().proposer as usize;
                let rel = a - A_TRADE_CONFIRM + 1;
                let partner = (proposer + rel) % 4;
                let (p_give, p_get) = {
                    let d = self.domestic.as_ref().unwrap();
                    match &d.replies[partner] {
                        TradeReply::Accept => (d.offer_give, d.offer_want),
                        TradeReply::Counter { give, want } => (*want, *give),
                        _ => return Err("confirm partner not available".into()),
                    }
                };
                self.exchange_player_trade(proposer, partner, &p_give, &p_get)?;
                self.domestic = None;
                self.phase = Phase::Main;
            }
            _ => return Err(format!("bad domestic action {action}")),
        }
        Ok(())
    }

    /// Move `a_gives` from `a` to `b` and `b_gives` from `b` to `a`. Updates the card tracker.
    pub fn exchange_player_trade(&mut self, a: usize, b: usize, a_gives: &[u8; 5], b_gives: &[u8; 5]) -> Result<(), String> {
        for r in 0..5 {
            if self.hands[a][r] < a_gives[r] || self.hands[b][r] < b_gives[r] {
                return Err("trade exceeds hand".into());
            }
        }
        for r in 0..5 {
            self.hands[a][r] = self.hands[a][r] - a_gives[r] + b_gives[r];
            self.hands[b][r] = self.hands[b][r] - b_gives[r] + a_gives[r];
        }
        self.tracker.spend(a, a_gives);
        self.tracker.spend(b, b_gives);
        for r in 0..5 {
            self.tracker.gain(a, r, b_gives[r]);
            self.tracker.gain(b, r, a_gives[r]);
        }
        Ok(())
    }

    fn finish_sub_phase(&mut self) {
        self.phase = if self.rolled { Phase::Main } else { Phase::PreRoll };
    }

    fn check_win(&mut self) {
        if self.phase == Phase::GameOver || self.turn == 0 {
            return;
        }
        let c = self.current as usize;
        if self.vp(c) >= self.config.vp_to_win {
            self.winner = Some(c as u8);
            self.phase = Phase::GameOver;
        }
    }

    fn pay(&mut self, seat: usize, cost: &[u8; 5]) {
        for r in 0..5 {
            self.hands[seat][r] -= cost[r];
            self.bank[r] += cost[r];
        }
        self.tracker.spend(seat, cost);
    }

    fn receive(&mut self, seat: usize, res: usize, n: u8) {
        self.hands[seat][res] += n;
        self.bank[res] -= n;
        self.tracker.gain(seat, res, n);
    }

    fn place_settlement(&mut self, seat: usize, v: usize) {
        self.buildings[v] = seat as u8 + 1;
        self.settlements_left[seat] -= 1;
        self.building_vp[seat] += 1;
        let p = self.board.vertex_port[v];
        if p != NO_PORT {
            self.ports_owned[seat][p as usize] = true;
        }
        self.update_longest_road();
    }

    fn place_road(&mut self, seat: usize, e: usize) {
        self.roads[e] = seat as u8;
        self.roads_left[seat] -= 1;
        self.update_longest_road();
    }

    fn roll(&mut self) -> ((u8, u8), Option<[[u8; 5]; 4]>) {
        let (d1, d2) = if !self.forced_dice.is_empty() {
            self.forced_dice.remove(0)
        } else {
            (self.dice_rng.below(6) as u8 + 1, self.dice_rng.below(6) as u8 + 1)
        };
        self.last_roll = Some((d1, d2));
        self.rolled = true;
        let total = d1 + d2;
        if total == 7 {
            let mut any = false;
            for s in 0..4 {
                let n = self.hand_total(s);
                self.discard_left[s] = if n > 7 { n / 2 } else { 0 };
                any |= self.discard_left[s] > 0;
            }
            if any {
                self.phase = Phase::Discard;
                self.discard_seat = self.current;
                if self.discard_left[self.current as usize] == 0 {
                    self.next_discarder();
                }
            } else {
                self.phase = Phase::MoveRobber;
            }
            ((d1, d2), None)
        } else {
            let gains = self.produce(total);
            self.phase = Phase::Main;
            ((d1, d2), Some(gains))
        }
    }

    fn produce(&mut self, total: u8) -> [[u8; 5]; 4] {
        let topo = topology();
        let mut owed = [[0u8; 5]; 4];
        for t in 0..NUM_TILES {
            if self.board.tile_num[t] != total || t == self.robber as usize {
                continue;
            }
            let r = self.board.tile_res[t] as usize;
            for &v in &topo.tile_vertices[t] {
                if let Some(o) = self.owner(v as usize) {
                    owed[o][r] += if self.is_city(v as usize) { 2 } else { 1 };
                }
            }
        }
        let mut gains = [[0u8; 5]; 4];
        for r in 0..5 {
            let total_owed: u8 = (0..4).map(|o| owed[o][r]).sum();
            if total_owed == 0 {
                continue;
            }
            let claimants = (0..4).filter(|&o| owed[o][r] > 0).count();
            if total_owed <= self.bank[r] {
                for o in 0..4 {
                    gains[o][r] = owed[o][r];
                }
            } else if claimants == 1 {
                // Bank shortage with a single claimant: that player takes what is left.
                let o = (0..4).find(|&o| owed[o][r] > 0).unwrap();
                gains[o][r] = self.bank[r];
            }
            for o in 0..4 {
                if gains[o][r] > 0 {
                    self.receive(o, r, gains[o][r]);
                }
            }
        }
        gains
    }

    fn next_discarder(&mut self) {
        for k in 1..=4 {
            let s = (self.discard_seat as usize + k) % 4;
            if self.discard_left[s] > 0 {
                self.discard_seat = s as u8;
                self.phase = Phase::Discard;
                return;
            }
        }
        self.phase = Phase::MoveRobber;
    }

    fn steal(&mut self, thief: usize, victim: usize) -> usize {
        let forced = if self.forced_steals.is_empty() { None } else { Some(self.forced_steals.remove(0) as usize) };
        let res = if let Some(r) = forced.filter(|&r| r < 5 && self.hands[victim][r] > 0) {
            r
        } else {
            let total = self.hand_total(victim) as usize;
            let mut k = self.rng.below(total);
            let mut r = 0;
            while k >= self.hands[victim][r] as usize {
                k -= self.hands[victim][r] as usize;
                r += 1;
            }
            r
        };
        self.hands[victim][res] -= 1;
        self.hands[thief][res] += 1;
        self.tracker.steal(thief, victim, res);
        res
    }

    fn play_dev(&mut self, seat: usize, action: usize) {
        let card = match action {
            A_KNIGHT => KNIGHT,
            A_PLAY_ROAD_BUILDING => ROAD_BUILDING,
            A_PLAY_YEAR_OF_PLENTY => YEAR_OF_PLENTY,
            _ => MONOPOLY,
        };
        self.dev_hand[seat][card] -= 1;
        self.dev_played[seat][card] += 1;
        self.dev_played_this_turn = true;
        match card {
            KNIGHT => {
                self.knights[seat] += 1;
                let k = self.knights[seat];
                let beats = match self.largest_army {
                    None => true,
                    Some(h) => h as usize != seat && k > self.knights[h as usize],
                };
                if k >= 3 && beats {
                    self.largest_army = Some(seat as u8);
                }
                self.phase = Phase::MoveRobber;
            }
            ROAD_BUILDING => {
                self.free_roads = self.roads_left[seat].min(2);
                self.phase = Phase::RoadBuilding;
            }
            YEAR_OF_PLENTY => {
                self.yop_left = 2;
                self.phase = Phase::YearOfPlenty;
            }
            _ => self.phase = Phase::Monopoly,
        }
    }

    fn end_turn(&mut self) {
        self.turn_actions = 0;
        self.domestic_offers = 0;
        self.domestic = None;
        self.dev_bought_this_turn = [0; 5];
        self.dev_played_this_turn = false;
        self.rolled = false;
        self.current = (self.current + 1) % 4;
        self.turn += 1;
        self.phase = Phase::PreRoll;
        if self.turn > self.config.max_turns {
            self.phase = Phase::GameOver;
        }
    }

    // ----- Longest road -----

    pub fn longest_road_of(&self, seat: usize) -> u8 {
        let topo = topology();
        let mut best = 0;
        for v in 0..NUM_VERTICES {
            if topo.vertex_edges[v].iter().any(|&e| self.roads[e as usize] == seat as u8) {
                best = best.max(self.road_dfs(seat, v, 0u128));
            }
        }
        best
    }

    fn road_dfs(&self, seat: usize, v: usize, used: u128) -> u8 {
        let topo = topology();
        let mut best = 0;
        for &e in &topo.vertex_edges[v] {
            let e = e as usize;
            if self.roads[e] != seat as u8 || used & (1u128 << e) != 0 {
                continue;
            }
            let [a, b] = topo.edge_vertices[e];
            let next = if a as usize == v { b as usize } else { a as usize };
            let blocked = matches!(self.owner(next), Some(o) if o != seat);
            let len = 1 + if blocked { 0 } else { self.road_dfs(seat, next, used | (1u128 << e)) };
            best = best.max(len);
        }
        best
    }

    pub fn update_longest_road(&mut self) {
        for s in 0..4 {
            self.road_len[s] = self.longest_road_of(s);
        }
        let max = *self.road_len.iter().max().unwrap();
        if max < 5 {
            self.longest_road = None;
            return;
        }
        if let Some(h) = self.longest_road {
            if self.road_len[h as usize] == max {
                return;
            }
        }
        let leaders: Vec<usize> = (0..4).filter(|&s| self.road_len[s] == max).collect();
        self.longest_road = if leaders.len() == 1 { Some(leaders[0] as u8) } else { None };
    }

    // ----- Hidden information -----

    /// Re-deal every card that `observer` cannot see, consistent with its card tracker, and reseed
    /// the dice. Used by determinized search.
    pub fn determinize(&mut self, observer: usize, rng: &mut Rng) {
        let mut pool: Vec<u8> = Vec::new();
        for r in 0..5 {
            let mut unseen = 19i32 - self.bank[r] as i32 - self.hands[observer][r] as i32;
            for t in 0..4 {
                if t != observer {
                    unseen -= self.tracker.known[observer][t][r] as i32;
                }
            }
            for _ in 0..unseen.max(0) {
                pool.push(r as u8);
            }
        }
        rng.shuffle(&mut pool);
        let mut it = pool.into_iter();
        for t in 0..4 {
            if t == observer {
                continue;
            }
            let mut hand = self.tracker.known[observer][t];
            for _ in 0..self.tracker.unknown[observer][t] {
                if let Some(r) = it.next() {
                    hand[r as usize] += 1;
                }
            }
            self.hands[t] = hand;
        }

        let mut dev_pool: Vec<u8> = self.dev_deck.clone();
        let mut counts = [0usize; 4];
        for t in 0..4 {
            if t == observer {
                continue;
            }
            for c in 0..5 {
                for _ in 0..self.dev_hand[t][c] {
                    dev_pool.push(c as u8);
                }
                counts[t] += self.dev_hand[t][c] as usize;
            }
            self.dev_hand[t] = [0; 5];
        }
        rng.shuffle(&mut dev_pool);
        for t in 0..4 {
            for _ in 0..counts[t] {
                let c = dev_pool.pop().unwrap() as usize;
                self.dev_hand[t][c] += 1;
            }
        }
        self.dev_deck = dev_pool;
        self.dice_rng = rng.fork();
        self.rng = rng.fork();
        self.forced_dice.clear();
        self.forced_steals.clear();
        self.forced_devs.clear();
        self.record = false;
    }
}
