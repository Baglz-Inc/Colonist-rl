//! Seat-relative observation. "Me" is always relative seat 0; the other seats follow in turn
//! order. The public part never contains opponent hands; the privileged part (critic only) does.

use crate::board::{pips, NO_PORT};
use crate::game::{Game, KNIGHT, MONOPOLY, NO_OWNER, PHASES, ROAD_BUILDING, VP_CARD, YEAR_OF_PLENTY};
use crate::topology::{topology, NUM_EDGES, NUM_TILES, NUM_VERTICES};

pub const TILE_F: usize = 8;
pub const VERTEX_F: usize = 22;
pub const EDGE_F: usize = 5;
/// Public global features before the domestic-trade block (`encode_global` writes these first).
pub const GLOBAL_BASE_F: usize = 114;
/// Domestic trade block appended to the global vector (open offer, draft bags, replies).
pub const TRADE_F: usize = 40;
pub const GLOBAL_F: usize = GLOBAL_BASE_F + TRADE_F;
pub const PRIV_F: usize = 35;

pub const TILE_LEN: usize = NUM_TILES * TILE_F;
pub const VERTEX_LEN: usize = NUM_VERTICES * VERTEX_F;
pub const EDGE_LEN: usize = NUM_EDGES * EDGE_F;

struct W<'a> {
    buf: &'a mut [f32],
    i: usize,
}

impl<'a> W<'a> {
    fn push(&mut self, x: f32) {
        self.buf[self.i] = x;
        self.i += 1;
    }
    fn flag(&mut self, b: bool) {
        self.push(if b { 1.0 } else { 0.0 });
    }
    fn one_hot(&mut self, idx: Option<usize>, n: usize) {
        for k in 0..n {
            self.flag(idx == Some(k));
        }
    }
}

fn rel(owner: usize, me: usize) -> usize {
    (owner + 4 - me) % 4
}

pub fn encode_tiles(g: &Game, out: &mut [f32]) {
    let mut w = W { buf: out, i: 0 };
    for t in 0..NUM_TILES {
        let r = g.board.tile_res[t];
        w.one_hot(Some(r as usize), 6);
        w.push(pips(g.board.tile_num[t]) as f32 / 5.0);
        w.flag(g.robber as usize == t);
    }
    debug_assert_eq!(w.i, TILE_LEN);
}

pub fn encode_vertices(g: &Game, me: usize, out: &mut [f32]) {
    let topo = topology();
    let mut w = W { buf: out, i: 0 };
    for v in 0..NUM_VERTICES {
        let slot = g.owner(v).map(|o| rel(o, me) * 2 + g.is_city(v) as usize);
        w.one_hot(slot, 8);
        let p = g.board.vertex_port[v];
        w.one_hot(if p == NO_PORT { None } else { Some(p as usize) }, 6);
        let vp = g.board.vertex_pips(v);
        let mut total = 0u32;
        for r in 0..5 {
            w.push(vp[r] as f32 / 10.0);
            total += vp[r] as u32;
        }
        w.push(total as f32 / 15.0);
        let distance_ok = g.buildings[v] == 0 && topo.vertex_neighbors[v].iter().all(|&n| g.buildings[n as usize] == 0);
        w.flag(distance_ok);
        w.flag(topo.vertex_edges[v].iter().any(|&e| g.roads[e as usize] == me as u8));
    }
    debug_assert_eq!(w.i, VERTEX_LEN);
}

pub fn encode_edges(g: &Game, me: usize, out: &mut [f32]) {
    let topo = topology();
    let mut w = W { buf: out, i: 0 };
    for e in 0..NUM_EDGES {
        let o = g.roads[e];
        w.one_hot(if o == NO_OWNER { None } else { Some(rel(o as usize, me)) }, 4);
        w.flag(topo.edge_tiles[e].len() == 1);
    }
    debug_assert_eq!(w.i, EDGE_LEN);
}

pub fn encode_global(g: &Game, me: usize, out: &mut [f32]) {
    let mut w = W { buf: out, i: 0 };
    for r in 0..5 {
        w.push(g.hands[me][r] as f32 / 10.0);
    }
    w.push(g.hand_total(me) as f32 / 20.0);
    for c in 0..5 {
        let playable = if c == VP_CARD { g.dev_hand[me][c] } else if g.playable_dev(me, c) {
            let bought = if me == g.current as usize { g.dev_bought_this_turn[c] } else { 0 };
            g.dev_hand[me][c] - bought
        } else {
            0
        };
        w.push(playable as f32 / 5.0);
    }
    let bought_now: u8 = if me == g.current as usize { g.dev_bought_this_turn.iter().sum() } else { 0 };
    w.push(bought_now as f32 / 3.0);
    w.push(g.vp(me) as f32 / 10.0);

    for k in 0..4 {
        let s = (me + k) % 4;
        let unplayed: u8 = g.dev_hand[s].iter().sum();
        w.push(g.public_vp(s) as f32 / 10.0);
        w.push(g.hand_total(s) as f32 / 20.0);
        w.push(g.knights[s] as f32 / 5.0);
        w.push(g.road_len[s] as f32 / 15.0);
        w.flag(g.longest_road == Some(s as u8));
        w.flag(g.largest_army == Some(s as u8));
        w.push(g.settlements_left[s] as f32 / 5.0);
        w.push(g.cities_left[s] as f32 / 4.0);
        w.push(g.roads_left[s] as f32 / 15.0);
        w.push(unplayed as f32 / 5.0);
    }
    for k in 1..4 {
        let s = (me + k) % 4;
        for r in 0..5 {
            w.push(g.tracker.known[me][s][r] as f32 / 10.0);
        }
        w.push(g.tracker.unknown[me][s] as f32 / 10.0);
    }
    for r in 0..5 {
        w.push(g.bank[r] as f32 / 19.0);
    }
    w.push(g.dev_deck.len() as f32 / 25.0);
    for c in [KNIGHT, ROAD_BUILDING, YEAR_OF_PLENTY, MONOPOLY] {
        let played: u8 = (0..4).map(|s| g.dev_played[s][c]).sum();
        w.push(played as f32 / 14.0);
    }
    let phase_idx = PHASES.iter().position(|&p| p == g.obs_phase()).unwrap();
    w.one_hot(Some(phase_idx), PHASES.len());
    w.push(g.discard_left[me] as f32 / 10.0);
    w.push(g.free_roads as f32 / 2.0);
    w.push(g.yop_left as f32 / 2.0);
    w.flag(g.dev_played_this_turn);
    w.flag(g.rolled);
    w.push((g.turn as f32 / 200.0).min(2.0));
    w.one_hot(Some(me), 4);
    w.push(g.setup_index as f32 / 8.0);
    let mut ports = [false; 6];
    for v in 0..NUM_VERTICES {
        if g.owner(v) == Some(me) {
            let p = g.board.vertex_port[v];
            if p != NO_PORT {
                ports[p as usize] = true;
            }
        }
    }
    for p in ports {
        w.flag(p);
    }
    for r in 0..5 {
        w.push(g.trade_rate(me, r) as f32 / 4.0);
    }
    debug_assert_eq!(w.i, GLOBAL_BASE_F, "global base feature count");
    encode_trade(g, me, &mut w);
    debug_assert_eq!(w.i, GLOBAL_F, "global feature count");
}

/// Seat-relative domestic trade features (zeros when no trade is open).
fn encode_trade(g: &Game, me: usize, w: &mut W<'_>) {
    use crate::game::Phase;
    use crate::trade::TradeReply;
    let start = w.i;
    let active = g.domestic.is_some();
    w.flag(active);
    w.flag(g.phase == Phase::TradeCompose);
    w.flag(g.phase == Phase::TradeRespond);
    w.flag(g.phase == Phase::TradeConfirm);
    if let Some(d) = g.domestic.as_ref() {
        w.flag(d.proposer as usize == me);
        w.flag(d.composer as usize == me);
        w.flag(d.is_counter);
        w.push(g.domestic_offers as f32 / 3.0);
        for r in 0..5 {
            w.push(d.offer_give[r] as f32 / 4.0);
        }
        for r in 0..5 {
            w.push(d.offer_want[r] as f32 / 4.0);
        }
        for r in 0..5 {
            w.push(d.give[r] as f32 / 4.0);
        }
        for r in 0..5 {
            w.push(d.want[r] as f32 / 4.0);
        }
        // Replies for relative seats 1..3 (proposer has no reply).
        for k in 1..4 {
            let s = (me + k) % 4;
            let kind = match &d.replies[s] {
                TradeReply::None => None,
                TradeReply::Pending => Some(0),
                TradeReply::Accept => Some(1),
                TradeReply::Reject => Some(2),
                TradeReply::Counter { .. } => Some(3),
            };
            w.one_hot(kind, 4);
        }
    } else {
        for _ in 0..(TRADE_F - 4) {
            w.push(0.0);
        }
    }
    debug_assert_eq!(w.i - start, TRADE_F, "trade feature count");
}

/// Hidden information for the training-only critic.
pub fn encode_privileged(g: &Game, me: usize, out: &mut [f32]) {
    let mut w = W { buf: out, i: 0 };
    for k in 1..4 {
        let s = (me + k) % 4;
        for r in 0..5 {
            w.push(g.hands[s][r] as f32 / 10.0);
        }
    }
    for k in 1..4 {
        let s = (me + k) % 4;
        for c in 0..5 {
            w.push(g.dev_hand[s][c] as f32 / 5.0);
        }
    }
    let mut deck = [0u8; 5];
    for &c in &g.dev_deck {
        deck[c as usize] += 1;
    }
    for c in 0..5 {
        w.push(deck[c] as f32 / 14.0);
    }
    debug_assert_eq!(w.i, PRIV_F);
}

/// Full observation into separate buffers.
pub fn encode(g: &Game, me: usize, tiles: &mut [f32], verts: &mut [f32], edges: &mut [f32], global: &mut [f32], privileged: &mut [f32]) {
    encode_tiles(g, tiles);
    encode_vertices(g, me, verts);
    encode_edges(g, me, edges);
    encode_global(g, me, global);
    encode_privileged(g, me, privileged);
}
