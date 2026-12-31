//! Monte Carlo end-game estimates for the Agent Insights panel.
//!
//! From a determinized state (hidden cards re-dealt for one observer), play out full games with
//! a heuristic bot in every seat. Aggregate win / Longest Road / Largest Army rates, turns to a
//! win, and the VP mix at the end of games that a seat wins.

use crate::bot::Bot;
use catan_core::board::pips;
use catan_core::game::VP_CARD;
use catan_core::topology::{topology, NUM_TILES, NUM_VERTICES};
use catan_core::{Game, Rng};
use rayon::prelude::*;
use serde::Serialize;

const MAX_STEPS: usize = 6_000;

#[derive(Clone, Debug)]
pub struct InsightConfig {
    pub samples: usize,
    pub seed: u64,
}

impl Default for InsightConfig {
    fn default() -> Self {
        Self { samples: 48, seed: 1 }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ExitMix {
    /// Settlement victory points (1 each).
    pub settlements: f32,
    /// City victory points (2 each).
    pub cities: f32,
    /// Longest Road (0 or 2).
    pub longest_road: f32,
    /// Largest Army (0 or 2).
    pub largest_army: f32,
    /// Hidden victory-point development cards.
    pub vp_cards: f32,
}

#[derive(Clone, Debug, Serialize)]
pub struct InsightReport {
    pub samples: usize,
    pub method: String,
    /// Fraction of rollouts each seat wins.
    pub win_rate: [f32; 4],
    /// Fraction of rollouts where the seat holds Longest Road at the end (or at game over).
    pub longest_road_rate: [f32; 4],
    /// Fraction of rollouts where the seat holds Largest Army at the end.
    pub largest_army_rate: [f32; 4],
    /// Mean turn number among rollouts that seat won. `None` when the seat never wins.
    pub expected_turns_to_win: [Option<f32>; 4],
    /// Mean VP mix among rollouts that seat won.
    pub exit: [ExitMix; 4],
    /// Fraction of rollouts that hit the step cap with no winner.
    pub no_winner_rate: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct TerminalSnap {
    winner: Option<u8>,
    turns: u32,
    longest_road: Option<u8>,
    largest_army: Option<u8>,
    settle_vp: [u8; 4],
    city_vp: [u8; 4],
    vp_cards: [u8; 4],
}

fn snap(g: &Game) -> TerminalSnap {
    let mut settle_vp = [0u8; 4];
    let mut city_vp = [0u8; 4];
    for v in 0..NUM_VERTICES {
        if let Some(o) = g.owner(v) {
            if g.is_city(v) {
                city_vp[o] += 2;
            } else {
                settle_vp[o] += 1;
            }
        }
    }
    let mut vp_cards = [0u8; 4];
    for s in 0..4 {
        vp_cards[s] = g.dev_hand[s][VP_CARD];
    }
    TerminalSnap {
        winner: g.winner,
        turns: g.turn,
        longest_road: g.longest_road,
        largest_army: g.largest_army,
        settle_vp,
        city_vp,
        vp_cards,
    }
}

fn play_one(base: &Game, observer: usize, bot: &Bot, seed: u64) -> TerminalSnap {
    let mut rng = Rng::new(seed);
    let mut g = base.clone();
    g.record = false;
    g.history.clear();
    g.determinize(observer, &mut rng);
    let mut steps = 0;
    while !g.is_over() && steps < MAX_STEPS {
        let a = bot.act(&g, &mut rng);
        if g.step(a).is_err() {
            break;
        }
        steps += 1;
    }
    snap(&g)
}

/// Run `cfg.samples` full-game rollouts from `g` as seen by `observer`.
pub fn analyze(g: &Game, observer: usize, bot: &Bot, cfg: &InsightConfig) -> InsightReport {
    let samples = cfg.samples.max(1);
    let snaps: Vec<TerminalSnap> = (0..samples)
        .into_par_iter()
        .map(|i| {
            let seed = cfg.seed.wrapping_mul(0x9E37_79B9).wrapping_add(i as u64 * 0xC2B2_AE3D);
            play_one(g, observer, bot, seed)
        })
        .collect();

    let n = snaps.len() as f32;
    let mut win = [0u32; 4];
    let mut lr = [0u32; 4];
    let mut la = [0u32; 4];
    let mut win_turns = [0u32; 4];
    let mut win_count = [0u32; 4];
    let mut exit_acc = [ExitMix::default(); 4];
    let mut no_winner = 0u32;

    for s in &snaps {
        match s.winner {
            Some(w) => {
                let w = w as usize;
                win[w] += 1;
                win_turns[w] += s.turns;
                win_count[w] += 1;
                exit_acc[w].settlements += s.settle_vp[w] as f32;
                exit_acc[w].cities += s.city_vp[w] as f32;
                if s.longest_road == Some(w as u8) {
                    exit_acc[w].longest_road += 2.0;
                }
                if s.largest_army == Some(w as u8) {
                    exit_acc[w].largest_army += 2.0;
                }
                exit_acc[w].vp_cards += s.vp_cards[w] as f32;
            }
            None => no_winner += 1,
        }
        if let Some(h) = s.longest_road {
            lr[h as usize] += 1;
        }
        if let Some(h) = s.largest_army {
            la[h as usize] += 1;
        }
    }

    let mut expected_turns = [None; 4];
    let mut exit = [ExitMix::default(); 4];
    for s in 0..4 {
        if win_count[s] > 0 {
            let c = win_count[s] as f32;
            expected_turns[s] = Some(win_turns[s] as f32 / c);
            exit[s] = ExitMix {
                settlements: exit_acc[s].settlements / c,
                cities: exit_acc[s].cities / c,
                longest_road: exit_acc[s].longest_road / c,
                largest_army: exit_acc[s].largest_army / c,
                vp_cards: exit_acc[s].vp_cards / c,
            };
        }
    }

    InsightReport {
        samples,
        method: format!(
            "Monte Carlo: {samples} determinized full-game rollouts with the {} bot in every seat",
            bot.name()
        ),
        win_rate: win.map(|x| x as f32 / n),
        longest_road_rate: lr.map(|x| x as f32 / n),
        largest_army_rate: la.map(|x| x as f32 / n),
        expected_turns_to_win: expected_turns,
        exit,
        no_winner_rate: no_winner as f32 / n,
    }
}

/// Expected resource income per dice roll for each seat (robber blocks the tile).
pub fn expected_production(g: &Game) -> [[f32; 5]; 4] {
    let topo = topology();
    let mut out = [[0f32; 5]; 4];
    for t in 0..NUM_TILES {
        if t == g.robber as usize {
            continue;
        }
        let res = g.board.tile_res[t] as usize;
        if res >= 5 {
            continue;
        }
        let n = g.board.tile_num[t];
        let p = pips(n) as f32 / 36.0;
        if p == 0.0 {
            continue;
        }
        for &v in &topo.tile_vertices[t] {
            if let Some(o) = g.owner(v as usize) {
                let mult = if g.is_city(v as usize) { 2.0 } else { 1.0 };
                out[o][res] += p * mult;
            }
        }
    }
    out
}

/// Port access per seat: index 0..4 = 2:1 for that resource, 5 = 3:1 generic.
pub fn port_access(g: &Game) -> [[bool; 6]; 4] {
    g.ports_owned
}

/// Heuristic resource priority for `seat` (higher = more valued right now).
pub fn resource_priority(g: &Game, seat: usize, params: &crate::params::Params) -> [f32; 5] {
    use crate::heuristic::Ctx;
    let ctx = Ctx::new(g, seat, params);
    let hand = g.hands[seat];
    let mut scores = [0f32; 5];
    for r in 0..5 {
        let hold = hand[r] as f32;
        scores[r] = ctx.res_value(r) / (1.0 + hold);
    }
    if let Some(c) = ctx.top_plan() {
        for r in 0..5 {
            if c.cost[r] > hand[r] {
                scores[r] += 1.5 * ctx.res_value(r) * (c.cost[r] - hand[r]) as f32;
            }
        }
    }
    scores
}

/// Heuristic plan for `seat` using `params`.
pub fn plan_hint(g: &Game, seat: usize, params: &crate::params::Params) -> Option<crate::heuristic::PlanHint> {
    use crate::heuristic::Ctx;
    Ctx::new(g, seat, params).top_plan()
}
