//! Duplicate-board tournaments: each board and dice seed is played in all 4 seat rotations.

use crate::bot::Bot;
use catan_core::action::*;
use catan_core::topology::NUM_VERTICES;
use catan_core::{Config, Game, Phase, Rng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const MAX_STEPS: usize = 20_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GameRecord {
    pub winner: Option<u8>,
    pub turns: u32,
    pub vp: [u8; 4],
    pub longest_road: Option<u8>,
    pub largest_army: Option<u8>,
    pub cities: [u8; 4],
    pub settlements: [u8; 4],
    pub dev_bought: [u8; 4],
    pub knights: [u8; 4],
    /// Production pips per resource of each seat's 2 starting settlements.
    pub start_pips: [[u8; 5]; 4],
    /// Player trades that a seat opened in its main phase. This includes cancelled drafts.
    #[serde(default)]
    pub domestic_opens: u32,
    #[serde(default)]
    pub accepts: u32,
    /// Refused offers. This includes the forced refusals of a seat that has no other reply.
    #[serde(default)]
    pub rejects: u32,
    #[serde(default)]
    pub counters: u32,
    /// Completed player trades.
    #[serde(default)]
    pub confirms: u32,
}

#[derive(Default)]
struct TradeCounts {
    opens: u32,
    accepts: u32,
    rejects: u32,
    counters: u32,
    confirms: u32,
}

pub fn play_game(seed: u64, bots: [&Bot; 4], config: &Config) -> GameRecord {
    let mut g = Game::new(seed, config.clone());
    let mut rngs: Vec<Rng> = (0..4).map(|s| Rng::new(seed ^ (0xA5A5_0000 + s as u64 * 7919))).collect();
    let mut start_pips = [[0u8; 5]; 4];
    let mut captured = false;
    let mut steps = 0;
    let mut trades = TradeCounts::default();
    g.record = true;
    g.advance_forced();
    while !g.is_over() && steps < MAX_STEPS {
        if !captured && g.turn >= 1 {
            start_pips = starting_pips(&g);
            captured = true;
        }
        let s = g.acting_seat();
        let a = bots[s].act(&g, &mut rngs[s]);
        // The same action opens an offer in the main phase and a counter in the reply phase.
        if a == A_DOMESTIC {
            if g.phase == Phase::Main {
                trades.opens += 1;
            } else {
                trades.counters += 1;
            }
        }
        if let Err(e) = g.step(a) {
            panic!("bot {} chose an illegal action: {e}", bots[s].name());
        }
        // The history also has the forced moves that `step` applied.
        for step in g.history.drain(..) {
            match step.action as usize {
                A_TRADE_ACCEPT => trades.accepts += 1,
                A_TRADE_REJECT => trades.rejects += 1,
                x if (A_TRADE_CONFIRM..A_TRADE_GIVE_INC).contains(&x) => trades.confirms += 1,
                _ => {}
            }
        }
        steps += 1;
    }
    let mut rec = GameRecord {
        winner: g.winner,
        turns: g.turn,
        vp: [0; 4],
        longest_road: g.longest_road,
        largest_army: g.largest_army,
        cities: [0; 4],
        settlements: [0; 4],
        dev_bought: g.dev_bought,
        knights: g.knights,
        start_pips,
        domestic_opens: trades.opens,
        accepts: trades.accepts,
        rejects: trades.rejects,
        counters: trades.counters,
        confirms: trades.confirms,
    };
    for s in 0..4 {
        rec.vp[s] = g.vp(s);
        rec.cities[s] = 4 - g.cities_left[s];
        rec.settlements[s] = 5 - g.settlements_left[s];
    }
    rec
}

fn starting_pips(g: &Game) -> [[u8; 5]; 4] {
    let mut out = [[0u8; 5]; 4];
    for v in 0..NUM_VERTICES {
        if let Some(o) = g.owner(v) {
            let p = g.board.vertex_pips(v);
            for r in 0..5 {
                out[o][r] += p[r];
            }
        }
    }
    out
}

/// One game at a table: which entrant sat in each seat, and the record.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TableGame {
    pub seats: [usize; 4],
    pub record: GameRecord,
}

/// Mean player-trade counts for each game.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct TradeSummary {
    pub opens_per_game: f64,
    pub accepts_per_game: f64,
    pub rejects_per_game: f64,
    pub counters_per_game: f64,
    pub confirms_per_game: f64,
    /// Part of the games (0..1) that have one or more completed player trades.
    pub games_with_trade: f64,
}

pub fn trade_summary(games: &[TableGame]) -> TradeSummary {
    let n = games.len().max(1) as f64;
    let mean = |f: fn(&GameRecord) -> u32| games.iter().map(|g| f(&g.record) as f64).sum::<f64>() / n;
    TradeSummary {
        opens_per_game: mean(|r| r.domestic_opens),
        accepts_per_game: mean(|r| r.accepts),
        rejects_per_game: mean(|r| r.rejects),
        counters_per_game: mean(|r| r.counters),
        confirms_per_game: mean(|r| r.confirms),
        games_with_trade: mean(|r| (r.confirms > 0) as u32),
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EntrantStats {
    pub name: String,
    pub games: u64,
    pub wins: u64,
    pub vp_sum: u64,
    pub lr_in_wins: u64,
    pub la_in_wins: u64,
    pub cities_in_wins: u64,
    pub dev_cards: u64,
    pub win_rate: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub elo: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TournamentResult {
    pub entrants: Vec<EntrantStats>,
    pub seat_wins: [u64; 4],
    pub games: u64,
    pub no_winner: u64,
    pub pairwise: Vec<Vec<u64>>,
}

pub fn wilson(wins: u64, n: u64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let z = 1.96f64;
    let n = n as f64;
    let p = wins as f64 / n;
    let denom = 1.0 + z * z / n;
    let centre = p + z * z / (2.0 * n);
    let spread = z * (p * (1.0 - p) / n + z * z / (4.0 * n * n)).sqrt();
    ((centre - spread) / denom, (centre + spread) / denom)
}

/// Bradley-Terry fit by minorization-maximization on pairwise wins; returns Elo-scaled ratings
/// centred on 1500.
pub fn bradley_terry(pairwise: &[Vec<u64>]) -> Vec<f64> {
    let n = pairwise.len();
    let mut p = vec![1.0f64; n];
    for _ in 0..500 {
        let mut next = vec![0.0; n];
        for i in 0..n {
            let w: f64 = pairwise[i].iter().sum::<u64>() as f64 + 0.5;
            let mut denom = 0.0;
            for j in 0..n {
                if i != j {
                    let nij = (pairwise[i][j] + pairwise[j][i]) as f64 + 1.0;
                    denom += nij / (p[i] + p[j]);
                }
            }
            next[i] = w / denom.max(1e-12);
        }
        let geo = (next.iter().map(|x| x.ln()).sum::<f64>() / n as f64).exp();
        for i in 0..n {
            p[i] = next[i] / geo;
        }
    }
    p.iter().map(|x| 1500.0 + 400.0 * x.log10()).collect()
}

/// Play `boards` boards. For each board, pick 4 entrants (distinct when possible), then play
/// all 4 seat rotations on the same board and dice seed.
pub fn run(entrants: &[Bot], boards: u64, seed: u64, config: &Config) -> (TournamentResult, Vec<TableGame>) {
    let n = entrants.len();
    let games: Vec<TableGame> = (0..boards)
        .into_par_iter()
        .flat_map_iter(|b| {
            let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(b));
            let mut idx: Vec<usize> = (0..n).collect();
            rng.shuffle(&mut idx);
            let table: [usize; 4] = std::array::from_fn(|i| if n >= 4 { idx[i] } else { idx[i % n] });
            let game_seed = rng.next_u64();
            (0..4).map(move |k| {
                let seats: [usize; 4] = std::array::from_fn(|i| table[(i + k) % 4]);
                let bots = seats.map(|e| &entrants[e]);
                TableGame { seats, record: play_game(game_seed, bots, config) }
            }).collect::<Vec<_>>()
        })
        .collect();
    (summarize(entrants, &games), games)
}

pub fn summarize(entrants: &[Bot], games: &[TableGame]) -> TournamentResult {
    let n = entrants.len();
    let mut stats: Vec<EntrantStats> = entrants.iter().map(|b| EntrantStats { name: b.name(), ..Default::default() }).collect();
    let mut pairwise = vec![vec![0u64; n]; n];
    let mut seat_wins = [0u64; 4];
    let mut no_winner = 0;
    for tg in games {
        let r = &tg.record;
        for s in 0..4 {
            let e = tg.seats[s];
            stats[e].games += 1;
            stats[e].vp_sum += r.vp[s] as u64;
            stats[e].dev_cards += r.dev_bought[s] as u64;
        }
        match r.winner {
            Some(w) => {
                let w = w as usize;
                let e = tg.seats[w];
                seat_wins[w] += 1;
                stats[e].wins += 1;
                if r.longest_road == Some(w as u8) {
                    stats[e].lr_in_wins += 1;
                }
                if r.largest_army == Some(w as u8) {
                    stats[e].la_in_wins += 1;
                }
                stats[e].cities_in_wins += r.cities[w] as u64;
                for s in 0..4 {
                    let o = tg.seats[s];
                    if s != w && o != e {
                        pairwise[e][o] += 1;
                    }
                }
            }
            None => no_winner += 1,
        }
    }
    let elo = bradley_terry(&pairwise);
    for (i, s) in stats.iter_mut().enumerate() {
        s.win_rate = if s.games > 0 { s.wins as f64 / s.games as f64 } else { 0.0 };
        let (lo, hi) = wilson(s.wins, s.games);
        s.ci_low = lo;
        s.ci_high = hi;
        s.elo = elo[i];
    }
    TournamentResult { entrants: stats, seat_wins, games: games.len() as u64, no_winner, pairwise }
}

/// Win rate of a "candidate" entrant against a fixed field: the candidate sits in one seat
/// (rotated over all 4) and 3 field bots fill the rest. Returns (wins, games).
pub fn vs_field(candidate: &Bot, field: &[Bot], boards: u64, seed: u64, config: &Config) -> (u64, u64) {
    let res: Vec<(u64, u64)> = (0..boards)
        .into_par_iter()
        .map(|b| {
            let mut rng = Rng::new(seed.wrapping_mul(7_000_003).wrapping_add(b));
            let opp: [usize; 3] = std::array::from_fn(|_| rng.below(field.len()));
            let game_seed = rng.next_u64();
            let mut wins = 0;
            for k in 0..4 {
                let mut bots: [&Bot; 4] = [candidate; 4];
                let mut j = 0;
                for s in 0..4 {
                    if s != k {
                        bots[s] = &field[opp[j]];
                        j += 1;
                    }
                }
                let r = play_game(game_seed, bots, config);
                if r.winner == Some(k as u8) {
                    wins += 1;
                }
            }
            (wins, 4)
        })
        .collect();
    res.iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
}
