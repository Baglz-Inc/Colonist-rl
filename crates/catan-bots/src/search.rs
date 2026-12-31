//! Determinized look-ahead. For each sampled hidden state (opponent hands, dev deck, dice), every
//! candidate move is applied and the game continues with a rollout bot until the searching seat's
//! next turn starts (or the game ends). The caller scores the leaves with a value network; each
//! seat maximizing its own value is the MaxN rule at the root.

use crate::bot::Bot;
use catan_core::{Game, Phase, Rng};
use rayon::prelude::*;

#[derive(Clone, Debug)]
pub struct SearchConfig {
    pub determinizations: usize,
    /// Full rounds to play after the searching seat's turn.
    pub opponent_turns: u32,
    pub seed: u64,
}

pub struct Leaf {
    pub candidate: usize,
    pub determinization: usize,
    pub game: Game,
}

const MAX_ROLLOUT_STEPS: usize = 4_000;

pub fn expand(g: &Game, candidates: &[usize], rollout: &Bot, cfg: &SearchConfig) -> Vec<Leaf> {
    let me = g.acting_seat();
    (0..cfg.determinizations)
        .into_par_iter()
        .flat_map_iter(|d| {
            let mut rng = Rng::new(cfg.seed.wrapping_mul(0x1000_0001).wrapping_add(d as u64));
            let mut base = g.clone();
            base.record = false;
            base.history.clear();
            base.determinize(me, &mut rng);
            let bot_seed = rng.next_u64();
            candidates
                .iter()
                .enumerate()
                .filter_map(|(ci, &a)| {
                    let mut h = base.clone();
                    h.step(a).ok()?;
                    let mut brng = Rng::new(bot_seed);
                    rollout_until_next_turn(&mut h, me, cfg.opponent_turns, rollout, &mut brng);
                    Some(Leaf { candidate: ci, determinization: d, game: h })
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Play with `bot` in every seat until `me` starts its turn `rounds` times, or the game ends.
pub fn rollout_until_next_turn(h: &mut Game, me: usize, rounds: u32, bot: &Bot, rng: &mut Rng) {
    let mut starts = 0;
    let mut was_mine = h.current as usize == me && h.phase == Phase::PreRoll && h.turn > 0;
    let mut steps = 0;
    while !h.is_over() && steps < MAX_ROLLOUT_STEPS {
        let mine_now = h.current as usize == me && h.phase == Phase::PreRoll && h.turn > 0;
        if mine_now && !was_mine {
            starts += 1;
            if starts >= rounds.max(1) {
                return;
            }
        }
        was_mine = mine_now;
        let a = bot.act(h, rng);
        if h.step(a).is_err() {
            return;
        }
        steps += 1;
    }
}
