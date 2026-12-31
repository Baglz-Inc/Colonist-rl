use crate::heuristic::{decide, decide_easy, Ctx};
use crate::params::{self, Params};
use catan_core::board::{BRICK, ORE, SHEEP, WHEAT, WOOD};
use catan_core::topology::NUM_VERTICES;
use catan_core::{Game, Rng};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Bot {
    Random,
    Easy,
    Heuristic(Params),
    /// Reads the board (or its own production once it has settlements) and plays the matching
    /// strategy from `options`.
    Adaptive(Vec<Params>),
}

impl Bot {
    pub fn name(&self) -> String {
        match self {
            Bot::Random => "Random".into(),
            Bot::Easy => "Easy".into(),
            Bot::Heuristic(p) => p.name.clone(),
            Bot::Adaptive(_) => "BoardAdaptive".into(),
        }
    }

    pub fn adaptive_default() -> Bot {
        Bot::Adaptive(params::fixed_strategies())
    }

    pub fn act(&self, g: &Game, rng: &mut Rng) -> usize {
        match self {
            Bot::Random => {
                let legal = g.legal_actions();
                legal[rng.below(legal.len())]
            }
            Bot::Easy => decide_easy(g, rng),
            Bot::Heuristic(p) => decide(g, p, rng),
            Bot::Adaptive(options) => {
                let name = adaptive_choice(g);
                let p = options.iter().find(|p| p.name == name).or_else(|| options.first()).expect("adaptive options");
                decide(g, p, rng)
            }
        }
    }
}

/// Strategy that the position supports: the bot's own production once it has buildings, else
/// the best open spot on the board.
pub fn adaptive_choice(g: &Game) -> &'static str {
    let me = g.acting_seat();
    let probe = params::balanced();
    let ctx = Ctx::new(g, me, &probe);
    let mut pips = ctx.my_pips;
    if pips.iter().all(|&x| x == 0.0) {
        let best = (0..NUM_VERTICES).max_by(|&a, &b| ctx.spot[a].total_cmp(&ctx.spot[b])).unwrap();
        let vp = g.board.vertex_pips(best);
        for r in 0..5 {
            pips[r] = vp[r] as f32;
        }
    }
    let ow = pips[ORE] + pips[WHEAT];
    let wb = pips[WOOD] + pips[BRICK];
    if ow >= wb + 2.0 && pips[ORE] > 0.0 && pips[WHEAT] > 0.0 {
        if pips[SHEEP] < 2.0 {
            "CityEngine"
        } else {
            "OwsPlus"
        }
    } else if wb >= ow + 2.0 {
        "RoadBuilder"
    } else {
        "Balanced"
    }
}
