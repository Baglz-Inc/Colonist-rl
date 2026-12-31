//! Flat action space. A choice with many parts is a sequence of single-step actions.

use crate::board::RES_NAMES;
use crate::topology::{NUM_EDGES, NUM_TILES, NUM_VERTICES};

pub const A_SETTLE: usize = 0;
pub const A_CITY: usize = A_SETTLE + NUM_VERTICES;
pub const A_ROAD: usize = A_CITY + NUM_VERTICES;
pub const A_ROBBER: usize = A_ROAD + NUM_EDGES;
/// Steal from relative seat 1..=3 (offset 0 = next seat in turn order).
pub const A_STEAL: usize = A_ROBBER + NUM_TILES;
pub const A_DISCARD: usize = A_STEAL + 3;
/// Bank or harbor trade: give `g`, get `t != g`, index `g * 4 + (t - (t > g))`.
pub const A_TRADE: usize = A_DISCARD + 5;
pub const A_BUY_DEV: usize = A_TRADE + 20;
pub const A_KNIGHT: usize = A_BUY_DEV + 1;
pub const A_PLAY_ROAD_BUILDING: usize = A_KNIGHT + 1;
pub const A_PLAY_YEAR_OF_PLENTY: usize = A_PLAY_ROAD_BUILDING + 1;
pub const A_PLAY_MONOPOLY: usize = A_PLAY_YEAR_OF_PLENTY + 1;
/// Resource choice for Year of Plenty and Monopoly.
pub const A_CHOOSE: usize = A_PLAY_MONOPOLY + 1;
pub const A_ROLL: usize = A_CHOOSE + 5;
pub const A_END_TURN: usize = A_ROLL + 1;
pub const NUM_ACTIONS: usize = A_END_TURN + 1;

pub fn trade_index(give: usize, get: usize) -> usize {
    debug_assert!(give != get);
    A_TRADE + give * 4 + if get > give { get - 1 } else { get }
}

pub fn trade_parts(action: usize) -> (usize, usize) {
    let i = action - A_TRADE;
    let give = i / 4;
    let j = i % 4;
    let get = if j >= give { j + 1 } else { j };
    (give, get)
}

pub fn describe(action: usize) -> String {
    match action {
        a if a < A_CITY => format!("settlement@{}", a - A_SETTLE),
        a if a < A_ROAD => format!("city@{}", a - A_CITY),
        a if a < A_ROBBER => format!("road@{}", a - A_ROAD),
        a if a < A_STEAL => format!("robber@{}", a - A_ROBBER),
        a if a < A_DISCARD => format!("steal+{}", a - A_STEAL + 1),
        a if a < A_TRADE => format!("discard {}", RES_NAMES[a - A_DISCARD]),
        a if a < A_BUY_DEV => {
            let (g, t) = trade_parts(a);
            format!("trade {}->{}", RES_NAMES[g], RES_NAMES[t])
        }
        A_BUY_DEV => "buy dev".into(),
        A_KNIGHT => "play knight".into(),
        A_PLAY_ROAD_BUILDING => "play road building".into(),
        A_PLAY_YEAR_OF_PLENTY => "play year of plenty".into(),
        A_PLAY_MONOPOLY => "play monopoly".into(),
        a if a < A_ROLL => format!("choose {}", RES_NAMES[a - A_CHOOSE]),
        A_ROLL => "roll".into(),
        A_END_TURN => "end turn".into(),
        _ => format!("invalid({action})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trade_roundtrip() {
        let mut seen = std::collections::HashSet::new();
        for g in 0..5 {
            for t in 0..5 {
                if g != t {
                    let a = trade_index(g, t);
                    assert!((A_TRADE..A_BUY_DEV).contains(&a));
                    assert_eq!(trade_parts(a), (g, t));
                    seen.insert(a);
                }
            }
        }
        assert_eq!(seen.len(), 20);
    }
}
