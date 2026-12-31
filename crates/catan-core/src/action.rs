//! Flat action space. A choice with many parts is a sequence of single-step actions.
//!
//! Indices `0 .. NUM_ACTIONS` (239) are the original non-domestic actions. Domestic
//! player-to-player trade actions run from `A_DOMESTIC` to `NUM_TOTAL_ACTIONS` (267).
//! The trained policy mask and logits now cover the full `NUM_TOTAL_ACTIONS` range.
//! Older checkpoints warm-start by copying the first 239 logits and padding trade rows.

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
/// Size of the trained policy / observation mask. Do not change without retraining.
pub const NUM_ACTIONS: usize = A_END_TURN + 1;

// ----- Domestic (player-to-player) trade actions (outside the policy head) -----

/// Open a domestic trade compose panel (Main) or start a counter-offer (TradeRespond).
pub const A_DOMESTIC: usize = NUM_ACTIONS;
pub const A_TRADE_CANCEL: usize = A_DOMESTIC + 1;
pub const A_TRADE_SUBMIT: usize = A_DOMESTIC + 2;
pub const A_TRADE_ACCEPT: usize = A_DOMESTIC + 3;
pub const A_TRADE_REJECT: usize = A_DOMESTIC + 4;
/// Confirm with relative partner offset 0..=2 (next seats in turn order that may accept).
pub const A_TRADE_CONFIRM: usize = A_DOMESTIC + 5;
pub const A_TRADE_GIVE_INC: usize = A_TRADE_CONFIRM + 3;
pub const A_TRADE_GIVE_DEC: usize = A_TRADE_GIVE_INC + 5;
pub const A_TRADE_WANT_INC: usize = A_TRADE_GIVE_DEC + 5;
pub const A_TRADE_WANT_DEC: usize = A_TRADE_WANT_INC + 5;
pub const NUM_TOTAL_ACTIONS: usize = A_TRADE_WANT_DEC + 5;

/// Max resource cards on one side of a domestic offer.
pub const MAX_TRADE_SIDE: u8 = 4;
/// Max domestic offers the current player may open in one turn.
pub const MAX_DOMESTIC_OFFERS: u8 = 3;
/// Max counter-offers allowed inside one domestic trade.
pub const MAX_TRADE_COUNTERS: u8 = 1;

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

pub fn is_policy_action(action: usize) -> bool {
    action < NUM_ACTIONS
}

pub fn is_domestic_action(action: usize) -> bool {
    (A_DOMESTIC..NUM_TOTAL_ACTIONS).contains(&action)
}

pub fn describe(action: usize) -> String {
    match action {
        a if a < A_CITY => "builds a settlement".into(),
        a if a < A_ROAD => "upgrades to a city".into(),
        a if a < A_ROBBER => "builds a road".into(),
        a if a < A_STEAL => "moves the robber".into(),
        a if a < A_DISCARD => format!("steals from seat {}", (a - A_STEAL + 1)),
        a if a < A_TRADE => format!("discards {}", RES_NAMES[a - A_DISCARD]),
        a if a < A_BUY_DEV => {
            let (g, t) = trade_parts(a);
            format!("bank trades {} for {}", RES_NAMES[g], RES_NAMES[t])
        }
        A_BUY_DEV => "buys a development card".into(),
        A_KNIGHT => "plays a knight".into(),
        A_PLAY_ROAD_BUILDING => "plays Road Building".into(),
        A_PLAY_YEAR_OF_PLENTY => "plays Year of Plenty".into(),
        A_PLAY_MONOPOLY => "plays Monopoly".into(),
        a if a < A_ROLL => format!("takes {}", RES_NAMES[a - A_CHOOSE]),
        A_ROLL => "rolls the dice".into(),
        A_END_TURN => "ends the turn".into(),
        A_DOMESTIC => "opens a player trade".into(),
        A_TRADE_CANCEL => "cancels the trade".into(),
        A_TRADE_SUBMIT => "submits a trade offer".into(),
        A_TRADE_ACCEPT => "accepts the trade".into(),
        A_TRADE_REJECT => "rejects the trade".into(),
        a if (A_TRADE_CONFIRM..A_TRADE_GIVE_INC).contains(&a) => {
            format!("completes trade with relative seat {}", a - A_TRADE_CONFIRM + 1)
        }
        a if (A_TRADE_GIVE_INC..A_TRADE_GIVE_DEC).contains(&a) => {
            format!("adds {} to give", RES_NAMES[a - A_TRADE_GIVE_INC])
        }
        a if (A_TRADE_GIVE_DEC..A_TRADE_WANT_INC).contains(&a) => {
            format!("removes {} from give", RES_NAMES[a - A_TRADE_GIVE_DEC])
        }
        a if (A_TRADE_WANT_INC..A_TRADE_WANT_DEC).contains(&a) => {
            format!("adds {} to want", RES_NAMES[a - A_TRADE_WANT_INC])
        }
        a if (A_TRADE_WANT_DEC..NUM_TOTAL_ACTIONS).contains(&a) => {
            format!("removes {} from want", RES_NAMES[a - A_TRADE_WANT_DEC])
        }
        _ => format!("invalid action ({action})"),
    }
}

/// True when both sides have at least one card, no resource appears on both sides, and each
/// side is within `MAX_TRADE_SIDE`.
pub fn offer_shape_ok(give: &[u8; 5], want: &[u8; 5]) -> bool {
    let gs: u8 = give.iter().sum();
    let ws: u8 = want.iter().sum();
    if gs == 0 || ws == 0 || gs > MAX_TRADE_SIDE || ws > MAX_TRADE_SIDE {
        return false;
    }
    (0..5).all(|r| give[r] == 0 || want[r] == 0)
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

    #[test]
    fn policy_size_stable() {
        assert_eq!(NUM_ACTIONS, 239);
        assert!(NUM_TOTAL_ACTIONS > NUM_ACTIONS);
        assert_eq!(A_DOMESTIC, NUM_ACTIONS);
    }

    #[test]
    fn offer_shape_rules() {
        assert!(offer_shape_ok(&[1, 0, 0, 0, 0], &[0, 1, 0, 0, 0]));
        assert!(!offer_shape_ok(&[0, 0, 0, 0, 0], &[0, 1, 0, 0, 0]));
        assert!(!offer_shape_ok(&[1, 0, 0, 0, 0], &[1, 0, 0, 0, 0]));
        assert!(!offer_shape_ok(&[5, 0, 0, 0, 0], &[0, 1, 0, 0, 0]));
    }
}
