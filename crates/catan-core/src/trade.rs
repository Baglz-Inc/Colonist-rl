//! Domestic (player-to-player) trade state and helpers.

use crate::action::{offer_shape_ok, MAX_TRADE_SIDE};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TradeReply {
    /// Seat is the proposer (no reply slot).
    None,
    Pending,
    Accept,
    Reject,
    /// Responder gives `give` and wants `want` (from the responder's view).
    Counter { give: [u8; 5], want: [u8; 5] },
}

impl Default for TradeReply {
    fn default() -> Self {
        TradeReply::None
    }
}

/// Active domestic trade. Present in compose / respond / confirm phases.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomesticTrade {
    /// Seat that opened the original offer (current player of the turn).
    pub proposer: u8,
    /// Seat that edits the draft bags during TradeCompose.
    pub composer: u8,
    /// Draft bags while composing (or unused outside compose).
    pub give: [u8; 5],
    pub want: [u8; 5],
    /// Standing offer from the proposer after submit.
    pub offer_give: [u8; 5],
    pub offer_want: [u8; 5],
    pub is_counter: bool,
    /// How many counter-offers this trade already took (capped so games do not stall).
    #[serde(default)]
    pub counter_count: u8,
    pub replies: [TradeReply; 4],
}

impl DomesticTrade {
    pub fn new_compose(proposer: u8) -> Self {
        DomesticTrade {
            proposer,
            composer: proposer,
            give: [0; 5],
            want: [0; 5],
            offer_give: [0; 5],
            offer_want: [0; 5],
            is_counter: false,
            counter_count: 0,
            replies: std::array::from_fn(|s| if s == proposer as usize { TradeReply::None } else { TradeReply::Pending }),
        }
    }

    pub fn start_counter(&mut self, seat: u8) {
        self.composer = seat;
        self.give = [0; 5];
        self.want = [0; 5];
        self.is_counter = true;
        self.counter_count = self.counter_count.saturating_add(1);
    }

    pub fn offer_ok(&self) -> bool {
        offer_shape_ok(&self.give, &self.want)
    }

    pub fn can_hold_give(&self, hands: &[[u8; 5]; 4]) -> bool {
        let s = self.composer as usize;
        (0..5).all(|r| hands[s][r] >= self.give[r])
    }

    pub fn side_total(side: &[u8; 5]) -> u8 {
        side.iter().sum()
    }

    pub fn can_inc_give(&self, hands: &[[u8; 5]; 4], res: usize) -> bool {
        let s = self.composer as usize;
        self.give[res] < hands[s][res]
            && Self::side_total(&self.give) < MAX_TRADE_SIDE
            && self.want[res] == 0
    }

    pub fn can_inc_want(&self, res: usize) -> bool {
        Self::side_total(&self.want) < MAX_TRADE_SIDE && self.give[res] == 0
    }

    /// Next seat (in turn order after `from`) that still has `Pending`.
    pub fn next_pending_after(&self, from: usize) -> Option<usize> {
        for k in 1..=4 {
            let s = (from + k) % 4;
            if matches!(self.replies[s], TradeReply::Pending) {
                return Some(s);
            }
        }
        None
    }

    pub fn all_replied(&self) -> bool {
        self.replies.iter().all(|r| !matches!(r, TradeReply::Pending))
    }

    /// Partner seats the proposer may confirm with, as absolute seats that Accept or Counter
    /// and can still pay.
    pub fn confirmable_partners(&self, hands: &[[u8; 5]; 4]) -> Vec<usize> {
        let p = self.proposer as usize;
        let mut out = Vec::new();
        for s in 0..4 {
            if s == p {
                continue;
            }
            match &self.replies[s] {
                TradeReply::Accept => {
                    if (0..5).all(|r| hands[p][r] >= self.offer_give[r] && hands[s][r] >= self.offer_want[r]) {
                        out.push(s);
                    }
                }
                TradeReply::Counter { give, want } => {
                    // Partner gives `give`, wants `want` from the proposer.
                    if (0..5).all(|r| hands[s][r] >= give[r] && hands[p][r] >= want[r]) {
                        out.push(s);
                    }
                }
                _ => {}
            }
        }
        out
    }
}
