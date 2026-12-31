//! Card tracker: what each seat can know about the hands of the other seats from public events
//! (plus the steals that involve it). `known` is a guaranteed lower bound per resource and
//! `unknown` is the number of cards whose type the observer cannot name. The possible range of
//! resource `r` is `known[r] ..= known[r] + unknown`.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Tracker {
    /// `known[observer][target][res]`
    pub known: [[[u8; 5]; 4]; 4],
    /// `unknown[observer][target]`
    pub unknown: [[u8; 4]; 4],
}

impl Tracker {
    pub fn gain(&mut self, target: usize, res: usize, n: u8) {
        for o in 0..4 {
            if o != target {
                self.known[o][target][res] += n;
            }
        }
    }

    fn remove_named(&mut self, o: usize, target: usize, res: usize, n: u8) {
        for _ in 0..n {
            if self.known[o][target][res] > 0 {
                self.known[o][target][res] -= 1;
            } else {
                debug_assert!(self.unknown[o][target] > 0, "tracker underflow");
                self.unknown[o][target] = self.unknown[o][target].saturating_sub(1);
            }
        }
    }

    /// Public loss of named cards (builds, bank trades, discards).
    pub fn spend(&mut self, target: usize, cost: &[u8; 5]) {
        for o in 0..4 {
            if o != target {
                for r in 0..5 {
                    self.remove_named(o, target, r, cost[r]);
                }
            }
        }
    }

    /// Random steal: thief and victim see the card, the others do not.
    pub fn steal(&mut self, thief: usize, victim: usize, res: usize) {
        for o in 0..4 {
            if o == victim {
                self.known[o][thief][res] += 1;
            } else if o == thief {
                self.remove_named(o, victim, res, 1);
            } else if self.unknown[o][victim] == 0
                && self.known[o][victim].iter().filter(|&&c| c > 0).count() == 1
            {
                // The victim's hand holds one resource type only, so the stolen card is public.
                self.remove_named(o, victim, res, 1);
                self.known[o][thief][res] += 1;
            } else {
                // One card of unknown type left the victim: every lower bound can drop by 1.
                let total: u8 = self.known[o][victim].iter().sum::<u8>() + self.unknown[o][victim];
                let mut sum = 0u8;
                for r in 0..5 {
                    self.known[o][victim][r] = self.known[o][victim][r].saturating_sub(1);
                    sum += self.known[o][victim][r];
                }
                self.unknown[o][victim] = total - 1 - sum;
                self.unknown[o][thief] += 1;
            }
        }
    }

    /// Monopoly: `taken[v]` cards of `res` move from each victim `v` to the thief. All public.
    pub fn monopoly(&mut self, thief: usize, res: usize, taken: &[u8; 4]) {
        let total: u8 = taken.iter().sum();
        for v in 0..4 {
            if v == thief {
                continue;
            }
            for o in 0..4 {
                if o == v {
                    continue;
                }
                let k = self.known[o][v][res];
                let extra = taken[v].saturating_sub(k);
                self.known[o][v][res] = 0;
                self.unknown[o][v] = self.unknown[o][v].saturating_sub(extra);
            }
        }
        self.gain(thief, res, total);
    }

    pub fn range(&self, observer: usize, target: usize, res: usize) -> (u8, u8) {
        let k = self.known[observer][target][res];
        (k, k + self.unknown[observer][target])
    }
}
