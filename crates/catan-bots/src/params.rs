//! One shared heuristic bot. Each strategy is a weight vector; each tactic module is a toggle.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Tactics {
    /// Block and steal from the leader.
    pub robber_leader: bool,
    /// Block wheat early in the game and ore late in the game.
    pub robber_phase_resource: bool,
    /// Keep Monopoly until opponents hold about 6 or more of one resource.
    pub monopoly_timing: bool,
    /// Buy no more than 2 dev cards before the first city.
    pub dev_budget: bool,
    /// Go for only one of Longest Road and Largest Army.
    pub no_double_play: bool,
    /// Do not take Longest Road early.
    pub late_longest_road: bool,
    /// Play knights early in a race for Largest Army.
    pub early_knights: bool,
    /// Spend or trade to keep the hand at 7 or fewer cards at the end of the turn.
    pub avoid_discard: bool,
    /// Keep Road Building, Year of Plenty, and Monopoly for the last 2 VP.
    pub save_closing_cards: bool,
}

impl Tactics {
    pub const NAMES: [&'static str; 9] = [
        "robber_leader",
        "robber_phase_resource",
        "monopoly_timing",
        "dev_budget",
        "no_double_play",
        "late_longest_road",
        "early_knights",
        "avoid_discard",
        "save_closing_cards",
    ];

    pub fn none() -> Tactics {
        Tactics {
            robber_leader: false,
            robber_phase_resource: false,
            monopoly_timing: false,
            dev_budget: false,
            no_double_play: false,
            late_longest_road: false,
            early_knights: false,
            avoid_discard: false,
            save_closing_cards: false,
        }
    }

    pub fn standard() -> Tactics {
        Tactics { robber_leader: true, avoid_discard: true, ..Tactics::none() }
    }

    pub fn get(&self, i: usize) -> bool {
        [
            self.robber_leader,
            self.robber_phase_resource,
            self.monopoly_timing,
            self.dev_budget,
            self.no_double_play,
            self.late_longest_road,
            self.early_knights,
            self.avoid_discard,
            self.save_closing_cards,
        ][i]
    }

    pub fn set(&mut self, i: usize, on: bool) {
        match i {
            0 => self.robber_leader = on,
            1 => self.robber_phase_resource = on,
            2 => self.monopoly_timing = on,
            3 => self.dev_budget = on,
            4 => self.no_double_play = on,
            5 => self.late_longest_road = on,
            6 => self.early_knights = on,
            7 => self.avoid_discard = on,
            _ => self.save_closing_cards = on,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Params {
    pub name: String,
    /// Placement value of each resource (wood, brick, sheep, wheat, ore).
    pub res_weight: [f32; 5],
    pub pip_weight: f32,
    /// Bonus for a resource that the bot does not produce yet.
    pub diversity: f32,
    /// Bonus for resources that are rare on this board.
    pub scarcity: f32,
    /// Bonus for each dice number that the bot does not have yet.
    pub number_spread: f32,
    pub port_generic: f32,
    /// 2:1 harbor bonus, scaled by the bot's production of that resource.
    pub port_specific: f32,
    pub city_pri: f32,
    pub settle_pri: f32,
    pub road_pri: f32,
    pub dev_pri: f32,
    pub longest_road_drive: f32,
    pub army_drive: f32,
    pub bank_trading: bool,
    /// Trade personality (0..1). A higher value accepts weaker player trades.
    #[serde(default = "default_generosity")]
    pub generosity: f32,
    pub tactics: Tactics,
}

/// Generosity for parameter files that do not have the field.
fn default_generosity() -> f32 {
    0.55
}

impl Params {
    pub const TUNABLE: [&'static str; 12] = [
        "pip_weight",
        "diversity",
        "scarcity",
        "number_spread",
        "port_generic",
        "port_specific",
        "city_pri",
        "settle_pri",
        "road_pri",
        "dev_pri",
        "longest_road_drive",
        "army_drive",
    ];

    pub fn get(&self, i: usize) -> f32 {
        match i {
            0 => self.pip_weight,
            1 => self.diversity,
            2 => self.scarcity,
            3 => self.number_spread,
            4 => self.port_generic,
            5 => self.port_specific,
            6 => self.city_pri,
            7 => self.settle_pri,
            8 => self.road_pri,
            9 => self.dev_pri,
            10 => self.longest_road_drive,
            _ => self.army_drive,
        }
    }

    pub fn set(&mut self, i: usize, x: f32) {
        let x = x.max(0.0);
        match i {
            0 => self.pip_weight = x,
            1 => self.diversity = x,
            2 => self.scarcity = x,
            3 => self.number_spread = x,
            4 => self.port_generic = x,
            5 => self.port_specific = x,
            6 => self.city_pri = x,
            7 => self.settle_pri = x,
            8 => self.road_pri = x,
            9 => self.dev_pri = x,
            10 => self.longest_road_drive = x,
            _ => self.army_drive = x,
        }
    }
}

fn base(name: &str, res_weight: [f32; 5]) -> Params {
    Params {
        name: name.into(),
        res_weight,
        pip_weight: 1.0,
        diversity: 2.0,
        scarcity: 1.0,
        number_spread: 0.5,
        port_generic: 1.0,
        port_specific: 0.5,
        city_pri: 1.0,
        settle_pri: 1.0,
        road_pri: 0.6,
        dev_pri: 0.5,
        longest_road_drive: 0.3,
        army_drive: 0.3,
        bank_trading: true,
        generosity: default_generosity(),
        tactics: Tactics::standard(),
    }
}

pub fn balanced() -> Params {
    Params { diversity: 3.0, ..base("Balanced", [1.0, 1.0, 1.0, 1.0, 1.0]) }
}

pub fn ows_plus() -> Params {
    Params {
        diversity: 1.5,
        city_pri: 1.3,
        settle_pri: 0.9,
        road_pri: 0.4,
        dev_pri: 0.8,
        army_drive: 0.6,
        longest_road_drive: 0.1,
        generosity: 0.45,
        ..base("OwsPlus", [0.7, 0.7, 1.1, 1.4, 1.4])
    }
}

pub fn dev_card_rush() -> Params {
    Params {
        diversity: 1.0,
        city_pri: 0.8,
        settle_pri: 0.3,
        road_pri: 0.2,
        dev_pri: 1.8,
        army_drive: 1.0,
        longest_road_drive: 0.0,
        generosity: 0.5,
        ..base("DevCardRush", [0.2, 0.2, 1.3, 1.3, 1.3])
    }
}

pub fn city_engine() -> Params {
    Params {
        diversity: 1.0,
        city_pri: 1.6,
        settle_pri: 0.7,
        road_pri: 0.4,
        dev_pri: 0.4,
        longest_road_drive: 0.1,
        generosity: 0.4,
        ..base("CityEngine", [0.6, 0.6, 0.3, 1.6, 1.6])
    }
}

pub fn road_builder() -> Params {
    Params {
        diversity: 1.5,
        city_pri: 0.6,
        settle_pri: 1.4,
        road_pri: 1.0,
        dev_pri: 0.3,
        longest_road_drive: 1.0,
        army_drive: 0.0,
        generosity: 0.65,
        ..base("RoadBuilder", [1.5, 1.5, 0.8, 0.9, 0.3])
    }
}

pub fn port_master() -> Params {
    Params {
        diversity: 0.3,
        number_spread: 0.2,
        port_specific: 3.0,
        port_generic: 1.5,
        generosity: 0.7,
        ..base("PortMaster", [1.0, 1.0, 1.0, 1.0, 1.0])
    }
}

/// The 6 fixed strategies (BoardAdaptive selects among these).
pub fn fixed_strategies() -> Vec<Params> {
    vec![balanced(), ows_plus(), dev_card_rush(), city_engine(), road_builder(), port_master()]
}

pub fn by_name(name: &str) -> Option<Params> {
    fixed_strategies().into_iter().find(|p| p.name.eq_ignore_ascii_case(name))
}
