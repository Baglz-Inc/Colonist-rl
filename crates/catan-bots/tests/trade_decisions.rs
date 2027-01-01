use catan_bots::{params, Bot, Params};
use catan_core::action::*;
use catan_core::{topology, Config, Game, Phase, Rng, TradeReply};

const SEATS: usize = 4;

/// Main phase of seat 0. Each seat has one settlement, and each seat has a road of two edges that
/// ends at a legal settlement spot. Every hand is set and every observer knows all the cards.
fn table(hands: [[u8; 5]; SEATS]) -> Game {
    let topo = topology();
    let mut g = Game::new(1, Config::default());
    g.phase = Phase::Main;
    g.turn = 5;
    g.rolled = true;
    g.setup_index = 8;
    // Vertices that a settlement or a planned settlement already uses.
    let mut used: Vec<usize> = Vec::new();
    let mut seat = 0;
    for v in 0..topo.vertex_neighbors.len() {
        if seat == SEATS {
            break;
        }
        let near = |x: usize, used: &[usize]| used.contains(&x) || topo.vertex_neighbors[x].iter().any(|&n| used.contains(&(n as usize)));
        if near(v, &used) {
            continue;
        }
        let path = topo.vertex_neighbors[v].iter().map(|&m| m as usize).find_map(|m| {
            topo.vertex_neighbors[m].iter().map(|&t| t as usize).find(|&t| t != v && !near(t, &used)).map(|t| (m, t))
        });
        if let Some((mid, target)) = path {
            g.buildings[v] = seat as u8 + 1;
            g.settlements_left[seat] -= 1;
            for e in [topo.edge_between(v, mid).unwrap(), topo.edge_between(mid, target).unwrap()] {
                g.roads[e] = seat as u8;
                g.roads_left[seat] -= 1;
            }
            used.extend([v, target]);
            seat += 1;
        }
    }
    assert_eq!(seat, SEATS, "each seat needs a place on the board");
    g.recompute_derived();
    for (s, hand) in hands.iter().enumerate() {
        for r in 0..5 {
            g.hands[s][r] = hand[r];
            g.bank[r] -= hand[r];
            for o in (0..SEATS).filter(|&o| o != s) {
                g.tracker.known[o][s][r] = hand[r];
            }
        }
    }
    g
}

/// Give a seat `vp` public VP without a change to its builds.
fn set_public_vp(g: &mut Game, seat: usize, vp: u8) {
    g.building_vp[seat] = vp;
    assert_eq!(g.public_vp(seat), vp);
}

fn add(side: [u8; 5], first: usize) -> Vec<usize> {
    (0..5).flat_map(|r| std::iter::repeat(first + r).take(side[r] as usize)).collect()
}

/// Seat 0 offers `give` for `want`. Seat 1 is the first seat that replies.
fn offer(g: &mut Game, give: [u8; 5], want: [u8; 5]) {
    g.step(A_DOMESTIC).unwrap();
    for a in add(give, A_TRADE_GIVE_INC).into_iter().chain(add(want, A_TRADE_WANT_INC)) {
        g.step(a).unwrap();
    }
    g.step(A_TRADE_SUBMIT).unwrap();
    assert_eq!(g.phase, Phase::TradeRespond);
    assert_eq!(g.acting_seat(), 1);
}

fn act(g: &Game, p: Params) -> usize {
    Bot::Heuristic(p).act(g, &mut Rng::new(1))
}

/// A strategy that wants the settlement first, so the target of each test is known.
fn settler(generosity: f32) -> Params {
    Params { settle_pri: 5.0, generosity, ..params::balanced() }
}

const ONE_BRICK: [u8; 5] = [0, 1, 0, 0, 0];
const ONE_ORE: [u8; 5] = [0, 0, 0, 0, 1];

#[test]
fn balanced_accepts_swap_that_completes_settlement() {
    // Seat 1 has all the settlement cards but brick, and it has spare ore.
    let mut g = table([[0, 2, 0, 0, 0], [1, 0, 1, 1, 2], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
    offer(&mut g, ONE_BRICK, ONE_ORE);
    assert_eq!(act(&g, params::balanced()), A_TRADE_ACCEPT);
}

#[test]
fn balanced_refuses_to_break_its_own_build() {
    // Seat 1 would pay its only brick for a fourth ore.
    let mut g = table([[0, 0, 0, 0, 3], [1, 1, 1, 0, 3], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
    offer(&mut g, ONE_ORE, ONE_BRICK);
    assert_ne!(act(&g, settler(0.55)), A_TRADE_ACCEPT);
}

#[test]
fn balanced_refuses_leader_near_win() {
    for vp in [8, 9] {
        let mut g = table([[0, 2, 0, 0, 0], [1, 0, 1, 1, 2], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
        set_public_vp(&mut g, 0, vp);
        offer(&mut g, ONE_BRICK, ONE_ORE);
        assert_eq!(act(&g, params::balanced()), A_TRADE_REJECT, "proposer with {vp} VP");
    }
}

#[test]
fn generosity_lowers_the_accept_bar() {
    // Seat 1 can pay for its next two builds. A spare ore for a spare sheep has almost no value.
    let accepts = |generosity: f32| {
        let mut g = table([[0, 0, 3, 0, 0], [1, 1, 1, 3, 5], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
        offer(&mut g, [0, 0, 1, 0, 0], ONE_ORE);
        act(&g, settler(generosity)) == A_TRADE_ACCEPT
    };
    assert!(!accepts(0.0), "a mean bot refuses a weak deal");
    assert!(accepts(1.0), "a generous bot accepts a weak deal");
}

#[test]
fn bot_counters_a_close_offer() {
    // Seat 0 offers sheep, but seat 1 needs brick, and seat 0 is known to hold brick.
    let mut g = table([[0, 2, 3, 0, 0], [1, 0, 1, 1, 2], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
    offer(&mut g, [0, 0, 1, 0, 0], ONE_ORE);
    assert_eq!(act(&g, settler(0.55)), A_DOMESTIC);
    while g.acting_seat() == 1 {
        let a = act(&g, settler(0.55));
        assert_ne!(a, A_TRADE_CANCEL, "a cancelled counter closes the trade of the proposer");
        g.step(a).unwrap();
    }
    let d = g.domestic.as_ref().unwrap();
    assert_eq!(d.replies[1], TradeReply::Counter { give: ONE_ORE, want: ONE_BRICK });
}

#[test]
fn proposer_offers_surplus_for_the_missing_card_and_completes() {
    // Seat 0 needs brick for a settlement and has spare ore. Seat 1 has the opposite problem.
    let hands = [[1, 0, 1, 1, 2], [1, 2, 1, 1, 0], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]];
    let (g0, p) = (table(hands), settler(0.55));
    let bot = Bot::Heuristic(p);
    let seed = (0..64)
        .find(|&s| bot.act(&g0, &mut Rng::new(s)) == A_DOMESTIC)
        .expect("the bot must open this trade for some seeds");
    let mut g = g0.clone();
    let mut rng = Rng::new(seed);
    while g.phase != Phase::TradeRespond {
        let a = bot.act(&g, &mut rng);
        g.step(a).unwrap();
    }
    let d = g.domestic.as_ref().unwrap();
    assert_eq!((d.offer_give, d.offer_want), (ONE_ORE, ONE_BRICK));
    // All the seats reply, and then seat 0 confirms with seat 1.
    g.step(A_TRADE_ACCEPT).unwrap();
    while g.phase == Phase::TradeRespond {
        g.step(A_TRADE_REJECT).unwrap();
    }
    assert_eq!(bot.act(&g, &mut rng), A_TRADE_CONFIRM);
    g.step(A_TRADE_CONFIRM).unwrap();
    assert_eq!(g.hands[0], [1, 1, 1, 1, 1]);
    assert!((A_SETTLE..A_CITY).contains(&bot.act(&g, &mut rng)), "the bot builds the settlement");
}

#[test]
fn proposer_does_not_offer_cards_that_the_build_needs() {
    // Seat 0 needs brick but has no surplus.
    let g = table([[1, 0, 1, 1, 0], [0, 3, 0, 0, 0], [0, 3, 0, 0, 0], [0, 3, 0, 0, 0]]);
    let bot = Bot::Heuristic(settler(0.55));
    assert!((0..64).all(|s| bot.act(&g, &mut Rng::new(s)) != A_DOMESTIC));
}

#[test]
fn proposer_confirms_with_the_follower_not_the_leader() {
    let mut g = table([[1, 0, 1, 1, 2], [0, 2, 0, 0, 0], [0, 2, 0, 0, 0], [0, 0, 2, 0, 0]]);
    set_public_vp(&mut g, 1, 9);
    offer(&mut g, ONE_ORE, ONE_BRICK);
    for a in [A_TRADE_ACCEPT, A_TRADE_ACCEPT, A_TRADE_REJECT] {
        g.step(a).unwrap();
    }
    assert_eq!(act(&g, settler(0.55)), A_TRADE_CONFIRM + 1);
}

#[test]
fn proposer_cancels_when_only_the_leader_accepts_unless_it_wins_now() {
    let confirm = |my_vp: u8| {
        let mut g = table([[1, 0, 1, 1, 2], [0, 2, 0, 0, 0], [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
        set_public_vp(&mut g, 0, my_vp);
        set_public_vp(&mut g, 1, 9);
        offer(&mut g, ONE_ORE, ONE_BRICK);
        for a in [A_TRADE_ACCEPT, A_TRADE_REJECT, A_TRADE_REJECT] {
            g.step(a).unwrap();
        }
        act(&g, settler(0.55))
    };
    assert_eq!(confirm(4), A_TRADE_CANCEL);
    assert_eq!(confirm(9), A_TRADE_CONFIRM);
}

#[test]
fn easy_prefers_offers_that_fill_a_gap() {
    let accept_rate = |hand: [u8; 5], give: [u8; 5], want: [u8; 5]| {
        let mut g = table([[2, 2, 2, 2, 2], hand, [0, 0, 2, 0, 0], [0, 0, 2, 0, 0]]);
        offer(&mut g, give, want);
        (0..400).filter(|&s| Bot::Easy.act(&g, &mut Rng::new(s)) == A_TRADE_ACCEPT).count() as f64 / 400.0
    };
    let good = accept_rate([1, 0, 1, 1, 3], ONE_BRICK, ONE_ORE);
    let bad = accept_rate([1, 3, 1, 1, 1], ONE_BRICK, ONE_ORE);
    assert!(good > 0.5 && good < 0.9, "good offer: {good}");
    assert!(bad < 0.2, "bad offer: {bad}");
}

#[test]
fn old_parameter_files_load_with_default_generosity() {
    let mut json = serde_json::to_value(params::port_master()).unwrap();
    json.as_object_mut().unwrap().remove("generosity");
    let p: Params = serde_json::from_value(json).unwrap();
    assert_eq!(p.generosity, 0.55);
}

#[test]
fn tuned_files_keep_the_trade_personality() {
    for p in params::fixed_strategies() {
        let path = format!("{}/../../params/tuned/{}.json", env!("CARGO_MANIFEST_DIR"), p.name);
        let tuned: Params = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        assert_eq!(tuned.generosity, p.generosity, "{}", p.name);
    }
}
