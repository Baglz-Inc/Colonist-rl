use catan_core::action::*;
use catan_core::board::*;
use catan_core::game::*;
use catan_core::obs;
use catan_core::topology::{topology, NUM_EDGES, NUM_VERTICES};
use catan_core::{Config, Game, Phase, Rng};

fn check_invariants(g: &Game) {
    check_invariants_for(g, &[0, 1, 2, 3]);
}

fn check_invariants_for(g: &Game, observers: &[usize]) {
    for r in 0..5 {
        let total: u32 = g.bank[r] as u32 + (0..4).map(|s| g.hands[s][r] as u32).sum::<u32>();
        assert_eq!(total, 19, "resource {r} not conserved");
    }
    for c in 0..5 {
        let deck = g.dev_deck.iter().filter(|&&x| x as usize == c).count() as u32;
        let held: u32 = (0..4).map(|s| g.dev_hand[s][c] as u32 + g.dev_played[s][c] as u32).sum();
        assert_eq!(deck + held, DEV_DECK[c] as u32, "dev card {c} not conserved");
    }
    for &o in observers {
        for t in 0..4 {
            if o == t {
                continue;
            }
            let known_sum: u32 = g.tracker.known[o][t].iter().map(|&x| x as u32).sum();
            assert_eq!(known_sum + g.tracker.unknown[o][t] as u32, g.hand_total(t) as u32, "tracker total o={o} t={t}");
            for r in 0..5 {
                let (lo, hi) = g.tracker.range(o, t, r);
                assert!(lo <= g.hands[t][r] && g.hands[t][r] <= hi, "tracker range o={o} t={t} r={r}");
            }
        }
    }
    for s in 0..4 {
        let settlements = (0..NUM_VERTICES).filter(|&v| g.buildings[v] == s as u8 + 1).count();
        let cities = (0..NUM_VERTICES).filter(|&v| g.buildings[v] == s as u8 + 5).count();
        let roads = (0..NUM_EDGES).filter(|&e| g.roads[e] == s as u8).count();
        assert_eq!(settlements + g.settlements_left[s] as usize, 5);
        assert_eq!(cities + g.cities_left[s] as usize, 4);
        assert_eq!(roads + g.roads_left[s] as usize, 15);
    }
    if let Some(h) = g.longest_road {
        let h = h as usize;
        assert!(g.road_len[h] >= 5);
        assert!((0..4).all(|s| g.road_len[s] <= g.road_len[h]));
    }
    if let Some(h) = g.largest_army {
        assert!(g.knights[h as usize] >= 3);
    }
    if let Some(w) = g.winner {
        assert!(g.vp(w as usize) >= 10);
    }
}

/// Random policy that prefers to build, so that random games finish.
fn biased_random(g: &Game, rng: &mut Rng) -> usize {
    let legal = g.legal_actions();
    let weight = |a: usize| -> f64 {
        match a {
            a if a < A_ROBBER => 20.0,
            A_BUY_DEV => 6.0,
            A_END_TURN => 2.0,
            a if (A_TRADE..A_BUY_DEV).contains(&a) => 0.5,
            A_DOMESTIC => 0.15,
            A_TRADE_ACCEPT => 0.4,
            A_TRADE_REJECT => 0.8,
            A_TRADE_CANCEL => 0.3,
            A_TRADE_SUBMIT => 0.5,
            a if is_domestic_action(a) => 0.25,
            _ => 1.0,
        }
    };
    let total: f64 = legal.iter().map(|&a| weight(a)).sum();
    let mut x = rng.unit() * total;
    for &a in &legal {
        x -= weight(a);
        if x <= 0.0 {
            return a;
        }
    }
    *legal.last().unwrap()
}

#[test]
fn fuzz_10000_games() {
    let mut finished = 0;
    let mut rng = Rng::new(12345);
    let mut mask = vec![false; NUM_ACTIONS];
    let mut bufs = (vec![0f32; obs::TILE_LEN], vec![0f32; obs::VERTEX_LEN], vec![0f32; obs::EDGE_LEN], vec![0f32; obs::GLOBAL_F], vec![0f32; obs::PRIV_F]);
    for seed in 0..10_000u64 {
        let mut g = Game::new(seed, Config { friendly_robber: seed % 2 == 1, ..Config::default() });
        g.advance_forced();
        let mut steps = 0;
        while !g.is_over() {
            if steps % 7 == 0 {
                check_invariants(&g);
                let legal = g.legal_actions();
                assert!(!legal.is_empty(), "no legal action in {:?}", g.phase);
                g.legal_mask(&mut mask);
                if !matches!(g.phase, Phase::TradeCompose | Phase::TradeRespond | Phase::TradeConfirm) {
                    assert!(mask.iter().any(|&m| m), "empty policy mask in {:?}", g.phase);
                }
                let me = g.acting_seat();
                obs::encode(&g, me, &mut bufs.0, &mut bufs.1, &mut bufs.2, &mut bufs.3, &mut bufs.4);
                assert!(bufs.3.iter().all(|x| x.is_finite()));
            }
            let a = biased_random(&g, &mut rng);
            g.step(a).unwrap();
            steps += 1;
        }
        check_invariants(&g);
        if g.winner.is_some() {
            finished += 1;
        }
    }
    assert!(finished > 9_500, "only {finished} of 10000 random games had a winner");
}

#[test]
fn deterministic_replay() {
    let mut rng = Rng::new(7);
    let mut g = Game::new(99, Config::default());
    g.record = true;
    g.advance_forced();
    while !g.is_over() {
        let a = biased_random(&g, &mut rng);
        g.step(a).unwrap();
    }
    let mut h = Game::new(99, Config::default());
    for s in g.history.iter().filter(|s| !s.auto) {
        h.advance_forced();
        h.step(s.action as usize).unwrap();
    }
    h.advance_forced();
    assert_eq!(g.winner, h.winner);
    assert_eq!(g.hands, h.hands);
    assert_eq!(g.buildings, h.buildings);
}

fn empty_game() -> Game {
    let mut g = Game::new(1, Config::default());
    g.phase = Phase::Main;
    g.turn = 5;
    g.rolled = true;
    g.setup_index = 8;
    g
}

#[test]
fn longest_road_is_broken_by_opponent_settlement() {
    let topo = topology();
    let mut g = empty_game();
    // Build a simple path of 6 edges for seat 0 by walking vertex to vertex.
    let mut path_vertices = vec![0usize];
    let mut used = Vec::new();
    while path_vertices.len() < 7 {
        let v = *path_vertices.last().unwrap();
        let next = topo.vertex_neighbors[v].iter().map(|&n| n as usize).find(|n| !path_vertices.contains(n)).unwrap();
        let e = topo.edge_between(v, next).unwrap();
        used.push(e);
        path_vertices.push(next);
    }
    g.buildings[path_vertices[0]] = 1;
    g.settlements_left[0] = 4;
    for &e in &used {
        g.hands[0] = [1, 1, 0, 0, 0];
        g.bank[WOOD] -= 1;
        g.bank[BRICK] -= 1;
        g.apply(A_ROAD + e, false).unwrap();
    }
    assert_eq!(g.road_len[0], 6);
    assert_eq!(g.longest_road, Some(0));
    // An opponent settlement in the middle of the path splits it into 3 + 3.
    g.buildings[path_vertices[3]] = 2;
    g.settlements_left[1] = 4;
    g.update_longest_road();
    assert_eq!(g.road_len[0], 3);
    assert_eq!(g.longest_road, None);
}

#[test]
fn bank_shortage_rule() {
    let topo = topology();
    let mut g = empty_game();
    g.rolled = false;
    g.phase = Phase::PreRoll;
    let t = (0..19).find(|&t| g.board.tile_res[t] != DESERT && g.board.tile_num[t] == 8).unwrap();
    let r = g.board.tile_res[t] as usize;
    let vs = topo.tile_vertices[t];
    g.buildings[vs[0] as usize] = 1; // seat 0 settlement
    g.buildings[vs[2] as usize] = 6; // seat 1 city
    g.robber = ((t + 1) % 19) as u8;
    if g.robber as usize == t {
        g.robber = ((t + 2) % 19) as u8;
    }
    // Leave 2 cards of `r` in the bank: 3 owed to 2 claimants means nobody receives.
    g.hands[2][r] = 17;
    g.bank[r] = 2;
    g.tracker.unknown[0][2] = 17;
    g.tracker.unknown[1][2] = 17;
    g.tracker.unknown[3][2] = 17;
    g.forced_dice.push((4, 4));
    g.step(A_ROLL).unwrap();
    assert_eq!(g.hands[0][r], 0);
    assert_eq!(g.hands[1][r], 0);
    assert_eq!(g.bank[r], 2);
}

#[test]
fn harbor_rates_and_trade() {
    let mut g = empty_game();
    let (e, kind) = g.board.ports.iter().copied().find(|&(_, k)| k != PORT_GENERIC).unwrap();
    let v = topology().edge_vertices[e as usize][0] as usize;
    g.buildings[v] = 1;
    g.recompute_derived();
    let res = kind as usize;
    assert_eq!(g.trade_rate(0, res), 2);
    assert_eq!(g.trade_rate(0, (res + 1) % 5), 4);
    g.hands[0][res] = 2;
    g.bank[res] -= 2;
    g.tracker.known[1][0][res] = 2;
    g.tracker.known[2][0][res] = 2;
    g.tracker.known[3][0][res] = 2;
    let get = (res + 1) % 5;
    g.step(trade_index(res, get)).unwrap();
    assert_eq!(g.hands[0][res], 0);
    assert_eq!(g.hands[0][get], 1);
}

#[test]
fn seven_forces_discard_of_half() {
    let mut g = empty_game();
    g.rolled = false;
    g.phase = Phase::PreRoll;
    g.hands[1] = [3, 3, 3, 0, 0];
    g.bank[WOOD] -= 3;
    g.bank[BRICK] -= 3;
    g.bank[SHEEP] -= 3;
    for o in [0, 2, 3] {
        g.tracker.known[o][1] = [3, 3, 3, 0, 0];
    }
    g.forced_dice.push((3, 4));
    g.step(A_ROLL).unwrap();
    assert_eq!(g.phase, Phase::Discard);
    assert_eq!(g.acting_seat(), 1);
    for _ in 0..4 {
        let a = g.legal_actions()[0];
        g.step(a).unwrap();
    }
    assert_eq!(g.hand_total(1), 5);
    assert_eq!(g.phase, Phase::MoveRobber);
}

#[test]
fn global_obs_includes_trade_features() {
    let mut g = Game::new(7, Config { player_trade: true, ..Config::default() });
    g.advance_forced();
    let mut glob = vec![0f32; obs::GLOBAL_F];
    obs::encode_global(&g, 0, &mut glob);
    assert_eq!(glob.len(), obs::GLOBAL_BASE_F + obs::TRADE_F);
    // No open trade → trade block is zeros after the 4 phase flags.
    assert!(glob[obs::GLOBAL_BASE_F] == 0.0);
}

#[test]
fn determinize_keeps_public_state() {
    let mut rng = Rng::new(3);
    let mut g = Game::new(5, Config::default());
    g.advance_forced();
    for _ in 0..300 {
        if g.is_over() {
            break;
        }
        let a = biased_random(&g, &mut rng);
        g.step(a).unwrap();
    }
    for _ in 0..20 {
        let mut d = g.clone();
        d.determinize(0, &mut rng);
        check_invariants_for(&d, &[0]);
        assert_eq!(d.hands[0], g.hands[0]);
        for s in 0..4 {
            assert_eq!(d.hand_total(s), g.hand_total(s));
        }
        assert_eq!(d.dev_deck.len(), g.dev_deck.len());
    }
}

#[test]
fn domestic_trade_accept_and_confirm() {
    let mut g = empty_game();
    g.hands[0] = [2, 0, 0, 0, 0];
    g.hands[1] = [0, 2, 0, 0, 0];
    // Seats 2 and 3 hold an unrelated card so Reject is not the only legal reply
    // (advance_forced would otherwise auto-reject empty hands).
    g.hands[2][SHEEP] = 1;
    g.hands[3][SHEEP] = 1;
    g.bank[WOOD] -= 2;
    g.bank[BRICK] -= 2;
    g.bank[SHEEP] -= 2;
    for o in 1..4 {
        g.tracker.known[o][0][WOOD] = 2;
    }
    for o in [0, 2, 3] {
        g.tracker.known[o][1][BRICK] = 2;
    }
    for o in [0, 1, 3] {
        g.tracker.known[o][2][SHEEP] = 1;
    }
    for o in [0, 1, 2] {
        g.tracker.known[o][3][SHEEP] = 1;
    }
    assert!(g.legal_actions().contains(&A_DOMESTIC));
    g.step(A_DOMESTIC).unwrap();
    assert_eq!(g.phase, Phase::TradeCompose);
    g.step(A_TRADE_GIVE_INC + WOOD).unwrap();
    g.step(A_TRADE_WANT_INC + BRICK).unwrap();
    g.step(A_TRADE_SUBMIT).unwrap();
    assert_eq!(g.phase, Phase::TradeRespond);
    assert_eq!(g.acting_seat(), 1);
    g.step(A_TRADE_ACCEPT).unwrap();
    assert_eq!(g.acting_seat(), 2);
    g.step(A_TRADE_REJECT).unwrap();
    assert_eq!(g.acting_seat(), 3);
    g.step(A_TRADE_REJECT).unwrap();
    assert_eq!(g.phase, Phase::TradeConfirm);
    assert_eq!(g.acting_seat(), 0);
    let conf = A_TRADE_CONFIRM; // relative +1 = seat 1
    g.step(conf).unwrap();
    assert_eq!(g.phase, Phase::Main);
    assert_eq!(g.hands[0], [1, 1, 0, 0, 0]);
    assert_eq!(g.hands[1], [1, 1, 0, 0, 0]);
    check_invariants(&g);
}

#[test]
fn domestic_trade_rejects_giveaway_and_caps_offers() {
    let mut g = empty_game();
    g.hands[0] = [4, 0, 0, 0, 0];
    g.bank[WOOD] -= 4;
    for o in 1..4 {
        g.tracker.known[o][0][WOOD] = 4;
    }
    g.step(A_DOMESTIC).unwrap();
    g.step(A_TRADE_GIVE_INC + WOOD).unwrap();
    assert!(!g.legal_actions().contains(&A_TRADE_SUBMIT), "one-sided offer must not submit");
    g.step(A_TRADE_CANCEL).unwrap();
    assert_eq!(g.phase, Phase::Main);
    for _ in 0..MAX_DOMESTIC_OFFERS {
        g.step(A_DOMESTIC).unwrap();
        g.step(A_TRADE_GIVE_INC + WOOD).unwrap();
        g.step(A_TRADE_WANT_INC + BRICK).unwrap();
        g.step(A_TRADE_SUBMIT).unwrap();
        // Empty-handed opponents have only Reject; advance_forced applies it.
        assert_eq!(g.phase, Phase::Main);
    }
    assert!(!g.legal_actions().contains(&A_DOMESTIC));
}

#[test]
fn domestic_counter_offer_exchange() {
    let mut g = empty_game();
    g.hands[0] = [0, 0, 2, 0, 0];
    g.hands[1] = [2, 0, 0, 0, 0];
    g.bank[SHEEP] -= 2;
    g.bank[WOOD] -= 2;
    for o in 1..4 {
        g.tracker.known[o][0][SHEEP] = 2;
    }
    for o in [0, 2, 3] {
        g.tracker.known[o][1][WOOD] = 2;
    }
    g.step(A_DOMESTIC).unwrap();
    g.step(A_TRADE_GIVE_INC + SHEEP).unwrap();
    g.step(A_TRADE_WANT_INC + BRICK).unwrap();
    g.step(A_TRADE_SUBMIT).unwrap();
    // seat 1 cannot accept (no brick) — counter wood for sheep
    assert!(!g.legal_actions().contains(&A_TRADE_ACCEPT));
    g.step(A_DOMESTIC).unwrap();
    assert_eq!(g.phase, Phase::TradeCompose);
    g.step(A_TRADE_GIVE_INC + WOOD).unwrap();
    g.step(A_TRADE_WANT_INC + SHEEP).unwrap();
    g.step(A_TRADE_SUBMIT).unwrap();
    // seats 2 and 3 auto-reject (empty hand)
    assert_eq!(g.phase, Phase::TradeConfirm);
    let conf = A_TRADE_CONFIRM; // relative +1 = seat 1
    g.step(conf).unwrap();
    assert_eq!(g.hands[0][WOOD], 1);
    assert_eq!(g.hands[0][SHEEP], 1);
    assert_eq!(g.hands[1][WOOD], 1);
    assert_eq!(g.hands[1][SHEEP], 1);
    check_invariants(&g);
}

#[test]
fn symmetry_permutes_observation() {
    let g = Game::new(11, Config::default());
    let topo = topology();
    let mut t0 = vec![0f32; obs::TILE_LEN];
    obs::encode_tiles(&g, &mut t0);
    let s = &topo.symmetries[1];
    let mut res = [0u8; 19];
    let mut num = [0u8; 19];
    for t in 0..19 {
        res[s.tile[t] as usize] = g.board.tile_res[t];
        num[s.tile[t] as usize] = g.board.tile_num[t];
    }
    let ports = g.board.ports.iter().map(|&(e, k)| (s.edge[e as usize], k)).collect();
    let mut g2 = Game::with_board(Board::from_parts(res, num, ports), 11, Config::default());
    g2.robber = s.tile[g.robber as usize];
    let mut t1 = vec![0f32; obs::TILE_LEN];
    obs::encode_tiles(&g2, &mut t1);
    for t in 0..19 {
        let nt = s.tile[t] as usize;
        assert_eq!(&t0[t * obs::TILE_F..(t + 1) * obs::TILE_F], &t1[nt * obs::TILE_F..(nt + 1) * obs::TILE_F]);
    }
    for v in 0..NUM_VERTICES {
        assert_eq!(g.board.vertex_port[v], g2.board.vertex_port[s.vertex[v] as usize]);
    }
}
