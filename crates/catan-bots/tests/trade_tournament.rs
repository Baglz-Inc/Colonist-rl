use catan_bots::params;
use catan_bots::tournament;
use catan_bots::Bot;
use catan_core::Config;

#[test]
fn trade_on_vs_off_sanity() {
    let bots: Vec<Bot> = ["Balanced", "OwsPlus", "CityEngine", "RoadBuilder"]
        .iter()
        .map(|n| Bot::Heuristic(params::by_name(n).unwrap()))
        .collect();
    let boards = 60u64;
    let off = Config { player_trade: false, ..Config::default() };
    let on = Config { player_trade: true, ..Config::default() };
    let (r_off, games_off) = tournament::run(&bots, boards, 42, &off);
    let (r_on, games_on) = tournament::run(&bots, boards, 42, &on);
    assert_eq!(games_off.len(), games_on.len());
    let mean_turns = |games: &[tournament::TableGame]| {
        games.iter().map(|g| g.record.turns as f64).sum::<f64>() / games.len() as f64
    };
    let turns_off = mean_turns(&games_off);
    let turns_on = mean_turns(&games_on);
    println!(
        "trade OFF: no_winner={} mean_turns={turns_off:.1} wins={:?}",
        r_off.no_winner,
        r_off.entrants.iter().map(|e| (e.name.as_str(), e.wins as f64 / e.games.max(1) as f64)).collect::<Vec<_>>()
    );
    println!(
        "trade ON:  no_winner={} mean_turns={turns_on:.1} wins={:?}",
        r_on.no_winner,
        r_on.entrants.iter().map(|e| (e.name.as_str(), e.wins as f64 / e.games.max(1) as f64)).collect::<Vec<_>>()
    );
    assert!(r_off.no_winner < games_off.len() as u64 / 10);
    assert!(r_on.no_winner < games_on.len() as u64 / 10);
    for e in r_off.entrants.iter().chain(r_on.entrants.iter()) {
        let wr = e.wins as f64 / e.games.max(1) as f64;
        assert!(wr > 0.05 && wr < 0.55, "{} win rate {wr}", e.name);
    }
    // Domestic trades should not stall games or explode length.
    assert!(turns_on < turns_off * 1.35 + 15.0, "trade ON games too long: {turns_on} vs {turns_off}");
}
