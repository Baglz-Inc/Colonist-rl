use catan_bots::params;
use catan_bots::tournament::{self, TableGame, TournamentResult, TradeSummary};
use catan_bots::Bot;
use catan_core::Config;

fn mean_turns(games: &[TableGame]) -> f64 {
    games.iter().map(|g| g.record.turns as f64).sum::<f64>() / games.len() as f64
}

fn report(label: &str, r: &TournamentResult, games: &[TableGame]) -> TradeSummary {
    let t = tournament::trade_summary(games);
    println!("{label}: games={} no_winner={} mean_turns={:.1}", r.games, r.no_winner, mean_turns(games));
    println!(
        "  trades per game: opens={:.2} accepts={:.2} rejects={:.2} counters={:.2} confirms={:.2} (games with a trade: {:.0}%)",
        t.opens_per_game,
        t.accepts_per_game,
        t.rejects_per_game,
        t.counters_per_game,
        t.confirms_per_game,
        100.0 * t.games_with_trade
    );
    for e in &r.entrants {
        println!("  {:<12} win rate {:.3} [{:.3}, {:.3}]", e.name, e.win_rate, e.ci_low, e.ci_high);
    }
    t
}

/// Bots must complete a human-like number of player trades. The trades must not stall the games
/// or let one strategy win too often.
#[test]
fn trade_on_vs_off_sanity() {
    let bots: Vec<Bot> = ["Balanced", "OwsPlus", "CityEngine", "RoadBuilder"]
        .iter()
        .map(|n| Bot::Heuristic(params::by_name(n).unwrap()))
        .collect();
    let boards = 100u64;
    let off = Config { player_trade: false, ..Config::default() };
    let on = Config { player_trade: true, ..Config::default() };
    let (r_off, games_off) = tournament::run(&bots, boards, 42, &off);
    let (r_on, games_on) = tournament::run(&bots, boards, 42, &on);
    assert_eq!(games_off.len(), games_on.len());
    let t_off = report("trade OFF", &r_off, &games_off);
    let t_on = report("trade ON", &r_on, &games_on);

    assert_eq!(t_off.opens_per_game, 0.0, "no trades when player trade is off");
    assert!(
        (0.5..=12.0).contains(&t_on.confirms_per_game),
        "completed trades per game out of band: {:.2}",
        t_on.confirms_per_game
    );
    assert!(t_on.opens_per_game <= 30.0, "too many offers per game: {:.2}", t_on.opens_per_game);
    assert!(r_off.no_winner < r_off.games / 10);
    assert!(r_on.no_winner < r_on.games / 10);
    for e in r_off.entrants.iter().chain(r_on.entrants.iter()) {
        assert!(e.win_rate > 0.05 && e.win_rate < 0.55, "{} win rate {}", e.name, e.win_rate);
    }
    let (turns_off, turns_on) = (mean_turns(&games_off), mean_turns(&games_on));
    assert!(turns_on < turns_off * 1.15 + 5.0, "trade ON games too long: {turns_on} vs {turns_off}");
}

/// The same check for a mixed field: all strategies, the adaptive bot, and the Easy bot.
#[test]
fn mixed_field_trades_in_band() {
    let mut bots: Vec<Bot> = params::fixed_strategies().into_iter().map(Bot::Heuristic).collect();
    bots.push(Bot::adaptive_default());
    bots.push(Bot::Easy);
    let (r, games) = tournament::run(&bots, 100, 7, &Config::default());
    let t = report("mixed field", &r, &games);
    assert!((0.5..=12.0).contains(&t.confirms_per_game), "completed trades per game out of band: {:.2}", t.confirms_per_game);
    assert!(r.no_winner < r.games / 10);
    let easy = r.entrants.iter().find(|e| e.name == "Easy").unwrap();
    assert!(easy.win_rate < 0.25, "Easy must stay below an equal share: {}", easy.win_rate);
}
