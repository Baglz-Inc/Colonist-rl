use catan_bots::insights::{analyze, expected_production, InsightConfig};
use catan_bots::Bot;
use catan_bots::params;
use catan_core::{Config, Game};

#[test]
fn rollouts_sum_to_one_and_production_nonneg() {
    let mut g = Game::new(42, Config::default());
    g.advance_forced();
    let bot = Bot::Heuristic(params::balanced());
    // Advance into the main game so production is non-zero for someone.
    let mut rng = catan_core::Rng::new(99);
    for _ in 0..80 {
        if g.is_over() {
            break;
        }
        let a = bot.act(&g, &mut rng);
        g.step(a).unwrap();
    }
    let report = analyze(&g, 0, &bot, &InsightConfig { samples: 16, seed: 7 });
    assert_eq!(report.samples, 16);
    let win_sum: f32 = report.win_rate.iter().sum::<f32>() + report.no_winner_rate;
    assert!((win_sum - 1.0).abs() < 1e-5, "win rates + no_winner must sum to 1, got {win_sum}");
    let prod = expected_production(&g);
    for seat in &prod {
        for &x in seat {
            assert!(x >= 0.0);
        }
    }
}

#[test]
fn describe_actions_are_readable() {
    use catan_core::action::{describe, A_CITY, A_ROBBER, A_SETTLE};
    assert!(!describe(A_SETTLE).contains('@'));
    assert!(!describe(A_CITY).contains('@'));
    assert!(!describe(A_ROBBER).contains('@'));
    assert!(describe(A_SETTLE).contains("settlement"));
}
