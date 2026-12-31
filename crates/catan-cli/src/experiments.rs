//! Strategy experiments E1 to E5 and the hypothesis report.

use crate::{resolve, Args, ALL_STRATEGIES};
use catan_bots::params::{self, Params, Tactics};
use catan_bots::tournament::{self, wilson, TableGame, TournamentResult};
use catan_bots::Bot;
use catan_core::board::RES_NAMES;
use catan_core::Config;
use serde_json::json;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

pub fn print_table(res: &TournamentResult) {
    let mut rows: Vec<_> = res.entrants.iter().collect();
    rows.sort_by(|a, b| b.win_rate.total_cmp(&a.win_rate));
    println!("{:<14} {:>8} {:>8} {:>17} {:>7} {:>7} {:>7} {:>7}", "entrant", "games", "win%", "95% CI", "elo", "avgVP", "LR|win", "LA|win");
    for s in rows {
        println!(
            "{:<14} {:>8} {:>7.1}% {:>7.1}%-{:>6.1}% {:>7.0} {:>7.2} {:>6.0}% {:>6.0}%",
            s.name,
            s.games,
            100.0 * s.win_rate,
            100.0 * s.ci_low,
            100.0 * s.ci_high,
            s.elo,
            s.vp_sum as f64 / s.games.max(1) as f64,
            100.0 * s.lr_in_wins as f64 / s.wins.max(1) as f64,
            100.0 * s.la_in_wins as f64 / s.wins.max(1) as f64,
        );
    }
    let total: u64 = res.seat_wins.iter().sum();
    let seat: Vec<String> = res.seat_wins.iter().map(|&w| format!("{:.1}%", 100.0 * w as f64 / total.max(1) as f64)).collect();
    println!("seat win share: {}", seat.join(" / "));
}

fn win_rate(field: &[Bot], cand: &Bot, boards: u64, seed: u64) -> (f64, u64, u64) {
    let (w, n) = tournament::vs_field(cand, field, boards, seed, &Config::default());
    (w as f64 / n as f64, w, n)
}

/// Coordinate ascent on the tunable weights. Resource preferences and tactics stay fixed.
pub fn tune(start: &Params, field: &[Bot], boards: u64, passes: usize, seed: u64, log: &mut String) -> (Params, f64, f64) {
    let mut best = start.clone();
    let (base_wr, _, n) = win_rate(field, &Bot::Heuristic(best.clone()), boards, seed);
    let mut best_wr = base_wr;
    let se = (0.25 * 0.75 / n as f64).sqrt();
    let _ = writeln!(log, "  {}: start {:.1}%", start.name, 100.0 * base_wr);
    for pass in 0..passes {
        let factors: [f32; 2] = if pass == 0 { [0.6, 1.5] } else { [0.8, 1.25] };
        for i in 0..Params::TUNABLE.len() {
            for &f in &factors {
                let mut c = best.clone();
                let x = c.get(i);
                let nx = if x == 0.0 { if f > 1.0 { 0.3 } else { continue } } else { x * f };
                c.set(i, nx);
                let (wr, _, _) = win_rate(field, &Bot::Heuristic(c.clone()), boards, seed);
                if wr > best_wr + 0.5 * se {
                    let _ = writeln!(log, "    {} {:.2} -> {:.2}: {:.1}% -> {:.1}%", Params::TUNABLE[i], x, nx, 100.0 * best_wr, 100.0 * wr);
                    best = c;
                    best_wr = wr;
                }
            }
        }
    }
    (best, base_wr, best_wr)
}

pub fn tune_cmd(args: &Args) {
    let name = args.str("strategy", "Balanced");
    let start = params::by_name(&name).expect("unknown strategy");
    let field: Vec<Bot> = params::fixed_strategies().into_iter().filter(|p| p.name != start.name).map(Bot::Heuristic).collect();
    let mut log = String::new();
    let (best, a, b) = tune(&start, &field, args.get("boards", 3000), args.get("passes", 2), args.get("seed", 11), &mut log);
    print!("{log}");
    println!("{}: {:.1}% -> {:.1}%", name, 100.0 * a, 100.0 * b);
    let out = args.str("out", "params/tuned");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(Path::new(&out).join(format!("{}.json", best.name)), serde_json::to_string_pretty(&best).unwrap()).unwrap();
}

#[derive(Default, Clone, Copy)]
struct Bucket {
    wins: u64,
    n: u64,
}

impl Bucket {
    fn add(&mut self, win: bool) {
        self.n += 1;
        self.wins += win as u64;
    }
    fn rate(&self) -> f64 {
        self.wins as f64 / self.n.max(1) as f64
    }
    fn fmt(&self) -> String {
        let (lo, hi) = wilson(self.wins, self.n);
        format!("{:.1}% ({:.1}-{:.1}%, n={})", 100.0 * self.rate(), 100.0 * lo, 100.0 * hi, self.n)
    }
}

struct Openings {
    og_heavy: Bucket,
    wb_heavy: Bucket,
    neither: Bucket,
    missing: [Bucket; 5],
    /// Mean starting pips per resource of winners minus losers.
    pip_gap: [f64; 5],
    lr_share_of_wins: f64,
    la_share_of_wins: f64,
}

fn openings(games: &[TableGame]) -> Openings {
    let mut o = Openings {
        og_heavy: Bucket::default(),
        wb_heavy: Bucket::default(),
        neither: Bucket::default(),
        missing: [Bucket::default(); 5],
        pip_gap: [0.0; 5],
        lr_share_of_wins: 0.0,
        la_share_of_wins: 0.0,
    };
    let mut win_sum = [0f64; 5];
    let mut lose_sum = [0f64; 5];
    let (mut nw, mut nl, mut lr, mut la) = (0f64, 0f64, 0f64, 0f64);
    for tg in games {
        let r = &tg.record;
        let Some(w) = r.winner else { continue };
        if r.longest_road == Some(w) {
            lr += 1.0;
        }
        if r.largest_army == Some(w) {
            la += 1.0;
        }
        for s in 0..4 {
            let p = r.start_pips[s];
            let won = w as usize == s;
            let total: u32 = p.iter().map(|&x| x as u32).sum();
            let og = (p[3] + p[4]) as u32;
            let wb = (p[0] + p[1]) as u32;
            if og * 2 >= total {
                o.og_heavy.add(won);
            }
            if wb * 2 >= total {
                o.wb_heavy.add(won);
            }
            if og * 2 < total && wb * 2 < total {
                o.neither.add(won);
            }
            for res in 0..5 {
                if p[res] == 0 {
                    o.missing[res].add(won);
                }
                if won {
                    win_sum[res] += p[res] as f64;
                } else {
                    lose_sum[res] += p[res] as f64;
                }
            }
            if won {
                nw += 1.0;
            } else {
                nl += 1.0;
            }
        }
    }
    for r in 0..5 {
        o.pip_gap[r] = win_sum[r] / nw.max(1.0) - lose_sum[r] / nl.max(1.0);
    }
    o.lr_share_of_wins = lr / nw.max(1.0);
    o.la_share_of_wins = la / nw.max(1.0);
    o
}

fn table_md(res: &TournamentResult) -> String {
    let mut rows: Vec<_> = res.entrants.iter().collect();
    rows.sort_by(|a, b| b.win_rate.total_cmp(&a.win_rate));
    let mut s = String::from("| Strategy | Win rate | 95% CI | Elo | Avg VP | Longest Road in wins | Largest Army in wins | Cities per win |\n|---|---|---|---|---|---|---|---|\n");
    for e in rows {
        let _ = writeln!(
            s,
            "| {} | {:.1}% | {:.1}-{:.1}% | {:.0} | {:.2} | {:.0}% | {:.0}% | {:.2} |",
            e.name,
            100.0 * e.win_rate,
            100.0 * e.ci_low,
            100.0 * e.ci_high,
            e.elo,
            e.vp_sum as f64 / e.games.max(1) as f64,
            100.0 * e.lr_in_wins as f64 / e.wins.max(1) as f64,
            100.0 * e.la_in_wins as f64 / e.wins.max(1) as f64,
            e.cities_in_wins as f64 / e.wins.max(1) as f64,
        );
    }
    s
}

fn order(res: &TournamentResult, names: &[&str]) -> Vec<(String, f64)> {
    let mut v: Vec<(String, f64)> = res.entrants.iter().filter(|e| names.contains(&e.name.as_str())).map(|e| (e.name.clone(), e.win_rate)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    v
}

fn verdict(ok: bool) -> &'static str {
    if ok {
        "SUPPORTED"
    } else {
        "NOT SUPPORTED"
    }
}

pub fn run_all(args: &Args) {
    let boards: u64 = args.get("boards", 50_000);
    let tune_boards: u64 = args.get("tune-boards", 3_000);
    let field_boards: u64 = args.get("field-boards", 10_000);
    let out = args.str("out", "reports");
    let tuned_dir = args.str("tuned-dir", "params/tuned");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::create_dir_all(&tuned_dir).unwrap();
    let config = Config::default();
    let t0 = Instant::now();
    let mut md = String::new();
    let mut log = String::new();

    // E1: hand-written strategies.
    println!("E1: hand-written tournament ({boards} boards x 4 rotations)");
    let hand: Vec<Bot> = ALL_STRATEGIES.iter().map(|n| resolve(n, None)).collect();
    let (e1, _) = tournament::run(&hand, boards, 101, &config);
    print_table(&e1);

    // E2: tune each fixed strategy against the other hand-written ones, then a fresh tournament.
    println!("E2: tuning ({tune_boards} boards per evaluation)");
    let mut tuned_params = Vec::new();
    let mut tune_rows = String::from("| Strategy | Hand-written | Tuned (tuning seeds) | Tuned (held-out seeds) | Changed weights |\n|---|---|---|---|---|\n");
    for start in params::fixed_strategies() {
        let field: Vec<Bot> = params::fixed_strategies().into_iter().filter(|p| p.name != start.name).map(Bot::Heuristic).collect();
        let (best, before, after) = tune(&start, &field, tune_boards, 2, 202, &mut log);
        let (held, _, _) = win_rate(&field, &Bot::Heuristic(best.clone()), field_boards, 909);
        let (held_before, _, _) = win_rate(&field, &Bot::Heuristic(start.clone()), field_boards, 909);
        let mut changes = Vec::new();
        for i in 0..Params::TUNABLE.len() {
            if (best.get(i) - start.get(i)).abs() > 1e-6 {
                changes.push(format!("{} {:.2}->{:.2}", Params::TUNABLE[i], start.get(i), best.get(i)));
            }
        }
        println!("  {}: {:.1}% -> {:.1}% (held-out {:.1}% -> {:.1}%)", start.name, 100.0 * before, 100.0 * after, 100.0 * held_before, 100.0 * held);
        let _ = writeln!(
            tune_rows,
            "| {} | {:.1}% | {:.1}% | {:.1}% -> {:.1}% | {} |",
            start.name,
            100.0 * before,
            100.0 * after,
            100.0 * held_before,
            100.0 * held,
            if changes.is_empty() { "none".into() } else { changes.join(", ") }
        );
        std::fs::write(Path::new(&tuned_dir).join(format!("{}.json", best.name)), serde_json::to_string_pretty(&best).unwrap()).unwrap();
        tuned_params.push((start, best));
    }
    let tuned: Vec<Bot> = ALL_STRATEGIES.iter().map(|n| resolve(n, Some(&tuned_dir))).collect();
    println!("E2: tuned tournament");
    let (e2, e2_games) = tournament::run(&tuned, boards, 303, &config);
    print_table(&e2);

    // E3: openings.
    let op = openings(&e2_games);

    // E4: tactic ablations on the best tuned fixed strategy.
    let fixed_names = &ALL_STRATEGIES[..6];
    let best_fixed = order(&e2, fixed_names)[0].0.clone();
    println!("E4: tactic ablations on {best_fixed}");
    let field: Vec<Bot> = fixed_names.iter().map(|n| resolve(n, Some(&tuned_dir))).collect();
    let mut base = crate::load_params(&tuned_dir, &best_fixed).unwrap();
    base.tactics = Tactics::none();
    let (base_wr, bw, bn) = win_rate(&field, &Bot::Heuristic(base.clone()), field_boards, 404);
    let mut e4_rows = format!("| Tactic module | Win rate | Change against no modules |\n|---|---|---|\n| (none) | {:.1}% | - |\n", 100.0 * base_wr);
    let mut e4_json = Vec::new();
    let mut helped = 0;
    let mut e4_variants: Vec<(String, Tactics)> = (0..Tactics::NAMES.len())
        .map(|i| {
            let mut t = Tactics::none();
            t.set(i, true);
            (Tactics::NAMES[i].to_string(), t)
        })
        .collect();
    e4_variants.push(("standard (robber_leader + avoid_discard)".into(), Tactics::standard()));
    let mut all = Tactics::none();
    for i in 0..Tactics::NAMES.len() {
        all.set(i, true);
    }
    e4_variants.push(("all modules".into(), all));
    for (name, tac) in &e4_variants {
        let mut c = base.clone();
        c.tactics = tac.clone();
        let (wr, w, n) = win_rate(&field, &Bot::Heuristic(c), field_boards, 404);
        let se = ((base_wr * (1.0 - base_wr) / bn as f64) + (wr * (1.0 - wr) / n as f64)).sqrt();
        let delta = wr - base_wr;
        let sig = if delta.abs() > 1.96 * se { "significant" } else { "not significant" };
        if Tactics::NAMES.contains(&name.as_str()) && delta > 1.96 * se {
            helped += 1;
        }
        println!("  {name}: {:.1}% ({:+.1} points, {sig})", 100.0 * wr, 100.0 * delta);
        let _ = writeln!(e4_rows, "| {} | {:.1}% | {:+.1} points ({}) |", name, 100.0 * wr, 100.0 * delta, sig);
        e4_json.push(json!({"tactic": name, "win_rate": wr, "wins": w, "games": n, "delta": delta, "se": se}));
    }
    let _ = (bw,);

    // E5: BoardAdaptive against the best tuned fixed strategy, on the same seeds and field.
    println!("E5: adaptive test");
    let adaptive = resolve("BoardAdaptive", Some(&tuned_dir));
    let best_bot = resolve(&best_fixed, Some(&tuned_dir));
    let (ad_wr, adw, adn) = win_rate(&field, &adaptive, field_boards, 505);
    let (bf_wr, bfw, bfn) = win_rate(&field, &best_bot, field_boards, 505);
    let (easy_wr, ew, en) = win_rate(&field, &Bot::Easy, field_boards, 505);
    let se5 = ((ad_wr * (1.0 - ad_wr) / adn as f64) + (bf_wr * (1.0 - bf_wr) / bfn as f64)).sqrt();
    let adaptive_wins = ad_wr - bf_wr > 1.96 * se5;
    let medium = if adaptive_wins { "BoardAdaptive".to_string() } else { best_fixed.clone() };
    println!("  BoardAdaptive {:.1}%, {best_fixed} {:.1}%, Easy {:.1}% -> Medium tier = {medium}", 100.0 * ad_wr, 100.0 * bf_wr, 100.0 * easy_wr);

    let tiers = json!({
        "medium": medium,
        "tuned_dir": tuned_dir,
        "anchors": ["Easy", "Balanced", "OwsPlus", "DevCardRush", "CityEngine", "RoadBuilder", "PortMaster", "BoardAdaptive"],
    });
    std::fs::write(Path::new(&tuned_dir).join("tiers.json"), serde_json::to_string_pretty(&tiers).unwrap()).unwrap();

    // Hypotheses.
    let o1 = order(&e1, fixed_names);
    let o2 = order(&e2, fixed_names);
    let fmt_order = |o: &[(String, f64)]| o.iter().map(|(n, w)| format!("{n} {:.1}%", 100.0 * w)).collect::<Vec<_>>().join(" > ");
    let pos = |o: &[(String, f64)], n: &str| o.iter().position(|x| x.0 == n).unwrap();
    let h1 = pos(&o2, "Balanced") < pos(&o2, "OwsPlus")
        && pos(&o2, "OwsPlus") < pos(&o2, "RoadBuilder")
        && pos(&o2, "RoadBuilder") < pos(&o2, "DevCardRush")
        && pos(&o2, "DevCardRush") < pos(&o2, "PortMaster");
    let h2 = op.og_heavy.rate() > op.wb_heavy.rate();
    let worst_missing = (0..5).min_by(|&a, &b| op.missing[a].rate().total_cmp(&op.missing[b].rate())).unwrap();
    let h3 = op.missing[2].rate() > 0.25 && worst_missing == 4;
    let top_gap = (0..5).max_by(|&a, &b| op.pip_gap[a].total_cmp(&op.pip_gap[b])).unwrap();
    let h4 = top_gap == 3;
    let pm = e2.entrants.iter().find(|e| e.name == "PortMaster").unwrap();
    let h5 = pm.ci_high < 0.25;
    let p_of = |n: &str| tuned_params.iter().find(|(s, _)| s.name == n).unwrap();
    let (ows0, ows1) = p_of("OwsPlus");
    let (dev0, dev1) = p_of("DevCardRush");
    let h6 = ows1.settle_pri >= ows0.settle_pri && ows1.dev_pri <= ows0.dev_pri && dev1.dev_pri <= dev0.dev_pri;
    let seat_total: u64 = e2.seat_wins.iter().sum();
    let seat_share: Vec<f64> = e2.seat_wins.iter().map(|&w| w as f64 / seat_total.max(1) as f64).collect();
    let (s1lo, _) = wilson(e2.seat_wins[0], seat_total);
    let (_, s4hi) = wilson(e2.seat_wins[3], seat_total);
    let h7 = s1lo > 0.25 && s4hi < 0.25;
    let h8 = (0.56..=0.61).contains(&op.lr_share_of_wins);
    let h9 = adaptive_wins;
    let h10 = helped == Tactics::NAMES.len();

    let _ = writeln!(md, "# Strategy experiments report\n");
    let _ = writeln!(md, "All games use 4 players, base Colonist rules with no player trading, duplicate boards (one board and dice seed in all 4 seat rotations), and seeded randomness. Win rates are out of 4 seats, so 25% is the break-even rate.\n");
    let _ = writeln!(md, "Run time: {:.0} s. Tournament size: {} boards x 4 rotations = {} games per tournament.\n", t0.elapsed().as_secs_f64(), boards, boards * 4);
    let _ = writeln!(md, "## E1: Hand-written strategies\n\nEach board seats 4 of the 7 strategies at random.\n\n{}", table_md(&e1));
    let _ = writeln!(md, "## E2: Tuning\n\nCoordinate ascent on the weights of each fixed strategy, against a field of the other 5 hand-written strategies ({} boards per evaluation). The held-out column uses new seeds ({} boards).\n\n{}", tune_boards, field_boards, tune_rows);
    let _ = writeln!(md, "### Tuned tournament\n\n{}", table_md(&e2));
    let _ = writeln!(md, "Seat win share: {}.\n", seat_share.iter().map(|x| format!("{:.1}%", 100.0 * x)).collect::<Vec<_>>().join(" / "));
    let _ = writeln!(md, "## E3: Openings (tuned tournament)\n\n| Starting mix | Win rate |\n|---|---|\n| Ore+wheat heavy (half or more of pips) | {} |\n| Wood+brick heavy (half or more of pips) | {} |\n| Neither | {} |", op.og_heavy.fmt(), op.wb_heavy.fmt(), op.neither.fmt());
    for r in 0..5 {
        let _ = writeln!(md, "| No {} | {} |", RES_NAMES[r], op.missing[r].fmt());
    }
    let _ = writeln!(md, "\nStarting pips of winners minus losers: {}.\n", (0..5).map(|r| format!("{} {:+.2}", RES_NAMES[r], op.pip_gap[r])).collect::<Vec<_>>().join(", "));
    let _ = writeln!(md, "The Longest Road holder won {:.1}% of the games with a winner. The Largest Army holder won {:.1}%.\n", 100.0 * op.lr_share_of_wins, 100.0 * op.la_share_of_wins);
    let _ = writeln!(md, "## E4: Tactic modules\n\nBase: tuned {} with no tactic modules. Each row switches on one module. Field: the 6 tuned fixed strategies. {} boards x 4 rotations per row.\n\n{}", best_fixed, field_boards, e4_rows);
    let _ = writeln!(md, "## E5: BoardAdaptive\n\nSame field and seeds for each candidate.\n\n| Candidate | Win rate |\n|---|---|\n| BoardAdaptive | {} |\n| {} (best tuned fixed) | {} |\n| Easy NPC | {} |\n\nMedium tier: **{}**.\n",
        Bucket { wins: adw, n: adn }.fmt(), best_fixed, Bucket { wins: bfw, n: bfn }.fmt(), Bucket { wins: ew, n: en }.fmt(), medium);
    let _ = writeln!(md, "## Hypotheses\n\n| Hypothesis | Result | Evidence |\n|---|---|---|");
    let _ = writeln!(md, "| H1: order Balanced > OWS > RoadBuilder > DevCardRush > PortMaster | {} | tuned: {}; hand-written: {} |", verdict(h1), fmt_order(&o2), fmt_order(&o1));
    let _ = writeln!(md, "| H2: ore+grain-heavy starts beat wood+brick-heavy starts | {} | {} against {} |", verdict(h2), op.og_heavy.fmt(), op.wb_heavy.fmt());
    let _ = writeln!(md, "| H3: no wool helps, no ore hurts most | {} | no wool {}, no ore {}, worst missing resource: {} |", verdict(h3), op.missing[2].fmt(), op.missing[4].fmt(), RES_NAMES[worst_missing]);
    let _ = writeln!(md, "| H4: wheat is the most important resource | {} | largest winner-loser pip gap: {} ({:+.2}); no wheat {} |", verdict(h4), RES_NAMES[top_gap], op.pip_gap[top_gap], op.missing[3].fmt());
    let _ = writeln!(md, "| H5: port specialization is a net loss | {} | PortMaster {:.1}% (CI {:.1}-{:.1}%) |", verdict(h5), 100.0 * pm.win_rate, 100.0 * pm.ci_low, 100.0 * pm.ci_high);
    let _ = writeln!(md, "| H6: tuning moves OWS and DevCardRush to more expansion and fewer dev cards | {} | OwsPlus settle {:.2}->{:.2}, dev {:.2}->{:.2}; DevCardRush dev {:.2}->{:.2} |", verdict(h6), ows0.settle_pri, ows1.settle_pri, ows0.dev_pri, ows1.dev_pri, dev0.dev_pri, dev1.dev_pri);
    let _ = writeln!(md, "| H7: seat 1 wins above 25%, seat 4 below 25% | {} | {} |", verdict(h7), seat_share.iter().map(|x| format!("{:.1}%", 100.0 * x)).collect::<Vec<_>>().join(" / "));
    let _ = writeln!(md, "| H8: Longest Road holder wins 56-61% of games | {} | {:.1}% |", verdict(h8), 100.0 * op.lr_share_of_wins);
    let _ = writeln!(md, "| H9: BoardAdaptive beats every fixed strategy | {} | {:.1}% against {:.1}% |", verdict(h9), 100.0 * ad_wr, 100.0 * bf_wr);
    let _ = writeln!(md, "| H10: each tactic module increases the win rate | {} | {} of {} modules gave a significant gain |", verdict(h10), helped, Tactics::NAMES.len());
    let _ = writeln!(md, "\n## Tuning log\n\n```\n{}```", log);

    std::fs::write(Path::new(&out).join("strategy_report.md"), &md).unwrap();
    let raw = json!({"e1": e1, "e2": e2, "e4": e4_json, "e5": {"adaptive": ad_wr, "best_fixed": best_fixed, "best_fixed_rate": bf_wr, "easy": easy_wr, "medium": medium}});
    std::fs::write(Path::new(&out).join("strategy_results.json"), serde_json::to_string_pretty(&raw).unwrap()).unwrap();
    println!("wrote {}/strategy_report.md in {:.0}s", out, t0.elapsed().as_secs_f64());
}
