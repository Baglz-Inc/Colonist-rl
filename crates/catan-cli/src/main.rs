mod experiments;
mod validate43k;

use catan_bots::params::{self, Params};
use catan_bots::tournament;
use catan_bots::Bot;
use catan_core::{Config, Game, Rng};
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

pub struct Args {
    pub cmd: String,
    pub kv: HashMap<String, String>,
}

impl Args {
    fn parse() -> Args {
        let mut it = std::env::args().skip(1);
        let cmd = it.next().unwrap_or_else(|| "help".into());
        let mut kv = HashMap::new();
        let rest: Vec<String> = it.collect();
        let mut i = 0;
        while i < rest.len() {
            let k = rest[i].trim_start_matches("--").to_string();
            let v = if i + 1 < rest.len() && !rest[i + 1].starts_with("--") {
                i += 1;
                rest[i].clone()
            } else {
                "true".into()
            };
            kv.insert(k, v);
            i += 1;
        }
        Args { cmd, kv }
    }

    pub fn get<T: std::str::FromStr>(&self, k: &str, default: T) -> T {
        self.kv.get(k).and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    pub fn str(&self, k: &str, default: &str) -> String {
        self.kv.get(k).cloned().unwrap_or_else(|| default.into())
    }
}

pub fn load_params(dir: &str, name: &str) -> Option<Params> {
    let p = Path::new(dir).join(format!("{name}.json"));
    let s = std::fs::read_to_string(p).ok()?;
    serde_json::from_str(&s).ok()
}

/// Resolve an entrant by name. Tuned parameters in `tuned_dir` replace the hand-written ones.
pub fn resolve(name: &str, tuned_dir: Option<&str>) -> Bot {
    let tuned = |n: &str| tuned_dir.and_then(|d| load_params(d, n));
    match name {
        "Random" => Bot::Random,
        "Easy" => Bot::Easy,
        "BoardAdaptive" => {
            let opts = params::fixed_strategies().into_iter().map(|p| tuned(&p.name).unwrap_or(p)).collect();
            Bot::Adaptive(opts)
        }
        n => Bot::Heuristic(tuned(n).or_else(|| params::by_name(n)).unwrap_or_else(|| panic!("unknown entrant {n}"))),
    }
}

pub const ALL_STRATEGIES: [&str; 7] = ["Balanced", "OwsPlus", "DevCardRush", "CityEngine", "RoadBuilder", "PortMaster", "BoardAdaptive"];

fn bench(args: &Args) {
    let games: u64 = args.get("games", 20_000);
    let config = Config::default();
    let t = Instant::now();
    let total: u64 = {
        use rayon::prelude::*;
        (0..games)
            .into_par_iter()
            .map(|seed| {
                let mut g = Game::new(seed, config.clone());
                let mut rng = Rng::new(seed);
                g.advance_forced();
                let mut steps = 0u64;
                while !g.is_over() {
                    let legal = g.legal_actions();
                    g.step(legal[rng.below(legal.len())]).unwrap();
                    steps += 1;
                }
                steps
            })
            .sum()
    };
    let dt = t.elapsed().as_secs_f64();
    println!("random play: {games} games in {dt:.2}s = {:.0} games/s ({:.0} decisions/s)", games as f64 / dt, total as f64 / dt);

    let bots: Vec<Bot> = ["Balanced", "OwsPlus", "RoadBuilder", "CityEngine"].iter().map(|n| resolve(n, None)).collect();
    let boards = args.get("boards", 2_000u64);
    let t = Instant::now();
    let (res, games_played) = tournament::run(&bots, boards, 1, &config);
    let dt = t.elapsed().as_secs_f64();
    let turns: f64 = games_played.iter().map(|g| g.record.turns as f64).sum::<f64>() / games_played.len() as f64;
    println!(
        "heuristic play: {} games in {dt:.2}s = {:.0} games/s, mean turns {turns:.1}, no winner {}",
        res.games,
        res.games as f64 / dt,
        res.no_winner
    );
}

fn run_tournament(args: &Args) {
    let tuned = args.kv.get("tuned").map(|s| s.as_str());
    let names: Vec<String> = match args.str("entrants", "all").as_str() {
        "all" => ALL_STRATEGIES.iter().map(|s| s.to_string()).collect(),
        list => list.split(',').map(|s| s.trim().to_string()).collect(),
    };
    let bots: Vec<Bot> = names.iter().map(|n| resolve(n, tuned)).collect();
    let boards = args.get("boards", 5_000u64);
    let seed = args.get("seed", 1u64);
    let t = Instant::now();
    let (res, _) = tournament::run(&bots, boards, seed, &Config::default());
    println!("{} games in {:.1}s (no winner: {})", res.games, t.elapsed().as_secs_f64(), res.no_winner);
    experiments::print_table(&res);
    if let Some(out) = args.kv.get("out") {
        std::fs::write(out, serde_json::to_string_pretty(&res).unwrap()).unwrap();
    }
}

fn main() {
    let args = Args::parse();
    match args.cmd.as_str() {
        "bench" => bench(&args),
        "tournament" => run_tournament(&args),
        "tune" => experiments::tune_cmd(&args),
        "experiments" => experiments::run_all(&args),
        "validate-43k" => validate43k::run(&args),
        _ => {
            println!("catan-sim <command> [--key value ...]");
            println!("  bench        [--games 20000] [--boards 2000]");
            println!("  tournament   [--entrants all|A,B,C] [--boards 5000] [--tuned params/tuned] [--out file.json]");
            println!("  tune         --strategy NAME [--boards 3000] [--passes 2] [--out params/tuned]");
            println!("  experiments  [--boards 50000] [--tune-boards 3000] [--out reports]");
            println!("  validate-43k [--dir data/games] [--out reports/43k_audit.json] [--export data/43k_replays.jsonl]");
        }
    }
}
