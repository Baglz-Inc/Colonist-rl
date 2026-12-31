use crate::Args;
use std::process::Command;

/// The Colonist JSON schema is only partly documented, so parsing and coordinate calibration are in
/// Python (`colonist_rl.data.dataset_43k`). Every action still goes through this engine's
/// legality checks through the PyO3 bindings.
pub fn run(args: &Args) {
    let games = args.str("games", "data/games");
    let out = args.str("out", "data/43k_samples.npz");
    let report = args.str("report", "reports/dataset_43k_report.md");
    let rate = args.str("sample-rate", "0.05");
    let python = if std::path::Path::new(".venv/bin/python").exists() { ".venv/bin/python" } else { "python3" };
    let status = Command::new(python)
        .args(["-m", "colonist_rl.data.dataset_43k", "--games", &games, "--out", &out, "--report", &report, "--sample-rate", &rate])
        .status();
    match status {
        Ok(s) if s.success() => println!("validation report: {report}"),
        Ok(s) => eprintln!("validator failed with {s}"),
        Err(e) => eprintln!("cannot start {python}: {e}"),
    }
}
