use oblivion::bench::run_bench;
use oblivion::board::{Board, STANDARD_STARTPOS_FEN};
use oblivion::datagen::run_datagen;
use oblivion::match_runner::run_match;
use oblivion::movegen::perft_divide;
use oblivion::trainer::{run_testnet, run_train};
use oblivion::uci::run_uci;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("bench") => {
            let depth: u8 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(9);
            run_bench(depth);
        }
        Some("match") => {
            run_match(&args[2..]);
        }
        Some("datagen") => {
            run_datagen(&args[2..]);
        }
        Some("train") => {
            run_train(&args[2..]);
        }
        Some("testnet") => run_testnet(&args[2..]),
        Some("perft") => {
            let depth: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
            let fen = args
                .get(3)
                .map(|s| s.as_str())
                .unwrap_or(STANDARD_STARTPOS_FEN);
            let mut board = Board::from_fen(fen).expect("valid FEN");
            let t0 = std::time::Instant::now();
            let total = perft_divide(&mut board, depth);
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "Total: {total} ({dt:.3}s, {:.0} nps)",
                total as f64 / dt.max(1e-6)
            );
        }
        _ => {
            run_uci();
        }
    }
}
