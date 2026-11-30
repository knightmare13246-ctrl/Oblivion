use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Instant;

use crate::board::{Board, STANDARD_STARTPOS_FEN};
use crate::movegen::{MoveList, generate_legal_moves};

const OPENING_FENS: &[&str] = &[
    STANDARD_STARTPOS_FEN,
    "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkbnr/ppp1pppp/8/3p4/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",
    "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",
    "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
    "rnbqkb1r/pp2pppp/2p2n2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",
];

struct UciProc {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl UciProc {
    fn spawn(path: &str, hash_mb: usize, threads: usize, eval_file: Option<&str>) -> Result<Self, String> {
        let mut child = Command::new(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Failed to spawn {path}: {e}"))?;
        let stdin = child.stdin.take().ok_or("No stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("No stdout")?);
        let mut proc = UciProc {
            child,
            stdin,
            stdout,
        };
        proc.send("uci")?;
        proc.wait_for("uciok")?;
        proc.send(&format!("setoption name Hash value {hash_mb}"))?;
        proc.send(&format!("setoption name Threads value {threads}"))?;
        if let Some(ef) = eval_file {
            proc.send(&format!("setoption name EvalFile value {ef}"))?;
        }
        proc.send("isready")?;
        proc.wait_for("readyok")?;
        Ok(proc)
    }

    fn send(&mut self, cmd: &str) -> Result<(), String> {
        writeln!(self.stdin, "{cmd}").map_err(|e| format!("Write error: {e}"))?;
        self.stdin.flush().map_err(|e| format!("Flush error: {e}"))
    }

    fn wait_for(&mut self, token: &str) -> Result<(), String> {
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("Read error: {e}"))?;
            if n == 0 {
                return Err(format!("Engine exited before {token}"));
            }
            if line.trim() == token {
                return Ok(());
            }
        }
    }

    fn go(&mut self, fen: &str, moves: &[String], wtime: u64, btime: u64, inc: u64) -> Result<String, String> {
        if moves.is_empty() {
            self.send(&format!("position fen {fen}"))?;
        } else {
            self.send(&format!("position fen {fen} moves {}", moves.join(" ")))?;
        }
        self.send(&format!(
            "go wtime {wtime} btime {btime} winc {inc} binc {inc}"
        ))?;
        let mut line = String::new();
        loop {
            line.clear();
            let n = self
                .stdout
                .read_line(&mut line)
                .map_err(|e| format!("Read error: {e}"))?;
            if n == 0 {
                return Err("Engine exited during search".into());
            }
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("bestmove ") {
                let mv = rest.split_whitespace().next().unwrap_or("0000");
                return Ok(mv.to_string());
            }
        }
    }
}

impl Drop for UciProc {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.wait();
    }
}

fn elo_to_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10.0f64.powf(-elo / 400.0))
}

fn sprt_llr(w: u32, d: u32, l: u32, elo0: f64, elo1: f64) -> f64 {
    let n = (w + d + l) as f64;
    if n < 1.0 {
        return 0.0;
    }
    let s = (w as f64 + 0.5 * d as f64) / n;
    let s0 = elo_to_score(elo0);
    let s1 = elo_to_score(elo1);
    let var = (w as f64 * (1.0 - s).powi(2)
        + d as f64 * (0.5 - s).powi(2)
        + l as f64 * (0.0 - s).powi(2))
        / n;
    if var < 1e-6 {
        return 0.0;
    }
    let llr = n * ((s - s0).powi(2) - (s - s1).powi(2)) / (2.0 * var);
    llr
}

fn play_game(
    white: &mut UciProc,
    black: &mut UciProc,
    fen: &str,
    base_ms: u64,
    inc_ms: u64,
) -> f64 {
    let _ = white.send("ucinewgame");
    let _ = black.send("ucinewgame");
    let _ = white.send("isready");
    let _ = white.wait_for("readyok");
    let _ = black.send("isready");
    let _ = black.wait_for("readyok");

    let mut board = Board::from_fen(fen).expect("valid opening FEN");
    let mut moves: Vec<String> = Vec::new();
    let mut wtime = base_ms;
    let mut btime = base_ms;

    for _ply in 0..300 {
        let mut legal = MoveList::new();
        generate_legal_moves(&mut board, &mut legal);
        if legal.len == 0 {
            return if board.is_in_check(board.side_to_move) {
                match board.side_to_move {
                    crate::types::Color::White => 0.0,
                    crate::types::Color::Black => 1.0,
                }
            } else {
                0.5
            };
        }
        if board.halfmove_clock >= 100 || board.is_repetition() || board.is_insufficient_material() {
            return 0.5;
        }

        let is_white = matches!(board.side_to_move, crate::types::Color::White);
        let t0 = Instant::now();
        let mv_str = if is_white {
            white.go(fen, &moves, wtime, btime, inc_ms)
        } else {
            black.go(fen, &moves, wtime, btime, inc_ms)
        };
        let elapsed = t0.elapsed().as_millis() as u64;

        if is_white {
            wtime = wtime.saturating_sub(elapsed) + inc_ms;
        } else {
            btime = btime.saturating_sub(elapsed) + inc_ms;
        }

        let mv_str = match mv_str {
            Ok(s) => s,
            Err(_) => return if is_white { 0.0 } else { 1.0 },
        };

        let found = legal.as_slice().iter().copied().find(|m| m.to_uci() == mv_str);
        match found {
            Some(mv) => {
                board.make_move(mv);
                moves.push(mv_str);
            }
            None => return if is_white { 0.0 } else { 1.0 },
        }
    }
    0.5
}

pub fn run_match(args: &[String]) {
    let mut e1_path = std::env::current_exe()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| "oblivion".to_string());
    let mut e2_path = e1_path.clone();
    let mut eval1: Option<String> = None;
    let mut eval2: Option<String> = None;
    let mut games: u32 = 40;
    let mut base_ms: u64 = 3000;
    let mut inc_ms: u64 = 50;
    let mut hash_mb: usize = 16;
    let mut threads: usize = 1;
    let mut elo0: f64 = 0.0;
    let mut elo1: f64 = 5.0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--e1" if i + 1 < args.len() => { e1_path = args[i + 1].clone(); i += 2; }
            "--e2" if i + 1 < args.len() => { e2_path = args[i + 1].clone(); i += 2; }
            "--eval1" if i + 1 < args.len() => { eval1 = Some(args[i + 1].clone()); i += 2; }
            "--eval2" if i + 1 < args.len() => { eval2 = Some(args[i + 1].clone()); i += 2; }
            "--games" if i + 1 < args.len() => { games = args[i + 1].parse().unwrap_or(40); i += 2; }
            "--base-ms" if i + 1 < args.len() => { base_ms = args[i + 1].parse().unwrap_or(3000); i += 2; }
            "--inc-ms" if i + 1 < args.len() => { inc_ms = args[i + 1].parse().unwrap_or(50); i += 2; }
            "--hash" if i + 1 < args.len() => { hash_mb = args[i + 1].parse().unwrap_or(16); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(1); i += 2; }
            "--elo0" if i + 1 < args.len() => { elo0 = args[i + 1].parse().unwrap_or(0.0); i += 2; }
            "--elo1" if i + 1 < args.len() => { elo1 = args[i + 1].parse().unwrap_or(5.0); i += 2; }
            _ => i += 1,
        }
    }

    let mut p1 = UciProc::spawn(&e1_path, hash_mb, threads, eval1.as_deref()).expect("spawn e1");
    let mut p2 = UciProc::spawn(&e2_path, hash_mb, threads, eval2.as_deref()).expect("spawn e2");

    let mut w = 0u32;
    let mut d = 0u32;
    let mut l = 0u32;
    let upper = ((1.0 - 0.05f64) / 0.05f64).ln();
    let lower = (0.05f64 / (1.0 - 0.05f64)).ln();

    for pair in 0..(games / 2).max(1) {
        let fen = OPENING_FENS[pair as usize % OPENING_FENS.len()];
        let r1 = play_game(&mut p1, &mut p2, fen, base_ms, inc_ms);
        if r1 > 0.75 { w += 1; } else if r1 < 0.25 { l += 1; } else { d += 1; }

        let r2 = play_game(&mut p2, &mut p1, fen, base_ms, inc_ms);
        if r2 < 0.25 { w += 1; } else if r2 > 0.75 { l += 1; } else { d += 1; }

        let total = (w + d + l) as f64;
        let score = (w as f64 + 0.5 * d as f64) / total;
        let elo = if score > 0.001 && score < 0.999 {
            -400.0 * (1.0 / score - 1.0).log10()
        } else {
            0.0
        };
        let llr = sprt_llr(w, d, l, elo0, elo1);
        println!(
            "Games: {:3} | +{} ={} -{} | Score: {:.1}% | Elo: {:+.1} | LLR: {:.2} [{:.2}, {:.2}]",
            w + d + l, w, d, l, score * 100.0, elo, llr, lower, upper
        );
        if total >= 10.0 && (llr >= upper || llr <= lower) {
            println!("SPRT finished: {}", if llr >= upper { "H1 accepted" } else { "H0 accepted" });
            break;
        }
    }
}
