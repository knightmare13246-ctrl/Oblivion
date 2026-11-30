use std::io::{self, BufRead, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use crate::attacks;
use crate::board::Board;
use crate::eval::DynEvaluator;
use crate::eval::nnue::NnueNetwork;
use crate::movegen::{MoveList, generate_legal_moves};
use crate::search::SearchEngine;
use crate::search::time::SearchLimits;
use crate::types::Move;
use crate::zobrist;

fn parse_uci_move(board: &mut Board, uci: &str) -> Option<Move> {
    let mut list = MoveList::new();
    generate_legal_moves(board, &mut list);
    list.as_slice().iter().copied().find(|m| m.to_uci() == uci)
}

fn parse_position(tokens: &[&str], board: &mut Board) {
    if tokens.is_empty() {
        return;
    }
    let mut idx = 0;
    if tokens[idx] == "startpos" {
        *board = Board::startpos();
        idx += 1;
    } else if tokens[idx] == "fen" {
        idx += 1;
        let mut fen_parts = Vec::new();
        while idx < tokens.len() && tokens[idx] != "moves" {
            fen_parts.push(tokens[idx]);
            idx += 1;
        }
        let fen = fen_parts.join(" ");
        if let Ok(b) = Board::from_fen(&fen) {
            *board = b;
        }
    }

    if idx < tokens.len() && tokens[idx] == "moves" {
        idx += 1;
        while idx < tokens.len() {
            if let Some(mv) = parse_uci_move(board, tokens[idx]) {
                board.make_move(mv);
            }
            idx += 1;
        }
    }
}

fn parse_go(tokens: &[&str]) -> SearchLimits {
    let mut limits = SearchLimits::default();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "wtime" if i + 1 < tokens.len() => {
                limits.wtime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "btime" if i + 1 < tokens.len() => {
                limits.btime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "winc" if i + 1 < tokens.len() => {
                limits.winc = tokens[i + 1].parse().ok();
                i += 2;
            }
            "binc" if i + 1 < tokens.len() => {
                limits.binc = tokens[i + 1].parse().ok();
                i += 2;
            }
            "movestogo" if i + 1 < tokens.len() => {
                limits.movestogo = tokens[i + 1].parse().ok();
                i += 2;
            }
            "depth" if i + 1 < tokens.len() => {
                limits.depth = tokens[i + 1].parse().ok();
                i += 2;
            }
            "nodes" if i + 1 < tokens.len() => {
                limits.nodes = tokens[i + 1].parse().ok();
                i += 2;
            }
            "movetime" if i + 1 < tokens.len() => {
                limits.movetime = tokens[i + 1].parse().ok();
                i += 2;
            }
            "infinite" => {
                limits.infinite = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    limits
}

pub fn run_uci() {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut board = Board::startpos();
    let mut hash_mb: usize = 64;
    let mut threads: usize = 1;
    let mut nnue_net: Option<Arc<NnueNetwork>> = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("oblivion.onue")))
        .filter(|p| p.exists())
        .and_then(|p| p.to_str().and_then(|s| NnueNetwork::load(s).ok()))
        .or_else(|| NnueNetwork::from_bytes(include_bytes!("../oblivion.onue")).ok())
        .map(Arc::new);
    let mut engine = Some(SearchEngine::new(
        DynEvaluator::from_optional_net(nnue_net.clone()),
        hash_mb,
    ));
    let mut stop_flag = Arc::new(AtomicBool::new(false));
    let mut worker: Option<JoinHandle<SearchEngine<DynEvaluator>>> = None;

    let stop_worker = |worker: &mut Option<JoinHandle<SearchEngine<DynEvaluator>>>,
                       stop_flag: &Arc<AtomicBool>,
                       engine: &mut Option<SearchEngine<DynEvaluator>>| {
        stop_flag.store(true, Ordering::Relaxed);
        if let Some(handle) = worker.take() {
            if let Ok(eng) = handle.join() {
                *engine = Some(eng);
            }
        }
    };

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }

        match tokens[0] {
            "uci" => {
                println!("id name Oblivion {}", env!("CARGO_PKG_VERSION"));
                println!("id author Oblivion Contributors");
                println!("option name Hash type spin default 64 min 1 max 4096");
                println!("option name Threads type spin default 1 min 1 max 64");
                println!("option name EvalFile type string default <empty>");
                println!("uciok");
                let _ = stdout.flush();
            }
            "isready" => {
                let _ = attacks::tables();
                let _ = zobrist::zobrist();
                println!("readyok");
                let _ = stdout.flush();
            }
            "setoption" => {
                stop_worker(&mut worker, &stop_flag, &mut engine);
                if let Some(name_pos) = tokens.iter().position(|&t| t == "name") {
                    if let Some(val_pos) = tokens.iter().position(|&t| t == "value") {
                        let name = tokens[name_pos + 1..val_pos].join(" ");
                        let val = tokens[val_pos + 1..].join(" ");
                        if name.eq_ignore_ascii_case("Hash") {
                            if let Ok(mb) = val.parse::<usize>() {
                                hash_mb = mb.clamp(1, 4096);
                                if let Some(ref mut eng) = engine {
                                    eng.resize_tt(hash_mb);
                                }
                            }
                        } else if name.eq_ignore_ascii_case("Threads") {
                            if let Ok(t) = val.parse::<usize>() {
                                threads = t.clamp(1, 64);
                            }
                        } else if name.eq_ignore_ascii_case("EvalFile") {
                            let trimmed = val.trim();
                            if trimmed.is_empty() || trimmed == "<empty>" {
                                nnue_net = None;
                            } else {
                                match NnueNetwork::load(trimmed) {
                                    Ok(net) => {
                                        nnue_net = Some(Arc::new(net));
                                        println!("info string NNUE loaded {trimmed}");
                                    }
                                    Err(err) => {
                                        println!("info string NNUE load failed: {err}");
                                        continue;
                                    }
                                }
                            }
                            if let Some(ref mut eng) = engine {
                                eng.evaluator = DynEvaluator::from_optional_net(nnue_net.clone());
                                eng.clear();
                            }
                        }
                    }
                }
            }
            "ucinewgame" => {
                stop_worker(&mut worker, &stop_flag, &mut engine);
                board = Board::startpos();
                if let Some(ref mut eng) = engine {
                    eng.clear();
                }
            }
            "position" => {
                stop_worker(&mut worker, &stop_flag, &mut engine);
                parse_position(&tokens[1..], &mut board);
            }
            "go" => {
                stop_worker(&mut worker, &stop_flag, &mut engine);
                let limits = parse_go(&tokens[1..]);
                let mut eng = engine
                    .take()
                    .unwrap_or_else(|| SearchEngine::new(DynEvaluator::from_optional_net(nnue_net.clone()), hash_mb));
                let mut search_board = board.clone();
                stop_flag = Arc::new(AtomicBool::new(false));
                let flag_clone = Arc::clone(&stop_flag);
                let net_clone = nnue_net.clone();
                worker = Some(thread::spawn(move || {
                    let (best_mv, _) = eng.search_smp(
                        &mut search_board,
                        &limits,
                        flag_clone,
                        threads,
                        || DynEvaluator::from_optional_net(net_clone.clone()),
                        true,
                    );
                    println!("bestmove {}", best_mv.to_uci());
                    let _ = io::stdout().flush();
                    eng
                }));
            }
            "stop" => {
                stop_worker(&mut worker, &stop_flag, &mut engine);
            }
            "quit" => {
                stop_worker(&mut worker, &stop_flag, &mut engine);
                break;
            }
            _ => {}
        }
    }
}
