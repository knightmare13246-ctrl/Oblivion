use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use crate::board::Board;
use crate::eval::hce::HceEvaluator;
use crate::movegen::{MoveList, generate_legal_moves};
use crate::nnue_format::{ObinRecord, piece_from_san_char};
use crate::search::SearchEngine;
use crate::search::time::SearchLimits;
use crate::types::{MATE_THRESHOLD, Move, PieceType, Square};

struct PgnGame {
    white_wdl: u8,
    moves_text: String,
}

fn parse_san_move(board: &mut Board, san: &str) -> Option<Move> {
    let s = san.trim_end_matches(&['+', '#', '!', '?'][..]);
    let mut list = MoveList::new();
    generate_legal_moves(board, &mut list);

    if s == "O-O" || s == "0-0" {
        return list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.flags() == Move::KING_CASTLE);
    }
    if s == "O-O-O" || s == "0-0-0" {
        return list
            .as_slice()
            .iter()
            .copied()
            .find(|m| m.flags() == Move::QUEEN_CASTLE);
    }

    let (base, promo) = if let Some(eq_idx) = s.find('=') {
        let p_char = s.as_bytes().get(eq_idx + 1).copied()? as char;
        let pt = match p_char {
            'Q' | 'q' => PieceType::Queen,
            'R' | 'r' => PieceType::Rook,
            'B' | 'b' => PieceType::Bishop,
            'N' | 'n' => PieceType::Knight,
            _ => return None,
        };
        (&s[..eq_idx], Some(pt))
    } else {
        (s, None)
    };

    if base.len() < 2 {
        return None;
    }
    let to_str = &base[base.len() - 2..];
    let to_sq = Square::from_uci(to_str)?;
    let prefix = &base[..base.len() - 2].replace('x', "");

    let first_ch = prefix.chars().next();
    let (pt, disambig) = match first_ch {
        Some(c @ ('N' | 'B' | 'R' | 'Q' | 'K')) => (piece_from_san_char(c), &prefix[1..]),
        _ => (PieceType::Pawn, prefix.as_str()),
    };

    let mut dis_file: Option<u8> = None;
    let mut dis_rank: Option<u8> = None;
    for ch in disambig.chars() {
        if ('a'..='h').contains(&ch) {
            dis_file = Some(ch as u8 - b'a');
        } else if ('1'..='8').contains(&ch) {
            dis_rank = Some(ch as u8 - b'1');
        }
    }

    list.as_slice().iter().copied().find(|&mv| {
        if mv.to_sq() != to_sq || mv.promo_piece() != promo {
            return false;
        }
        let p = match board.mailbox[mv.from_sq().index()] {
            Some(p) => p,
            None => return false,
        };
        if p.piece_type() != pt {
            return false;
        }
        if let Some(f) = dis_file {
            if mv.from_sq().file() != f {
                return false;
            }
        }
        if let Some(r) = dis_rank {
            if mv.from_sq().rank() != r {
                return false;
            }
        }
        true
    })
}

fn tokenize_pgn_moves(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut brace_depth = 0usize;
    let mut paren_depth = 0usize;

    for ch in text.chars() {
        match ch {
            '{' => brace_depth += 1,
            '}' => brace_depth = brace_depth.saturating_sub(1),
            '(' if brace_depth == 0 => paren_depth += 1,
            ')' if brace_depth == 0 => paren_depth = paren_depth.saturating_sub(1),
            _ if brace_depth > 0 || paren_depth > 0 => {}
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    if !cur.ends_with('.')
                        && !cur.starts_with('$')
                        && !matches!(cur.as_str(), "1-0" | "0-1" | "1/2-1/2" | "*")
                    {
                        // Strip leading move numbers like "12.e4" or "12...e5"
                        let cleaned = if let Some(dot) = cur.rfind('.') {
                            &cur[dot + 1..]
                        } else {
                            cur.as_str()
                        };
                        if !cleaned.is_empty() {
                            tokens.push(cleaned.to_string());
                        }
                    }
                    cur.clear();
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty()
        && !cur.ends_with('.')
        && !cur.starts_with('$')
        && !matches!(cur.as_str(), "1-0" | "0-1" | "1/2-1/2" | "*")
    {
        let cleaned = if let Some(dot) = cur.rfind('.') {
            &cur[dot + 1..]
        } else {
            cur.as_str()
        };
        if !cleaned.is_empty() {
            tokens.push(cleaned.to_string());
        }
    }
    tokens
}

pub fn run_datagen(args: &[String]) {
    let mut pgn_paths: Vec<String> = Vec::new();
    let mut pgn_dirs: Vec<String> = Vec::new();
    let mut priority_names: Vec<String> = Vec::new();
    let mut out_path = String::from("gm_data.obin");
    let mut min_elo: u32 = 0;
    let mut allow_unrated = false;
    let mut resume = false;
    let mut max_games_per_pgn: usize = usize::MAX;
    let mut selfplay_games: usize = 0;
    let mut max_positions: usize = 500_000;
    let mut nodes_limit: u64 = 4000;
    let mut depth_limit: Option<u8> = None;
    let mut threads: usize = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pgn" if i + 1 < args.len() => { pgn_paths.push(args[i + 1].clone()); i += 2; }
            "--pgn-dir" if i + 1 < args.len() => { pgn_dirs.push(args[i + 1].clone()); i += 2; }
            "--priority-pgn" if i + 1 < args.len() => { priority_names.push(args[i + 1].clone()); i += 2; }
            "--out" if i + 1 < args.len() => { out_path = args[i + 1].clone(); i += 2; }
            "--min-elo" if i + 1 < args.len() => { min_elo = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--allow-unrated" => { allow_unrated = true; i += 1; }
            "--resume" => { resume = true; i += 1; }
            "--max-games-per-pgn" if i + 1 < args.len() => { max_games_per_pgn = args[i + 1].parse().unwrap_or(usize::MAX); i += 2; }
            "--selfplay" if i + 1 < args.len() => { selfplay_games = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--max-positions" if i + 1 < args.len() => { max_positions = args[i + 1].parse().unwrap_or(500_000); i += 2; }
            "--nodes" if i + 1 < args.len() => { nodes_limit = args[i + 1].parse().unwrap_or(4000); i += 2; }
            "--depth" if i + 1 < args.len() => { depth_limit = args[i + 1].parse().ok(); i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(4).max(1); i += 2; }
            _ => i += 1,
        }
    }

    for dir in &pgn_dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut dir_files: Vec<String> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.extension()
                        .and_then(|s| s.to_str())
                        .map(|ext| ext.eq_ignore_ascii_case("pgn"))
                        .unwrap_or(false)
                })
                .map(|p| p.to_string_lossy().to_string())
                .collect();
            dir_files.sort();
            pgn_paths.extend(dir_files);
        }
    }

    if !priority_names.is_empty() && !pgn_paths.is_empty() {
        let mut prioritized = Vec::with_capacity(pgn_paths.len());
        let mut used = vec![false; pgn_paths.len()];
        for pname in &priority_names {
            for (idx, p) in pgn_paths.iter().enumerate() {
                if used[idx] {
                    continue;
                }
                let fname = Path::new(p)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("");
                if fname.eq_ignore_ascii_case(pname) {
                    prioritized.push(p.clone());
                    used[idx] = true;
                }
            }
        }
        for (idx, p) in pgn_paths.into_iter().enumerate() {
            if !used[idx] {
                prioritized.push(p);
            }
        }
        pgn_paths = prioritized;
    }

    if pgn_paths.is_empty() && selfplay_games == 0 {
        eprintln!("Usage: oblivion datagen [--pgn <file.pgn> ...] [--pgn-dir <dir>] [--priority-pgn <name>] [--allow-unrated] [--resume] [--max-games-per-pgn N] [--selfplay <games>] --out <out.obin> [--min-elo 2200] [--nodes 4000] [--threads N] [--max-positions 500000]");
        return;
    }

    let state_path = format!("{out_path}.dgstate");
    let mut done_pgns: HashSet<String> = HashSet::new();
    let mut existing_positions = 0usize;

    if resume && Path::new(&out_path).exists() {
        if let Ok(meta) = std::fs::metadata(&out_path) {
            let clean_len = meta.len() - (meta.len() % 32);
            if clean_len != meta.len() {
                if let Ok(f) = OpenOptions::new().write(true).open(&out_path) {
                    let _ = f.set_len(clean_len);
                }
            }
            existing_positions = (clean_len / 32) as usize;
        }
        if let Ok(sf) = File::open(&state_path) {
            for line in BufReader::new(sf).lines().map_while(Result::ok) {
                let t = line.trim();
                if !t.is_empty() {
                    done_pgns.insert(t.to_string());
                }
            }
        }
        if existing_positions >= max_positions {
            println!("Datagen already complete ({existing_positions}/{max_positions} positions in {out_path}); skipping.");
            return;
        }
        println!("Resuming datagen from {existing_positions}/{max_positions} positions ({} PGNs already done)...", done_pgns.len());
    } else if !resume {
        let _ = std::fs::remove_file(&state_path);
    }

    let (game_tx, game_rx) = mpsc::sync_channel::<PgnGame>(threads * 4);
    let game_rx = Arc::new(std::sync::Mutex::new(game_rx));
    let (rec_tx, rec_rx) = mpsc::sync_channel::<Vec<u8>>(threads * 4);
    let total_written = Arc::new(AtomicUsize::new(existing_positions));
    let stop_all = Arc::new(AtomicBool::new(false));
    let next_sp_game = Arc::new(AtomicUsize::new(0));

    let limits = SearchLimits {
        depth: depth_limit,
        nodes: if depth_limit.is_none() { Some(nodes_limit) } else { None },
        ..Default::default()
    };

    let mut workers = Vec::with_capacity(threads);
    for tid in 0..threads {
        let rx = Arc::clone(&game_rx);
        let tx = rec_tx.clone();
        let written = Arc::clone(&total_written);
        let stop = Arc::clone(&stop_all);
        let lim = limits.clone();
        let sp_counter = Arc::clone(&next_sp_game);
        workers.push(thread::spawn(move || {
            let mut engine = SearchEngine::new(HceEvaluator::new(), 8);
            loop {
                if stop.load(Ordering::Relaxed) {
                    break;
                }
                let game = {
                    let guard = rx.lock().unwrap();
                    guard.recv()
                };
                let game = match game {
                    Ok(g) => g,
                    Err(_) => break,
                };

                let mut board = Board::startpos();
                let mut buf = Vec::with_capacity(4096);
                for (ply, san) in tokenize_pgn_moves(&game.moves_text).iter().enumerate() {
                    if written.load(Ordering::Relaxed) >= max_positions {
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                    let mv = match parse_san_move(&mut board, san) {
                        Some(m) => m,
                        None => break,
                    };

                    if ply >= 8
                        && !board.is_in_check(board.side_to_move)
                        && !mv.is_capture()
                        && !mv.is_promotion()
                    {
                        engine.clear();
                        let sflag = Arc::new(AtomicBool::new(false));
                        let (best_mv, score) = engine.search(&mut board, &lim, sflag, false);
                        if !best_mv.is_none()
                            && !best_mv.is_capture()
                            && !best_mv.is_promotion()
                            && score.abs() < MATE_THRESHOLD
                        {
                            let rec = ObinRecord::from_board(&board, score, game.white_wdl);
                            buf.extend_from_slice(&rec.to_bytes());
                            written.fetch_add(1, Ordering::Relaxed);
                        }
                    }

                    board.make_move(mv);
                }
                if !buf.is_empty() {
                    let _ = tx.send(buf);
                }
            }

            // Self-play datagen (if requested)
            let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ ((tid as u64 + 1) * 0xBF58_476D_1CE4_E5B9);
            while !stop.load(Ordering::Relaxed) {
                let g_idx = sp_counter.fetch_add(1, Ordering::Relaxed);
                if g_idx >= selfplay_games || written.load(Ordering::Relaxed) >= max_positions {
                    if written.load(Ordering::Relaxed) >= max_positions {
                        stop.store(true, Ordering::Relaxed);
                    }
                    break;
                }
                let mut board = Board::startpos();
                let mut list = MoveList::new();
                for _ in 0..6 {
                    generate_legal_moves(&mut board, &mut list);
                    if list.len == 0 {
                        break;
                    }
                    rng ^= rng << 13;
                    rng ^= rng >> 7;
                    rng ^= rng << 17;
                    let mv = list.moves[(rng as usize) % list.len];
                    board.make_move(mv);
                }
                engine.clear();
                let mut pending: Vec<(ObinRecord, bool)> = Vec::with_capacity(128);
                let mut white_wdl = 1u8;
                for ply in 0..220 {
                    if board.halfmove_clock >= 100
                        || board.is_repetition()
                        || board.is_insufficient_material()
                    {
                        white_wdl = 1;
                        break;
                    }
                    generate_legal_moves(&mut board, &mut list);
                    if list.len == 0 {
                        white_wdl = if board.is_in_check(board.side_to_move) {
                            match board.side_to_move {
                                crate::types::Color::White => 0,
                                crate::types::Color::Black => 2,
                            }
                        } else {
                            1
                        };
                        break;
                    }
                    let sflag = Arc::new(AtomicBool::new(false));
                    let (best_mv, score) = engine.search(&mut board, &lim, sflag, false);
                    if best_mv.is_none() {
                        break;
                    }
                    if score.abs() >= MATE_THRESHOLD - 10 {
                        let stm_wins = score > 0;
                        white_wdl = match (board.side_to_move, stm_wins) {
                            (crate::types::Color::White, true)
                            | (crate::types::Color::Black, false) => 2,
                            _ => 0,
                        };
                        break;
                    }
                    let quiet = !board.is_in_check(board.side_to_move)
                        && !best_mv.is_capture()
                        && !best_mv.is_promotion()
                        && ply >= 2;
                    if quiet {
                        pending.push((ObinRecord::from_board(&board, score, 1), true));
                    }
                    board.make_move(best_mv);
                }
                let mut buf = Vec::with_capacity(pending.len() * 32);
                for (mut rec, _) in pending {
                    if written.load(Ordering::Relaxed) >= max_positions {
                        stop.store(true, Ordering::Relaxed);
                        break;
                    }
                    rec.wdl = if rec.stm == 0 { white_wdl } else { 2 - white_wdl };
                    buf.extend_from_slice(&rec.to_bytes());
                    written.fetch_add(1, Ordering::Relaxed);
                }
                if !buf.is_empty() {
                    let _ = tx.send(buf);
                }
            }
        }));
    }
    drop(game_rx);
    drop(rec_tx);

    let out_file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(resume)
        .truncate(!resume)
        .open(&out_path)
        .expect("open .obin file");
    let t_start = Instant::now();
    let writer_handle = thread::spawn(move || {
        let mut bw = BufWriter::new(out_file);
        let mut new_bytes = 0usize;
        let mut since_flush = 0usize;
        let mut next_report = 10_000usize;
        for chunk in rec_rx {
            bw.write_all(&chunk).expect("write .obin");
            new_bytes += chunk.len();
            since_flush += chunk.len();
            if since_flush >= 4096 * 32 {
                let _ = bw.flush();
                since_flush = 0;
            }
            let total = existing_positions + new_bytes / 32;
            if total >= next_report {
                let dt = t_start.elapsed().as_secs_f64().max(1e-3);
                println!(
                    "[datagen] {total}/{max_positions} positions ({:.0} new pos/s)",
                    (new_bytes / 32) as f64 / dt
                );
                next_report = total + 10_000;
            }
        }
        bw.flush().expect("flush .obin");
        existing_positions + new_bytes / 32
    });

    // Stream PGN games on main thread
    let elo_ok = |elo: u32| -> bool { elo >= min_elo || (allow_unrated && elo == 0) };
    let mut state_writer = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&state_path)
        .ok();
    for pgn_path in &pgn_paths {
        if stop_all.load(Ordering::Relaxed) {
            break;
        }
        let fname_key = Path::new(pgn_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(pgn_path.as_str())
            .to_string();
        if done_pgns.contains(&fname_key) {
            continue;
        }
        let file = File::open(pgn_path).expect("open PGN file");
        let reader = BufReader::new(file);
        let mut w_elo = 0u32;
        let mut b_elo = 0u32;
        let mut result_str = String::new();
        let mut moves_buf = String::new();
        let mut in_moves = false;
        let mut games_sent = 0usize;

        for line in reader.lines().map_while(Result::ok) {
            if stop_all.load(Ordering::Relaxed) || games_sent >= max_games_per_pgn {
                break;
            }
            let trimmed = line.trim();
            if trimmed.starts_with('[') && trimmed.ends_with(']') {
                if in_moves && !moves_buf.is_empty() {
                    if let Some(wdl) = parse_wdl(&result_str) {
                        if elo_ok(w_elo) && elo_ok(b_elo) {
                            let _ = game_tx.send(PgnGame {
                                white_wdl: wdl,
                                moves_text: std::mem::take(&mut moves_buf),
                            });
                            games_sent += 1;
                        }
                    }
                    w_elo = 0;
                    b_elo = 0;
                    result_str.clear();
                    moves_buf.clear();
                    in_moves = false;
                }
                if let Some(val) = extract_tag(trimmed, "WhiteElo") {
                    w_elo = val.parse().unwrap_or(0);
                } else if let Some(val) = extract_tag(trimmed, "BlackElo") {
                    b_elo = val.parse().unwrap_or(0);
                } else if let Some(val) = extract_tag(trimmed, "Result") {
                    result_str = val.to_string();
                }
            } else if !trimmed.is_empty() {
                in_moves = true;
                moves_buf.push(' ');
                moves_buf.push_str(trimmed);
            }
        }
        if in_moves && !moves_buf.is_empty() && !stop_all.load(Ordering::Relaxed) && games_sent < max_games_per_pgn {
            if let Some(wdl) = parse_wdl(&result_str) {
                if elo_ok(w_elo) && elo_ok(b_elo) {
                    let _ = game_tx.send(PgnGame {
                        white_wdl: wdl,
                        moves_text: moves_buf,
                    });
                }
            }
        }
        if !stop_all.load(Ordering::Relaxed) {
            if let Some(ref mut sf) = state_writer {
                let _ = writeln!(sf, "{fname_key}");
                let _ = sf.flush();
            }
        }
    }
    drop(game_tx);

    for w in workers {
        let _ = w.join();
    }
    let count = writer_handle.join().unwrap_or(0);
    println!("Datagen complete: {count} total positions in {out_path}");
}

fn extract_tag<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let prefix = format!("[{key} \"");
    let rest = line.strip_prefix(&prefix)?;
    rest.strip_suffix("\"]")
}

fn parse_wdl(res: &str) -> Option<u8> {
    match res {
        "1-0" => Some(2),
        "1/2-1/2" => Some(1),
        "0-1" => Some(0),
        _ => None,
    }
}
