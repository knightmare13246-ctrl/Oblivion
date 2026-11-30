pub mod ordering;
pub mod see;
pub mod time;
pub mod tt;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crate::board::Board;
use crate::eval::Evaluator;
use crate::movegen::{MoveList, generate_pseudo_legal};
use crate::search::ordering::{SearchTables, score_moves};
use crate::search::see::{piece_value, see};
use crate::search::time::{SearchLimits, TimeManager};
use crate::search::tt::{Bound, TranspositionTable, score_from_tt, score_to_tt};
use crate::types::{DRAW_SCORE, INFINITE_SCORE, MATE_SCORE, MATE_THRESHOLD, MAX_PLY, Move, Piece, Square};

fn lmr_table() -> [[i32; 64]; 64] {
    let mut table = [[0i32; 64]; 64];
    for d in 1..64 {
        for m in 1..64 {
            let r = 0.75 + (d as f64).ln() * (m as f64).ln() / 2.25;
            table[d][m] = r as i32;
        }
    }
    table
}

pub struct SearchEngine<E: Evaluator> {
    pub evaluator: E,
    pub tt: Arc<TranspositionTable>,
    pub tables: SearchTables,
    pub nodes: u64,
    pub seldepth: usize,
    pv_table: [[Move; MAX_PLY]; MAX_PLY],
    pv_len: [usize; MAX_PLY],
    move_stack: [Move; MAX_PLY],
    piece_stack: [Option<Piece>; MAX_PLY],
    eval_stack: [i32; MAX_PLY],
    excluded_move: [Move; MAX_PLY],
    lmr: [[i32; 64]; 64],
}

impl<E: Evaluator + 'static> SearchEngine<E> {
    pub fn new(evaluator: E, tt_mb: usize) -> Self {
        Self::with_shared_tt(evaluator, Arc::new(TranspositionTable::new(tt_mb)))
    }

    pub fn with_shared_tt(evaluator: E, tt: Arc<TranspositionTable>) -> Self {
        SearchEngine {
            evaluator,
            tt,
            tables: SearchTables::new(),
            nodes: 0,
            seldepth: 0,
            pv_table: [[Move::NONE; MAX_PLY]; MAX_PLY],
            pv_len: [0; MAX_PLY],
            move_stack: [Move::NONE; MAX_PLY],
            piece_stack: [None; MAX_PLY],
            eval_stack: [0; MAX_PLY],
            excluded_move: [Move::NONE; MAX_PLY],
            lmr: lmr_table(),
        }
    }

    pub fn resize_tt(&mut self, size_mb: usize) {
        self.tt = Arc::new(TranspositionTable::new(size_mb));
    }

    pub fn clear(&mut self) {
        self.tt.clear();
        self.tables.clear();
    }

    pub fn search_smp<F>(
        &mut self,
        board: &mut Board,
        limits: &SearchLimits,
        stop_flag: Arc<AtomicBool>,
        threads: usize,
        make_eval: F,
        print_info: bool,
    ) -> (Move, i32)
    where
        F: Fn() -> E + Send + Sync,
    {
        let threads = threads.max(1);
        if threads == 1 {
            return self.search(board, limits, stop_flag, print_info);
        }

        let mut handles = Vec::with_capacity(threads - 1);
        for tid in 1..threads {
            let mut b_clone = board.clone();
            let tt_clone = Arc::clone(&self.tt);
            let stop_clone = Arc::clone(&stop_flag);
            let mut helper_limits = limits.clone();
            if let Some(d) = helper_limits.depth {
                helper_limits.depth = Some(d.saturating_add((tid % 2) as u8));
            }
            let ev = make_eval();
            let tables_clone = self.tables.clone();
            handles.push(thread::spawn(move || {
                let mut eng = SearchEngine::with_shared_tt(ev, tt_clone);
                eng.tables = tables_clone;
                eng.search(&mut b_clone, &helper_limits, stop_clone, false);
                eng.nodes
            }));
        }

        let res = self.search(board, limits, Arc::clone(&stop_flag), print_info);
        stop_flag.store(true, Ordering::Relaxed);
        for h in handles {
            if let Ok(helper_nodes) = h.join() {
                self.nodes += helper_nodes;
            }
        }
        res
    }

    pub fn search(
        &mut self,
        board: &mut Board,
        limits: &SearchLimits,
        stop_flag: Arc<AtomicBool>,
        print_info: bool,
    ) -> (Move, i32) {
        self.nodes = 0;
        self.tt.new_search();
        self.tables.age_history();
        self.excluded_move = [Move::NONE; MAX_PLY];
        self.move_stack = [Move::NONE; MAX_PLY];
        self.piece_stack = [None; MAX_PLY];
        self.eval_stack = [0; MAX_PLY];
        self.evaluator.on_refresh(board);

        let tm = TimeManager::new(limits, board.side_to_move, stop_flag);
        let max_depth = limits.depth.unwrap_or(64).min((MAX_PLY - 2) as u8);

        let mut best_move = Move::NONE;
        let mut best_score = 0i32;
        let mut prev_score = 0i32;
        let mut stable_count = 0u32;

        for depth in 1..=max_depth {
            self.seldepth = 0;
            let mut alpha = -INFINITE_SCORE;
            let mut beta = INFINITE_SCORE;
            let mut delta = 25i32;

            if depth >= 4 && best_score.abs() < MATE_THRESHOLD {
                alpha = (best_score - delta).max(-INFINITE_SCORE);
                beta = (best_score + delta).min(INFINITE_SCORE);
            }

            let mut score;
            loop {
                score = self.pvs(board, alpha, beta, depth as i32, 0, true, &tm);
                if tm.is_stopped() {
                    break;
                }
                if score <= alpha {
                    beta = (alpha + beta) / 2;
                    alpha = (score - delta).max(-INFINITE_SCORE);
                    delta = (delta * 2).min(1000);
                } else if score >= beta {
                    beta = (score + delta).min(INFINITE_SCORE);
                    delta = (delta * 2).min(1000);
                } else {
                    break;
                }
            }

            if tm.is_stopped() && depth > 1 {
                break;
            }

            let iter_best = self.pv_table[0][0];
            if !iter_best.is_none() {
                if iter_best == best_move {
                    stable_count += 1;
                } else {
                    stable_count = 0;
                    best_move = iter_best;
                }
                prev_score = best_score;
                best_score = score;
            }
            let score_drop = if depth >= 4 { prev_score - best_score } else { 0 };

            if print_info {
                let elapsed_ms = tm.elapsed_ms().max(1);
                let nps = (self.nodes as u128 * 1000 / elapsed_ms as u128) as u64;
                let score_str = if best_score.abs() >= MATE_THRESHOLD {
                    let mate_plies = MATE_SCORE - best_score.abs();
                    let mate_moves = (mate_plies + 1) / 2;
                    if best_score > 0 {
                        format!("mate {mate_moves}")
                    } else {
                        format!("mate -{mate_moves}")
                    }
                } else {
                    format!("cp {best_score}")
                };
                let pv_str: Vec<String> = self.pv_table[0][..self.pv_len[0]]
                    .iter()
                    .filter(|m| !m.is_none())
                    .map(|m| m.to_uci())
                    .collect();
                println!(
                    "info depth {} seldepth {} score {} nodes {} nps {} time {} pv {}",
                    depth,
                    self.seldepth,
                    score_str,
                    self.nodes,
                    nps,
                    elapsed_ms,
                    pv_str.join(" ")
                );
            }

            if best_score.abs() >= MATE_THRESHOLD && (MATE_SCORE - best_score.abs()) <= depth as i32 {
                if limits.depth.is_none() && !limits.infinite {
                    break;
                }
            }

            if !tm.can_start_next_depth(stable_count, score_drop) {
                break;
            }
        }

        if best_move.is_none() {
            let mut list = MoveList::new();
            generate_pseudo_legal(board, &mut list, false);
            for &mv in list.as_slice() {
                if board.make_move(mv) {
                    board.unmake_move(mv);
                    best_move = mv;
                    break;
                }
            }
        }

        (best_move, best_score)
    }

    #[inline(always)]
    fn prev_info(&self, ply: usize, back: usize) -> Option<(Piece, Square)> {
        if ply >= back {
            let mv = self.move_stack[ply - back];
            let p = self.piece_stack[ply - back];
            if !mv.is_none() {
                return p.map(|piece| (piece, mv.to_sq()));
            }
        }
        None
    }

    fn pvs(
        &mut self,
        board: &mut Board,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
        allow_nmp: bool,
        tm: &TimeManager,
    ) -> i32 {
        self.pv_len[ply] = 0;

        if ply > self.seldepth {
            self.seldepth = ply;
        }

        if (self.nodes & 2047) == 0 && tm.check_hard_stop(self.nodes) {
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluator.evaluate(board);
        }

        let is_root = ply == 0;
        let pv_node = beta - alpha > 1;
        let excluded = self.excluded_move[ply];

        if !is_root {
            if board.halfmove_clock >= 100
                || board.is_repetition()
                || board.is_insufficient_material()
            {
                return 1 - ((self.nodes & 2) as i32);
            }

            alpha = alpha.max(-MATE_SCORE + ply as i32);
            beta = beta.min(MATE_SCORE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let in_check = board.is_in_check(board.side_to_move);
        if in_check && depth < 12 {
            depth += 1;
        }

        if depth <= 0 {
            return self.qsearch(board, alpha, beta, ply, tm);
        }

        self.nodes += 1;

        // Probe TT (skip cutoffs when an excluded move is active for Singular Extension)
        let mut tt_move = Move::NONE;
        let mut tt_eval: Option<i32> = None;
        let mut tt_score = 0i32;
        let mut tt_depth = 0u8;
        let mut tt_bound = Bound::None;

        if excluded.is_none() {
            if let Some(entry) = self.tt.probe(board.zobrist_key) {
                tt_move = entry.best_move;
                tt_eval = Some(entry.static_eval as i32);
                tt_score = score_from_tt(entry.score as i32, ply);
                tt_depth = entry.depth;
                tt_bound = entry.bound();
                if !pv_node && tt_depth as i32 >= depth {
                    match tt_bound {
                        Bound::Exact => return tt_score,
                        Bound::Lower if tt_score >= beta => return tt_score,
                        Bound::Upper if tt_score <= alpha => return tt_score,
                        _ => {}
                    }
                }
            }
        }

        // Internal Iterative Reductions (IIR)
        if tt_move.is_none() && depth >= 4 && excluded.is_none() {
            depth -= 1;
        }

        let static_eval = if in_check {
            -INFINITE_SCORE
        } else if let Some(ev) = tt_eval {
            ev
        } else {
            self.evaluator.evaluate(board)
        };
        self.eval_stack[ply] = static_eval;

        let improving = if in_check {
            false
        } else if ply >= 2 && self.eval_stack[ply - 2] > -MATE_THRESHOLD {
            static_eval > self.eval_stack[ply - 2]
        } else if ply >= 4 && self.eval_stack[ply - 4] > -MATE_THRESHOLD {
            static_eval > self.eval_stack[ply - 4]
        } else {
            false
        };

        // Razoring
        if !pv_node
            && !in_check
            && excluded.is_none()
            && depth <= 2
            && alpha.abs() < MATE_THRESHOLD
            && static_eval + 250 * depth <= alpha
        {
            let razor_score = self.qsearch(board, alpha, beta, ply, tm);
            if razor_score <= alpha {
                return razor_score;
            }
        }

        // Reverse Futility Pruning (RFP)
        if !pv_node
            && !in_check
            && excluded.is_none()
            && depth <= 7
            && beta.abs() < MATE_THRESHOLD
            && static_eval - 85 * (depth - improving as i32) >= beta
        {
            return static_eval;
        }

        // Null Move Pruning (NMP)
        let mut mate_threat = false;
        if !pv_node
            && !in_check
            && excluded.is_none()
            && allow_nmp
            && depth >= 3
            && beta.abs() < MATE_THRESHOLD
            && static_eval >= beta
            && board.has_non_pawn_material(board.side_to_move)
        {
            let r = 3 + depth / 3 + ((static_eval - beta) / 200).min(2);
            self.move_stack[ply] = Move::NONE;
            self.piece_stack[ply] = None;
            board.make_null_move();
            let null_score = -self.pvs(board, -beta, -beta + 1, depth - 1 - r, ply + 1, false, tm);
            board.unmake_null_move();
            if tm.is_stopped() {
                return 0;
            }
            if null_score >= beta {
                return if null_score >= MATE_THRESHOLD {
                    beta
                } else {
                    null_score
                };
            }
            if null_score <= -MATE_THRESHOLD {
                mate_threat = true;
            }
        }

        // ProbCut
        if !pv_node
            && !in_check
            && excluded.is_none()
            && depth >= 5
            && beta.abs() < MATE_THRESHOLD
            && !(tt_depth as i32 >= depth - 3 && tt_score < beta + 180)
        {
            let probcut_beta = (beta + 180).min(MATE_THRESHOLD - 1);
            let probcut_threshold = probcut_beta - static_eval;
            let mut pc_list = MoveList::new();
            generate_pseudo_legal(board, &mut pc_list, true);
            for &pc_mv in pc_list.as_slice() {
                if !pc_mv.is_capture() || !see(board, pc_mv, probcut_threshold) {
                    continue;
                }
                let pc_piece = board.mailbox[pc_mv.from_sq().index()];
                if !board.make_move(pc_mv) {
                    continue;
                }
                self.evaluator.on_make_move(board, pc_mv);
                self.move_stack[ply] = pc_mv;
                self.piece_stack[ply] = pc_piece;
                let pc_score = -self.pvs(
                    board,
                    -probcut_beta,
                    -probcut_beta + 1,
                    depth - 4,
                    ply + 1,
                    true,
                    tm,
                );
                self.evaluator.on_unmake_move(board, pc_mv);
                board.unmake_move(pc_mv);
                if tm.is_stopped() {
                    return 0;
                }
                if pc_score >= probcut_beta {
                    return pc_score;
                }
            }
        }

        let mut list = MoveList::new();
        generate_pseudo_legal(board, &mut list, false);
        let prev1 = self.prev_info(ply, 1);
        let prev2 = self.prev_info(ply, 2);
        let mut scores = [0i32; 256];
        score_moves(board, &list, tt_move, prev1, prev2, ply, &self.tables, &mut scores);

        let len = list.len;

        let orig_alpha = alpha;
        let mut best_move = Move::NONE;
        let mut best_score = -INFINITE_SCORE;
        let mut legal_moves = 0usize;
        let mut quiets_tried = [Move::NONE; 64];
        let mut quiets_count = 0usize;

        for i in 0..len {
            let mut best_idx = i;
            let mut best_mv_score = scores[i];
            for j in (i + 1)..len {
                if scores[j] > best_mv_score {
                    best_mv_score = scores[j];
                    best_idx = j;
                }
            }
            if best_idx != i {
                list.moves.swap(i, best_idx);
                scores.swap(i, best_idx);
            }
            let mv = list.moves[i];

            if mv == excluded {
                continue;
            }

            let is_quiet = !mv.is_capture() && !mv.is_promotion();

            // Futility & Late Move Pruning (LMP)
            if !is_root
                && !pv_node
                && !in_check
                && !mate_threat
                && legal_moves > 0
                && is_quiet
                && best_score > -MATE_THRESHOLD
            {
                if depth <= 4 && legal_moves >= (4 + depth as usize * depth as usize) {
                    continue;
                }
                if depth <= 3 && static_eval + 120 * depth <= alpha {
                    continue;
                }
            }

            if !is_root
                && !pv_node
                && !in_check
                && !mate_threat
                && legal_moves > 0
                && mv.is_capture()
                && !mv.is_promotion()
                && depth <= 4
                && best_score > -MATE_THRESHOLD
                && !see(board, mv, -100 * depth)
            {
                continue;
            }

            let captured_pt = if mv.is_ep() {
                Some(crate::types::PieceType::Pawn)
            } else {
                board.mailbox[mv.to_sq().index()].map(|p| p.piece_type())
            };
            let moving_piece = board.mailbox[mv.from_sq().index()];
            if !board.make_move(mv) {
                continue;
            }
            let gives_check = board.is_in_check(board.side_to_move);
            self.evaluator.on_make_move(board, mv);
            self.move_stack[ply] = mv;
            self.piece_stack[ply] = moving_piece;
            legal_moves += 1;

            // Singular Extension for TT move
            let mut extension = 0i32;
            if !is_root
                && ply < MAX_PLY - 4
                && mv == tt_move
                && excluded.is_none()
                && depth >= 8
                && tt_depth as i32 >= depth - 3
                && matches!(tt_bound, Bound::Lower | Bound::Exact)
                && tt_score.abs() < MATE_THRESHOLD
            {
                // Undo temporarily to run excluded search from parent position
                self.evaluator.on_unmake_move(board, mv);
                board.unmake_move(mv);

                let singular_beta = tt_score - 2 * depth;
                let singular_depth = (depth - 1) / 2;
                self.excluded_move[ply] = mv;
                let se_score =
                    self.pvs(board, singular_beta - 1, singular_beta, singular_depth, ply, false, tm);
                self.excluded_move[ply] = Move::NONE;

                if tm.is_stopped() {
                    return 0;
                }
                if se_score < singular_beta {
                    extension = if !pv_node && se_score < singular_beta - 50 {
                        2
                    } else {
                        1
                    };
                }

                // Re-apply move
                board.make_move(mv);
                self.evaluator.on_make_move(board, mv);
                self.move_stack[ply] = mv;
                self.piece_stack[ply] = moving_piece;
            }

            if extension == 0
                && !is_root
                && depth < 10
                && moving_piece
                    .map(|p| p.piece_type() == crate::types::PieceType::Pawn)
                    .unwrap_or(false)
                && mv.to_sq().relative_rank(board.side_to_move.flip()) == 6
            {
                extension = 1;
            }

            let new_depth = depth - 1 + extension;
            let mut score;
            if legal_moves == 1 {
                score = -self.pvs(board, -beta, -alpha, new_depth, ply + 1, true, tm);
            } else {
                let mut reduction = 0i32;
                if depth >= 3 && legal_moves >= 3 && !in_check && is_quiet {
                    let d_idx = (depth as usize).min(63);
                    let m_idx = legal_moves.min(63);
                    reduction = self.lmr[d_idx][m_idx];
                    if pv_node {
                        reduction -= 1;
                    }
                    if gives_check {
                        reduction -= 1;
                    }
                    if improving {
                        reduction -= 1;
                    }
                    if mate_threat {
                        reduction -= 1;
                    }
                    if (ply < MAX_PLY
                        && (self.tables.killers[ply][0] == mv || self.tables.killers[ply][1] == mv))
                        || prev1
                            .map(|(p, to)| self.tables.countermoves[p.index()][to.index()] == mv)
                            .unwrap_or(false)
                    {
                        reduction -= 1;
                    }
                    let mut hist = self.tables.history[board.side_to_move.flip().index()]
                        [mv.from_sq().index()][mv.to_sq().index()];
                    if let Some(p) = moving_piece {
                        let pt = p.piece_type().index();
                        let to = mv.to_sq().index();
                        if let Some((p1, to1)) = prev1 {
                            hist += self.tables.cont_hist[p1.index()][to1.index()][pt][to] as i32;
                        }
                        if let Some((p2, to2)) = prev2 {
                            hist += self.tables.cont_hist[p2.index()][to2.index()][pt][to] as i32;
                        }
                    }
                    reduction -= (hist / 6000).clamp(-2, 2);
                    reduction = reduction.clamp(0, new_depth - 1);
                }

                score = -self.pvs(
                    board,
                    -alpha - 1,
                    -alpha,
                    new_depth - reduction,
                    ply + 1,
                    true,
                    tm,
                );

                if score > alpha && reduction > 0 {
                    score = -self.pvs(board, -alpha - 1, -alpha, new_depth, ply + 1, true, tm);
                }

                if score > alpha && score < beta {
                    score = -self.pvs(board, -beta, -alpha, new_depth, ply + 1, true, tm);
                }
            }

            self.evaluator.on_unmake_move(board, mv);
            board.unmake_move(mv);

            if tm.is_stopped() {
                return 0;
            }

            if score > best_score {
                best_score = score;
                best_move = mv;

                if score > alpha {
                    alpha = score;

                    self.pv_table[ply][0] = mv;
                    let child_len = self.pv_len[ply + 1].min(MAX_PLY - ply - 2);
                    for k in 0..child_len {
                        self.pv_table[ply][k + 1] = self.pv_table[ply + 1][k];
                    }
                    self.pv_len[ply] = child_len + 1;

                    if score >= beta {
                        let bonus = depth * depth;
                        if is_quiet {
                            self.tables.update_killer(ply, mv);
                            self.tables.update_countermove(prev1, mv);
                            self.tables.update_history(board.side_to_move, mv, bonus);
                            if let Some(p) = moving_piece {
                                self.tables.update_cont_hist(prev1, p.piece_type(), mv.to_sq(), bonus);
                                self.tables.update_cont_hist(prev2, p.piece_type(), mv.to_sq(), bonus);
                            }
                            // History malus for failed quiets
                            for &qm in &quiets_tried[..quiets_count] {
                                self.tables.update_history(board.side_to_move, qm, -bonus);
                                if let Some(qp) = board.mailbox[qm.from_sq().index()] {
                                    self.tables.update_cont_hist(prev1, qp.piece_type(), qm.to_sq(), -bonus);
                                    self.tables.update_cont_hist(prev2, qp.piece_type(), qm.to_sq(), -bonus);
                                }
                            }
                        } else if let (Some(mp), Some(cp)) = (moving_piece, captured_pt) {
                            self.tables.update_cap_hist(mp, mv.to_sq(), cp, bonus);
                        }
                        break;
                    }
                }
            }

            if is_quiet && quiets_count < 64 {
                quiets_tried[quiets_count] = mv;
                quiets_count += 1;
            }
        }

        if legal_moves == 0 {
            return if !excluded.is_none() {
                alpha
            } else if in_check {
                -MATE_SCORE + ply as i32
            } else {
                DRAW_SCORE
            };
        }

        if excluded.is_none() {
            let bound = if best_score >= beta {
                Bound::Lower
            } else if best_score > orig_alpha {
                Bound::Exact
            } else {
                Bound::Upper
            };

            self.tt.store(
                board.zobrist_key,
                best_move,
                score_to_tt(best_score, ply),
                static_eval.clamp(-30_000, 30_000) as i16,
                depth as u8,
                bound,
            );
        }

        best_score
    }

    fn qsearch(
        &mut self,
        board: &mut Board,
        mut alpha: i32,
        beta: i32,
        ply: usize,
        tm: &TimeManager,
    ) -> i32 {
        if ply > self.seldepth {
            self.seldepth = ply;
        }

        if (self.nodes & 2047) == 0 && tm.check_hard_stop(self.nodes) {
            return 0;
        }

        if ply >= MAX_PLY - 1 {
            return self.evaluator.evaluate(board);
        }

        self.nodes += 1;
        let in_check = board.is_in_check(board.side_to_move);

        let stand_pat = if in_check {
            -INFINITE_SCORE
        } else {
            let ev = self.evaluator.evaluate(board);
            if ev >= beta {
                return beta;
            }
            if ev > alpha {
                alpha = ev;
            }
            ev
        };

        let mut list = MoveList::new();
        generate_pseudo_legal(board, &mut list, !in_check);
        let prev1 = self.prev_info(ply, 1);
        let prev2 = self.prev_info(ply, 2);
        let mut scores = [0i32; 256];
        score_moves(board, &list, Move::NONE, prev1, prev2, ply, &self.tables, &mut scores);

        let len = list.len;
        let mut legal_moves = 0usize;

        for i in 0..len {
            let mut best_idx = i;
            let mut best_mv_score = scores[i];
            for j in (i + 1)..len {
                if scores[j] > best_mv_score {
                    best_mv_score = scores[j];
                    best_idx = j;
                }
            }
            if best_idx != i {
                list.moves.swap(i, best_idx);
                scores.swap(i, best_idx);
            }
            let mv = list.moves[i];

            if !in_check && mv.is_capture() && !mv.is_promotion() {
                let cap_val = if mv.is_ep() {
                    piece_value(crate::types::PieceType::Pawn)
                } else if let Some(p) = board.mailbox[mv.to_sq().index()] {
                    piece_value(p.piece_type())
                } else {
                    0
                };
                if stand_pat + cap_val + 200 < alpha {
                    continue;
                }
                if !see(board, mv, 0) {
                    continue;
                }
            }

            let moving_piece = board.mailbox[mv.from_sq().index()];
            if !board.make_move(mv) {
                continue;
            }
            self.evaluator.on_make_move(board, mv);
            self.move_stack[ply] = mv;
            self.piece_stack[ply] = moving_piece;
            legal_moves += 1;

            let score = -self.qsearch(board, -beta, -alpha, ply + 1, tm);

            self.evaluator.on_unmake_move(board, mv);
            board.unmake_move(mv);

            if tm.is_stopped() {
                return 0;
            }

            if score >= beta {
                return beta;
            }
            if score > alpha {
                alpha = score;
            }
        }

        if in_check && legal_moves == 0 {
            return -MATE_SCORE + ply as i32;
        }

        alpha
    }
}
