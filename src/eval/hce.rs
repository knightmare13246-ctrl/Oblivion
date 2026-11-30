use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks};
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::eval::Evaluator;
use crate::eval::pawn_hash::{PawnEntry, PawnHashTable};
use crate::eval::pst::{PHASE_WEIGHTS, TaperedScore, piece_pst};
use crate::types::{Color, Move, Piece, PieceType, Square};

const TEMPO_BONUS: i32 = 15;

const PASSED_BONUS: [TaperedScore; 8] = [
    TaperedScore::new(0, 0),
    TaperedScore::new(5, 10),
    TaperedScore::new(10, 18),
    TaperedScore::new(18, 30),
    TaperedScore::new(35, 55),
    TaperedScore::new(65, 95),
    TaperedScore::new(110, 155),
    TaperedScore::new(0, 0),
];

const ISOLATED_PENALTY: TaperedScore = TaperedScore::new(-14, -18);
const DOUBLED_PENALTY: TaperedScore = TaperedScore::new(-11, -20);
const BACKWARD_PENALTY: TaperedScore = TaperedScore::new(-10, -14);
const CONNECTED_BONUS: TaperedScore = TaperedScore::new(12, 10);

const BISHOP_PAIR_BONUS: TaperedScore = TaperedScore::new(30, 50);
const ROOK_OPEN_FILE: TaperedScore = TaperedScore::new(24, 14);
const ROOK_SEMI_OPEN_FILE: TaperedScore = TaperedScore::new(12, 8);
const ROOK_ON_SEVENTH: TaperedScore = TaperedScore::new(18, 32);
const KNIGHT_OUTPOST: TaperedScore = TaperedScore::new(22, 12);

const MOBILITY_BONUS: [TaperedScore; 4] = [
    TaperedScore::new(4, 4), // Knight
    TaperedScore::new(5, 5), // Bishop
    TaperedScore::new(2, 4), // Rook
    TaperedScore::new(1, 2), // Queen
];

#[derive(Copy, Clone, Default)]
struct HceState {
    pst: TaperedScore,
    phase: i32,
    bishops: [u8; 2],
}

pub struct HceEvaluator {
    pawn_table: PawnHashTable,
    stack: Vec<HceState>,
}

impl Default for HceEvaluator {
    fn default() -> Self {
        Self::new()
    }
}

impl HceEvaluator {
    pub fn new() -> Self {
        HceEvaluator {
            pawn_table: PawnHashTable::new(),
            stack: Vec::with_capacity(128),
        }
    }

    #[inline(always)]
    fn add_piece(state: &mut HceState, piece: Piece, sq: Square) {
        let sign = if matches!(piece.color(), Color::White) { 1 } else { -1 };
        let s = piece_pst(piece.piece_type(), piece.color(), sq);
        state.pst.mg += sign * s.mg;
        state.pst.eg += sign * s.eg;
        state.phase += PHASE_WEIGHTS[piece.piece_type().index()];
        if piece.piece_type() == PieceType::Bishop {
            state.bishops[piece.color().index()] += 1;
        }
    }

    #[inline(always)]
    fn sub_piece(state: &mut HceState, piece: Piece, sq: Square) {
        let sign = if matches!(piece.color(), Color::White) { 1 } else { -1 };
        let s = piece_pst(piece.piece_type(), piece.color(), sq);
        state.pst.mg -= sign * s.mg;
        state.pst.eg -= sign * s.eg;
        state.phase -= PHASE_WEIGHTS[piece.piece_type().index()];
        if piece.piece_type() == PieceType::Bishop {
            state.bishops[piece.color().index()] -= 1;
        }
    }
}

#[inline(always)]
fn adjacent_files_mask(file: u8) -> Bitboard {
    let mut m = Bitboard::EMPTY;
    if file > 0 {
        m |= Bitboard::FILES[(file - 1) as usize];
    }
    if file < 7 {
        m |= Bitboard::FILES[(file + 1) as usize];
    }
    m
}

#[inline(always)]
fn front_span(color: Color, sq: Square) -> Bitboard {
    let f = sq.file();
    let r = sq.rank();
    let files = Bitboard::FILES[f as usize] | adjacent_files_mask(f);
    let mut ranks = Bitboard::EMPTY;
    match color {
        Color::White => {
            for rr in (r + 1)..8 {
                ranks |= Bitboard::RANKS[rr as usize];
            }
        }
        Color::Black => {
            for rr in 0..r {
                ranks |= Bitboard::RANKS[rr as usize];
            }
        }
    }
    files & ranks
}

fn evaluate_pawns(board: &Board) -> PawnEntry {
    let w_pawns = board.piece_bb(Color::White, PieceType::Pawn);
    let b_pawns = board.piece_bb(Color::Black, PieceType::Pawn);
    let mut score = TaperedScore::default();
    let mut passed = [Bitboard::EMPTY; 2];

    for color in [Color::White, Color::Black] {
        let us_pawns = if matches!(color, Color::White) {
            w_pawns
        } else {
            b_pawns
        };
        let them_pawns = if matches!(color, Color::White) {
            b_pawns
        } else {
            w_pawns
        };
        let sign = if matches!(color, Color::White) { 1 } else { -1 };
        let mut s = TaperedScore::default();

        for sq in us_pawns {
            let f = sq.file();
            let adj = adjacent_files_mask(f);
            let same_file = Bitboard::FILES[f as usize];

            // Doubled pawn (another friendly pawn ahead on same file)
            let file_pawns = us_pawns & same_file;
            if file_pawns.count() > 1 {
                // Penalize each pawn on a doubled file once (half penalty per pawn or check if one is ahead)
                let ahead_mask = match color {
                    Color::White => Bitboard(!0u64 << ((sq.rank() + 1) * 8).min(63)),
                    Color::Black => Bitboard((1u64 << (sq.rank() * 8)).wrapping_sub(1)),
                };
                if (file_pawns & ahead_mask).is_not_empty() && sq.rank() < 7 {
                    s += DOUBLED_PENALTY;
                }
            }

            // Isolated pawn
            if (us_pawns & adj).is_empty() {
                s += ISOLATED_PENALTY;
            } else {
                // Connected / phalanx or defended by pawn
                let defenders = pawn_attacks(color.flip(), sq) & us_pawns;
                let phalanx = (Bitboard::from_sq(sq).east() | Bitboard::from_sq(sq).west()) & us_pawns;
                if defenders.is_not_empty() || phalanx.is_not_empty() {
                    s += CONNECTED_BONUS;
                } else {
                    // Backward: no friendly pawns behind on adjacent files and stop square controlled by enemy pawn
                    let behind_adj = match color {
                        Color::White => adj & Bitboard((1u64 << ((sq.rank() + 1) * 8)).wrapping_sub(1)),
                        Color::Black => adj & Bitboard(!0u64 << (sq.rank() * 8)),
                    };
                    if (us_pawns & behind_adj).is_empty() {
                        let stop_sq = match color {
                            Color::White => Square::new(sq.0 + 8),
                            Color::Black => Square::new(sq.0 - 8),
                        };
                        if (pawn_attacks(color, stop_sq) & them_pawns).is_not_empty() {
                            s += BACKWARD_PENALTY;
                        }
                    }
                }
            }

            // Passed pawn
            if (front_span(color, sq) & them_pawns).is_empty() {
                let rel_rank = sq.relative_rank(color) as usize;
                s += PASSED_BONUS[rel_rank];
                passed[color.index()] |= Bitboard::from_sq(sq);
            }
        }

        score.mg += sign * s.mg;
        score.eg += sign * s.eg;
    }

    PawnEntry {
        key: board.pawn_key,
        score,
        passed,
    }
}

impl Evaluator for HceEvaluator {
    fn on_refresh(&mut self, board: &Board) {
        self.stack.clear();
        let mut state = HceState::default();
        for color in [Color::White, Color::Black] {
            for pt in PieceType::ALL {
                let bb = board.piece_bb(color, pt);
                for sq in bb {
                    Self::add_piece(&mut state, Piece::new(color, pt), sq);
                }
            }
        }
        self.stack.push(state);
    }

    fn on_make_move(&mut self, board: &Board, mv: Move) {
        if self.stack.is_empty() {
            self.on_refresh(board);
            return;
        }
        let mut state = *self.stack.last().unwrap();
        let us = board.side_to_move.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();

        let moving = if mv.promo_piece().is_some() {
            Piece::new(us, PieceType::Pawn)
        } else {
            board.mailbox[to.index()].unwrap()
        };

        Self::sub_piece(&mut state, moving, from);
        if let Some(promo_pt) = mv.promo_piece() {
            Self::add_piece(&mut state, Piece::new(us, promo_pt), to);
        } else {
            Self::add_piece(&mut state, moving, to);
        }

        if let Some(cap) = board.state_stack.last().and_then(|s| s.captured_piece) {
            let cap_sq = if mv.is_ep() {
                match us {
                    Color::White => Square::new(to.0 - 8),
                    Color::Black => Square::new(to.0 + 8),
                }
            } else {
                to
            };
            Self::sub_piece(&mut state, cap, cap_sq);
        }

        if mv.is_castle() {
            let (r_from, r_to) = match (us, mv.flags()) {
                (Color::White, Move::KING_CASTLE) => (Square::H1, Square::F1),
                (Color::White, Move::QUEEN_CASTLE) => (Square::A1, Square::D1),
                (Color::Black, Move::KING_CASTLE) => (Square::H8, Square::F8),
                (Color::Black, Move::QUEEN_CASTLE) => (Square::A8, Square::D8),
                _ => unreachable!(),
            };
            let rook = Piece::new(us, PieceType::Rook);
            Self::sub_piece(&mut state, rook, r_from);
            Self::add_piece(&mut state, rook, r_to);
        }

        self.stack.push(state);
    }

    fn on_unmake_move(&mut self, _board: &Board, _mv: Move) {
        self.stack.pop();
    }

    fn evaluate(&mut self, board: &Board) -> i32 {
        if self.stack.is_empty() {
            self.on_refresh(board);
        }
        let state = *self.stack.last().unwrap();
        let mut total = state.pst;
        let phase = state.phase;

        if state.bishops[0] >= 2 {
            total += BISHOP_PAIR_BONUS;
        }
        if state.bishops[1] >= 2 {
            total -= BISHOP_PAIR_BONUS;
        }

        // 2. Pawn Structure (cached)
        let pawn_entry = if let Some(e) = self.pawn_table.probe(board.pawn_key) {
            *e
        } else {
            let e = evaluate_pawns(board);
            self.pawn_table.store(e);
            e
        };
        total += pawn_entry.score;

        // 3. Dynamic Passed Pawn (blocked vs free path + king proximity in EG)
        let w_king = board.king_square(Color::White);
        let b_king = board.king_square(Color::Black);
        for color in [Color::White, Color::Black] {
            let sign = if matches!(color, Color::White) { 1 } else { -1 };
            let our_king = if matches!(color, Color::White) { w_king } else { b_king };
            let enemy_king = if matches!(color, Color::White) { b_king } else { w_king };
            let us_passed = pawn_entry.passed[color.index()];
            let us_rooks = board.piece_bb(color, PieceType::Rook);
            let them_rooks = board.piece_bb(color.flip(), PieceType::Rook);
            for sq in us_passed {
                let stop_sq = match color {
                    Color::White => Square::new(sq.0 + 8),
                    Color::Black => Square::new(sq.0 - 8),
                };
                if !board.all_occ.contains(stop_sq) {
                    total.mg += sign * 6;
                    total.eg += sign * 14;
                }
                if (us_passed & adjacent_files_mask(sq.file())).is_not_empty() {
                    total.mg += sign * 8;
                    total.eg += sign * (18 + sq.relative_rank(color) as i32 * 2);
                }
                let file_mask = Bitboard::FILES[sq.file() as usize];
                let behind_mask = match color {
                    Color::White => {
                        if sq.rank() > 0 {
                            Bitboard((1u64 << (sq.rank() * 8)).wrapping_sub(1)) & file_mask
                        } else {
                            Bitboard::EMPTY
                        }
                    }
                    Color::Black => {
                        if sq.rank() < 7 {
                            Bitboard(!0u64 << ((sq.rank() + 1) * 8)) & file_mask
                        } else {
                            Bitboard::EMPTY
                        }
                    }
                };
                if (us_rooks & behind_mask).is_not_empty() {
                    total.mg += sign * 6;
                    total.eg += sign * 14;
                }
                if (them_rooks & behind_mask).is_not_empty() {
                    total.mg -= sign * 4;
                    total.eg -= sign * 10;
                }
                let dist_us = (our_king.rank() as i32 - stop_sq.rank() as i32)
                    .abs()
                    .max((our_king.file() as i32 - stop_sq.file() as i32).abs());
                let dist_them = (enemy_king.rank() as i32 - stop_sq.rank() as i32)
                    .abs()
                    .max((enemy_king.file() as i32 - stop_sq.file() as i32).abs());
                total.eg += sign * (dist_them * 5 - dist_us * 3);
            }
        }

        // 4. Mobility, Outposts, Rooks & King Safety
        let w_pawns = board.piece_bb(Color::White, PieceType::Pawn);
        let b_pawns = board.piece_bb(Color::Black, PieceType::Pawn);
        let all_pawns = w_pawns | b_pawns;
        let occ = board.all_occ;

        let w_pawn_att = w_pawns.north_east() | w_pawns.north_west();
        let b_pawn_att = b_pawns.south_east() | b_pawns.south_west();

        for color in [Color::White, Color::Black] {
            let sign = if matches!(color, Color::White) { 1 } else { -1 };
            let us_pawns = if matches!(color, Color::White) { w_pawns } else { b_pawns };
            let them_pawns = if matches!(color, Color::White) { b_pawns } else { w_pawns };
            let enemy_pawn_att = if matches!(color, Color::White) { b_pawn_att } else { w_pawn_att };
            let mobility_area = !(board.occupancy[color.index()] | enemy_pawn_att);

            let enemy_king = board.king_square(color.flip());
            let enemy_king_zone = king_attacks(enemy_king) | Bitboard::from_sq(enemy_king);
            let mut attack_units = 0i32;
            let mut attackers = 0i32;

            let mut c_score = TaperedScore::default();

            // Knights + Outposts
            for sq in board.piece_bb(color, PieceType::Knight) {
                let att = knight_attacks(sq);
                let mob = (att & mobility_area).count() as i32;
                c_score += MOBILITY_BONUS[0].scale(mob);
                if (att & enemy_king_zone).is_not_empty() {
                    attack_units += 3;
                    attackers += 1;
                }
                let rel_rank = sq.relative_rank(color);
                if (3..=5).contains(&rel_rank)
                    && (pawn_attacks(color.flip(), sq) & us_pawns).is_not_empty()
                {
                    let adj_front = front_span(color, sq) & adjacent_files_mask(sq.file());
                    if (adj_front & them_pawns).is_empty() {
                        c_score += KNIGHT_OUTPOST;
                    }
                }
            }

            // Bishops
            for sq in board.piece_bb(color, PieceType::Bishop) {
                let att = bishop_attacks(sq, occ);
                let mob = (att & mobility_area).count() as i32;
                c_score += MOBILITY_BONUS[1].scale(mob);
                if (att & enemy_king_zone).is_not_empty() {
                    attack_units += 3;
                    attackers += 1;
                }
            }

            // Rooks + Open/Semi-open files + 7th rank
            for sq in board.piece_bb(color, PieceType::Rook) {
                let att = rook_attacks(sq, occ);
                let mob = (att & mobility_area).count() as i32;
                c_score += MOBILITY_BONUS[2].scale(mob);
                if (att & enemy_king_zone).is_not_empty() {
                    attack_units += 4;
                    attackers += 1;
                }
                let file_mask = Bitboard::FILES[sq.file() as usize];
                if (file_mask & all_pawns).is_empty() {
                    c_score += ROOK_OPEN_FILE;
                } else if (file_mask & us_pawns).is_empty() {
                    c_score += ROOK_SEMI_OPEN_FILE;
                }
                if sq.relative_rank(color) == 6 {
                    c_score += ROOK_ON_SEVENTH;
                }
            }

            // Queens
            for sq in board.piece_bb(color, PieceType::Queen) {
                let att = queen_attacks(sq, occ);
                let mob = (att & mobility_area).count() as i32;
                c_score += MOBILITY_BONUS[3].scale(mob);
                if (att & enemy_king_zone).is_not_empty() {
                    attack_units += 6;
                    attackers += 1;
                }
            }

            // King Attack Units (quadratic danger, scaled up when 2+ attackers coordinate)
            if attack_units > 0 {
                let danger = if attackers >= 2 {
                    (attack_units * attack_units * 2 / 3).min(480)
                } else {
                    (attack_units * attack_units / 4).min(450)
                };
                c_score.mg += danger;
            }

            // Pawn threats (pawns attacking enemy non-pawn, non-king pieces)
            let us_pawn_att = if matches!(color, Color::White) { w_pawn_att } else { b_pawn_att };
            let enemy = color.flip();
            let enemy_targets = board.occupancy[enemy.index()]
                ^ board.piece_bb(enemy, PieceType::Pawn)
                ^ board.piece_bb(enemy, PieceType::King);
            let pawn_threats = (us_pawn_att & enemy_targets).count() as i32;
            c_score += TaperedScore::new(10, 6).scale(pawn_threats);

            // Blocked central d/e pawns on home rank (prevents cramping moves like 3...Bd6)
            let (d_home, d_stop, e_home, e_stop) = match color {
                Color::White => (
                    Square::new(11),
                    Square::new(19),
                    Square::new(12),
                    Square::new(20),
                ),
                Color::Black => (
                    Square::new(51),
                    Square::new(43),
                    Square::new(52),
                    Square::new(44),
                ),
            };
            let our_non_pawns = board.occupancy[color.index()] ^ us_pawns;
            if us_pawns.contains(d_home) && our_non_pawns.contains(d_stop) {
                c_score.mg -= 18;
            }
            if us_pawns.contains(e_home) && our_non_pawns.contains(e_stop) {
                c_score.mg -= 18;
            }

            // Own King Pawn Shield / Exposed King Penalty (midgame)
            let our_king = board.king_square(color);
            let k_file = our_king.file();
            let k_rel_rank = our_king.relative_rank(color);
            let enemy_has_queen = board.piece_bb(enemy, PieceType::Queen).is_not_empty();
            if k_rel_rank <= 1 && (k_file <= 2 || k_file >= 5) {
                let shield_files = Bitboard::FILES[k_file as usize] | adjacent_files_mask(k_file);
                let (rank2, rank3, rank4, rank5) = match color {
                    Color::White => (Bitboard::RANK_2, Bitboard::RANK_3, Bitboard::RANK_4, Bitboard::RANK_5),
                    Color::Black => (Bitboard::RANK_7, Bitboard::RANK_6, Bitboard::RANK_5, Bitboard::RANK_4),
                };
                let r2_count = (us_pawns & shield_files & rank2).count() as i32;
                let r3_count = (us_pawns & shield_files & rank3).count() as i32;
                c_score.mg += r2_count * 16 + r3_count * 8;

                let mut missing_shield = 0i32;
                for f in k_file.saturating_sub(1)..=(k_file + 1).min(7) {
                    let fm = Bitboard::FILES[f as usize];
                    let shield_empty = (fm & us_pawns & (rank2 | rank3)).is_empty();
                    if (fm & us_pawns).is_empty() {
                        c_score.mg -= if (fm & them_pawns).is_empty() {
                            if enemy_has_queen { 34 } else { 24 }
                        } else {
                            12
                        };
                        missing_shield += 1;
                    } else if shield_empty {
                        c_score.mg -= if enemy_has_queen { 16 } else { 12 };
                        missing_shield += 1;
                    }
                    // Enemy pawn storm toward castled king
                    if (fm & them_pawns & rank3).is_not_empty() {
                        c_score.mg -= if shield_empty { 24 } else { 14 };
                    } else if (fm & them_pawns & rank4).is_not_empty() {
                        c_score.mg -= if shield_empty { 16 } else { 10 };
                    } else if (fm & them_pawns & rank5).is_not_empty() {
                        c_score.mg -= 5;
                    }
                }
                if missing_shield > 0 && enemy_has_queen {
                    c_score.mg -= missing_shield * missing_shield * 8;
                }
            } else if k_rel_rank <= 1 {
                // Uncastled central king (d/e files)
                c_score.mg -= 20;
                if k_rel_rank == 1 {
                    c_score.mg -= 14;
                }
                let k_fm = Bitboard::FILES[k_file as usize];
                if (k_fm & us_pawns).is_empty() {
                    c_score.mg -= if (k_fm & them_pawns).is_empty() { 22 } else { 12 };
                }
            } else {
                c_score.mg -= (k_rel_rank as i32 - 1) * 24;
            }

            total.mg += sign * c_score.mg;
            total.eg += sign * c_score.eg;
        }

        let eval = total.taper(phase);
        let stm_eval = match board.side_to_move {
            Color::White => eval,
            Color::Black => -eval,
        };
        stm_eval + TEMPO_BONUS
    }
}
