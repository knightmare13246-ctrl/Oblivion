use crate::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
};
use crate::bitboard::Bitboard;
use crate::board::Board;
use crate::types::{
    CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ, Color, Move, PieceType, Square,
};

pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub const fn new() -> Self {
        MoveList {
            moves: [Move::NONE; 256],
            len: 0,
        }
    }

    #[inline(always)]
    pub fn push(&mut self, mv: Move) {
        debug_assert!(self.len < 256);
        self.moves[self.len] = mv;
        self.len += 1;
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

#[inline(always)]
fn push_promotions(list: &mut MoveList, from: Square, to: Square, is_capture: bool) {
    if is_capture {
        list.push(Move::new(from, to, Move::PROMO_CAPTURE_QUEEN));
        list.push(Move::new(from, to, Move::PROMO_CAPTURE_ROOK));
        list.push(Move::new(from, to, Move::PROMO_CAPTURE_BISHOP));
        list.push(Move::new(from, to, Move::PROMO_CAPTURE_KNIGHT));
    } else {
        list.push(Move::new(from, to, Move::PROMO_QUEEN));
        list.push(Move::new(from, to, Move::PROMO_ROOK));
        list.push(Move::new(from, to, Move::PROMO_BISHOP));
        list.push(Move::new(from, to, Move::PROMO_KNIGHT));
    }
}

pub fn generate_pseudo_legal(board: &Board, list: &mut MoveList, captures_only: bool) {
    list.len = 0;
    let us = board.side_to_move;
    let them = us.flip();
    let our_occ = board.occupancy[us.index()];
    let their_occ = board.occupancy[them.index()];
    let all_occ = board.all_occ;
    let empty = !all_occ;

    // 1. Pawns
    let pawns = board.piece_bb(us, PieceType::Pawn);
    let promo_rank = if matches!(us, Color::White) {
        Bitboard::RANK_7
    } else {
        Bitboard::RANK_2
    };
    let start_rank = if matches!(us, Color::White) {
        Bitboard::RANK_2
    } else {
        Bitboard::RANK_7
    };

    let promo_pawns = pawns & promo_rank;
    let non_promo_pawns = pawns & !promo_rank;

    if !captures_only {
        // Single pushes (non-promo)
        let single = if matches!(us, Color::White) {
            non_promo_pawns.north() & empty
        } else {
            non_promo_pawns.south() & empty
        };
        let mut double_candidates = single & if matches!(us, Color::White) {
            Bitboard::RANK_3
        } else {
            Bitboard::RANK_6
        };
        for to in single {
            let from = Square::new(if matches!(us, Color::White) {
                to.0 - 8
            } else {
                to.0 + 8
            });
            list.push(Move::new(from, to, Move::QUIET));
        }
        let _ = start_rank;
        double_candidates = if matches!(us, Color::White) {
            double_candidates.north() & empty
        } else {
            double_candidates.south() & empty
        };
        for to in double_candidates {
            let from = Square::new(if matches!(us, Color::White) {
                to.0 - 16
            } else {
                to.0 + 16
            });
            list.push(Move::new(from, to, Move::DOUBLE_PUSH));
        }
    }

    // Promotion pushes (always include in qsearch? Standard qsearch includes queen promos, or we include all promos in captures_only)
    if promo_pawns.is_not_empty() {
        let promo_pushes = if matches!(us, Color::White) {
            promo_pawns.north() & empty
        } else {
            promo_pawns.south() & empty
        };
        for to in promo_pushes {
            let from = Square::new(if matches!(us, Color::White) {
                to.0 - 8
            } else {
                to.0 + 8
            });
            if captures_only {
                list.push(Move::new(from, to, Move::PROMO_QUEEN));
            } else {
                push_promotions(list, from, to, false);
            }
        }
    }

    // Pawn captures (non-promo & promo)
    for from in non_promo_pawns {
        let caps = pawn_attacks(us, from) & their_occ;
        for to in caps {
            list.push(Move::new(from, to, Move::CAPTURE));
        }
    }
    for from in promo_pawns {
        let caps = pawn_attacks(us, from) & their_occ;
        for to in caps {
            push_promotions(list, from, to, true);
        }
    }

    // En passant
    if let Some(ep_sq) = board.ep_square {
        let ep_attackers = pawn_attacks(them, ep_sq) & pawns;
        for from in ep_attackers {
            list.push(Move::new(from, ep_sq, Move::EP_CAPTURE));
        }
    }

    let target_mask = if captures_only { their_occ } else { !our_occ };

    // 2. Knights
    for from in board.piece_bb(us, PieceType::Knight) {
        let att = knight_attacks(from) & target_mask;
        for to in att {
            let flag = if their_occ.contains(to) {
                Move::CAPTURE
            } else {
                Move::QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 3. Bishops
    for from in board.piece_bb(us, PieceType::Bishop) {
        let att = bishop_attacks(from, all_occ) & target_mask;
        for to in att {
            let flag = if their_occ.contains(to) {
                Move::CAPTURE
            } else {
                Move::QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 4. Rooks
    for from in board.piece_bb(us, PieceType::Rook) {
        let att = rook_attacks(from, all_occ) & target_mask;
        for to in att {
            let flag = if their_occ.contains(to) {
                Move::CAPTURE
            } else {
                Move::QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 5. Queens
    for from in board.piece_bb(us, PieceType::Queen) {
        let att = queen_attacks(from, all_occ) & target_mask;
        for to in att {
            let flag = if their_occ.contains(to) {
                Move::CAPTURE
            } else {
                Move::QUIET
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 6. King
    let k_sq = board.king_square(us);
    let k_att = king_attacks(k_sq) & target_mask;
    for to in k_att {
        let flag = if their_occ.contains(to) {
            Move::CAPTURE
        } else {
            Move::QUIET
        };
        list.push(Move::new(k_sq, to, flag));
    }

    // 7. Castling
    if !captures_only && !board.is_in_check(us) {
        match us {
            Color::White => {
                if (board.castling_rights & CASTLE_WK) != 0
                    && !all_occ.contains(Square::F1)
                    && !all_occ.contains(Square::G1)
                    && !board.is_square_attacked(Square::F1, them)
                    && !board.is_square_attacked(Square::G1, them)
                {
                    list.push(Move::new(Square::E1, Square::G1, Move::KING_CASTLE));
                }
                if (board.castling_rights & CASTLE_WQ) != 0
                    && !all_occ.contains(Square::D1)
                    && !all_occ.contains(Square::C1)
                    && !all_occ.contains(Square::B1)
                    && !board.is_square_attacked(Square::D1, them)
                    && !board.is_square_attacked(Square::C1, them)
                {
                    list.push(Move::new(Square::E1, Square::C1, Move::QUEEN_CASTLE));
                }
            }
            Color::Black => {
                if (board.castling_rights & CASTLE_BK) != 0
                    && !all_occ.contains(Square::F8)
                    && !all_occ.contains(Square::G8)
                    && !board.is_square_attacked(Square::F8, them)
                    && !board.is_square_attacked(Square::G8, them)
                {
                    list.push(Move::new(Square::E8, Square::G8, Move::KING_CASTLE));
                }
                if (board.castling_rights & CASTLE_BQ) != 0
                    && !all_occ.contains(Square::D8)
                    && !all_occ.contains(Square::C8)
                    && !all_occ.contains(Square::B8)
                    && !board.is_square_attacked(Square::D8, them)
                    && !board.is_square_attacked(Square::C8, them)
                {
                    list.push(Move::new(Square::E8, Square::C8, Move::QUEEN_CASTLE));
                }
            }
        }
    }
}

pub fn generate_legal_moves(board: &mut Board, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(board, &mut pseudo, false);
    list.len = 0;
    for &mv in pseudo.as_slice() {
        if board.make_move(mv) {
            board.unmake_move(mv);
            list.push(mv);
        }
    }
}

pub fn perft(board: &mut Board, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut list = MoveList::new();
    generate_pseudo_legal(board, &mut list, false);
    let mut nodes = 0u64;
    for &mv in list.as_slice() {
        if board.make_move(mv) {
            if depth == 1 {
                nodes += 1;
            } else {
                nodes += perft(board, depth - 1);
            }
            board.unmake_move(mv);
        }
    }
    nodes
}

pub fn perft_divide(board: &mut Board, depth: u32) -> u64 {
    let mut list = MoveList::new();
    generate_pseudo_legal(board, &mut list, false);
    let mut total = 0u64;
    for &mv in list.as_slice() {
        if board.make_move(mv) {
            let nodes = if depth <= 1 { 1 } else { perft(board, depth - 1) };
            board.unmake_move(mv);
            println!("{mv}: {nodes}");
            total += nodes;
        }
    }
    total
}
