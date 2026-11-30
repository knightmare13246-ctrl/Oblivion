use crate::attacks::{bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks};
use crate::bitboard::Bitboard;
use crate::types::{
    CASTLE_BK, CASTLE_BQ, CASTLE_WK, CASTLE_WQ, Color, Move, Piece, PieceType, Square,
};
use crate::zobrist::zobrist;

pub const STARTPOS_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQK2R w KQkq - 0 1";
// Note: standard startpos is RNBQKBNR! Let's define STARTPOS_FEN accurately:
pub const STANDARD_STARTPOS_FEN: &str =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const CASTLING_MASK: [u8; 64] = {
    let mut m = [0x0Fu8; 64];
    m[0] &= !CASTLE_WQ; // a1
    m[4] &= !(CASTLE_WK | CASTLE_WQ); // e1
    m[7] &= !CASTLE_WK; // h1
    m[56] &= !CASTLE_BQ; // a8
    m[60] &= !(CASTLE_BK | CASTLE_BQ); // e8
    m[63] &= !CASTLE_BK; // h8
    m
};

#[derive(Copy, Clone, Debug)]
pub struct StateInfo {
    pub castling_rights: u8,
    pub ep_square: Option<Square>,
    pub halfmove_clock: u8,
    pub captured_piece: Option<Piece>,
    pub zobrist_key: u64,
    pub pawn_key: u64,
}

#[derive(Clone)]
pub struct Board {
    pub pieces: [[Bitboard; 6]; 2],
    pub occupancy: [Bitboard; 2],
    pub all_occ: Bitboard,
    pub mailbox: [Option<Piece>; 64],
    pub side_to_move: Color,
    pub castling_rights: u8,
    pub ep_square: Option<Square>,
    pub halfmove_clock: u8,
    pub fullmove_number: u16,
    pub zobrist_key: u64,
    pub pawn_key: u64,
    pub state_stack: Vec<StateInfo>,
    pub key_history: Vec<u64>,
}

impl Board {
    pub fn startpos() -> Self {
        Self::from_fen(STANDARD_STARTPOS_FEN).expect("valid startpos FEN")
    }

    pub fn empty() -> Self {
        Board {
            pieces: [[Bitboard::EMPTY; 6]; 2],
            occupancy: [Bitboard::EMPTY; 2],
            all_occ: Bitboard::EMPTY,
            mailbox: [None; 64],
            side_to_move: Color::White,
            castling_rights: 0,
            ep_square: None,
            halfmove_clock: 0,
            fullmove_number: 1,
            zobrist_key: 0,
            pawn_key: 0,
            state_stack: Vec::with_capacity(256),
            key_history: Vec::with_capacity(256),
        }
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("FEN must have at least 4 fields".into());
        }

        let mut board = Self::empty();
        let mut rank: i32 = 7;
        let mut file: i32 = 0;

        for ch in parts[0].chars() {
            match ch {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => {
                    file += (ch as u8 - b'0') as i32;
                }
                _ => {
                    if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                        return Err("Invalid square in FEN".into());
                    }
                    let piece = Piece::from_char(ch)
                        .ok_or_else(|| format!("Invalid piece char '{ch}' in FEN"))?;
                    let sq = Square::from_rf(rank as u8, file as u8);
                    board.put_piece(piece, sq);
                    file += 1;
                }
            }
        }

        board.side_to_move = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("Invalid side to move in FEN".into()),
        };

        if parts[2] != "-" {
            for ch in parts[2].chars() {
                match ch {
                    'K' => board.castling_rights |= CASTLE_WK,
                    'Q' => board.castling_rights |= CASTLE_WQ,
                    'k' => board.castling_rights |= CASTLE_BK,
                    'q' => board.castling_rights |= CASTLE_BQ,
                    _ => return Err("Invalid castling char in FEN".into()),
                }
            }
        }

        board.ep_square = if parts[3] == "-" {
            None
        } else {
            Some(Square::from_uci(parts[3]).ok_or("Invalid ep square in FEN")?)
        };

        board.halfmove_clock = parts.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        board.fullmove_number = parts.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);

        board.recompute_hashes();
        board.key_history.push(board.zobrist_key);
        Ok(board)
    }

    pub fn to_fen(&self) -> String {
        let mut fen = String::with_capacity(64);
        for r in (0..8).rev() {
            let mut empty = 0;
            for f in 0..8 {
                let sq = Square::from_rf(r, f);
                if let Some(p) = self.mailbox[sq.index()] {
                    if empty > 0 {
                        fen.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    fen.push(p.to_char());
                } else {
                    empty += 1;
                }
            }
            if empty > 0 {
                fen.push((b'0' + empty) as char);
            }
            if r > 0 {
                fen.push('/');
            }
        }
        fen.push(' ');
        fen.push(if matches!(self.side_to_move, Color::White) {
            'w'
        } else {
            'b'
        });
        fen.push(' ');
        if self.castling_rights == 0 {
            fen.push('-');
        } else {
            if (self.castling_rights & CASTLE_WK) != 0 {
                fen.push('K');
            }
            if (self.castling_rights & CASTLE_WQ) != 0 {
                fen.push('Q');
            }
            if (self.castling_rights & CASTLE_BK) != 0 {
                fen.push('k');
            }
            if (self.castling_rights & CASTLE_BQ) != 0 {
                fen.push('q');
            }
        }
        fen.push(' ');
        match self.ep_square {
            Some(sq) => fen.push_str(&sq.to_uci()),
            None => fen.push('-'),
        }
        fen.push_str(&format!(" {} {}", self.halfmove_clock, self.fullmove_number));
        fen
    }

    #[inline(always)]
    pub fn piece_bb(&self, color: Color, pt: PieceType) -> Bitboard {
        self.pieces[color.index()][pt.index()]
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Square {
        self.pieces[color.index()][PieceType::King.index()].lsb()
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let c = color.index();
        (self.pieces[c][PieceType::Knight.index()]
            | self.pieces[c][PieceType::Bishop.index()]
            | self.pieces[c][PieceType::Rook.index()]
            | self.pieces[c][PieceType::Queen.index()])
        .is_not_empty()
    }

    #[inline(always)]
    fn put_piece(&mut self, piece: Piece, sq: Square) {
        let bb = Bitboard::from_sq(sq);
        let c = piece.color().index();
        let pt = piece.piece_type().index();
        self.pieces[c][pt] |= bb;
        self.occupancy[c] |= bb;
        self.all_occ |= bb;
        self.mailbox[sq.index()] = Some(piece);
    }

    #[inline(always)]
    fn remove_piece(&mut self, piece: Piece, sq: Square) {
        let bb = Bitboard::from_sq(sq);
        let c = piece.color().index();
        let pt = piece.piece_type().index();
        self.pieces[c][pt] &= !bb;
        self.occupancy[c] &= !bb;
        self.all_occ &= !bb;
        self.mailbox[sq.index()] = None;
    }

    #[inline(always)]
    fn move_piece(&mut self, piece: Piece, from: Square, to: Square) {
        let mask = Bitboard::from_sq(from) | Bitboard::from_sq(to);
        let c = piece.color().index();
        let pt = piece.piece_type().index();
        self.pieces[c][pt] ^= mask;
        self.occupancy[c] ^= mask;
        self.all_occ ^= mask;
        self.mailbox[from.index()] = None;
        self.mailbox[to.index()] = Some(piece);
    }

    pub fn recompute_hashes(&mut self) {
        let z = zobrist();
        let mut key = 0u64;
        let mut pkey = 0u64;
        for sq_idx in 0..64 {
            if let Some(piece) = self.mailbox[sq_idx] {
                let k = z.pieces[piece.index()][sq_idx];
                key ^= k;
                if piece.piece_type() == PieceType::Pawn {
                    pkey ^= k;
                }
            }
        }
        if matches!(self.side_to_move, Color::Black) {
            key ^= z.side;
        }
        key ^= z.castling[self.castling_rights as usize];
        if let Some(ep) = self.ep_square {
            key ^= z.ep[ep.file() as usize];
        }
        self.zobrist_key = key;
        self.pawn_key = pkey;
    }

    #[inline(always)]
    pub fn is_square_attacked(&self, sq: Square, by_color: Color) -> bool {
        let c = by_color.index();
        let occ = self.all_occ;

        if (pawn_attacks(by_color.flip(), sq) & self.pieces[c][PieceType::Pawn.index()])
            .is_not_empty()
        {
            return true;
        }
        if (knight_attacks(sq) & self.pieces[c][PieceType::Knight.index()]).is_not_empty() {
            return true;
        }
        if (king_attacks(sq) & self.pieces[c][PieceType::King.index()]).is_not_empty() {
            return true;
        }
        let queens = self.pieces[c][PieceType::Queen.index()];
        if (bishop_attacks(sq, occ) & (self.pieces[c][PieceType::Bishop.index()] | queens))
            .is_not_empty()
        {
            return true;
        }
        if (rook_attacks(sq, occ) & (self.pieces[c][PieceType::Rook.index()] | queens))
            .is_not_empty()
        {
            return true;
        }
        false
    }

    #[inline(always)]
    pub fn is_in_check(&self, color: Color) -> bool {
        self.is_square_attacked(self.king_square(color), color.flip())
    }

    pub fn attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let w_pawns = self.pieces[Color::White.index()][PieceType::Pawn.index()];
        let b_pawns = self.pieces[Color::Black.index()][PieceType::Pawn.index()];
        let knights = self.pieces[0][PieceType::Knight.index()]
            | self.pieces[1][PieceType::Knight.index()];
        let kings =
            self.pieces[0][PieceType::King.index()] | self.pieces[1][PieceType::King.index()];
        let bishops_queens = self.pieces[0][PieceType::Bishop.index()]
            | self.pieces[1][PieceType::Bishop.index()]
            | self.pieces[0][PieceType::Queen.index()]
            | self.pieces[1][PieceType::Queen.index()];
        let rooks_queens = self.pieces[0][PieceType::Rook.index()]
            | self.pieces[1][PieceType::Rook.index()]
            | self.pieces[0][PieceType::Queen.index()]
            | self.pieces[1][PieceType::Queen.index()];

        (pawn_attacks(Color::Black, sq) & w_pawns)
            | (pawn_attacks(Color::White, sq) & b_pawns)
            | (knight_attacks(sq) & knights)
            | (king_attacks(sq) & kings)
            | (bishop_attacks(sq, occ) & bishops_queens)
            | (rook_attacks(sq, occ) & rooks_queens)
    }

    /// Applies a pseudo-legal move. Returns `false` (and immediately undoes) if the move
    /// leaves the moving side's king in check.
    pub fn make_move(&mut self, mv: Move) -> bool {
        let z = zobrist();
        let us = self.side_to_move;
        let them = us.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();
        let moving = self.mailbox[from.index()].expect("no piece on from square");

        let mut captured = if mv.is_ep() {
            let cap_sq = match us {
                Color::White => Square::new(to.0 - 8),
                Color::Black => Square::new(to.0 + 8),
            };
            self.mailbox[cap_sq.index()]
        } else {
            self.mailbox[to.index()]
        };

        self.state_stack.push(StateInfo {
            castling_rights: self.castling_rights,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            captured_piece: captured,
            zobrist_key: self.zobrist_key,
            pawn_key: self.pawn_key,
        });

        let mut key = self.zobrist_key;
        let mut pkey = self.pawn_key;

        if let Some(ep) = self.ep_square {
            key ^= z.ep[ep.file() as usize];
        }
        key ^= z.castling[self.castling_rights as usize];

        self.ep_square = None;
        if moving.piece_type() == PieceType::Pawn || mv.is_capture() {
            self.halfmove_clock = 0;
        } else {
            self.halfmove_clock = self.halfmove_clock.saturating_add(1);
        }

        // Remove captured piece if any
        if let Some(cap) = captured.take() {
            let cap_sq = if mv.is_ep() {
                match us {
                    Color::White => Square::new(to.0 - 8),
                    Color::Black => Square::new(to.0 + 8),
                }
            } else {
                to
            };
            self.remove_piece(cap, cap_sq);
            let k = z.pieces[cap.index()][cap_sq.index()];
            key ^= k;
            if cap.piece_type() == PieceType::Pawn {
                pkey ^= k;
            }
        }

        // Move piece (and handle promotion)
        if let Some(promo_pt) = mv.promo_piece() {
            self.remove_piece(moving, from);
            let promo_piece = Piece::new(us, promo_pt);
            self.put_piece(promo_piece, to);
            let k_from = z.pieces[moving.index()][from.index()];
            key ^= k_from ^ z.pieces[promo_piece.index()][to.index()];
            pkey ^= k_from;
        } else {
            self.move_piece(moving, from, to);
            let k = z.pieces[moving.index()][from.index()] ^ z.pieces[moving.index()][to.index()];
            key ^= k;
            if moving.piece_type() == PieceType::Pawn {
                pkey ^= k;
            }
        }

        // Handle castling rook movement
        if mv.is_castle() {
            let (r_from, r_to) = match (us, mv.flags()) {
                (Color::White, Move::KING_CASTLE) => (Square::H1, Square::F1),
                (Color::White, Move::QUEEN_CASTLE) => (Square::A1, Square::D1),
                (Color::Black, Move::KING_CASTLE) => (Square::H8, Square::F8),
                (Color::Black, Move::QUEEN_CASTLE) => (Square::A8, Square::D8),
                _ => unreachable!(),
            };
            let rook = Piece::new(us, PieceType::Rook);
            self.move_piece(rook, r_from, r_to);
            key ^= z.pieces[rook.index()][r_from.index()] ^ z.pieces[rook.index()][r_to.index()];
        }

        // Handle double pawn push EP square
        if mv.is_double_push() {
            let ep_sq = match us {
                Color::White => Square::new(from.0 + 8),
                Color::Black => Square::new(from.0 - 8),
            };
            self.ep_square = Some(ep_sq);
            key ^= z.ep[ep_sq.file() as usize];
        }

        self.castling_rights &= CASTLING_MASK[from.index()] & CASTLING_MASK[to.index()];
        key ^= z.castling[self.castling_rights as usize];

        self.side_to_move = them;
        key ^= z.side;
        if matches!(us, Color::Black) {
            self.fullmove_number += 1;
        }

        self.zobrist_key = key;
        self.pawn_key = pkey;
        self.key_history.push(key);

        if self.is_in_check(us) {
            self.unmake_move(mv);
            return false;
        }
        true
    }

    pub fn unmake_move(&mut self, mv: Move) {
        let st = self.state_stack.pop().expect("empty state stack");
        self.key_history.pop();

        let them = self.side_to_move;
        let us = them.flip();
        self.side_to_move = us;
        if matches!(us, Color::Black) {
            self.fullmove_number -= 1;
        }

        let from = mv.from_sq();
        let to = mv.to_sq();

        if mv.is_castle() {
            let (r_from, r_to) = match (us, mv.flags()) {
                (Color::White, Move::KING_CASTLE) => (Square::H1, Square::F1),
                (Color::White, Move::QUEEN_CASTLE) => (Square::A1, Square::D1),
                (Color::Black, Move::KING_CASTLE) => (Square::H8, Square::F8),
                (Color::Black, Move::QUEEN_CASTLE) => (Square::A8, Square::D8),
                _ => unreachable!(),
            };
            let rook = Piece::new(us, PieceType::Rook);
            self.move_piece(rook, r_to, r_from);
        }

        if let Some(promo_pt) = mv.promo_piece() {
            let promo_piece = Piece::new(us, promo_pt);
            self.remove_piece(promo_piece, to);
            self.put_piece(Piece::new(us, PieceType::Pawn), from);
        } else {
            let moving = self.mailbox[to.index()].expect("no piece on to square");
            self.move_piece(moving, to, from);
        }

        if let Some(cap) = st.captured_piece {
            let cap_sq = if mv.is_ep() {
                match us {
                    Color::White => Square::new(to.0 - 8),
                    Color::Black => Square::new(to.0 + 8),
                }
            } else {
                to
            };
            self.put_piece(cap, cap_sq);
        }

        self.castling_rights = st.castling_rights;
        self.ep_square = st.ep_square;
        self.halfmove_clock = st.halfmove_clock;
        self.zobrist_key = st.zobrist_key;
        self.pawn_key = st.pawn_key;
    }

    pub fn make_null_move(&mut self) {
        let z = zobrist();
        self.state_stack.push(StateInfo {
            castling_rights: self.castling_rights,
            ep_square: self.ep_square,
            halfmove_clock: self.halfmove_clock,
            captured_piece: None,
            zobrist_key: self.zobrist_key,
            pawn_key: self.pawn_key,
        });
        let mut key = self.zobrist_key ^ z.side;
        if let Some(ep) = self.ep_square {
            key ^= z.ep[ep.file() as usize];
        }
        self.ep_square = None;
        self.halfmove_clock = self.halfmove_clock.saturating_add(1);
        self.side_to_move = self.side_to_move.flip();
        self.zobrist_key = key;
        self.key_history.push(key);
    }

    pub fn unmake_null_move(&mut self) {
        let st = self.state_stack.pop().expect("empty state stack");
        self.key_history.pop();
        self.side_to_move = self.side_to_move.flip();
        self.ep_square = st.ep_square;
        self.halfmove_clock = st.halfmove_clock;
        self.zobrist_key = st.zobrist_key;
    }

    pub fn is_repetition(&self) -> bool {
        let len = self.key_history.len();
        if len < 5 || self.halfmove_clock < 4 {
            return false;
        }
        let limit = (self.halfmove_clock as usize).min(len - 1);
        let cur = self.zobrist_key;
        let mut i = 2;
        while i <= limit {
            if self.key_history[len - 1 - i] == cur {
                return true;
            }
            i += 2;
        }
        false
    }

    pub fn is_insufficient_material(&self) -> bool {
        let pawns = self.pieces[0][PieceType::Pawn.index()]
            | self.pieces[1][PieceType::Pawn.index()];
        let rooks = self.pieces[0][PieceType::Rook.index()]
            | self.pieces[1][PieceType::Rook.index()];
        let queens = self.pieces[0][PieceType::Queen.index()]
            | self.pieces[1][PieceType::Queen.index()];
        if (pawns | rooks | queens).is_not_empty() {
            return false;
        }
        let w_minors = (self.pieces[0][PieceType::Knight.index()]
            | self.pieces[0][PieceType::Bishop.index()])
        .count();
        let b_minors = (self.pieces[1][PieceType::Knight.index()]
            | self.pieces[1][PieceType::Bishop.index()])
        .count();
        w_minors <= 1 && b_minors <= 1
    }

    /// Mirrors the board vertically and flips all piece colors (used for eval symmetry tests).
    pub fn mirror_vertical_and_flip_colors(&self) -> Self {
        let mut b = Self::empty();
        for sq_idx in 0..64 {
            if let Some(p) = self.mailbox[sq_idx] {
                let flipped = Piece::new(p.color().flip(), p.piece_type());
                b.put_piece(flipped, Square::new(sq_idx as u8).mirror_vertical());
            }
        }
        b.side_to_move = self.side_to_move.flip();
        let mut cr = 0u8;
        if (self.castling_rights & CASTLE_WK) != 0 {
            cr |= CASTLE_BK;
        }
        if (self.castling_rights & CASTLE_WQ) != 0 {
            cr |= CASTLE_BQ;
        }
        if (self.castling_rights & CASTLE_BK) != 0 {
            cr |= CASTLE_WK;
        }
        if (self.castling_rights & CASTLE_BQ) != 0 {
            cr |= CASTLE_WQ;
        }
        b.castling_rights = cr;
        b.ep_square = self.ep_square.map(|sq| sq.mirror_vertical());
        b.halfmove_clock = self.halfmove_clock;
        b.fullmove_number = self.fullmove_number;
        b.recompute_hashes();
        b.key_history.push(b.zobrist_key);
        b
    }
}
