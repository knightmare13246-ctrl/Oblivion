use std::fs::File;
use std::io::Read;
use std::sync::Arc;

use crate::board::Board;
use crate::eval::Evaluator;
use crate::nnue_format::{
    NNUE_FEATURES, NNUE_HIDDEN, NNUE_QA, NNUE_QB, NNUE_SCALE, ONUE_MAGIC, feature_index,
};
use crate::types::{Color, MAX_PLY, Move, Piece, PieceType, Square};

pub struct NnueNetwork {
    pub ft_weights: Vec<i16>,  // [768 * 256]
    pub ft_bias: [i16; NNUE_HIDDEN],
    pub out_weights: [i16; NNUE_HIDDEN * 2],
    pub out_bias: i32,
}

impl NnueNetwork {
    pub fn load(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("Failed to open {path}: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("Failed to read {path}: {e}"))?;

        Self::from_bytes(&buf)
    }

    pub(crate) fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        let expected_len = 8
            + 4
            + 2
            + 2
            + NNUE_FEATURES * NNUE_HIDDEN * 2
            + NNUE_HIDDEN * 2
            + NNUE_HIDDEN * 2 * 2
            + 4;
        if buf.len() != expected_len {
            return Err(format!(
                "Invalid .onue size: got {}, expected {}",
                buf.len(),
                expected_len
            ));
        }
        if &buf[0..8] != ONUE_MAGIC {
            return Err("Invalid .onue magic header".into());
        }

        let hidden = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        if hidden != NNUE_HIDDEN {
            return Err(format!("Unsupported hidden size: {hidden}"));
        }

        let mut offset = 16usize;
        let mut read_i16 = || {
            let v = i16::from_le_bytes(buf[offset..offset + 2].try_into().unwrap());
            offset += 2;
            v
        };

        let mut ft_weights = Vec::with_capacity(NNUE_FEATURES * NNUE_HIDDEN);
        for _ in 0..(NNUE_FEATURES * NNUE_HIDDEN) {
            ft_weights.push(read_i16());
        }
        let mut ft_bias = [0i16; NNUE_HIDDEN];
        for b in &mut ft_bias {
            *b = read_i16();
        }
        let mut out_weights = [0i16; NNUE_HIDDEN * 2];
        for w in &mut out_weights {
            *w = read_i16();
        }
        let out_bias = i32::from_le_bytes(buf[offset..offset + 4].try_into().unwrap());

        Ok(NnueNetwork {
            ft_weights,
            ft_bias,
            out_weights,
            out_bias,
        })
    }
}

pub struct NnueEvaluator {
    net: Arc<NnueNetwork>,
    acc_stack: Vec<[[i16; NNUE_HIDDEN]; 2]>,
}

impl NnueEvaluator {
    pub fn new(net: Arc<NnueNetwork>) -> Self {
        NnueEvaluator {
            net,
            acc_stack: Vec::with_capacity(MAX_PLY + 4),
        }
    }

    #[inline(always)]
    fn add_feature(&self, acc: &mut [[i16; NNUE_HIDDEN]; 2], piece: Piece, sq: Square) {
        let w_idx = feature_index(Color::White, piece, sq) * NNUE_HIDDEN;
        let b_idx = feature_index(Color::Black, piece, sq) * NNUE_HIDDEN;
        let w_row = &self.net.ft_weights[w_idx..w_idx + NNUE_HIDDEN];
        let b_row = &self.net.ft_weights[b_idx..b_idx + NNUE_HIDDEN];
        for j in 0..NNUE_HIDDEN {
            acc[0][j] = acc[0][j].saturating_add(w_row[j]);
            acc[1][j] = acc[1][j].saturating_add(b_row[j]);
        }
    }

    #[inline(always)]
    fn sub_feature(&self, acc: &mut [[i16; NNUE_HIDDEN]; 2], piece: Piece, sq: Square) {
        let w_idx = feature_index(Color::White, piece, sq) * NNUE_HIDDEN;
        let b_idx = feature_index(Color::Black, piece, sq) * NNUE_HIDDEN;
        let w_row = &self.net.ft_weights[w_idx..w_idx + NNUE_HIDDEN];
        let b_row = &self.net.ft_weights[b_idx..b_idx + NNUE_HIDDEN];
        for j in 0..NNUE_HIDDEN {
            acc[0][j] = acc[0][j].saturating_sub(w_row[j]);
            acc[1][j] = acc[1][j].saturating_sub(b_row[j]);
        }
    }
}

impl Evaluator for NnueEvaluator {
    fn on_refresh(&mut self, board: &Board) {
        self.acc_stack.clear();
        let mut acc = [self.net.ft_bias; 2];
        for sq in board.all_occ {
            if let Some(piece) = board.mailbox[sq.index()] {
                self.add_feature(&mut acc, piece, sq);
            }
        }
        self.acc_stack.push(acc);
    }

    fn on_make_move(&mut self, board: &Board, mv: Move) {
        let mut acc = *self.acc_stack.last().expect("acc_stack non-empty");
        let us = board.side_to_move.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();

        let moving_after = board.mailbox[to.index()].expect("piece on to square");
        let moved_from = if mv.is_promotion() {
            Piece::new(us, PieceType::Pawn)
        } else {
            moving_after
        };

        self.sub_feature(&mut acc, moved_from, from);
        self.add_feature(&mut acc, moving_after, to);

        if let Some(cap) = board.state_stack.last().and_then(|s| s.captured_piece) {
            let cap_sq = if mv.is_ep() {
                match us {
                    Color::White => Square::new(to.0 - 8),
                    Color::Black => Square::new(to.0 + 8),
                }
            } else {
                to
            };
            self.sub_feature(&mut acc, cap, cap_sq);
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
            self.sub_feature(&mut acc, rook, r_from);
            self.add_feature(&mut acc, rook, r_to);
        }

        self.acc_stack.push(acc);
    }

    fn on_unmake_move(&mut self, _board: &Board, _mv: Move) {
        self.acc_stack.pop();
    }

    fn evaluate(&mut self, board: &Board) -> i32 {
        if self.acc_stack.is_empty() {
            self.on_refresh(board);
        }
        let acc = self.acc_stack.last().unwrap();
        let stm = board.side_to_move.index();
        let opp = 1 - stm;
        let qa = NNUE_QA as i64;
        let qa32 = NNUE_QA as i32;
        let denom = qa * qa * (NNUE_QB as i64);

        let mut sum: i64 = self.net.out_bias as i64;
        let (w_stm, w_opp) = self.net.out_weights.split_at(NNUE_HIDDEN);
        let c_stm = &acc[stm][..NNUE_HIDDEN];
        let c_opp = &acc[opp][..NNUE_HIDDEN];
        let w0 = &w_stm[..NNUE_HIDDEN];
        let w1 = &w_opp[..NNUE_HIDDEN];
        for j in 0..NNUE_HIDDEN {
            let a0 = (c_stm[j] as i32).clamp(0, qa32);
            let a1 = (c_opp[j] as i32).clamp(0, qa32);
            sum += (a0 * a0) as i64 * (w0[j] as i64) + (a1 * a1) as i64 * (w1[j] as i64);
        }

        ((sum * (NNUE_SCALE as i64)) / denom) as i32
    }
}
