use crate::board::Board;
use crate::movegen::MoveList;
use crate::search::see::{piece_value, see};
use crate::types::{Color, MAX_PLY, Move, Piece, PieceType, Square};

const MAX_HISTORY: i32 = 16_384;

#[derive(Clone)]
pub struct SearchTables {
    pub killers: [[Move; 2]; MAX_PLY],
    pub countermoves: [[Move; 64]; 12],
    pub history: [[[i32; 64]; 64]; 2],
    // [prev_piece][prev_to][curr_piece_type][curr_to]
    pub cont_hist: Box<[[[[i16; 64]; 6]; 64]; 12]>,
    // [moving_piece][to_sq][captured_pt]
    pub cap_hist: [[[i32; 6]; 64]; 12],
}

impl Default for SearchTables {
    fn default() -> Self {
        Self::new()
    }
}

impl SearchTables {
    pub fn new() -> Self {
        SearchTables {
            killers: [[Move::NONE; 2]; MAX_PLY],
            countermoves: [[Move::NONE; 64]; 12],
            history: [[[0; 64]; 64]; 2],
            cont_hist: vec![[[[0i16; 64]; 6]; 64]; 12]
                .into_boxed_slice()
                .try_into()
                .unwrap_or_else(|_| unreachable!()),
            cap_hist: [[[0; 6]; 64]; 12],
        }
    }

    pub fn clear(&mut self) {
        self.killers = [[Move::NONE; 2]; MAX_PLY];
        self.countermoves = [[Move::NONE; 64]; 12];
        self.history = [[[0; 64]; 64]; 2];
        self.cap_hist = [[[0; 6]; 64]; 12];
        for a in self.cont_hist.iter_mut() {
            for b in a.iter_mut() {
                for c in b.iter_mut() {
                    c.fill(0);
                }
            }
        }
    }

    pub fn age_history(&mut self) {
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    self.history[c][f][t] /= 2;
                }
            }
        }
        for p in 0..12 {
            for t in 0..64 {
                for cap in 0..6 {
                    self.cap_hist[p][t][cap] /= 2;
                }
            }
        }
    }

    #[inline(always)]
    pub fn update_killer(&mut self, ply: usize, mv: Move) {
        if ply < MAX_PLY && self.killers[ply][0] != mv {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = mv;
        }
    }

    #[inline(always)]
    pub fn update_countermove(&mut self, prev: Option<(Piece, Square)>, mv: Move) {
        if let Some((p, to)) = prev {
            self.countermoves[p.index()][to.index()] = mv;
        }
    }

    #[inline(always)]
    pub fn update_history(&mut self, color: Color, mv: Move, bonus: i32) {
        let clamped = bonus.clamp(-400, 400);
        let entry = &mut self.history[color.index()][mv.from_sq().index()][mv.to_sq().index()];
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
    }

    #[inline(always)]
    pub fn update_cont_hist(
        &mut self,
        prev: Option<(Piece, Square)>,
        curr_pt: PieceType,
        to: Square,
        bonus: i32,
    ) {
        if let Some((p, p_to)) = prev {
            let clamped = bonus.clamp(-400, 400);
            let entry = &mut self.cont_hist[p.index()][p_to.index()][curr_pt.index()][to.index()];
            let cur = *entry as i32;
            let updated = cur + clamped - (cur * clamped.abs()) / MAX_HISTORY;
            *entry = updated.clamp(-16_384, 16_384) as i16;
        }
    }

    #[inline(always)]
    pub fn update_cap_hist(&mut self, piece: Piece, to: Square, captured: PieceType, bonus: i32) {
        let clamped = bonus.clamp(-400, 400);
        let entry = &mut self.cap_hist[piece.index()][to.index()][captured.index()];
        *entry += clamped - (*entry * clamped.abs()) / MAX_HISTORY;
    }
}

pub fn score_moves(
    board: &Board,
    list: &MoveList,
    tt_move: Move,
    prev1: Option<(Piece, Square)>,
    prev2: Option<(Piece, Square)>,
    ply: usize,
    tables: &SearchTables,
    scores: &mut [i32; 256],
) {
    let us = board.side_to_move.index();
    let counter = prev1
        .map(|(p, to)| tables.countermoves[p.index()][to.index()])
        .unwrap_or(Move::NONE);

    for i in 0..list.len {
        let mv = list.moves[i];
        if mv == tt_move {
            scores[i] = 10_000_000;
        } else if mv.is_capture() || mv.promo_piece() == Some(PieceType::Queen) {
            let captured_pt = if mv.is_ep() {
                Some(PieceType::Pawn)
            } else {
                board.mailbox[mv.to_sq().index()].map(|p| p.piece_type())
            };
            let victim_val = captured_pt.map(piece_value).unwrap_or(0);
            let moving_p = board.mailbox[mv.from_sq().index()];
            let attacker_val = moving_p.map(|p| piece_value(p.piece_type())).unwrap_or(100);
            let cap_h = match (moving_p, captured_pt) {
                (Some(mp), Some(cp)) => tables.cap_hist[mp.index()][mv.to_sq().index()][cp.index()] / 16,
                _ => 0,
            };
            let mvv_lva = victim_val * 16 - attacker_val
                + cap_h
                + if mv.promo_piece() == Some(PieceType::Queen) {
                    9000
                } else {
                    0
                };
            if see(board, mv, 0) {
                scores[i] = 1_000_000 + mvv_lva;
            } else {
                scores[i] = -1_000_000 + mvv_lva;
            }
        } else if ply < MAX_PLY && tables.killers[ply][0] == mv {
            scores[i] = 900_000;
        } else if ply < MAX_PLY && tables.killers[ply][1] == mv {
            scores[i] = 800_000;
        } else if !counter.is_none() && mv == counter {
            scores[i] = 700_000;
        } else {
            let mut h = tables.history[us][mv.from_sq().index()][mv.to_sq().index()];
            if let Some(p) = board.mailbox[mv.from_sq().index()] {
                let pt = p.piece_type().index();
                let to = mv.to_sq().index();
                if let Some((p1, to1)) = prev1 {
                    h += tables.cont_hist[p1.index()][to1.index()][pt][to] as i32;
                }
                if let Some((p2, to2)) = prev2 {
                    h += tables.cont_hist[p2.index()][to2.index()][pt][to] as i32;
                }
            }
            scores[i] = h;
        }
    }
}
