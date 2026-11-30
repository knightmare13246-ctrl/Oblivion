pub mod hce;
pub mod nnue;
pub mod pawn_hash;
pub mod pst;

use std::sync::Arc;

use crate::board::Board;
use crate::eval::hce::HceEvaluator;
use crate::eval::nnue::{NnueEvaluator, NnueNetwork};
use crate::types::Move;

pub trait Evaluator: Send {
    fn evaluate(&mut self, board: &Board) -> i32;
    fn on_make_move(&mut self, _board: &Board, _mv: Move) {}
    fn on_unmake_move(&mut self, _board: &Board, _mv: Move) {}
    fn on_refresh(&mut self, _board: &Board) {}
}

pub enum DynEvaluator {
    Hce(HceEvaluator),
    Nnue(NnueEvaluator),
}

impl DynEvaluator {
    pub fn from_optional_net(net: Option<Arc<NnueNetwork>>) -> Self {
        match net {
            Some(n) => DynEvaluator::Nnue(NnueEvaluator::new(n)),
            None => DynEvaluator::Hce(HceEvaluator::new()),
        }
    }
}

impl Evaluator for DynEvaluator {
    #[inline(always)]
    fn evaluate(&mut self, board: &Board) -> i32 {
        match self {
            DynEvaluator::Hce(e) => e.evaluate(board),
            DynEvaluator::Nnue(e) => e.evaluate(board),
        }
    }

    #[inline(always)]
    fn on_make_move(&mut self, board: &Board, mv: Move) {
        match self {
            DynEvaluator::Hce(e) => e.on_make_move(board, mv),
            DynEvaluator::Nnue(e) => e.on_make_move(board, mv),
        }
    }

    #[inline(always)]
    fn on_unmake_move(&mut self, board: &Board, mv: Move) {
        match self {
            DynEvaluator::Hce(e) => e.on_unmake_move(board, mv),
            DynEvaluator::Nnue(e) => e.on_unmake_move(board, mv),
        }
    }

    #[inline(always)]
    fn on_refresh(&mut self, board: &Board) {
        match self {
            DynEvaluator::Hce(e) => e.on_refresh(board),
            DynEvaluator::Nnue(e) => e.on_refresh(board),
        }
    }
}
