use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use oblivion::board::{Board, STANDARD_STARTPOS_FEN};
use oblivion::eval::Evaluator;
use oblivion::eval::hce::HceEvaluator;
use oblivion::eval::nnue::{NnueEvaluator, NnueNetwork};
use oblivion::movegen::{MoveList, generate_pseudo_legal};
use oblivion::nnue_format::{NNUE_FEATURES, NNUE_HIDDEN};
use oblivion::search::SearchEngine;
use oblivion::search::see::see;
use oblivion::search::time::SearchLimits;
use oblivion::types::{MATE_THRESHOLD, Move, Square};

#[test]
fn test_eval_symmetry() {
    let fens = [
        STANDARD_STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bqk2r/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 7",
        "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 18",
        "3r2k1/p5p1/2p4p/4p3/4P3/1P1P2P1/P3K2P/3R4 b - - 0 30",
    ];
    let mut eval = HceEvaluator::new();
    for fen in fens {
        let b1 = Board::from_fen(fen).unwrap();
        let b2 = b1.mirror_vertical_and_flip_colors();
        assert_eq!(
            eval.evaluate(&b1),
            eval.evaluate(&b2),
            "Eval symmetry failed for {fen}"
        );
    }
}

#[test]
fn test_startpos_eval_near_zero() {
    let b = Board::startpos();
    let mut eval = HceEvaluator::new();
    let score = eval.evaluate(&b);
    assert!(
        (score - 15).abs() <= 5,
        "Expected startpos eval near tempo (15), got {score}"
    );
}

#[test]
fn test_see_captures() {
    // White queen on d1 can capture undefended pawn on d5? No, let's test a defended pawn: Qd1xd5 vs Pd6/Nc6
    // Position: White Qd1, Black Pd5, Nc6. Qxd5 is losing (Q=900 for P=100).
    // Position: White Qd1, Black Pd5, Nf6. Qxd5 is losing (Q=900 for P=100).
    let b = Board::from_fen("4k3/8/5n2/3p4/8/8/8/3QK3 w - - 0 1").unwrap();
    let mv_lose = Move::new(Square::D1, Square::from_uci("d5").unwrap(), Move::CAPTURE);
    assert!(!see(&b, mv_lose, 0), "Qxd5 defended by Nf6 should fail SEE >= 0");

    let b2 = Board::from_fen("4k3/8/5n2/3p4/3N4/8/8/3QK3 w - - 0 1").unwrap();
    let mv_win = Move::new(
        Square::from_uci("d4").unwrap(),
        Square::from_uci("d5").unwrap(),
        Move::CAPTURE,
    );
    assert!(see(&b2, mv_win, 0), "Nxd5 backed by Qd1 vs Nf6 should pass SEE >= 0");
}

#[test]
fn test_mate_in_one_and_two() {
    // Mate in 1: White Qh5, Bc4, Black f7 pawn? Classic scholar's mate: Qxf7#
    let mut b1 = Board::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4").unwrap();
    let mut eng = SearchEngine::new(HceEvaluator::new(), 16);
    let limits = SearchLimits {
        depth: Some(4),
        ..Default::default()
    };
    let (mv1, score1) = eng.search(&mut b1, &limits, Arc::new(AtomicBool::new(false)), false);
    assert_eq!(mv1.to_uci(), "h5f7");
    assert!(score1 >= MATE_THRESHOLD);

    // Mate in 2: 1. Qg6+ Kh8 2. Qh7# (or 1. Qxf7+ Kh8 2. Qf8#)
    let mut b2 = Board::from_fen("5rk1/5ppp/8/8/8/8/5QPP/6K1 w - - 0 1").unwrap();
    // Wait: let's use a forced mate-in-2: Back rank mate 1. Rd8+ Rxd8 2. Rxd8#
    let mut b3 = Board::from_fen("3r2k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 0 1").unwrap();
    let limits2 = SearchLimits {
        depth: Some(6),
        ..Default::default()
    };
    let (mv3, score3) = eng.search(&mut b3, &limits2, Arc::new(AtomicBool::new(false)), false);
    assert!(mv3.to_uci() == "d1d8" || mv3.to_uci() == "e1e8");
    assert!(score3 >= MATE_THRESHOLD);
    let _ = &mut b2;
}

#[test]
fn test_nnue_incremental_vs_refresh_and_symmetry() {
    let mut ft_weights = vec![0i16; NNUE_FEATURES * NNUE_HIDDEN];
    for (i, w) in ft_weights.iter_mut().enumerate() {
        *w = ((i as i32 * 37) % 41 - 20) as i16;
    }
    let mut ft_bias = [0i16; NNUE_HIDDEN];
    for (i, b) in ft_bias.iter_mut().enumerate() {
        *b = ((i as i32 * 13) % 19 - 9) as i16;
    }
    let mut out_weights = [0i16; NNUE_HIDDEN * 2];
    for (i, w) in out_weights.iter_mut().enumerate() {
        *w = ((i as i32 * 29) % 23 - 11) as i16;
    }
    let net = Arc::new(NnueNetwork {
        ft_weights,
        ft_bias,
        out_weights,
        out_bias: 1234,
    });

    let mut inc_eval = NnueEvaluator::new(Arc::clone(&net));
    let mut ref_eval = NnueEvaluator::new(Arc::clone(&net));

    // Kiwipete has castling, captures, promotions, en passant
    let mut b = Board::from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1").unwrap();
    inc_eval.on_refresh(&b);

    let mut list = MoveList::new();
    generate_pseudo_legal(&mut b, &mut list, false);
    for &mv in list.as_slice() {
        if b.make_move(mv) {
            inc_eval.on_make_move(&b, mv);
            ref_eval.on_refresh(&b);
            assert_eq!(
                inc_eval.evaluate(&b),
                ref_eval.evaluate(&b),
                "Incremental NNUE mismatch on move {}",
                mv.to_uci()
            );

            // Symmetry check on resulting position
            let b_mir = b.mirror_vertical_and_flip_colors();
            ref_eval.on_refresh(&b_mir);
            assert_eq!(
                inc_eval.evaluate(&b),
                ref_eval.evaluate(&b_mir),
                "NNUE symmetry mismatch after move {}",
                mv.to_uci()
            );

            inc_eval.on_unmake_move(&b, mv);
            b.unmake_move(mv);
        }
    }
}
