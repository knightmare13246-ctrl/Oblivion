use oblivion::board::{Board, STANDARD_STARTPOS_FEN};
use oblivion::movegen::{MoveList, generate_pseudo_legal, perft};

#[test]
fn test_perft_startpos() {
    let mut b = Board::startpos();
    assert_eq!(perft(&mut b, 1), 20);
    assert_eq!(perft(&mut b, 2), 400);
    assert_eq!(perft(&mut b, 3), 8902);
    assert_eq!(perft(&mut b, 4), 197281);
    assert_eq!(perft(&mut b, 5), 4865609);
}

#[test]
fn test_perft_kiwipete() {
    let fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    let mut b = Board::from_fen(fen).unwrap();
    assert_eq!(perft(&mut b, 1), 48);
    assert_eq!(perft(&mut b, 2), 2039);
    assert_eq!(perft(&mut b, 3), 97862);
    assert_eq!(perft(&mut b, 4), 4085603);
}

#[test]
fn test_perft_position3() {
    let fen = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    let mut b = Board::from_fen(fen).unwrap();
    assert_eq!(perft(&mut b, 1), 14);
    assert_eq!(perft(&mut b, 2), 191);
    assert_eq!(perft(&mut b, 3), 2812);
    assert_eq!(perft(&mut b, 4), 43238);
    assert_eq!(perft(&mut b, 5), 674624);
}

#[test]
fn test_perft_position4() {
    let fen = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    let mut b = Board::from_fen(fen).unwrap();
    assert_eq!(perft(&mut b, 1), 6);
    assert_eq!(perft(&mut b, 2), 264);
    assert_eq!(perft(&mut b, 3), 9467);
    assert_eq!(perft(&mut b, 4), 422333);
}

#[test]
fn test_perft_position5() {
    let fen = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
    let mut b = Board::from_fen(fen).unwrap();
    assert_eq!(perft(&mut b, 1), 44);
    assert_eq!(perft(&mut b, 2), 1486);
    assert_eq!(perft(&mut b, 3), 62379);
    assert_eq!(perft(&mut b, 4), 2103487);
}

fn verify_hashes_recursive(board: &mut Board, depth: u32) {
    let inc_key = board.zobrist_key;
    let inc_pkey = board.pawn_key;
    let mut clone = board.clone();
    clone.recompute_hashes();
    assert_eq!(inc_key, clone.zobrist_key, "zobrist mismatch at {}", board.to_fen());
    assert_eq!(inc_pkey, clone.pawn_key, "pawn_key mismatch at {}", board.to_fen());

    if depth == 0 {
        return;
    }
    let mut list = MoveList::new();
    generate_pseudo_legal(board, &mut list, false);
    for &mv in list.as_slice() {
        if board.make_move(mv) {
            verify_hashes_recursive(board, depth - 1);
            board.unmake_move(mv);
            assert_eq!(board.zobrist_key, inc_key);
            assert_eq!(board.pawn_key, inc_pkey);
        }
    }
}

#[test]
fn test_zobrist_and_fen_roundtrip() {
    let fens = [
        STANDARD_STARTPOS_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];
    for fen in fens {
        let mut b = Board::from_fen(fen).unwrap();
        assert_eq!(b.to_fen(), fen);
        verify_hashes_recursive(&mut b, 2);
    }
}
