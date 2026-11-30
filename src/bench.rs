use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

use crate::board::Board;
use crate::eval::hce::HceEvaluator;
use crate::search::SearchEngine;
use crate::search::time::SearchLimits;

const BENCH_FENS: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqk2r/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R1BQKB1R w KQkq - 0 7",
    "2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB2PPP/R4RK1 w - - 0 18",
    "r2q1rk1/1b2bppp/p2ppn2/1p6/3NP3/1BN1B3/PPP2PPP/R2Q1RK1 w - - 0 12",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 0 21",
    "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 25",
    "3r2k1/p5p1/2p4p/4p3/4P3/1P1P2P1/P3K2P/3R4 w - - 0 30",
];

pub fn run_bench(depth: u8) {
    let mut engine = SearchEngine::new(HceEvaluator::new(), 16);
    let limits = SearchLimits {
        depth: Some(depth),
        ..Default::default()
    };
    let mut total_nodes = 0u64;
    let t0 = Instant::now();

    for (idx, fen) in BENCH_FENS.iter().enumerate() {
        engine.clear();
        let mut board = Board::from_fen(fen).expect("valid bench FEN");
        let stop = Arc::new(AtomicBool::new(false));
        let (mv, score) = engine.search(&mut board, &limits, stop, false);
        total_nodes += engine.nodes;
        println!(
            "Bench [{:2}/{}]: best={} score={:5} nodes={}",
            idx + 1,
            BENCH_FENS.len(),
            mv.to_uci(),
            score,
            engine.nodes
        );
    }

    let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
    let nps = (total_nodes as f64 / elapsed) as u64;
    println!("===========================");
    println!("Total nodes : {total_nodes}");
    println!("Elapsed     : {elapsed:.3}s");
    println!("Nodes/sec   : {nps}");
}
