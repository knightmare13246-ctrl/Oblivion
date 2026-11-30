# Oblivion

Oblivion is an aggressive positional chess engine written in Rust. It aims to build pressure through piece activity and pawn structure, then turn that pressure into tactical chances.

Its estimated playing strength is **around 1800 Elo**. This is an informal estimate. Results can vary with time control, hardware, and opponents.

## Try it on Windows

1. Download the [Oblivion 0.1.0 Windows x64 ZIP](https://github.com/knightmare13246-ctrl/Oblivion/releases/download/v0.1.0/Oblivion-0.1.0-windows-x64.zip).
2. Extract the ZIP and keep `oblivion.onue` beside `oblivion.exe` so the engine can load it at startup.
3. In a chess GUI that supports UCI engines, add `oblivion.exe` to play against it or analyze positions.

To check the connection from a terminal, launch `oblivion.exe` and type `uci`. The engine responds with its name, options, and `uciok`. Type `quit` to exit.

## Inside the engine

- **Search** uses principal variation search, a transposition table, move ordering, and static exchange evaluation. See [`src/search`](src/search).
- **Evaluation** supports the included NNUE network and a handcrafted evaluator for play without a network. See [`src/eval`](src/eval) and [`oblivion.onue`](oblivion.onue).
- **Chess rules** are handled by the bitboard, board, and move generation modules. See [`src/board.rs`](src/board.rs) and [`src/movegen.rs`](src/movegen.rs).
- **UCI** supports the `Hash`, `Threads`, and `EvalFile` options. See [`src/uci.rs`](src/uci.rs).
- **Engine tools** include `bench` for search performance, `perft` for move generation, `match` for engine games, and `datagen`, `train`, and `testnet` for NNUE development. See [`src/main.rs`](src/main.rs).
- **Tests** cover move generation, search, board state, and evaluation. See [`tests`](tests).

## Build from source

With a Rust toolchain that supports edition 2024, run `cargo build --release --locked`. Copy `oblivion.onue` to `target/release` alongside the executable. Run `cargo test --locked` to check move generation, search, and evaluation.
