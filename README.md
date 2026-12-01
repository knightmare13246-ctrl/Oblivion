# Oblivion

Oblivion is a Rust chess engine designed for aggressive positional play. It aims to build pressure with active pieces and pawn structure, then turn that pressure into tactical chances.

Its playing strength is informally estimated at **around 1800 Elo**. Try a game and see how it handles your style.

## Download Oblivion

Pick the executable for your computer from [GitHub Releases](https://github.com/knightmare13246-ctrl/Oblivion/releases/latest). Each download includes the NNUE evaluation network.

| Computer | Download |
| --- | --- |
| Windows x64 (Intel or AMD) | [`oblivion.exe`](https://github.com/knightmare13246-ctrl/Oblivion/releases/latest/download/oblivion.exe) |
| Windows ARM64 (including Snapdragon) | [`oblivion-windows-arm64.exe`](https://github.com/knightmare13246-ctrl/Oblivion/releases/latest/download/oblivion-windows-arm64.exe) |
| macOS (Apple silicon) | [`oblivion-macos-arm64`](https://github.com/knightmare13246-ctrl/Oblivion/releases/latest/download/oblivion-macos-arm64) |
| macOS (Intel) | [`oblivion-macos-x64`](https://github.com/knightmare13246-ctrl/Oblivion/releases/latest/download/oblivion-macos-x64) |
| Linux x64 | [`oblivion-linux-x64`](https://github.com/knightmare13246-ctrl/Oblivion/releases/latest/download/oblivion-linux-x64) |
| Linux ARM64 | [`oblivion-linux-arm64`](https://github.com/knightmare13246-ctrl/Oblivion/releases/latest/download/oblivion-linux-arm64) |

Add the executable to a UCI-compatible chess GUI to play against Oblivion or analyze positions. On macOS and Linux, make the file executable first. For example, run `chmod +x oblivion-macos-arm64` or `chmod +x oblivion-linux-x64` in the download folder, using the filename you downloaded. The Linux builds use Ubuntu 22.04 as their compatibility baseline.

To check the connection from a terminal, launch the executable and type `uci`. The engine responds with its name, options, and `uciok`. Type `quit` to exit.

## Play the 10+5 challenge

Try a game against Oblivion with 10 minutes per side and 5 seconds added after each move. If it found an attack you missed or played a move you could punish, share the PGN or the position in a [GitHub issue](https://github.com/knightmare13246-ctrl/Oblivion/issues/new). Include your time control and the move that stood out.

## Inside the engine

- **Search** uses principal variation search, a transposition table, move ordering, and static exchange evaluation. See [`src/search`](src/search).
- **Evaluation** supports the included NNUE network and a handcrafted evaluator for play without a network. See [`src/eval`](src/eval) and [`oblivion.onue`](oblivion.onue).
- **Chess rules** are handled by the bitboard, board, and move generation modules. See [`src/board.rs`](src/board.rs) and [`src/movegen.rs`](src/movegen.rs).
- **UCI** supports the `Hash`, `Threads`, and `EvalFile` options. See [`src/uci.rs`](src/uci.rs).
- **Engine tools** include `bench` for search performance, `perft` for move generation, `match` for engine games, and `datagen`, `train`, and `testnet` for NNUE development. See [`src/main.rs`](src/main.rs).
- **Tests** cover move generation, search, board state, and evaluation. See [`tests`](tests).

## Build from source

With a Rust toolchain that supports edition 2024, run `cargo build --release --locked`. The build embeds `oblivion.onue` in the executable. Run `cargo test --locked` to check move generation, search, and evaluation.
