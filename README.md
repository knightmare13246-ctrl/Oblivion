# Oblivion

Oblivion is a chess engine written in Rust. It speaks the Universal Chess Interface (UCI) protocol and supports NNUE evaluation.

## Try it on Windows

1. Download **Oblivion-0.1.0-windows-x64.zip** from the [v0.1.0 release](https://github.com/knightmare13246-ctrl/Oblivion/releases/tag/v0.1.0).
2. Extract the ZIP and keep `oblivion.onue` beside `oblivion.exe` so the engine can load it at startup.
3. In a chess GUI that supports UCI engines, add `oblivion.exe` as an engine. You can then play against it or use it for analysis.

To check the connection from a terminal, launch `oblivion.exe` and type `uci`. The engine responds with its name, options, and `uciok`. Type `quit` to exit.

## Build from source

With a Rust toolchain that supports edition 2024, run `cargo build --release --locked`. Copy `oblivion.onue` to `target/release` alongside the executable. Run `cargo test --locked` to check move generation, search, and evaluation.
