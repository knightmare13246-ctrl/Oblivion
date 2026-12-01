"""Build and validate one native release executable."""

import os
from pathlib import Path
import queue
import shutil
import subprocess
import tempfile
import threading
import tomllib


def check_uci(exe, version):
    with subprocess.Popen(
        [str(exe)], cwd=exe.parent, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, text=True,
    ) as engine:
        lines = queue.Queue()

        def read_output():
            for line in engine.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        threading.Thread(target=read_output, daemon=True).start()

        def send(command):
            engine.stdin.write(command + "\n")
            engine.stdin.flush()

        def expect(match):
            for _ in range(100):
                line = lines.get(timeout=15)
                if line is None:
                    raise RuntimeError("Engine exited during the UCI check")
                print(line, flush=True)
                if match(line):
                    return line
            raise RuntimeError("Expected UCI response was missing")

        try:
            send("uci")
            expect(lambda line: line == f"id name Oblivion {version}")
            expect(lambda line: line == "uciok")
            send("isready")
            expect(lambda line: line == "readyok")
            send("position startpos")
            send("go depth 4")
            result = expect(lambda line: line.startswith("info depth 4 "))
            if "score cp 52 nodes 812 " not in result or not result.endswith(
                " pv d2d4 e7e5 e2e4 f8b4 c1d2"
            ):
                raise RuntimeError(f"Unexpected depth-four result: {result}")
            expect(lambda line: line == "bestmove d2d4")
            send("quit")
            if engine.wait(timeout=10) != 0:
                raise RuntimeError("Engine exited with an error")
        finally:
            if engine.poll() is None:
                engine.kill()


def main():
    target = os.environ["OBLIVION_TARGET"]
    asset = os.environ["OBLIVION_ASSET"]
    root = Path.cwd()
    home = Path.home()
    cargo_home = Path(os.environ.get("CARGO_HOME", home / ".cargo"))
    version = tomllib.loads((root / "Cargo.toml").read_text())["package"]["version"]
    mappings = {home: "/build/home", root: "/build/oblivion", cargo_home: "/build/cargo"}
    prefixes = {
        form: replacement
        for path, replacement in mappings.items()
        for form in (str(path), path.as_posix())
    }

    env = os.environ.copy()
    env["CARGO_ENCODED_RUSTFLAGS"] = "\x1f".join(
        f"--remap-path-prefix={prefix}={replacement}"
        for prefix, replacement in sorted(prefixes.items(), key=lambda item: len(item[0]))
    )
    cargo = ["cargo", f"+stable-{target}"]
    subprocess.run([*cargo, "test", "--locked", "--target", target], env=env, check=True)
    subprocess.run(
        [*cargo, "build", "--release", "--locked", "--target", target],
        env=env, check=True,
    )

    name = "oblivion.exe" if target.endswith("windows-msvc") else "oblivion"
    binary = root / "target" / target / "release" / name
    contents = binary.read_bytes().lower()
    for prefix in prefixes:
        for encoding in ("utf-8", "utf-16-le"):
            if prefix.lower().encode(encoding) in contents:
                raise RuntimeError(f"Executable contains a build path ({encoding})")

    with tempfile.TemporaryDirectory() as folder:
        isolated = Path(folder) / asset
        shutil.copy2(binary, isolated)
        check_uci(isolated, version)

    destination = root / "release-out"
    destination.mkdir(exist_ok=True)
    shutil.copy2(binary, destination / asset)


if __name__ == "__main__":
    main()
