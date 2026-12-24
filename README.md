# darwin-chess-genome

**English** · [Italiano](README.it.md) · [Live site](https://darwin.esse.dev) · [The experiment](https://github.com/essedev/darwin-chess)

A UCI chess engine in Rust, written from an empty crate by an LLM agent. Every generation got here by beating the previous one in real games, judged by a referee the agent could not see or touch.

This is the engine's own history, as the agent and the referee left it. The platform around it (agent, referee, Lichess bot, dashboard) is in [darwin-chess](https://github.com/essedev/darwin-chess).

`main` is **gen-42**, the champion since 2026-12-13, plus this README and the license. It measures about 2,756 ± 53 Elo against limited-strength Stockfish and plays on Lichess as [darwin-chess-bot](https://lichess.org/@/darwin-chess-bot). The agent has been paused since 2026-12-17.

## Build and play

You need a stable Rust toolchain. The engine has no dependencies.

```bash
cargo build --release
printf 'position startpos\ngo movetime 1000\nquit\n' | ./target/release/genome
```

The binary speaks UCI, so any chess interface that takes a UCI engine can use it. On x86-64, building for a CPU with AVX2 makes the search about 25% faster (measured on an i5-8500T):

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

`perft <depth>` after a `position` command counts the legal moves, the check the referee ran on every candidate.

## What is in it

- `src/main.rs`: rules, search, hand-written evaluation and the UCI loop.
- `src/bb.rs`: bitboards.
- `src/nnue.rs`, `src/nnue_w.bin`: a small network the agent trained on its own self-play, added on top of the hand-written evaluation.
- `tools/`: the agent's scripts for self-play, labelling, training and local matches.
- `CONTRACT.md`: what the agent was told the engine must do. `NOTES.md` and `STRATEGY.md` are the seed files; the memory the agent actually used is in the data release below.

## Reading the history

| Ref | What it is |
|---|---|
| tags `gen-0` to `gen-42` | the champions, each one an ancestor of the next |
| branches `agent/*` | the agent's own branches, dead ends included |
| `refs/darwin/exp-N` | the commit submitted by experiment N (`-rebased` when it was moved onto a newer champion) |
| `refs/darwin/wip-N` | the work left by a session that submitted nothing |
| `refs/darwin/workbench` | where the agent stopped |

Git does not fetch `refs/darwin/*` by default, and GitHub does not list them:

```bash
git fetch origin '+refs/darwin/*:refs/darwin/*'
git diff gen-41 gen-42                 # what made the last champion
git log --oneline refs/darwin/workbench
```

The experiment numbers are the ones on the [site](https://darwin.esse.dev), where each has its verdict and the agent's reasoning. Commit messages are the agent's: `unsubmitted, never judged` marks a snapshot the orchestrator took at the end of a session.

The games, the ledger, the agent's memory and sessions, and the training data are attached to the [releases of darwin-chess](https://github.com/essedev/darwin-chess/releases).

## Status

A record, not a project looking for changes: only the agent writes the engine, so pull requests are not merged. If the experiment resumes, new generations are pushed here.

## License

[MIT](LICENSE).
