# darwin-chess-genome

[English](README.md) · **Italiano** · [Sito](https://darwin.esse.dev) · [L'esperimento](https://github.com/essedev/darwin-chess)

Un motore di scacchi UCI in Rust, scritto da un agente LLM partendo da un crate vuoto. Ogni generazione è arrivata qui battendo la precedente in partite vere, giudicata da un arbitro che l'agente non poteva vedere né toccare.

Questa è la storia del motore, come l'hanno lasciata l'agente e l'arbitro. La piattaforma intorno (agente, arbitro, bot di Lichess, dashboard) sta in [darwin-chess](https://github.com/essedev/darwin-chess).

`main` è **gen-42**, il campione dal 13/12/2026, più questo README e la licenza. Misura circa 2.756 ± 53 Elo contro Stockfish a forza limitata e gioca su Lichess come [darwin-chess-bot](https://lichess.org/@/darwin-chess-bot). L'agente è in pausa dal 17/12/2026.

## Compilare e giocare

Serve una toolchain Rust stabile. Il motore non ha dipendenze.

```bash
cargo build --release
printf 'position startpos\ngo movetime 1000\nquit\n' | ./target/release/genome
```

Il binario parla UCI, quindi funziona con qualunque interfaccia di scacchi che accetti un motore UCI. Su x86-64, compilare per una CPU con AVX2 rende la ricerca circa il 25% più veloce (misurato su un i5-8500T):

```bash
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release
```

`perft <profondità>` dopo un comando `position` conta le mosse legali: è il controllo che l'arbitro faceva su ogni candidato.

## Cosa contiene

- `src/main.rs`: regole, ricerca, valutazione scritta a mano e ciclo UCI.
- `src/bb.rs`: bitboard.
- `src/nnue.rs`, `src/nnue_w.bin`: una piccola rete che l'agente ha addestrato sulle proprie partite contro sé stesso, sommata alla valutazione scritta a mano.
- `tools/`: gli script dell'agente per partite contro sé stesso, etichette, addestramento e match locali.
- `CONTRACT.md`: cosa è stato detto all'agente che il motore deve fare. `NOTES.md` e `STRATEGY.md` sono i file di partenza; la memoria che l'agente ha usato davvero sta nella release dei dati, più sotto.

## Leggere la storia

| Riferimento | Cos'è |
|---|---|
| tag da `gen-0` a `gen-42` | i campioni, ognuno antenato del successivo |
| branch `agent/*` | i branch dell'agente, vicoli ciechi compresi |
| `refs/darwin/exp-N` | il commit proposto dall'esperimento N (`-rebased` se è stato spostato su un campione più nuovo) |
| `refs/darwin/wip-N` | il lavoro lasciato da una sessione che non ha proposto niente |
| `refs/darwin/workbench` | dove l'agente si è fermato |

Git non scarica `refs/darwin/*` da solo, e GitHub non li elenca:

```bash
git fetch origin '+refs/darwin/*:refs/darwin/*'
git diff gen-41 gen-42                 # cosa ha fatto l'ultimo campione
git log --oneline refs/darwin/workbench
```

I numeri degli esperimenti sono quelli del [sito](https://darwin.esse.dev), dove ognuno ha il suo verdetto e il ragionamento dell'agente. I messaggi di commit sono dell'agente: `unsubmitted, never judged` segna una copia fatta dall'orchestratore a fine sessione.

Le partite, il ledger, la memoria e le sessioni dell'agente e i dati di addestramento sono allegati alle [release di darwin-chess](https://github.com/essedev/darwin-chess/releases).

## Stato

È una testimonianza, non un progetto in cerca di modifiche: il motore lo scrive solo l'agente, quindi le pull request non vengono accettate. Se l'esperimento riprende, le nuove generazioni arrivano qui.

## Licenza

[MIT](LICENSE).
