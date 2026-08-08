<div align="center">

# ♞ The Difficulty Ladder

**A chess engine and desktop app built with zero ML APIs.**
Alpha-beta search, a hand-tuned evaluation function, and five opponents to prove it —
the last one named after the person who built it.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![pygame](https://img.shields.io/badge/pygame-2.6-3776AB)
![python--chess](https://img.shields.io/badge/python--chess-1.11-3776AB)
![No ML APIs](https://img.shields.io/badge/ML%20APIs-none-brightgreen)
![License](https://img.shields.io/badge/license-MIT-yellow)

<img src="assets/screenshot-menu.png" width="800" alt="Bot select screen">
<img src="assets/screenshot-game.png" width="800" alt="Gameplay screen">

</div>

---

## Quick start

```bash
pip install -r requirements.txt
python3 chess_gui.py
```

Pick an opponent, pick a side, then click a piece then click a destination square. That's it.

> **Note:** this uses [`pygame-ce`](https://pyga.me) (community edition), not classic `pygame`.
> Classic pygame doesn't yet support Python 3.14 cleanly — you'll hit a font-module
> circular-import error on it ([pygame/pygame#4795](https://github.com/pygame/pygame/issues/4795)).
> pygame-ce is a maintained, drop-in-compatible fork; no code changes needed either way.

Prefer the terminal?

```bash
python3 chess_engine.py --list-bots
python3 chess_engine.py --bot Leviathan --color black
```

---

## The ladder

Five opponents, increasing strength. Each is the same engine, given more time, more
search depth, and — for the last two — more CPU cores.

| Opponent | | Depth | Time / move | Cores |
|---|---|---|---|---|
| **Wraith** | ★☆☆☆☆ | 3 | 0.4s | 1 |
| **Banshee** | ★★☆☆☆ | 4 | 1.2s | 1 |
| **Grendel** | ★★★☆☆ | 6 | 3s | 1 |
| **Leviathan** | ★★★★☆ | 8 | 7s | 2 |
| **AIBEL** | ★★★★★ | uncapped | 15s | every core |

> AIBEL isn't named after a legend like the other four — it's named after
> whoever's search tree this is. No myth, no monster, just chess played
> without a single mistake. It's also the only opponent that uses every
> core on your machine.

---

## What's actually here

- 🧠 **Real search, not a lookup table** — iterative deepening negamax with
  alpha-beta pruning, principal variation search, a Zobrist-hashed transposition
  table, quiescence search, null-move pruning, late-move reductions, and check
  extensions
- ⚖️ **Hand-tuned evaluation** — material, tapered middlegame/endgame
  piece-square tables, pawn structure (doubled/isolated/passed), king safety,
  mobility, bishop pairs, rooks on open files
- 🖥️ **A real GUI, not a terminal grid** — pygame app with click-to-move,
  legal-move highlighting, check glow, promotion picker, move list, and a live
  eval bar
- ⚙️ **Actual multi-core search** — Python's GIL blocks true multithreading, so
  the hardest opponents split the search tree across separate *processes*
  instead, using every core you've got
- 🎭 **Five opponents, one difficulty ladder** — `DIFFICULTY_LADDER` in
  `chess_engine.py` is a plain list of dicts; add a sixth bot in four lines

<details>
<summary><strong>How the search works</strong></summary>

<br>

`Engine.negamax` / `Engine.quiescence` in `chess_engine.py`:

- **Iterative deepening** negamax with alpha-beta pruning
- **Principal Variation Search** — the best-ordered move at each node gets a
  full-window search; every other move gets a cheap narrow-window probe first,
  and only earns a full re-search if the probe suggests it might be better
- **Transposition table** keyed by Zobrist hash (`chess.polyglot`), storing
  depth, score, bound type, and best move for move ordering
- **Move ordering**: TT move → captures by MVV-LVA → killer moves → history
  heuristic, so pruning cuts off most of the tree early
- **Quiescence search** at every leaf so the engine never stops mid-capture and
  misjudges a position (the classic horizon effect)
- **Null-move pruning** and **late-move reductions** to search selectively
  deeper in promising lines and skip the obviously bad ones
- **Check extensions** so forced sequences get seen further ahead
- **Time management** that projects the next depth's cost from the last one, so
  it stops *before* starting an iteration it can't finish

`ParallelEngine` for the two hardest bots:

Real parallelism means separate OS processes, not threads — Python's GIL won't
let threads run bytecode on more than one core. `ParallelEngine` hands each
legal root move to a worker process via `ProcessPoolExecutor`; each worker
keeps its own persistent transposition table alive for the whole game, so later
moves benefit from earlier searches too. It trades away some of the pruning
you'd get from a single shared, tightening alpha-beta window — but on a
multi-core machine, the extra raw throughput wins in wall-clock terms, which is
what actually matters with a clock on the game.

</details>

<details>
<summary><strong>Honest performance numbers</strong></summary>

<br>

Single-threaded, from the starting position, pure Python (no bitboards):

| Depth | Nodes searched | Time |
|---|---|---|
| 6 | ~54,000 | ~4s |
| 7 | ~235,000 | ~15s |
| 8 | ~516,000 | ~35s |

That's roughly **15,000 positions/second** single-threaded; `ParallelEngine`
multiplies that by however many cores your machine has. Over a full game, or
with AIBEL's 15-second budget, total positions searched climbs into the
millions — but this is not a bitboard C++ engine doing tens of millions of
nodes/sec. What it *does* do reliably: punish blunders immediately, never miss
a forced tactic inside its search depth, and grind a material or positional
edge to a win. Casual players should expect to lose from Grendel upward; a
strong club player is a fairer test of Leviathan and AIBEL.

Two free speedups that don't touch any chess logic:
1. Run it under **PyPy** instead of CPython (often 3–5x on pure-Python code)
2. Give it more time — edit `movetime_ms` in `DIFFICULTY_LADDER`

</details>

---

## Project layout

```
.
├── chess_engine.py   # search, evaluation, difficulty ladder, terminal CLI
├── chess_gui.py       # pygame desktop app
├── requirements.txt
└── assets/            # README screenshots
```

## What's next

- An opening book (`FEN → good moves` for the first several plies)
- Endgame tablebases (Syzygy) for perfect play with few pieces left
- Rewriting the hot path (`evaluate`, `negamax`) in Rust via PyO3 or a C
  extension, to remove the Python interpreter overhead that's the real
  speed ceiling here

## License

MIT — see [`LICENSE`](LICENSE). Do whatever you want with it.
