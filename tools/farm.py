#!/usr/bin/env python3
"""Parallel local match (scratch, not the referee). Uses match.py's play() from /memory.
usage: farm.py ENGINE_A ENGINE_B GAMES BASE_MS INC_MS [WORKERS=4]
Each game: fresh engine pair (one core each), colours alternate. Prints W/D/L, Elo, SE.
"""
import sys, math, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import match

A_PATH, B_PATH = sys.argv[1], sys.argv[2]
GAMES = int(sys.argv[3]); BASE = int(sys.argv[4]); INC = int(sys.argv[5])
WORKERS = int(sys.argv[6]) if len(sys.argv) > 6 else 4

def one(g):
    a_white = g % 2 == 0
    A, B = match.Eng(A_PATH), match.Eng(B_PATH)
    white, black = (A, B) if a_white else (B, A)
    try:
        res, turn_white = match.play(white, black, BASE, INC)
    finally:
        A.quit(); B.quit()
    if res == "draw" or res is None:
        return 0.5
    if res == "illegal":
        mover_is_a = (turn_white == a_white)
        return 0.0 if mover_is_a else 1.0
    mover_is_a = (turn_white == a_white)  # mover is checkmated
    return 0.0 if mover_is_a else 1.0

if __name__ == "__main__":
    scores = []
    with Pool(WORKERS) as pool:
        for i, s in enumerate(pool.imap(one, range(GAMES))):
            scores.append(s)
            if (i + 1) % 20 == 0:
                n = len(scores); m = sum(scores) / n
                print(f"{n} games score {m:.3f}", flush=True)
    n = len(scores); m = sum(scores) / n
    var = sum((x - m) ** 2 for x in scores) / max(1, n - 1)
    se = math.sqrt(var / n)
    elo = -400 * math.log10(1 / m - 1) if 0 < m < 1 else float("nan")
    d_elo = 400 / math.log(10) * se / (m * (1 - m)) if 0 < m < 1 else float("nan")
    print(f"FINAL A vs B n={n} score {m:.4f} elo {elo:+.1f} +- {d_elo:.1f} (1 SE)", flush=True)
