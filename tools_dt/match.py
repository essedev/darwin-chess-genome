#!/usr/bin/env python3
"""Local self-play match between two UCI engines (scratch tool, not the referee).
usage: match.py ENGINE_A ENGINE_B [games] [base_ms] [inc_ms]
Checks every move against the engine's own `perft 1` list (illegal move => loss for mover).
Prints W/D/L from A's view and an Elo estimate. Games are capped at 300 plies (draw).
"""
import subprocess, sys, random, time

import os
DEPTH = int(os.environ.get("DEPTH","6"))
SQ = lambda s: "abcdefgh"[s % 8] + str(s // 8 + 1)

class Eng:
    def __init__(self, path):
        self.p = subprocess.Popen([path], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("uci"); self.read_until("uciok"); self.send("isready"); self.read_until("readyok")
    def send(self, s): self.p.stdin.write(s + "\n"); self.p.stdin.flush()
    def read_until(self, tok):
        out = []
        while True:
            l = self.p.stdout.readline()
            if not l: raise RuntimeError("engine died")
            l = l.strip(); out.append(l)
            if l.startswith(tok): return out
    def legal(self, moves):
        self.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self.send("perft 1")
        lines = self.read_until("total:")
        return {l.split(":")[0] for l in lines if ": " in l and not l.startswith("total")}
    def go(self, moves, wt, bt, inc):
        self.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        self.send(f"go depth {DEPTH}")
        while True:
            l = self.p.stdout.readline().strip()
            if l.startswith("bestmove"): return l.split()[1]
    def quit(self):
        try: self.send("quit"); self.p.wait(timeout=2)
        except Exception: self.p.kill()

def play(white, black, base, inc):
    # random 6-ply opening for variety, checked for legality
    moves = []
    rnd = random.Random(random.random())
    for _ in range(6):
        ls = sorted(white.legal(moves) if len(moves) % 2 == 0 else black.legal(moves))
        if not ls: break
        moves.append(rnd.choice(ls))
    t = {True: base, False: base}
    clk = {True: base, False: base}
    turn_white = len(moves) % 2 == 0
    while len(moves) < 300:
        eng = white if turn_white else black
        legal = eng.legal(moves)
        if not legal:
            # no legal move: mated or stalemated; the mover loses only if in check (checked via bestmove 0000 sentinel)
            return ("loss" if eng_in_check(eng, moves) else "draw"), turn_white
        t0 = time.time()
        m = eng.go(moves, clk[True], clk[False], inc)
        spent_ms = int((time.time() - t0) * 1000)
        if m not in legal:
            return "illegal", turn_white
        clk[turn_white] = max(1, clk[turn_white] - spent_ms + inc)
        moves.append(m)
        turn_white = not turn_white
    return "draw", None

def eng_in_check(eng, moves):
    # Ask the engine for a null-ish answer: a side with no legal move is in check iff
    # the king is attacked; approximate by comparing with a position where the mover passes is
    # not available, so we use a simple attack test on the replayed board.
    b = {}
    files = "abcdefgh"
    for i in range(8):
        for j, c in enumerate("rnbqkbnr"):
            pass
    board = start_board()
    white = True
    for m in moves:
        board = apply(board, m)
    side = 1 if (len(moves) % 2 == 0) else -1
    k = 6 * side
    ks = [i for i in range(64) if board[i] == k]
    if not ks: return False
    return attacked(board, ks[0], -side)

PIECE = {"P": 1, "N": 2, "B": 3, "R": 4, "Q": 5, "K": 6}

def start_board():
    rows = ["rnbqkbnr", "pppppppp", "", "", "", "", "PPPPPPPP", "RNBQKBNR"]
    b = [0] * 64
    for r, row in enumerate(rows):
        for f, c in enumerate(row):
            if c == "": continue
            v = PIECE[c.upper()] * (1 if c.isupper() else -1)
            b[(7 - r) * 8 + f] = v
    return b

def apply(board, m):
    b = list(board)
    f = "abcdefgh".index(m[0]) + 8 * (int(m[1]) - 1)
    t = "abcdefgh".index(m[2]) + 8 * (int(m[3]) - 1)
    pc = b[f]; side = 1 if pc > 0 else -1
    if abs(pc) == 1 and f % 8 != t % 8 and b[t] == 0:
        b[t - 8 * side] = 0
    if abs(pc) == 6 and abs(t - f) == 2:
        rf, rt = (7, 5) if t > f else (0, 3)
        if t > f: rf, rt = (t + 1, t - 1)
        else: rf, rt = (t - 2, t + 1)
        b[rt] = b[rf]; b[rf] = 0
    b[t] = pc
    if len(m) == 5: b[t] = PIECE[m[4].upper()] * side
    b[f] = 0
    return b

def attacked(b, s, by):
    # by: 1 white attacks, -1 black attacks
    r, f = divmod(s, 8)
    for dr, df in [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]:
        rr, ff = r + dr, f + df
        if 0 <= rr < 8 and 0 <= ff < 8 and b[rr * 8 + ff] == 2 * by: return True
    for dr, df in [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        rr, ff = r + dr, f + df
        if 0 <= rr < 8 and 0 <= ff < 8 and b[rr * 8 + ff] == 6 * by: return True
    for dr, df in [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        rr, ff = r, f
        diag = dr != 0 and df != 0
        while True:
            rr += dr; ff += df
            if not (0 <= rr < 8 and 0 <= ff < 8): break
            v = b[rr * 8 + ff]
            if v == 0: continue
            if v * by > 0 and (abs(v) == 5 or (diag and abs(v) == 3) or (not diag and abs(v) == 4)): return True
            if v * by > 0 and diag is False and False: pass
            break
    # pawns: a white pawn attacks s from s-7 / s-9 (one rank below)
    pr = r - by
    for df in (-1, 1):
        if 0 <= pr < 8 and 0 <= f + df < 8 and b[pr * 8 + f + df] == 1 * by: return True
    return False

def main():
    a_path, b_path = sys.argv[1], sys.argv[2]
    games = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    base = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
    inc = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    A, B = Eng(a_path), Eng(b_path)
    w = d = l = 0
    for g in range(games):
        a_white = g % 2 == 0
        white, black = (A, B) if a_white else (B, A)
        res, turn_white = play(white, black, base, inc)
        if res in ("illegal",):
            mover_is_a = (turn_white == a_white)
            print(f"game {g}: ILLEGAL move by {'A' if mover_is_a else 'B'}", flush=True)
            if mover_is_a: l += 1
            else: w += 1
            continue
        if res == "draw":
            d += 1; s = "draw"
        elif res == "loss":
            # mover is checkmated
            mover_is_a = (turn_white == a_white)
            if mover_is_a: l += 1; s = "A lost"
            else: w += 1; s = "A won"
        print(f"game {g}: {s if res != 'draw' else 'draw'}  W{w} D{d} L{l}", flush=True)
    n = w + d + l
    score = (w + 0.5 * d) / n
    import math
    elo = -400 * math.log10(1 / score - 1) if 0 < score < 1 else float("nan")
    print(f"final A vs B: W{w} D{d} L{l}  score {score:.3f}  elo {elo:+.1f}")
    A.quit(); B.quit()

if __name__ == "__main__":
    main()
