# Data generator for a learned eval: engine self-play, one line per position.
# Each line: "<board64> <stm> <score_cp> <game_id> <ply> <end>"
#   board64: 64 chars, one per mailbox square (a1..h8 order as the engine's b[]), char = chr(ord('a')+v+6), v in -6..6
#   stm: w/b; score_cp: last completed iteration score (side-to-move view, search at depth D, noise <= 4 cp);
#   end: 1 if the game ended here (no legal move), else 0.
# Usage: python3 gen_data.py BIN OUTFILE HOURS [DEPTH] [SEED]
import subprocess, random, sys, time

BIN, OUT, HOURS = sys.argv[1], sys.argv[2], float(sys.argv[3])
DEPTH = int(sys.argv[4]) if len(sys.argv) > 4 else 7
SEED = int(sys.argv[5]) if len(sys.argv) > 5 else 1
random.seed(SEED)
p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def cmd(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def until(prefix):
    while True:
        l = p.stdout.readline()
        if not l:
            raise SystemExit("engine closed")
        l = l.strip()
        if l.startswith(prefix):
            return l


def legal(moves):
    cmd("position startpos moves " + " ".join(moves))
    cmd("perft 1")
    out = []
    while True:
        l = until("")
        if l.startswith("total:"):
            break
        if ":" in l:
            out.append(l.split(":")[0].strip())
    return out


def search(moves):
    cmd("position startpos moves " + " ".join(moves))
    cmd("board")
    b = until("board").split()
    cmd(f"go depth {DEPTH}")
    score = None
    while True:
        l = until("")
        if l.startswith("info"):
            score = int(l.split()[-1])
        if l.startswith("bestmove"):
            return b, score, l.split()[1]


cmd("uci")
until("uciok")
end = time.time() + HOURS * 3600
game = 0
with open(OUT, "a") as f:
    while time.time() < end:
        game += 1
        moves = []
        ok = True
        for _ in range(8):
            L = legal(moves)
            if not L:
                ok = False
                break
            moves.append(random.choice(L))
        if not ok:
            continue
        rows = []
        for ply in range(200):
            L = legal(moves)
            if not L:
                # end (mate or stalemate, not distinguished)
                if rows:
                    rows[-1] = rows[-1] + " 1"
                break
            b, score, bm = search(moves)  # b: ['board', 64 values, stm, castle, ep]
            if score is None:
                break
            vals = b[1:65]
            board = "".join(chr(ord('a') + int(v) + 6) for v in vals)
            rows.append(f"{board} {b[65]} {score} {SEED}-{game} {ply} 0")
            moves.append(bm)
        for r in rows:
            f.write(r + "\n")
        f.flush()
