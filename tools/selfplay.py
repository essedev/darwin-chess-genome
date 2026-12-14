# Self-play game generator for later tuning: engine vs itself, `go depth D`, 8 random
# opening plies (legal moves listed by the engine's own `perft 1`). One line per game:
#   <result> <moves...>   result: 'end' (side to move had no legal move, mate or stalemate
#   not distinguished), 'draw' (300 plies), or 'cap' (reached 300 plies with no end).
# Usage: python3 selfplay.py BIN OUTFILE HOURS [DEPTH]
import subprocess, random, sys, time

BIN, OUT, HOURS = sys.argv[1], sys.argv[2], float(sys.argv[3])
DEPTH = int(sys.argv[4]) if len(sys.argv) > 4 else 4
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


def best(moves):
    cmd("position startpos moves " + " ".join(moves))
    cmd(f"go depth {DEPTH}")
    return until("bestmove").split()[1]


cmd("uci")
until("uciok")
end = time.time() + HOURS * 3600
games = 0
with open(OUT, "a") as f:
    while time.time() < end:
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
        result = "cap"
        for ply in range(300):
            mv = best(moves)
            if mv == "0000":
                result = "end"
                break
            moves.append(mv)
        else:
            result = "cap"
        f.write(result + " " + " ".join(moves) + "\n")
        f.flush()
        games += 1
cmd("quit")
