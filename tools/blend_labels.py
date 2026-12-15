# Blended labels for an eval trainer: label = LAM*search_cp + (1-LAM)*Z*ZCP, from the side to move.
# Input: selfplay2 games ('<result> <moves...> | <scores...>'); the scores cover the last len(scores) plies.
# Output lines in train_nnue.py format: "<board64> <stm> <label_cp> <game_id> <ply> <end>".
# Result Z: 'end' = side that just moved mated the opponent (winner = last mover; stalemate not detected),
# 'draw'/'cap' = 0. Usage: python3 blend_labels.py BIN OUT LAM ZCP GAMES...
import subprocess, sys
BIN, OUT, LAM, ZCP = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
files = sys.argv[5:]
p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)


def cmd(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


def board(moves):
    cmd("position startpos moves " + " ".join(moves))
    cmd("board")
    while True:
        l = p.stdout.readline().strip()
        if l.startswith("board"):
            f = l.split()
            return "".join(chr(ord('a') + int(v) + 6) for v in f[1:65]), f[65]


cmd("uci")
while p.stdout.readline().strip() != "uciok":
    pass
gid = 0
n = 0
with open(OUT, "w") as out:
    for fn in files:
        for line in open(fn):
            if "|" not in line:
                continue
            head, tail = line.split("|", 1)
            hf = head.split()
            result, moves = hf[0], hf[1:]
            scores = tail.split()
            if result == "cap" or result == "draw":
                z_last = 0
            else:
                z_last = 1  # mover of the last ply won
            k0 = len(moves) - len(scores)
            gid += 1
            for i in range(k0, len(moves)):
                s = scores[i - k0]
                if s == "None":
                    continue
                # side to move at ply i is white if i even (startpos), last mover at len(moves)-1
                if z_last == 0:
                    z = 0
                else:
                    last_mover_white = (len(moves) - 1) % 2 == 0
                    stm_white = i % 2 == 0
                    z = 1 if stm_white == last_mover_white else -1
                b, stm = board(moves[:i])
                lab = LAM * int(s) + (1 - LAM) * z * ZCP
                end = 0  # terminal positions carry no search score, so they are not written
                out.write(f"{b} {stm} {int(round(lab))} {gid} {i} {end}\n")
                n += 1
cmd("quit")
print("rows", n, "games", gid)
