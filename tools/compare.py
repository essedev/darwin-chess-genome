# Held-out comparison: hand eval (engine `evalb` command, analysis patch /memory/evalb.diff) vs a trained net,
# both against the search score, on the same positions (games not used in training: same split as train.py).
# Usage: python3 compare.py BIN NET_PT DATA_FILE [N]
import sys, random, torch, torch.nn as nn, subprocess
sys.argv_saved = sys.argv
BIN, NET, DATA = sys.argv[1], sys.argv[2], sys.argv[3]
N = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
rows = []
for line in open(DATA):
    f = line.split()
    if len(f) < 6 or len(f[0]) != 64 or abs(int(f[2])) >= 30000:
        continue
    rows.append((f[0], f[1], int(f[2]), f[3]))
games = sorted(set(r[3] for r in rows)); random.seed(0); random.shuffle(games)
held = set(games[: max(1, len(games) // 10)])
H = [r for r in rows if r[3] in held][:N]
sys.path.insert(0, "/genome/tools")
from train_feats import feats
net = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 1))
net.load_state_dict(torch.load(NET))
p = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
hand, learned, target = [], [], []
with torch.no_grad():
    for board, stm, sc, g in H:
        p.stdin.write(f"evalb {board} {stm}\n"); p.stdin.flush()
        e = int(p.stdout.readline().split()[1])
        hand.append(e / 100.0)
        learned.append(net(feats(board, stm)).item())
        target.append(max(-1000, min(1000, sc)) / 100.0)
p.stdin.write("quit\n"); p.stdin.flush()
mae = lambda a: sum(abs(x - t) for x, t in zip(a, target)) / len(target)
print("positions", len(H), "hand MAE", round(mae(hand), 3), "net MAE", round(mae(learned), 3))
