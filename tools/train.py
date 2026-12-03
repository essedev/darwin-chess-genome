# Trainer for a small net on engine data (see gen_data.py). Held-out split by game id.
# Usage: python3 train.py OUT_PT DATA_FILE [DATA_FILE ...]
# Target: search score (cp, side-to-move view), clipped to +-1000, scaled by 1/100.
# Features: 768 one-hot (piece kind 1..6 x colour x 64 squares), stm bit not needed (stm flips board view below).
import sys, random, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, torch.nn as nn

OUT = sys.argv[1]
files = sys.argv[2:]
rows = []
for fn in files:
    for line in open(fn):
        f = line.split()
        if len(f) < 6 or len(f[0]) != 64:
            continue
        if abs(int(f[2])) >= 30000:  # mate scores are not eval-like: skip
            continue
        rows.append((f[0], f[1], int(f[2]), f[3]))
print("rows", len(rows))


from train_feats import feats


games = sorted(set(g for _, _, _, g in rows))
random.seed(0)
random.shuffle(games)
held = set(games[: max(1, len(games) // 10)])
X, Y, H, HY = [], [], [], []
for board, stm, sc, g in rows:
    s = max(-1000, min(1000, sc)) / 100.0
    x = feats(board, stm)
    if g in held:
        H.append(x); HY.append(s)
    else:
        X.append(x); Y.append(s)
X = torch.stack(X); Y = torch.tensor(Y)
H = torch.stack(H); HY = torch.tensor(HY)
print("train", len(X), "held", len(H))

net = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 1))
opt = torch.optim.Adam(net.parameters(), lr=1e-3)
EPOCHS = 8
for ep in range(EPOCHS):
    perm = torch.randperm(len(X))
    for i in range(0, len(X), 512):
        idx = perm[i:i + 512]
        loss = nn.functional.smooth_l1_loss(net(X[idx]).squeeze(1), Y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        p = net(H).squeeze(1)
        mae = (p - HY).abs().mean().item()
    print("epoch", ep, "held MAE (pawns)", round(mae, 3), "zero-baseline MAE", round(HY.abs().mean().item(), 3))
torch.save(net.state_dict(), OUT)
