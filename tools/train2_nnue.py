# (HANDF=file env: residual mode, target = score - hand eval per row, see hand_rows.py)
# NNUE-style trainer on engine data (job-18 format: board64 stm score ply game).
# Two perspectives (white view, black view), each a 768-feature sparse input -> H-wide accumulator,
# clipped ReLU on both, concat -> 1 output (stm view: stm accumulator first).
# Usage: python3 train_nnue.py OUT_PT H EPOCHS FILE [FILE ...]
import sys, random, time, os
import numpy as np
import torch, torch.nn as nn

OUT, H, EPOCHS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
files = sys.argv[4:]
t0 = time.time()

import array
bb_ = bytearray(); st_ = array.array('b'); sc_ = array.array('f'); gi_ = array.array('i')
gid = {}
for fn in files:
    for line in open(fn):
        f = line.split(None, 5)
        if len(f) < 4 or len(f[0]) != 64:
            continue
        s = int(f[2])
        if abs(s) >= 30000:
            continue
        bb_ += f[0].encode(); st_.append(1 if f[1] == 'w' else 0)
        sc_.append(max(-1000, min(1000, s)) / 100.0)
        gi_.append(gid.setdefault(f[3], len(gid)))
N = len(st_)
print("rows", N, "parse s", round(time.time() - t0), flush=True)
B = np.frombuffer(bytes(bb_), dtype=np.uint8).reshape(N, 64)
del bb_
stms = np.frombuffer(st_, dtype=np.int8).copy()
Y = np.frombuffer(sc_, dtype=np.float32).copy()
GI = np.frombuffer(gi_, dtype=np.int32).copy()
import os
if os.environ.get('HANDF'):
    HV = np.loadtxt(os.environ['HANDF']).astype(np.float32)
    assert len(HV) == N, (len(HV), N)
    Y = Y - np.clip(HV / 100.0, -10, 10).astype(np.float32)
    print('residual mode, hand MAE zero-baseline', float(np.abs(Y).mean()), flush=True)
del st_, sc_, gi_
# NB=1: v1 king-independent features (pad 768). NB=8: v2 king buckets (engine nnue::kcode): perspective king
# square ks (black: ks^56), mirror m = 7 if file>=4, bucket = ((file^m))*2 + (rank>=4); rows bucket*768 + local.
NB = int(os.environ.get('NB', '1')); PAD = NB * 768
IW = np.empty((N, 64), dtype=np.int16); IB = np.empty((N, 64), dtype=np.int16)
CH = 200000
sq = np.arange(64, dtype=np.int16)[None, :]
for i in range(0, N, CH):
    v = B[i:i + CH].astype(np.int16) - 103  # 'g' = 0 (empty); positive = white piece
    kind = np.abs(v) - 1
    wp = v > 0
    if NB == 1:
        sw = sq; sb = sq ^ 56; bw = 0; bb_ = 0
    else:
        kw = np.argmax(v == 6, axis=1).astype(np.int16)[:, None]   # white king
        kb = np.argmax(v == -6, axis=1).astype(np.int16)[:, None]  # black king
        mw = np.where((kw & 7) >= 4, 7, 0).astype(np.int16)
        kb2 = kb ^ 56
        mb = np.where((kb2 & 7) >= 4, 7, 0).astype(np.int16)
        bw = (((kw & 7) ^ mw) * 2 + ((kw >> 3) >= 4)).astype(np.int16) * 768
        bb_ = (((kb2 & 7) ^ mb) * 2 + ((kb2 >> 3) >= 4)).astype(np.int16) * 768
        sw = sq ^ mw; sb = (sq ^ 56) ^ mb
    iw = bw + np.where(wp, 0, 384) + kind * 64 + sw
    ib = bb_ + np.where(wp, 384, 0) + kind * 64 + sb
    IW[i:i + CH] = np.where(v == 0, PAD, iw)
    IB[i:i + CH] = np.where(v == 0, PAD, ib)
del B
# held-out split by game
ng = len(gid); rng = np.random.default_rng(0)
held_g = rng.permutation(ng) < max(1, ng // 10)
held = held_g[GI]
tr = np.where(~held)[0]; ho = np.where(held)[0]
print("train", len(tr), "held", len(ho), "prep s", round(time.time() - t0), flush=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb_w = nn.Embedding(PAD + 1, H, padding_idx=PAD)
        self.emb_b = nn.Embedding(PAD + 1, H, padding_idx=PAD)
        self.bias = nn.Parameter(torch.zeros(H))
        self.L2 = int(os.environ.get('L2', '0'))
        self.LIN = int(os.environ.get('LIN', '0'))
        if self.LIN:
            self.lin = nn.Linear(2 * H, 1, bias=False)
        if self.L2:
            self.h2 = nn.Linear(2 * H, self.L2); self.out = nn.Linear(self.L2, 1)
        else:
            self.out = nn.Linear(2 * H, 1)

    def forward(self, iw, ib, stm):
        aw = self.emb_w(iw).sum(1) + self.bias
        ab = self.emb_b(ib).sum(1) + self.bias
        aw = aw.clamp(0, 1); ab = ab.clamp(0, 1)
        white_first = torch.cat([aw, ab], 1)
        black_first = torch.cat([ab, aw], 1)
        x = torch.where(stm.unsqueeze(1) > 0, white_first, black_first)
        if self.L2:
            h = self.h2(x).clamp(0, 1)
            y = self.out(h).squeeze(1)
        else:
            y = self.out(x).squeeze(1)
        if self.LIN:
            y = y + self.lin(x).squeeze(1)
        return y


def batch(idx):
    iw = torch.from_numpy(IW[idx].astype(np.int64))
    ib = torch.from_numpy(IB[idx].astype(np.int64))
    st = torch.from_numpy(stms[idx].astype(np.int64))
    return iw, ib, st


net = Net()
with torch.no_grad():
    net.emb_w.weight.normal_(0, 0.05); net.emb_b.weight.normal_(0, 0.05)
    net.emb_w.weight[PAD].zero_(); net.emb_b.weight[PAD].zero_()
opt = torch.optim.Adam(net.parameters(), lr=float(os.environ.get("LR", "2e-3")))
BS = 1024
steps_per_ep = len(tr) // BS
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=float(os.environ.get("LR", "2e-3")), total_steps=EPOCHS * steps_per_ep, pct_start=0.05)
for ep in range(EPOCHS):
    perm = np.random.permutation(tr)
    tl = 0.0
    for i in range(steps_per_ep):
        idx = perm[i * BS:(i + 1) * BS]
        iw, ib, st = batch(idx)
        y = torch.from_numpy(Y[idx])
        loss = nn.functional.smooth_l1_loss(net(iw, ib, st), y)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        tl += loss.item()
    with torch.no_grad():
        ps, ys = [], []
        for i in range(0, len(ho), 8192):
            idx = ho[i:i + 8192]
            iw, ib, st = batch(idx)
            ps.append(net(iw, ib, st).numpy()); ys.append(Y[idx])
        p = np.concatenate(ps); y = np.concatenate(ys)
        mae = float(np.abs(p - y).mean())
    print("epoch", ep, "train loss", round(tl / steps_per_ep, 4), "held MAE", round(mae, 3),
          "zero-baseline", round(float(np.abs(y).mean()), 3), "s", round(time.time() - t0), flush=True)
    torch.save(net.state_dict(), OUT)
print("done", flush=True)
