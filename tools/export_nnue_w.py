# Export train_nnue.py net (emb_w, emb_b, bias, out) to the src/nnue.rs weight file (from_bytes layout).
# Usage: python3 export_nnue_w.py NET_PT OUT_BIN [CHECK_ROWS_FILE]
# Layout: w1[1536][128] i16 (x127; rows 0..767 white persp, 768.. black persp), b1[128] i16 (x127),
#         w2[256] i32 (x6400/127; stm accumulator first), b2 i32 (x6400). Output = cp.
import sys, struct, numpy as np, torch
sd = {k: v.numpy() for k, v in torch.load(sys.argv[1], map_location='cpu').items()}
w1 = np.concatenate([sd['emb_w.weight'][:768], sd['emb_b.weight'][:768]]) * 127
b1 = sd['bias'] * 127
w2 = sd['out.weight'][0] * 6400 / 127
b2 = sd['out.bias'][0] * 6400
W1 = np.round(w1).astype('<i2'); B1 = np.round(b1).astype('<i2')
W2 = np.round(w2).astype('<i4'); B2 = int(round(b2))
with open(sys.argv[2], 'wb') as f:
    f.write(W1.tobytes()); f.write(B1.tobytes()); f.write(W2.tobytes()); f.write(struct.pack('<i', B2))
print('wrote', sys.argv[2], 'max |w1|', np.abs(W1).max(), 'max |w2|', np.abs(W2).max(), 'b2', B2)
# float vs quantized check on the emb tables (no search): cp = 100 * float_net(x)
if len(sys.argv) > 3:
    def fwd_float(iw, ib, stm):
        aw = np.clip(sd['emb_w.weight'][iw].sum(0) + sd['bias'], 0, 1)
        ab = np.clip(sd['emb_b.weight'][ib].sum(0) + sd['bias'], 0, 1)
        x = np.concatenate([aw, ab]) if stm else np.concatenate([ab, aw])
        return 100 * (x @ sd['out.weight'][0] + sd['out.bias'][0])
    def fwd_int(iw, ib, stm):
        aw = np.clip(W1[iw].astype(np.int64).sum(0) + B1, 0, 127)
        ab = np.clip(W1[768 + ib].astype(np.int64).sum(0) + B1, 0, 127)
        # note: iw/ib here are indices in 0..767 per perspective, so the black table is 768+ib
        x = np.concatenate([aw, ab]) if stm else np.concatenate([ab, aw])
        return (x @ W2.astype(np.int64) + B2) // 64
    rng = np.random.default_rng(1)
    errs = []
    for _ in range(200):
        n = rng.integers(2, 30)
        iw = rng.integers(0, 768, n); ib = rng.integers(0, 768, n)
        stm = bool(rng.integers(0, 2))
        errs.append(fwd_int(iw, ib, stm) - fwd_float(iw, ib, stm))
    e = np.array(errs, dtype=float)
    print('quantization error cp: mean', e.mean().round(2), 'max abs', np.abs(e).max().round(2))
