# Export a 2-hidden-layer net (train2_nnue.py with L2=32, H=128) to the engine files.
# Usage: python3 export_h2.py NET_PT OUT_W1_BIN OUT_HEAD_BIN
# OUT_W1_BIN: same layout as export_nnue_w.py (w1 [1536][128] i16 x127, b1 [128] i16 x127), w2 part zeros.
# OUT_HEAD_BIN: W2q [L2][256] i32 (= h2.weight*64), b2q [L2] i32 (= h2.bias*127*64),
#               W3q [L2] i32 (= out.weight*6400/127), b3q i32 (= out.bias*6400). Read by nnue::head_from_bytes.
import sys, struct, numpy as np, torch
sd = {k: v.numpy() for k, v in torch.load(sys.argv[1], map_location='cpu').items()}
NBW = (sd['emb_w.weight'].shape[0] - 1) // 768
assert NBW == 1, 'v1 layout only'
NR = 768
w1 = np.concatenate([sd['emb_w.weight'][:NR], sd['emb_b.weight'][:NR]]) * 127
b1 = sd['bias'] * 127
W1 = np.round(w1).astype('<i2'); B1 = np.round(b1).astype('<i2')
with open(sys.argv[2], 'wb') as f:
    f.write(W1.tobytes()); f.write(B1.tobytes()); f.write(np.zeros(256, '<i4').tobytes()); f.write(struct.pack('<i', 0))
W2 = np.round(sd['h2.weight'] * 64).astype('<i4')
B2 = np.round(sd['h2.bias'] * 127 * 64).astype('<i4')
W3 = np.round(sd['out.weight'][0] * 6400 / 127).astype('<i4')
B3 = int(round(float(sd['out.bias'][0]) * 6400))
assert np.abs(W2).max() < 2**20 and np.abs(W3).max() < 2**20
with open(sys.argv[3], 'wb') as f:
    f.write(W2.tobytes()); f.write(B2.tobytes()); f.write(W3.tobytes()); f.write(struct.pack('<i', B3))
    # linear skip on the clamped accumulators (stm first): cp = 100*lin.x  ->  int = lin*6400/127 * x_unit
    WL = np.round(sd['lin.weight'][0] * 6400 / 127).astype('<i4') if 'lin.weight' in sd else np.zeros(2 * 128, '<i4')
    assert len(WL) == 256 and np.abs(WL).max() < 2**20
    f.write(WL.tobytes())
print('wrote', sys.argv[2], sys.argv[3], 'L2', W2.shape[0], 'max|W2|', np.abs(W2).max(), 'max|W3|', np.abs(W3).max(), 'B3', B3)
