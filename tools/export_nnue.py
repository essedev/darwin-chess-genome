# Export a train_nnue.py state dict to src/nnue.bin (f32 LE): emb_w[769*H], emb_b[769*H], bias[H], out.w[2H], out.b[1].
# Usage: python3 tools/export_nnue.py NET_PT OUT_BIN
import sys, torch
sd = torch.load(sys.argv[1])
parts = [sd['emb_w.weight'], sd['emb_b.weight'], sd['bias'], sd['out.weight'].reshape(-1), sd['out.bias']]
with open(sys.argv[2], 'wb') as f:
    for p in parts:
        f.write(p.detach().float().contiguous().numpy().astype('<f4').tobytes())
print('wrote', sys.argv[2], sum(p.numel() for p in parts), 'floats')
