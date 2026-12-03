import torch

def feats(board, stm):
    # side-to-move relative: ours at 0..383, theirs at 384..767; ranks flipped for black
    x = torch.zeros(768)
    for sq, c in enumerate(board):
        v = ord(c) - 97 - 6
        if v == 0:
            continue
        kind = abs(v) - 1
        ours = (v > 0) == (stm == "w")
        r, f = sq // 8, sq % 8
        if stm == "b":
            r = 7 - r
        x[(0 if ours else 6 * 64) + kind * 64 + r * 8 + f] = 1.0
    return x


