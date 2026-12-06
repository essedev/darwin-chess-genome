// NNUE-style evaluation: two perspectives (white view, black view), each a 768-feature sparse input
// (own pieces 0..383, opponent 384..767; black view flips ranks) into an NH-wide accumulator.
// Accumulators are integers (scale NQ) kept by put() in step with the board, so make/unmake
// update them incrementally. Output: clipped ReLU on both accumulators, linear to one score in
// pawns, times 100 = centipawns from the side to move. Weights: nnue.bin (f32 LE, see tools/export_nnue.py).

pub const NH: usize = 128;
pub const NQ: f32 = 4096.0;
const NFEAT: usize = 769; // 768 + one padding row (unused by the engine)

pub static NET_BIN: &[u8] = include_bytes!("nnue.bin");

pub struct Net {
    emb: Vec<[i32; NH]>, // [persp * NFEAT + feature]
    bias: [i32; NH],
    ow: [f32; 2 * NH],
    ob: f32,
}

pub fn net() -> &'static Net {
    static N: std::sync::OnceLock<Net> = std::sync::OnceLock::new();
    N.get_or_init(|| {
        let f: Vec<f32> = NET_BIN
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let n = NFEAT * NH;
        assert_eq!(f.len(), 2 * n + NH + 2 * NH + 1, "nnue.bin size");
        let mut emb = vec![[0i32; NH]; 2 * NFEAT];
        for p in 0..2 {
            for k in 0..NFEAT {
                for j in 0..NH {
                    emb[p * NFEAT + k][j] = (f[p * n + k * NH + j] * NQ).round() as i32;
                }
            }
        }
        let mut bias = [0i32; NH];
        for j in 0..NH {
            bias[j] = (f[2 * n + j] * NQ).round() as i32;
        }
        let mut ow = [0f32; 2 * NH];
        ow.copy_from_slice(&f[2 * n + NH..2 * n + NH + 2 * NH]);
        Net { emb, bias, ow, ob: f[2 * n + NH + 2 * NH] }
    })
}

// Row index of piece v (sign = colour, |v| = kind 1..6) on square s, from perspective p (0 white, 1 black).
#[inline]
fn row(p: usize, v: i8, s: usize) -> usize {
    let white = v > 0;
    let own = white == (p == 0);
    let kind = (v.unsigned_abs() as usize) - 1;
    let sq = if p == 0 { s } else { s ^ 56 };
    p * NFEAT + if own { 0 } else { 384 } + kind * 64 + sq
}

// Adds (sign = 1) or removes (sign = -1) piece v on square s from both accumulators.
#[inline]
pub fn update(acc: &mut [[i32; NH]; 2], v: i8, s: usize, add: bool) {
    let nn = net();
    for p in 0..2 {
        let r = &nn.emb[row(p, v, s)];
        let a = &mut acc[p];
        if add {
            for j in 0..NH {
                a[j] += r[j];
            }
        } else {
            for j in 0..NH {
                a[j] -= r[j];
            }
        }
    }
}

// Accumulators from scratch for a board.
pub fn refresh(b: &[i8; 64]) -> [[i32; NH]; 2] {
    let nn = net();
    let mut acc = [nn.bias; 2];
    for s in 0..64 {
        if b[s] != 0 {
            for p in 0..2 {
                let r = &nn.emb[row(p, b[s], s)];
                for j in 0..NH {
                    acc[p][j] += r[j];
                }
            }
        }
    }
    acc
}

// Centipawn score from the side to move (acc[0] = white view, acc[1] = black view).
pub fn eval(acc: &[[i32; NH]; 2], white: bool) -> i32 {
    let nn = net();
    let (a, b) = if white { (&acc[0], &acc[1]) } else { (&acc[1], &acc[0]) };
    let inv = 1.0 / NQ;
    let mut sum = [0f32; NH];
    for j in 0..NH {
        sum[j] = (a[j] as f32 * inv).clamp(0.0, 1.0) * nn.ow[j] + (b[j] as f32 * inv).clamp(0.0, 1.0) * nn.ow[NH + j];
    }
    let out: f32 = nn.ob + sum.iter().sum::<f32>();
    (out * 100.0).round() as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incremental_matches_refresh() {
        let mut b = [0i8; 64];
        b[0] = 4; b[4] = 6; b[60] = -6; b[59] = -5; b[9] = 1; b[52] = -1;
        let mut acc = refresh(&b);
        // move white pawn 9 -> 17 and capture 52 with a rook on 36 (direct update test)
        update(&mut acc, 1, 9, false);
        update(&mut acc, 1, 17, true);
        update(&mut acc, -1, 52, false);
        update(&mut acc, 4, 36, true);
        b[9] = 0; b[17] = 1; b[52] = 0; b[36] = 4;
        assert!(acc == refresh(&b));
    }
}
