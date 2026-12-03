// Learned eval (experimental): 768 one-hot features (side-to-move relative, black ranks flipped)
// -> 256 ReLU -> 32 ReLU -> 1. Weights from tools/export_net.py (f32 LE), embedded in the binary.
use std::sync::OnceLock;

const RAW: &[u8] = include_bytes!("net.bin");
const H1: usize = 256;
const H2: usize = 32;


struct Net {
    w1: Vec<f32>, // [768][H1]
    b1: Vec<f32>,
    w2: Vec<f32>, // [H2][H1]
    b2: Vec<f32>,
    w3: Vec<f32>, // [H2]
    b3: f32,
}

fn net() -> &'static Net {
    static NET: OnceLock<Net> = OnceLock::new();
    NET.get_or_init(|| {
        let f: Vec<f32> = RAW
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut i = 0;
        let mut take = |n: usize| {
            let v = f[i..i + n].to_vec();
            i += n;
            v
        };
        let w1raw = take(H1 * 768);
        // transpose to [768][H1] so one feature's weights are contiguous
        let mut w1 = vec![0f32; H1 * 768];
        for h in 0..H1 {
            for x in 0..768 {
                w1[x * H1 + h] = w1raw[h * 768 + x];
            }
        }
        let b1 = take(H1);
        let w2 = take(H2 * H1);
        let b2 = take(H2);
        let w3 = take(H2);
        let b3 = take(1)[0];
        Net { w1, b1, w2, b2, w3, b3 }
    })
}

pub type Acc = [[f32; H1]; 2]; // [0] white perspective, [1] black perspective

#[inline]
fn col(persp_white: bool, sq: usize, v: i32) -> usize {
    let ours = (v > 0) == persp_white;
    let (mut r, f) = (sq / 8, sq % 8);
    if !persp_white {
        r = 7 - r;
    }
    (if ours { 0 } else { 384 }) + (v.abs() as usize - 1) * 64 + r * 8 + f
}

/// Accumulators for a whole board (first layer, before ReLU).
pub fn acc_full(b: &[i8; 64]) -> Acc {
    let n = net();
    let mut acc = [[0f32; H1]; 2];
    for p in 0..2 {
        acc[p].copy_from_slice(&n.b1);
        for sq in 0..64 {
            if b[sq] != 0 {
                let c = col(p == 0, sq, b[sq] as i32);
                for h in 0..H1 {
                    acc[p][h] += n.w1[c * H1 + h];
                }
            }
        }
    }
    acc
}

/// Square `sq` changes from `old` to `new` (piece values as in the board array).
#[inline]
pub fn acc_put(acc: &mut Acc, sq: usize, old: i8, new: i8) {
    if old == new {
        return;
    }
    let n = net();
    for p in 0..2 {
        let pw = p == 0;
        if old != 0 {
            let c = col(pw, sq, old as i32);
            for h in 0..H1 {
                acc[p][h] -= n.w1[c * H1 + h];
            }
        }
        if new != 0 {
            let c = col(pw, sq, new as i32);
            for h in 0..H1 {
                acc[p][h] += n.w1[c * H1 + h];
            }
        }
    }
}

/// Eval (centipawns, side-to-move view) from maintained accumulators.
pub fn eval_acc(acc: &Acc, white: bool) -> i32 {
    let n = net();
    let a = &acc[if white { 0 } else { 1 }];
    let mut out = n.b3;
    for j in 0..H2 {
        let mut s = n.b2[j];
        let row = &n.w2[j * H1..(j + 1) * H1];
        let mut t = [0f32; 8];
        for (ac, rc) in a.chunks_exact(8).zip(row.chunks_exact(8)) {
            for k in 0..8 {
                t[k] += ac[k].max(0.0) * rc[k];
            }
        }
        s += t.iter().sum::<f32>();
        if s > 0.0 {
            out += s * n.w3[j];
        }
    }
    (out * 100.0).round() as i32
}

/// Static evaluation from a board (slow path, for checks). `b` uses the data encoding:
/// value v in -6..6 (positive = white), square 0..63 as in the engine's board array.
pub fn nn_eval(b: &[i8; 64], white: bool) -> i32 {
    let n = net();
    let mut acc = [0f32; H1];
    acc.copy_from_slice(&n.b1);
    for sq in 0..64 {
        let v = b[sq] as i32;
        if v == 0 {
            continue;
        }
        let kind = (v.abs() - 1) as usize;
        let ours = (v > 0) == white;
        let (mut r, f) = (sq / 8, sq % 8);
        if !white {
            r = 7 - r;
        }
        let idx = (if ours { 0 } else { 384 }) + kind * 64 + r * 8 + f;
        let col = &n.w1[idx * H1..(idx + 1) * H1];
        for (a, w) in acc.iter_mut().zip(col.iter()) {
            *a += *w;
        }
    }
    let mut out = n.b3;
    for j in 0..H2 {
        let mut s = n.b2[j];
        let row = &n.w2[j * H1..(j + 1) * H1];
        let mut t = [0f32; 8];
        for (ac, rc) in acc.chunks_exact(8).zip(row.chunks_exact(8)) {
            for k in 0..8 {
                t[k] += ac[k].max(0.0) * rc[k];
            }
        }
        s += t.iter().sum::<f32>();
        if s > 0.0 {
            out += s * n.w3[j];
        }
    }
    (out * 100.0).round() as i32
}
