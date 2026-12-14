// NNUE scaffold (road N3): king-independent 768-feature net, two perspectives, incremental
// accumulators. Not wired into eval yet: the hand eval stays the only evaluator. The accumulator
// is updated from the squares changed by a move (Undo.sq), never refreshed inside search.
#![allow(dead_code)]
use crate::Pos;

pub const H: usize = 128;
pub const NFEAT: usize = 768;

pub struct Net {
    pub w1: Vec<[i16; H]>, // 2*NFEAT rows: white perspective 0..768, black perspective 768..1536
    pub b1: [i16; H],
    pub w2: [i16; 2 * H], // |w2| <= 15 in the shipped net (checked in from_bytes): i16 products sum exactly in i32
    pub b2: i32,
    pub nb: usize, // king buckets per perspective: 1 (v1, king-independent) or 8 (v2)
}

pub type Acc = [[i16; H]; 2]; // [0] white perspective, [1] black perspective

// Feature of piece v (signed: +kind white, -kind black, kind 1..6) on square s, seen from perspective p
// (0 white, 1 black). Own pieces use block 0..5, enemy pieces 6..11; black's view mirrors the board.
#[inline]
// kc = king code of perspective p (kcode): row base * 2 + horizontal mirror bit (mirror = xor 7 on squares).
#[inline]
pub fn feat(v: i8, s: usize, p: usize, kc: u32) -> usize {
    let own = (v > 0) == (p == 0);
    let kind = (v.unsigned_abs() - 1) as usize;
    let m = (kc & 1) as usize * 7;
    let sq = (if p == 0 { s } else { s ^ 56 }) ^ m;
    (kc >> 1) as usize + ((if own { 0 } else { 6 }) + kind) * 64 + sq
}

// King code of perspective p with its king on k (v2, nb = 8): king file mirrored onto a-d, bucket =
// (file 0..3) * 2 + (rank >= 4). nb = 1 gives the v1 layout (row base p * NFEAT, no mirror).
#[inline]
pub fn kcode(nb: usize, k: usize, p: usize) -> u32 {
    if nb == 1 { return (p * NFEAT * 2) as u32; }
    let ks = if p == 0 { k } else { k ^ 56 };
    let m = if (ks & 7) >= 4 { 7 } else { 0 };
    let bucket = (((ks & 7) ^ m) * 2 + ((ks >> 3) >= 4) as usize) as usize;
    let base = (p * nb + bucket) * NFEAT;
    (base * 2 + (m > 0) as usize) as u32
}

pub fn king_sq(b: &[i8; 64], white: bool) -> usize {
    let k: i8 = if white { 6 } else { -6 };
    (0..64).find(|&s| b[s] == k).unwrap_or(4)
}

#[inline]
pub fn kcode_of(net: &Net, b: &[i8; 64], p: usize) -> u32 {
    kcode(net.nb, king_sq(b, p == 0), p)
}

// Weight file (little endian), written by /memory/export_net.py: w1 [2*NFEAT][H] i16 (scale 127),
// b1 [H] i16, w2 [2*H] i32 (scale 6400/127), b2 i32 (scale 6400). Output in centipawns.
pub fn from_bytes(d: &[u8]) -> Net {
    let mut o = 0usize;
    let rows = (d.len() - (10 * H + 4)) / (2 * H);
    let nb = rows / (2 * NFEAT);
    let mut i16_at = |o: &mut usize| { let v = i16::from_le_bytes([d[*o], d[*o + 1]]); *o += 2; v };
    let mut w1 = Vec::with_capacity(2 * NFEAT);
    for _ in 0..rows {
        let mut row = [0i16; H];
        for v in row.iter_mut() { *v = i16_at(&mut o); }
        w1.push(row);
    }
    let mut b1 = [0i16; H];
    for v in b1.iter_mut() { *v = i16_at(&mut o); }
    let mut w2 = [0i16; 2 * H];
    for v in w2.iter_mut() { let x = i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]); assert!(x >= i16::MIN as i32 && x <= i16::MAX as i32); *v = x as i16; o += 4; }
    let b2 = i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    Net { w1, b1, w2, b2, nb }
}

pub fn refresh_one(net: &Net, b: &[i8; 64], p: usize) -> [i16; H] {
    let mut a = net.b1;
    let kc = kcode_of(net, b, p);
    for s in 0..64 {
        if b[s] != 0 {
            upd(net, &mut a, feat(b[s], s, p, kc), 1);
        }
    }
    a
}

pub fn refresh(net: &Net, b: &[i8; 64]) -> Acc {
    [refresh_one(net, b, 0), refresh_one(net, b, 1)]
}

#[inline]
pub fn upd(net: &Net, a: &mut [i16; H], f: usize, sign: i16) {
    let w = &net.w1[f];
    for i in 0..H {
        a[i] = a[i].wrapping_add(sign.wrapping_mul(w[i]));
    }
}

// Applies the change of a move: every square saved in u (old content) against the current board.
// A king move changes that perspective's bucket: its accumulator is then refreshed in full.
pub fn apply_delta(net: &Net, acc: &mut Acc, old: &[(u8, i8)], b: &[i8; 64]) {
    for p in 0..2 {
        let kig: i8 = if p == 0 { 6 } else { -6 };
        if net.nb > 1 && old.iter().any(|&(_, ov)| ov == kig) {
            acc[p] = refresh_one(net, b, p);
            continue;
        }
        let kc = kcode_of(net, b, p);
        for &(s, ov) in old {
            let s = s as usize;
            let nv = b[s];
            if ov != 0 {
                upd(net, &mut acc[p], feat(ov, s, p, kc), -1);
            }
            if nv != 0 {
                upd(net, &mut acc[p], feat(nv, s, p, kc), 1);
            }
        }
    }
}

// Output from the side to move's point of view (white = perspective 0).
pub fn output(net: &Net, acc: &Acc, white: bool) -> i32 {
    let (me, them) = if white { (0, 1) } else { (1, 0) };
    let (am, at) = (&acc[me], &acc[them]);
    let (wm, wt) = (&net.w2[..H], &net.w2[H..]);
    let mut sm: i32 = 0;
    let mut st: i32 = 0;
    for i in 0..H {
        sm += am[i].clamp(0, 127) as i32 * wm[i] as i32;
        st += at[i].clamp(0, 127) as i32 * wt[i] as i32;
    }
    (net.b2 + sm + st) / 64
}

// Second hidden layer (road N4): x = [stm acc, nstm acc] clamped to 0..127 (x127 units) -> L2 units
// (clamped to 0..127 after >> 6) -> cp. Weights from export_h2.py (nnue_h2.bin).
pub const L2: usize = 32;
pub struct Head {
    pub w2: Vec<[i16; 2 * H]>, // [L2][256], = h2.weight * 64 (|w| <= 31 in the shipped net)
    pub b2: [i32; L2],         // = h2.bias * 127 * 64
    pub w3: [i32; L2],         // = out.weight * 6400 / 127
    pub b3: i32,               // = out.bias * 6400
    pub wl: [i32; 2 * H],      // linear skip on the clamped accumulators (= lin.weight * 6400 / 127)
}

pub fn head_from_bytes(d: &[u8]) -> Head {
    let mut o = 0usize;
    let mut rd = || { let v = i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]); o += 4; v };
    let mut w2 = vec![[0i16; 2 * H]; L2];
    for row in w2.iter_mut() { for v in row.iter_mut() { let x = rd(); assert!(x >= i16::MIN as i32 && x <= i16::MAX as i32); *v = x as i16; } }
    let mut b2 = [0i32; L2];
    for v in b2.iter_mut() { *v = rd(); }
    let mut w3 = [0i32; L2];
    for v in w3.iter_mut() { *v = rd(); }
    let b3 = rd();
    let mut wl = [0i32; 2 * H];
    for v in wl.iter_mut() { *v = rd(); }
    assert_eq!(o, d.len());
    Head { w2, b2, w3, b3, wl }
}

// Output in cp from the side to move's point of view, through the two hidden layers.
pub fn output2(hd: &Head, acc: &Acc, white: bool) -> i32 {
    let (me, them) = if white { (0, 1) } else { (1, 0) };
    let mut x = [0i16; 2 * H];
    for i in 0..H {
        x[i] = acc[me][i].clamp(0, 127);
        x[H + i] = acc[them][i].clamp(0, 127);
    }
    let mut out = hd.b3;
    for i in 0..2 * H { out += hd.wl[i] * x[i] as i32; }
    for j in 0..L2 {
        let w = &hd.w2[j];
        let mut z = hd.b2[j];
        for i in 0..2 * H { z += w[i] as i32 * x[i] as i32; }
        out += hd.w3[j] * (z >> 6).clamp(0, 127);
    }
    out / 64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{legal_moves, make_mut, unmake_mv, parse_fen, START_FEN};

    fn rand_net(seed: u64) -> Net {
        let mut x = seed | 1;
        let mut r = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % 201) as i32 - 100
        };
        let mut w1 = Vec::with_capacity(2 * NFEAT);
        for _ in 0..2 * NFEAT {
            let mut row = [0i16; H];
            for v in row.iter_mut() {
                *v = r() as i16;
            }
            w1.push(row);
        }
        let mut b1 = [0i16; H];
        for v in b1.iter_mut() {
            *v = r() as i16;
        }
        let mut w2 = [0i16; 2 * H];
        for v in w2.iter_mut() {
            *v = r() as i16;
        }
        Net { w1, b1, w2, b2: 5, nb: 1 }
    }

    // 1000+ random plies: incremental accumulators equal a full refresh after every move and
    // after every unmake (both perspectives, all squares).
    #[test]
    fn incremental_equals_refresh() {
        let net = rand_net(12345);
        let mut seed: u64 = 987654321;
        let mut rnd = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let start = parse_fen(START_FEN).unwrap();
        let mut plies = 0;
        while plies < 3000 {
            let mut p = start;
            let mut acc = refresh(&net, &p.b);
            for _ in 0..200 {
                let mv = legal_moves(&p);
                if mv.is_empty() {
                    break;
                }
                let (m, _) = mv[rnd(mv.len())];
                let before = p.b;
                let before_acc = acc;
                let u = make_mut(&mut p, m);
                apply_delta(&net, &mut acc, &u.sq[..u.n as usize], &p.b);
                assert_eq!(acc, refresh(&net, &p.b));
                let mut q = p;
                unmake_mv(&mut q, &u);
                assert_eq!(q.b, before);
                if net.nb == 1 { assert_eq!(acc_back(&net, &acc, &u, &p.b), refresh(&net, &before)); }
                assert_eq!(before_acc, refresh(&net, &before));
                plies += 1;
                assert_eq!(output(&net, &acc, p.white), output(&net, &refresh(&net, &p.b), p.white));
            }
        }
    }

    // Pos.acc (kept by put()) equals a full refresh after every make, unmake and FEN load.
    // Checked only when USE_NNUE is on (the accumulators are not maintained otherwise).
    #[test]
    fn pos_acc_equals_refresh() {
        if !crate::USE_NNUE { return; }
        let net = crate::nnue_net();
        let mut seed: u64 = 55555;
        let mut rnd = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let start = parse_fen(START_FEN).unwrap();
        let mut plies = 0;
        while plies < 3000 {
            let mut p = start;
            for _ in 0..200 {
                let mv = legal_moves(&p);
                if mv.is_empty() { break; }
                let (m, _) = mv[rnd(mv.len())];
                let before = p;
                let u = make_mut(&mut p, m);
                assert_eq!(p.acc, refresh(net, &p.b));
                let mut q = p;
                unmake_mv(&mut q, &u);
                assert_eq!(q.acc, before.acc);
                assert_eq!(q.acc, refresh(net, &q.b));
                plies += 1;
            }
        }
    }

    // from_bytes reads the export layout (w1 rows, b1, w2, b2) exactly.
    #[test]
    fn from_bytes_layout() {
        let net = rand_net(99);
        let mut d = Vec::new();
        for row in &net.w1 { for v in row { d.extend_from_slice(&v.to_le_bytes()); } }
        for v in &net.b1 { d.extend_from_slice(&v.to_le_bytes()); }
        for v in &net.w2 { d.extend_from_slice(&(*v as i32).to_le_bytes()); }
        d.extend_from_slice(&net.b2.to_le_bytes());
        assert_eq!(d.len(), (2 * NFEAT * H + H) * 2 + 2 * H * 4 + 4);
        let back = from_bytes(&d);
        assert_eq!(back.w1, net.w1);
        assert_eq!(back.b1, net.b1);
        assert_eq!(back.w2, net.w2);
        assert_eq!(back.b2, net.b2);
    }

    // Undo the accumulator change: apply the inverse delta to a copy.
    fn acc_back(net: &Net, acc: &Acc, u: &crate::Undo, after: &[i8; 64]) -> Acc {
        let mut a = *acc;
        // move board from `after` back to `before` squares: sub what is there now, add the old value
        for i in 0..u.n as usize {
            let s = u.sq[i].0 as usize;
            let nv = after[s];
            let ov = u.sq[i].1;
            for p in 0..2 {
                let kc = kcode_of(net, after, p);
                if nv != 0 {
                    upd(net, &mut a[p], feat(nv, s, p, kc), -1);
                }
                if ov != 0 {
                    upd(net, &mut a[p], feat(ov, s, p, kc), 1);
                }
            }
        }
        a
    }

    // Timing (ignored by default): cost of make + delta update + output per move, versus make alone.
    #[test]
    #[ignore]
    fn bench_acc() {
        let net = rand_net(777);
        let mut seed: u64 = 4242;
        let mut rnd = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as usize
        };
        let start = parse_fen(START_FEN).unwrap();
        let mut moves = 0u64;
        let (mut t_make, mut t_acc, mut t_out) = (0f64, 0f64, 0f64);
        let mut sink = 0i64;
        let mut buf: Vec<crate::Mv> = Vec::with_capacity(256);
        while moves < 2_000_000 {
            let mut p = start;
            let mut acc = refresh(&net, &p.b);
            for _ in 0..150 {
                buf.clear();
                crate::gen_moves(&p, &mut buf, false);
                if buf.is_empty() { break; }
                let m = buf[rnd(buf.len())];
                let t0 = std::time::Instant::now();
                let u = make_mut(&mut p, m);
                let t1 = std::time::Instant::now();
                apply_delta(&net, &mut acc, &u.sq[..u.n as usize], &p.b);
                let t2 = std::time::Instant::now();
                sink += output(&net, &acc, p.white) as i64;
                let t3 = std::time::Instant::now();
                t_make += (t1 - t0).as_secs_f64();
                t_acc += (t2 - t1).as_secs_f64();
                t_out += (t3 - t2).as_secs_f64();
                moves += 1;
            }
        }
        eprintln!("moves {} make {:.1} ns acc {:.1} ns out {:.1} ns (sink {})", moves,
            t_make * 1e9 / moves as f64, t_acc * 1e9 / moves as f64, t_out * 1e9 / moves as f64, sink);
    }
}
