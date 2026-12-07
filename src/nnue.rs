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
    pub w2: [i32; 2 * H],
    pub b2: i32,
}

pub type Acc = [[i16; H]; 2]; // [0] white perspective, [1] black perspective

// Feature of piece v (signed: +kind white, -kind black, kind 1..6) on square s, seen from perspective p
// (0 white, 1 black). Own pieces use block 0..5, enemy pieces 6..11; black's view mirrors the board.
#[inline]
pub fn feat(v: i8, s: usize, p: usize) -> usize {
    let own = (v > 0) == (p == 0);
    let kind = (v.unsigned_abs() - 1) as usize;
    let sq = if p == 0 { s } else { s ^ 56 };
    p * NFEAT + ((if own { 0 } else { 6 }) + kind) * 64 + sq
}

// Weight file (little endian), written by /memory/export_net.py: w1 [2*NFEAT][H] i16 (scale 127),
// b1 [H] i16, w2 [2*H] i32 (scale 6400/127), b2 i32 (scale 6400). Output in centipawns.
pub fn from_bytes(d: &[u8]) -> Net {
    let mut o = 0usize;
    let mut i16_at = |o: &mut usize| { let v = i16::from_le_bytes([d[*o], d[*o + 1]]); *o += 2; v };
    let mut w1 = Vec::with_capacity(2 * NFEAT);
    for _ in 0..2 * NFEAT {
        let mut row = [0i16; H];
        for v in row.iter_mut() { *v = i16_at(&mut o); }
        w1.push(row);
    }
    let mut b1 = [0i16; H];
    for v in b1.iter_mut() { *v = i16_at(&mut o); }
    let mut w2 = [0i32; 2 * H];
    for v in w2.iter_mut() { *v = i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]); o += 4; }
    let b2 = i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
    Net { w1, b1, w2, b2 }
}

pub fn refresh(net: &Net, b: &[i8; 64]) -> Acc {
    let mut acc = [net.b1; 2];
    for p in 0..2 {
        for s in 0..64 {
            if b[s] != 0 {
                upd(net, &mut acc[p], feat(b[s], s, p), 1);
            }
        }
    }
    acc
}

#[inline]
pub fn upd(net: &Net, a: &mut [i16; H], f: usize, sign: i16) {
    let w = &net.w1[f];
    for i in 0..H {
        a[i] = a[i].wrapping_add(sign.wrapping_mul(w[i]));
    }
}

// Applies the change of a move: every square saved in u (old content) against the current board.
pub fn apply_delta(net: &Net, acc: &mut Acc, old: &[(u8, i8)], b: &[i8; 64]) {
    for &(s, ov) in old {
        let s = s as usize;
        let nv = b[s];
        for p in 0..2 {
            if ov != 0 {
                upd(net, &mut acc[p], feat(ov, s, p), -1);
            }
            if nv != 0 {
                upd(net, &mut acc[p], feat(nv, s, p), 1);
            }
        }
    }
}

// Output from the side to move's point of view (white = perspective 0).
pub fn output(net: &Net, acc: &Acc, white: bool) -> i32 {
    let (me, them) = if white { (0, 1) } else { (1, 0) };
    let mut s: i32 = net.b2;
    for i in 0..H {
        s += acc[me][i].clamp(0, 127) as i32 * net.w2[i];
        s += acc[them][i].clamp(0, 127) as i32 * net.w2[H + i];
    }
    s / 64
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
        let mut w2 = [0i32; 2 * H];
        for v in w2.iter_mut() {
            *v = r();
        }
        Net { w1, b1, w2, b2: 5 }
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
                assert_eq!(acc_back(&net, &acc, &u, &p.b), refresh(&net, &before));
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
        for v in &net.w2 { d.extend_from_slice(&v.to_le_bytes()); }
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
                if nv != 0 {
                    upd(net, &mut a[p], feat(nv, s, p), -1);
                }
                if ov != 0 {
                    upd(net, &mut a[p], feat(ov, s, p), 1);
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
