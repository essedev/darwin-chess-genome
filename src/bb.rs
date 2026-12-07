// Bitboard step 1 (plan A.1): attack sets and an is_attacked() check, not wired into the engine yet.
// Square s = rank*8 + file (a1 = 0). Piece kinds as in main.rs: 1 pawn, 2 knight, 3 bishop, 4 rook, 5 queen, 6 king.
#![allow(dead_code)]

#[derive(Clone, Copy)]
pub struct Bits {
    pub white: [u64; 7], // index by kind, occupancy of white pieces
    pub black: [u64; 7],
}

const KN_D: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KG_D: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
const DIAG_D: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ORTH_D: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];

fn leaper(s: usize, d: &[(i32, i32)]) -> u64 {
    let (f, r) = ((s % 8) as i32, (s / 8) as i32);
    let mut a = 0u64;
    for &(dx, dy) in d {
        let (x, y) = (f + dx, r + dy);
        if (0..8).contains(&x) && (0..8).contains(&y) {
            a |= 1u64 << (y * 8 + x);
        }
    }
    a
}

/// Ray masks per direction (dirs 0..8 as RAY_D) from each square, excluding the square itself.
pub struct Rays {
    pub r: [[u64; 64]; 8],
}

const RAY_D: [(i32, i32); 8] = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (-1, -1), (1, -1)];

pub fn rays() -> &'static Rays {
    use std::sync::OnceLock;
    static R: OnceLock<Rays> = OnceLock::new();
    R.get_or_init(|| {
        let mut t = Rays { r: [[0; 64]; 8] };
        for s in 0..64 {
            let (f0, r0) = ((s % 8) as i32, (s / 8) as i32);
            for (d, &(dx, dy)) in RAY_D.iter().enumerate() {
                let (mut x, mut y) = (f0 + dx, r0 + dy);
                while (0..8).contains(&x) && (0..8).contains(&y) {
                    t.r[d][s] |= 1u64 << (y * 8 + x);
                    x += dx;
                    y += dy;
                }
            }
        }
        t
    })
}

/// Attacks along direction d from s with blockers; the ray index increases along positive dirs (0,1,2,3 are
/// not all positive: see RAY_D order, positive when dy*8+dx > 0).
#[inline]
fn ray_att(rt: &Rays, d: usize, s: usize, occ: u64) -> u64 {
    let mut a = rt.r[d][s];
    let bl = a & occ;
    if bl != 0 {
        let idx = if RAY_D[d].1 * 8 + RAY_D[d].0 > 0 { bl.trailing_zeros() } else { 63 - bl.leading_zeros() };
        a &= !rt.r[d][idx as usize];
    }
    a
}

pub struct Tables {
    pub knight: [u64; 64],
    pub king: [u64; 64],
    // pawn[c][s]: squares a pawn of colour c (0 white, 1 black) on s attacks
    pub pawn: [[u64; 64]; 2],
}

pub fn tables() -> &'static Tables {
    use std::sync::OnceLock;
    static T: OnceLock<Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = Tables { knight: [0; 64], king: [0; 64], pawn: [[0; 64]; 2] };
        for s in 0..64 {
            t.knight[s] = leaper(s, &KN_D);
            t.king[s] = leaper(s, &KG_D);
            let (f, r) = ((s % 8) as i32, (s / 8) as i32);
            for (c, dy) in [(0usize, 1i32), (1usize, -1i32)] {
                for dx in [-1i32, 1] {
                    let (x, y) = (f + dx, r + dy);
                    if (0..8).contains(&x) && (0..8).contains(&y) {
                        t.pawn[c][s] |= 1u64 << (y * 8 + x);
                    }
                }
            }
        }
        t
    })
}

/// Sliding attacks along the given directions, stopping at (and including) the first blocker.
pub fn slide(s: usize, occ: u64, d: &[(i32, i32)]) -> u64 {
    let (f0, r0) = ((s % 8) as i32, (s / 8) as i32);
    let mut a = 0u64;
    for &(dx, dy) in d {
        let (mut x, mut y) = (f0 + dx, r0 + dy);
        while (0..8).contains(&x) && (0..8).contains(&y) {
            let bit = 1u64 << (y * 8 + x);
            a |= bit;
            if occ & bit != 0 {
                break;
            }
            x += dx;
            y += dy;
        }
    }
    a
}

/// Toggle piece value v (mailbox encoding, +kind white, -kind black) on square s.
pub fn tog(t: &mut Bits, v: i8, s: usize) {
    if v > 0 {
        t.white[v as usize] ^= 1u64 << s;
    } else if v < 0 {
        t.black[(-v) as usize] ^= 1u64 << s;
    }
}

impl Bits {
    pub fn from_board(b: &[i8; 64]) -> Bits {
        let mut t = Bits { white: [0; 7], black: [0; 7] };
        for s in 0..64 {
            let q = b[s];
            if q > 0 {
                t.white[q as usize] |= 1u64 << s;
            } else if q < 0 {
                t.black[(-q) as usize] |= 1u64 << s;
            }
        }
        t
    }

    pub fn occ(&self) -> u64 {
        let mut o = 0u64;
        for k in 1..7 {
            o |= self.white[k] | self.black[k];
        }
        o
    }

    /// Is square s attacked by any piece of the given colour?
    pub fn attacked(&self, s: usize, by_white: bool) -> bool {
        let t = tables();
        let p = if by_white { &self.white } else { &self.black };
        let occ = self.white.iter().chain(self.black.iter()).fold(0u64, |a, &x| a | x);
        // a pawn of colour c attacks s iff s is in pawn[!c][s] set
        let pawn_src = if by_white { t.pawn[1][s] } else { t.pawn[0][s] };
        if pawn_src & p[1] != 0 {
            return true;
        }
        if t.knight[s] & p[2] != 0 || t.king[s] & p[6] != 0 {
            return true;
        }
        let rt = rays();
        if diag_hq(rt, occ, s) & (p[3] | p[5]) != 0 {
            return true;
        }
        orth_hq(rt, occ, s) & (p[4] | p[5]) != 0
    }
}

/// Bishop-direction attacks from s (hyperbola quintessence; same sets as ray_att on directions 2,3,6,7).
#[inline]
fn diag_hq(rt: &Rays, occ: u64, s: usize) -> u64 {
    let bit = 1u64 << s;
    hq(occ, bit, rt.r[2][s] | rt.r[6][s] | bit) | hq(occ, bit, rt.r[3][s] | rt.r[7][s] | bit)
}

/// Rook-direction attacks from s (hyperbola quintessence; same sets as ray_att on directions 0,1,4,5).
#[inline]
fn orth_hq(rt: &Rays, occ: u64, s: usize) -> u64 {
    let bit = 1u64 << s;
    hq(occ, bit, rt.r[0][s] | rt.r[4][s] | bit) | hq(occ, bit, rt.r[1][s] | rt.r[5][s] | bit)
}

/// One line through s: mask is the whole line including s (bit). Returns the attacked squares on the line (s excluded),
/// stopping at the first blocker in each direction.
#[inline]
fn hq(occ: u64, bit: u64, mask: u64) -> u64 {
    let o = occ & mask;
    let fwd = o.wrapping_sub(bit.wrapping_mul(2));
    let rev = o.reverse_bits().wrapping_sub(bit.reverse_bits().wrapping_mul(2)).reverse_bits();
    (fwd ^ rev) & mask & !bit
}

/// All pieces of either colour attacking square s given occupancy occ (the caller masks with occ).
pub fn all_attackers(b: &Bits, occ: u64, s: usize) -> u64 {
    let t = tables();
    let rt = rays();
    let mut a = (t.pawn[1][s] & b.white[1]) | (t.pawn[0][s] & b.black[1]);
    a |= t.knight[s] & (b.white[2] | b.black[2]);
    a |= t.king[s] & (b.white[6] | b.black[6]);
    a |= diag_hq(rt, occ, s) & (b.white[3] | b.black[3] | b.white[5] | b.black[5]);
    a |= orth_hq(rt, occ, s) & (b.white[4] | b.black[4] | b.white[5] | b.black[5]);
    a & occ
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{attacked, legal_moves, parse_fen, START_FEN};

    #[test]
    fn matches_mailbox_attacks_on_random_games() {
        let mut seed: u64 = 0x9E3779B97F4A7C15;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut checked = 0u64;
        for _game in 0..20 {
            let mut p = parse_fen(START_FEN).unwrap();
            for _ply in 0..200 {
                let bits = Bits::from_board(&p.b);
                for s in 0..64 {
                    for by_white in [true, false] {
                        assert_eq!(bits.attacked(s, by_white), attacked(&p.b, s, by_white), "sq {s} white {by_white}");
                        checked += 1;
                    }
                }
                let moves = legal_moves(&p);
                if moves.is_empty() {
                    break;
                }
                let i = (next() % moves.len() as u64) as usize;
                p = moves[i].1;
            }
        }
        assert!(checked > 100_000);
    }
}

#[cfg(test)]
mod eval_tests {
    use crate::{eval, eval_ref, legal_moves, parse_fen, START_FEN};

    #[test]
    fn bitboard_eval_matches_reference_on_random_games() {
        let mut seed: u64 = 0x2545F4914F6CDD1D;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut checked = 0u64;
        for _game in 0..30 {
            let mut p = parse_fen(START_FEN).unwrap();
            for _ply in 0..200 {
                assert_eq!(eval(&p), eval_ref(&p), "eval differs");
                checked += 1;
                let moves = legal_moves(&p);
                if moves.is_empty() {
                    break;
                }
                let i = (next() % moves.len() as u64) as usize;
                p = moves[i].1;
            }
        }
        assert!(checked > 1000);
    }
}

#[cfg(test)]
mod hq_tests {
    use super::*;
    #[test]
    fn hq_matches_rays() {
        let rt = rays();
        let mut x: u64 = 0x1234_5678_9abc_def1;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let occ = x & x.rotate_left(29) & x.rotate_left(11);
            let s = (x % 64) as usize;
            let rays_d = ray_att(rt, 2, s, occ) | ray_att(rt, 3, s, occ) | ray_att(rt, 6, s, occ) | ray_att(rt, 7, s, occ);
            let rays_o = ray_att(rt, 0, s, occ) | ray_att(rt, 1, s, occ) | ray_att(rt, 4, s, occ) | ray_att(rt, 5, s, occ);
            assert_eq!(diag_hq(rt, occ, s), rays_d, "diag s={} occ={:x}", s, occ);
            assert_eq!(orth_hq(rt, occ, s), rays_o, "orth s={} occ={:x}", s, occ);
        }
    }
}

/// Attack-based features (research, offline NNUE inputs): [mob_w, mob_b, kzatt_w, kzatt_b, hang_w, hang_b, thr_w, thr_b].
/// mob = squares attacked by side not occupied by own pieces; kzatt = enemy attacks on own king zone;
/// hang = own non-king pieces attacked by enemy and undefended; thr = enemy non-king pieces attacked and undefended.
pub fn attack_feats(b: &Bits) -> [f64; 8] {
    let t = tables();
    let rt = rays();
    let occ = b.occ();
    let mut att = [0u64; 2];
    let mut own = [0u64; 2];
    let mut ksq = [0usize; 2];
    for side in 0..2 {
        let p = if side == 0 { &b.white } else { &b.black };
        let mut a = 0u64;
        let mut o = 0u64;
        for k in 1..7 { o |= p[k]; }
        own[side] = o;
        let mut x = p[1];
        while x != 0 {
            let s = x.trailing_zeros() as usize; x &= x - 1;
            a |= if side == 0 { t.pawn[0][s] } else { t.pawn[1][s] };
        }
        let mut x = p[2];
        while x != 0 { let s = x.trailing_zeros() as usize; x &= x - 1; a |= t.knight[s]; }
        let mut x = p[3] | p[5];
        while x != 0 { let s = x.trailing_zeros() as usize; x &= x - 1; a |= diag_hq(rt, occ, s); }
        let mut x = p[4] | p[5];
        while x != 0 { let s = x.trailing_zeros() as usize; x &= x - 1; a |= orth_hq(rt, occ, s); }
        let mut x = p[6];
        if x != 0 { ksq[side] = x.trailing_zeros() as usize; }
        while x != 0 { let s = x.trailing_zeros() as usize; x &= x - 1; a |= t.king[s]; }
        att[side] = a;
    }
    let nonking = |side: usize| -> u64 {
        let p = if side == 0 { &b.white } else { &b.black };
        p[1] | p[2] | p[3] | p[4] | p[5]
    };
    let mut f = [0f64; 8];
    for c in 0..2 {
        let e = 1 - c;
        let kz = t.king[ksq[c]] | (1u64 << ksq[c]);
        f[c] = (att[c] & !own[c]).count_ones() as f64;
        f[2 + c] = (att[e] & kz).count_ones() as f64;
        f[4 + c] = (nonking(c) & att[e] & !att[c]).count_ones() as f64;
        f[6 + c] = (nonking(e) & att[c] & !att[e]).count_ones() as f64;
    }
    f
}
