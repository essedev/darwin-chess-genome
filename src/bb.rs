// Bitboard step 1 (plan A.1): attack sets and an is_attacked() check, not wired into the engine yet.
// Square s = rank*8 + file (a1 = 0). Piece kinds as in main.rs: 1 pawn, 2 knight, 3 bishop, 4 rook, 5 queen, 6 king.
#![allow(dead_code)]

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
        let occ = self.occ();
        // a pawn of colour c attacks s iff s is in pawn[!c][s] set
        let pawn_src = if by_white { t.pawn[1][s] } else { t.pawn[0][s] };
        if pawn_src & p[1] != 0 {
            return true;
        }
        if t.knight[s] & p[2] != 0 || t.king[s] & p[6] != 0 {
            return true;
        }
        let diag = slide(s, occ, &DIAG_D);
        if diag & (p[3] | p[5]) != 0 {
            return true;
        }
        let orth = slide(s, occ, &ORTH_D);
        orth & (p[4] | p[5]) != 0
    }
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
