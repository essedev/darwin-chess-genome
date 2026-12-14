use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant};
mod bb;
mod nnue;

const MAXD: u32 = 20;

// Square index: 0 = a1 .. 7 = h1, 56 = a8 .. 63 = h8.
// Piece codes: 1 P, 2 N, 3 B, 4 R, 5 Q, 6 K; white positive, black negative.

const KN: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KG: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
const KG8: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
const DIAG: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const ORTH: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
// Precomputed rays per square and direction (squares in step order), for knight/king (one step) and sliders.
// Directions 0..4 are DIAG, 4..8 ORTH, so a bishop uses 0..4, a rook 4..8 and a queen 0..8 (as before).
const DIRS8: [(i32, i32); 8] = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)];
#[derive(Clone, Copy)]
struct Ray {
    n: u8,
    sq: [u8; 7],
}
const fn build_rays(dirs: &[(i32, i32); 8], slide: bool) -> [[Ray; 8]; 64] {
    let mut out = [[Ray { n: 0, sq: [0; 7] }; 8]; 64];
    let mut s = 0;
    while s < 64 {
        let f = (s % 8) as i32;
        let r = (s / 8) as i32;
        let mut d = 0;
        while d < 8 {
            let (dx, dy) = dirs[d];
            let mut x = f + dx;
            let mut y = r + dy;
            let mut n = 0;
            while x >= 0 && x < 8 && y >= 0 && y < 8 {
                out[s][d].sq[n] = (y * 8 + x) as u8;
                n += 1;
                if !slide {
                    break;
                }
                x += dx;
                y += dy;
            }
            out[s][d].n = n as u8;
            d += 1;
        }
        s += 1;
    }
    out
}
const KN8: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
static KNT: [[Ray; 8]; 64] = build_rays(&KN8, false);
static KGT: [[Ray; 8]; 64] = build_rays(&KG8, false);
static RAYS: [[Ray; 8]; 64] = build_rays(&DIRS8, true);
// Full ray bitboards per direction and square (no blocker), for the bitboard slider generation.
const fn build_masks(dirs: &[(i32, i32); 8]) -> [[u64; 64]; 8] {
    let mut out = [[0u64; 64]; 8];
    let mut d = 0;
    while d < 8 {
        let mut s = 0;
        while s < 64 {
            let (dx, dy) = dirs[d];
            let mut x = (s % 8) as i32 + dx;
            let mut y = (s / 8) as i32 + dy;
            let mut m = 0u64;
            while x >= 0 && x < 8 && y >= 0 && y < 8 {
                m |= 1u64 << (y * 8 + x);
                x += dx;
                y += dy;
            }
            out[d][s] = m;
            s += 1;
        }
        d += 1;
    }
    out
}
static RAYM: [[u64; 64]; 8] = build_masks(&DIRS8);
const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Mv {
    from: u8,
    to: u8,
    promo: u8, // 0 or piece kind 2..5
}

#[derive(Clone, Copy)]
struct Pos {
    b: [i8; 64],
    white: bool,
    castle: u8, // 1 K, 2 Q, 4 k, 8 q
    ep: i8,     // -1 none
    bits: bb::Bits, // piece bitboards, kept in step with b by put()
    zp: u64,        // piece-square Zobrist part, kept in step with b by put()
    st: [i32; 4],   // static eval sums (material+square terms, pst mg, pst eg, phase), kept by put()
    hm: u8,         // halfmove clock: plies since the last pawn move or capture (fifty-move rule)
    acc: nnue::Acc, // NNUE accumulators, kept by put() when USE_NNUE (zero otherwise)
    kb: [u32; 2],   // NNUE king codes per perspective (nnue::kcode), kept by make_mut()
}

fn on(f: i32, r: i32) -> Option<usize> {
    if (0..8).contains(&f) && (0..8).contains(&r) {
        Some((r * 8 + f) as usize)
    } else {
        None
    }
}

#[allow(dead_code)]
fn attacked(b: &[i8; 64], s: usize, by_white: bool) -> bool {
    let sign: i8 = if by_white { 1 } else { -1 };
    let f = (s % 8) as i32;
    let r = (s / 8) as i32;
    let pr = if by_white { r - 1 } else { r + 1 };
    for df in [-1, 1] {
        if let Some(t) = on(f + df, pr) {
            if b[t] == sign * 1 {
                return true;
            }
        }
    }
    for (dx, dy) in KN {
        if let Some(t) = on(f + dx, r + dy) {
            if b[t] == sign * 2 {
                return true;
            }
        }
    }
    for (dx, dy) in KG {
        if let Some(t) = on(f + dx, r + dy) {
            if b[t] == sign * 6 {
                return true;
            }
        }
    }
    for (dirs, pk) in [(DIAG.as_slice(), 3i8), (ORTH.as_slice(), 4i8)] {
        for &(dx, dy) in dirs {
            let (mut x, mut y) = (f + dx, r + dy);
            while let Some(t) = on(x, y) {
                let q = b[t];
                if q != 0 {
                    if q == sign * pk || q == sign * 5 {
                        return true;
                    }
                    break;
                }
                x += dx;
                y += dy;
            }
        }
    }
    false
}

fn push_promos(out: &mut Vec<Mv>, from: usize, to: usize, promo_rank: usize) {
    if to / 8 == promo_rank {
        for pk in [2u8, 3, 4, 5] {
            out.push(Mv { from: from as u8, to: to as u8, promo: pk });
        }
    } else {
        out.push(Mv { from: from as u8, to: to as u8, promo: 0 });
    }
}

fn gen_moves(p: &Pos, out: &mut Vec<Mv>, caps_only: bool) {
    let side: i8 = if p.white { 1 } else { -1 };
    // own pieces in increasing square order (the same order as a scan of all 64 squares)
    let mut own = if p.white { p.bits.white.iter().fold(0u64, |a, &x| a | x) } else { p.bits.black.iter().fold(0u64, |a, &x| a | x) };
    let own_bb = own;
    let all_occ = p.bits.occ();
    while own != 0 {
        let s = own.trailing_zeros() as usize;
        own &= own - 1;
        let pc = p.b[s];
        let f = (s % 8) as i32;
        let r = (s / 8) as i32;
        match pc.abs() {
            1 => {
                let dir: i32 = 8 * side as i32;
                let promo_rank: usize = if p.white { 7 } else { 0 };
                let start_rank = if p.white { 1 } else { 6 };
                let t1 = s as i32 + dir;
                if (0..64).contains(&t1) && p.b[t1 as usize] == 0 {
                    if !caps_only || r + side as i32 == promo_rank as i32 {
                        push_promos(out, s, t1 as usize, promo_rank);
                    }
                    let t2 = t1 + dir;
                    if !caps_only && r == start_rank && p.b[t2 as usize] == 0 {
                        out.push(Mv { from: s as u8, to: t2 as u8, promo: 0 });
                    }
                }
                for df in [-1, 1] {
                    if let Some(t) = on(f + df, r + side as i32) {
                        let q = p.b[t];
                        if (q != 0 && q.signum() != side) || t as i8 == p.ep {
                            push_promos(out, s, t, promo_rank);
                        }
                    }
                }
            }
            2 => {
                for ray in KNT[s].iter() {
                    if ray.n == 0 {
                        continue;
                    }
                    let t = ray.sq[0] as usize;
                    if p.b[t].signum() != side && (!caps_only || p.b[t] != 0) {
                        out.push(Mv { from: s as u8, to: t as u8, promo: 0 });
                    }
                }
            }
            6 => {
                for ray in KGT[s].iter() {
                    if ray.n == 0 {
                        continue;
                    }
                    let t = ray.sq[0] as usize;
                    if p.b[t].signum() != side && (!caps_only || p.b[t] != 0) {
                        out.push(Mv { from: s as u8, to: t as u8, promo: 0 });
                    }
                }
                let opp_white = !p.white;
                if !caps_only && p.white && s == 4 {
                    if p.castle & 1 != 0
                        && p.b[5] == 0
                        && p.b[6] == 0
                        && p.b[7] == 4
                        && !p.bits.attacked(4, opp_white)
                        && !p.bits.attacked(5, opp_white)
                        && !p.bits.attacked(6, opp_white)
                    {
                        out.push(Mv { from: 4, to: 6, promo: 0 });
                    }
                    if p.castle & 2 != 0
                        && p.b[1] == 0
                        && p.b[2] == 0
                        && p.b[3] == 0
                        && p.b[0] == 4
                        && !p.bits.attacked(4, opp_white)
                        && !p.bits.attacked(3, opp_white)
                        && !p.bits.attacked(2, opp_white)
                    {
                        out.push(Mv { from: 4, to: 2, promo: 0 });
                    }
                }
                if !caps_only && !p.white && s == 60 {
                    if p.castle & 4 != 0
                        && p.b[61] == 0
                        && p.b[62] == 0
                        && p.b[63] == -4
                        && !p.bits.attacked(60, opp_white)
                        && !p.bits.attacked(61, opp_white)
                        && !p.bits.attacked(62, opp_white)
                    {
                        out.push(Mv { from: 60, to: 62, promo: 0 });
                    }
                    if p.castle & 8 != 0
                        && p.b[57] == 0
                        && p.b[58] == 0
                        && p.b[59] == 0
                        && p.b[56] == -4
                        && !p.bits.attacked(60, opp_white)
                        && !p.bits.attacked(59, opp_white)
                        && !p.bits.attacked(58, opp_white)
                    {
                        out.push(Mv { from: 60, to: 58, promo: 0 });
                    }
                }
            }
            kind => {
                let (d0, d1) = match kind {
                    3 => (0, 4),
                    4 => (4, 8),
                    _ => (0, 8),
                };
                // bitboard rays, same order as the mailbox walk: per direction, nearest square first
                for d in d0..d1 {
                    let mut a = RAYM[d][s];
                    let bl = a & all_occ;
                    let fwd = DIRS8[d].0 + 8 * DIRS8[d].1 > 0;
                    if bl != 0 {
                        let idx = if fwd { bl.trailing_zeros() } else { 63 - bl.leading_zeros() } as usize;
                        a &= !RAYM[d][idx];
                    }
                    let mut t = if caps_only { a & (all_occ & !own_bb) } else { a & !own_bb };
                    while t != 0 {
                        let b = if fwd { t.trailing_zeros() } else { 63 - t.leading_zeros() } as usize;
                        t &= !(1u64 << b);
                        out.push(Mv { from: s as u8, to: b as u8, promo: 0 });
                    }
                }
            }
        }
    }
}

fn castle_mask(s: usize) -> u8 {
    match s {
        0 => 2,
        4 => 3,
        7 => 1,
        56 => 8,
        60 => 12,
        63 => 4,
        _ => 0,
    }
}

fn put_b(q: &mut Pos, s: usize, v: i8) {
    let k = zkeys();
    let old = q.b[s];
    if old != 0 {
        q.zp ^= k[(old + 6) as usize][s];
        let c = stat(old, s);
        for j in 0..4 {
            q.st[j] -= c[j];
        }
    }
    if v != 0 {
        q.zp ^= k[(v + 6) as usize][s];
        let c = stat(v, s);
        for j in 0..4 {
            q.st[j] += c[j];
        }
    }
    bb::tog(&mut q.bits, old, s);
    q.b[s] = v;
    bb::tog(&mut q.bits, v, s);
}

// put() plus the NNUE accumulator update (flag USE_NNUE); unmake_mv restores q.acc from its Undo instead.
fn put(q: &mut Pos, s: usize, v: i8) {
    let old = q.b[s];
    put_b(q, s, v);
    if USE_NNUE {
        let net = nnue_net();
        for p in 0..2 {
            if old != 0 { nnue::upd(net, &mut q.acc[p], nnue::feat(old, s, p, q.kb[p]), -1); }
            if v != 0 { nnue::upd(net, &mut q.acc[p], nnue::feat(v, s, p, q.kb[p]), 1); }
        }
    }
}

// Static eval terms of one piece on square s: [material (incl. square bonuses), pst mg, pst eg, phase].
// Only terms that depend on the piece and its square alone; rook file and passed pawns are read in eval().
fn stat(v: i8, s: usize) -> [i32; 4] {
    STAT[(v + 6) as usize * 64 + s]
}

// Table of stat_calc for every piece value and square (built at compile time).
static STAT: [[i32; 4]; 13 * 64] = build_stat();
const fn build_stat() -> [[i32; 4]; 13 * 64] {
    let mut t = [[0i32; 4]; 13 * 64];
    let mut i = 0;
    while i < 13 * 64 {
        t[i] = stat_calc((i / 64) as i8 - 6, i % 64);
        i += 1;
    }
    t
}

const fn stat_calc(v: i8, s: usize) -> [i32; 4] {
    if v == 0 {
        return [0; 4];
    }
    let white = v > 0;
    let kind = v.unsigned_abs() as usize;
    let sg: i32 = if white { 1 } else { -1 };
    let (r, f) = (s / 8, s % 8);
    let idx = if white { (7 - r) * 8 + f } else { r * 8 + f };
    let mg = sg * PST_MG[kind - 1][idx];
    let eg = sg * if kind == 6 { KING_EG[idx] } else { PST_MG[kind - 1][idx] };
    let mut m = value(kind as i8);
    if (kind == 2 || kind == 3) && matches!(s, 27 | 28 | 35 | 36) {
        m += 10;
    }
    if kind == 2 && matches!(s, 18 | 21 | 42 | 45) {
        m += 6;
    }
    if kind == 1 {
        m += if white { 2 * (r as i32 - 1) } else { 2 * (6 - r as i32) };
    }
    [sg * m, mg, eg, PHASE_W[kind]]
}

fn st_of(b: &[i8; 64]) -> [i32; 4] {
    let mut t = [0i32; 4];
    for (s, &v) in b.iter().enumerate() {
        let c = stat(v, s);
        for j in 0..4 {
            t[j] += c[j];
        }
    }
    t
}

// Piece-square part of the Zobrist key of a board (the same keys put() updates incrementally).
fn zp_of(b: &[i8; 64]) -> u64 {
    let k = zkeys();
    let mut h = 0u64;
    for (s, &v) in b.iter().enumerate() {
        if v != 0 {
            h ^= k[(v + 6) as usize][s];
        }
    }
    h
}

// Undo record of an in-place move: the squares it changed (old contents, in change order) and the scalar fields.
#[derive(Clone, Copy)]
struct Undo {
    sq: [(u8, i8); 5],
    n: u8,
    castle: u8,
    ep: i8,
    white: bool,
    hm: u8,
    acc: nnue::Acc,
    kb: [u32; 2],
}

// Makes m in place (put() keeps bits, zp and st in step); unmake_mv restores q exactly.
fn make_mut(q: &mut Pos, m: Mv) -> Undo {
    let mut u = Undo { sq: [(0, 0); 5], n: 0, castle: q.castle, ep: q.ep, white: q.white, hm: q.hm, acc: if USE_NNUE { q.acc } else { [[0; nnue::H]; 2] }, kb: q.kb };
    let old_ep = q.ep;
    let from = m.from as usize;
    let to = m.to as usize;
    let pc = q.b[from];
    let side = pc.signum();
    let kind = pc.abs();
    let save = |q: &mut Pos, s: usize, v: i8, u: &mut Undo| {
        u.sq[u.n as usize] = (s as u8, q.b[s]);
        u.n += 1;
        put(q, s, v);
    };
    save(q, from, 0, &mut u);
    let cap = q.b[to];
    if kind == 1 && to as i8 == old_ep && cap == 0 && from % 8 != to % 8 {
        save(q, (to as i32 - 8 * side as i32) as usize, 0, &mut u);
    }
    save(q, to, if m.promo != 0 { m.promo as i8 * side } else { pc }, &mut u);
    if kind == 6 && (to as i32 - from as i32).abs() == 2 {
        match to {
            6 => { save(q, 7, 0, &mut u); save(q, 5, 4, &mut u); }
            2 => { save(q, 0, 0, &mut u); save(q, 3, 4, &mut u); }
            62 => { save(q, 63, 0, &mut u); save(q, 61, -4, &mut u); }
            58 => { save(q, 56, 0, &mut u); save(q, 59, -4, &mut u); }
            _ => {}
        }
    }
    q.ep = if kind == 1 && (to as i32 - from as i32).abs() == 16 {
        ((from + to) / 2) as i8
    } else {
        -1
    };
    q.castle &= !(castle_mask(from) | castle_mask(to));
    q.hm = if kind == 1 || cap != 0 { 0 } else { q.hm.saturating_add(1) };
    q.white = !u.white;
    if USE_NNUE && kind == 6 && nnue_net().nb > 1 {
        // the king moved: its perspective's bucket changed, so its accumulator is rebuilt from the board
        let p = if side > 0 { 0 } else { 1 };
        q.kb[p] = nnue::kcode(nnue_net().nb, to, p);
        q.acc[p] = nnue::refresh_one(nnue_net(), &q.b, p);
    }
    u
}

fn unmake_mv(q: &mut Pos, u: &Undo) {
    for i in (0..u.n as usize).rev() {
        let (s, v) = u.sq[i];
        put_b(q, s as usize, v);
    }
    if USE_NNUE { q.acc = u.acc; q.kb = u.kb; }
    q.castle = u.castle;
    q.ep = u.ep;
    q.white = u.white;
    q.hm = u.hm;
}

fn make(p: &Pos, m: Mv) -> Pos {
    let mut q = *p;
    make_mut(&mut q, m);
    q
}

fn in_check_after(q: &Pos, mover_white: bool) -> bool {
    let king = if mover_white { 6 } else { -6 };
    match q.b.iter().position(|&x| x == king) {
        Some(ks) => q.bits.attacked(ks, !mover_white),
        None => false,
    }
}

// King square of the given colour, found once per node (legality checks reuse it).
fn king_of(p: &Pos, white: bool) -> Option<usize> {
    let bb = if white { p.bits.white[6] } else { p.bits.black[6] };
    if bb == 0 { None } else { Some(bb.trailing_zeros() as usize) }
}

// Legality of move m (from the position with king square ks) after it was made as q.
fn legal_fast(q: &Pos, m: Mv, ks: Option<usize>, mover_white: bool) -> bool {
    match ks {
        Some(k) => {
            let s = if m.from as usize == k { m.to as usize } else { k };
            !q.bits.attacked(s, !mover_white)
        }
        None => true,
    }
}

fn legal_moves(p: &Pos) -> Vec<(Mv, Pos)> {
    let mut v = Vec::with_capacity(48);
    gen_moves(p, &mut v, false);
    let mut out = Vec::with_capacity(v.len());
    let ks = king_of(p, p.white);
    for m in v {
        let q = make(p, m);
        if legal_fast(&q, m, ks, p.white) {
            out.push((m, q));
        }
    }
    out
}

fn perft(p: &Pos, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = legal_moves(p);
    if depth == 1 {
        return moves.len() as u64;
    }
    moves.iter().map(|(_, q)| perft(q, depth - 1)).sum()
}

fn sq_name(s: u8) -> String {
    let s = s as usize;
    format!("{}{}", (b'a' + (s % 8) as u8) as char, (b'1' + (s / 8) as u8) as char)
}

fn mv_str(m: Mv) -> String {
    let mut s = format!("{}{}", sq_name(m.from), sq_name(m.to));
    if m.promo != 0 {
        s.push(b" nbrq"[m.promo as usize - 1] as char);
    }
    s
}

fn parse_fen(fen: &str) -> Option<Pos> {
    let f: Vec<&str> = fen.split_whitespace().collect();
    if f.len() < 4 {
        return None;
    }
    let mut b = [0i8; 64];
    let mut r: i32 = 7;
    let mut file: i32 = 0;
    for c in f[0].chars() {
        match c {
            '/' => { r -= 1; file = 0; }
            '1'..='8' => file += c as i32 - '0' as i32,
            _ => {
                let kind = match c.to_ascii_lowercase() {
                    'p' => 1,
                    'n' => 2,
                    'b' => 3,
                    'r' => 4,
                    'q' => 5,
                    'k' => 6,
                    _ => return None,
                };
                let sign = if c.is_ascii_uppercase() { 1 } else { -1 };
                let s = on(file, r)?;
                b[s] = kind * sign;
                file += 1;
            }
        }
    }
    let white = f[1] == "w";
    let mut castle = 0;
    for c in f[2].chars() {
        castle |= match c { 'K' => 1, 'Q' => 2, 'k' => 4, 'q' => 8, _ => 0 };
    }
    let ep = if f[3] == "-" {
        -1
    } else {
        let bs = f[3].as_bytes();
        ((bs[0] - b'a') as i32 + 8 * (bs[1] - b'1') as i32) as i8
    };
    let zp = zp_of(&b);
    let st = st_of(&b);
    let hm = f.get(4).and_then(|t| t.parse::<u8>().ok()).unwrap_or(0);
    let acc = if USE_NNUE { nnue::refresh(nnue_net(), &b) } else { [[0i16; nnue::H]; 2] };
    let kb = if USE_NNUE { [nnue::kcode_of(nnue_net(), &b, 0), nnue::kcode_of(nnue_net(), &b, 1)] } else { [0; 2] };
    Some(Pos { bits: bb::Bits::from_board(&b), b, white, castle, ep, zp, st, hm, acc, kb })
}

fn parse_move(p: &Pos, s: &str) -> Option<Mv> {
    let bs = s.as_bytes();
    if bs.len() < 4 {
        return None;
    }
    let from = (bs[0].wrapping_sub(b'a') as usize) + 8 * (bs[1].wrapping_sub(b'1') as usize);
    let to = (bs[2].wrapping_sub(b'a') as usize) + 8 * (bs[3].wrapping_sub(b'1') as usize);
    let promo = if bs.len() >= 5 {
        match bs[4] { b'n' => 2, b'b' => 3, b'r' => 4, b'q' => 5, _ => 0 }
    } else {
        0
    };
    legal_moves(p)
        .into_iter()
        .map(|(m, _)| m)
        .find(|m| m.from as usize == from && m.to as usize == to && m.promo == promo)
}

const fn value(kind: i8) -> i32 {
    match kind {
        1 => 100,
        2 => 320,
        3 => 330,
        4 => 500,
        5 => 900,
        _ => 0,
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

// Piece-square tables (simplified, rows listed from rank 8 down to rank 1), indexed by kind-1
// (pawn, knight, bishop, rook, queen, king). Tapered: king uses KING_EG when the game is thin.
const PST_MG: [[i32; 64]; 6] = [
    [0,0,0,0,0,0,0,0, 50,50,50,50,50,50,50,50, 10,10,20,30,30,20,10,10, 5,5,10,25,25,10,5,5, 0,0,0,20,20,0,0,0, 5,-5,-10,0,0,-10,-5,5, 5,10,10,-20,-20,10,10,5, 0,0,0,0,0,0,0,0],
    [-50,-40,-30,-30,-30,-30,-40,-50, -40,-20,0,0,0,0,-20,-40, -30,0,10,15,15,10,0,-30, -30,5,15,20,20,15,5,-30, -30,0,15,20,20,15,0,-30, -30,5,10,15,15,10,5,-30, -40,-20,0,5,5,0,-20,-40, -50,-40,-30,-30,-30,-30,-40,-50],
    [-20,-10,-10,-10,-10,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,10,10,5,0,-10, -10,5,5,10,10,5,5,-10, -10,0,10,10,10,10,0,-10, -10,10,10,10,10,10,10,-10, -10,5,0,0,0,0,5,-10, -20,-10,-10,-10,-10,-10,-10,-20],
    [0,0,0,0,0,0,0,0, 5,10,10,10,10,10,10,5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, -5,0,0,0,0,0,0,-5, 0,0,0,5,5,0,0,0],
    [-20,-10,-10,-5,-5,-10,-10,-20, -10,0,0,0,0,0,0,-10, -10,0,5,5,5,5,0,-10, -5,0,5,5,5,5,0,-5, 0,0,5,5,5,5,0,-5, -10,5,5,5,5,5,0,-10, -10,0,5,0,0,0,0,-10, -20,-10,-10,-5,-5,-10,-10,-20],
    [-30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -30,-40,-40,-50,-50,-40,-40,-30, -20,-30,-30,-40,-40,-30,-30,-20, -10,-20,-20,-20,-20,-20,-20,-10, 20,20,0,0,0,0,20,20, 20,30,10,0,0,10,30,20],
];
const KING_EG: [i32; 64] = [-50,-40,-30,-20,-20,-30,-40,-50, -30,-20,-10,0,0,-10,-20,-30, -30,-10,20,30,30,20,-10,-30, -30,-10,30,40,40,30,-10,-30, -30,-10,30,40,40,30,-10,-30, -30,-10,20,30,30,20,-10,-30, -30,-30,0,0,0,0,-30,-30, -50,-30,-30,-30,-30,-30,-30,-50];
// game phase weight per kind (pawn, knight, bishop, rook, queen, king)
const PHASE_W: [i32; 7] = [0, 0, 1, 1, 2, 4, 0];

// Pawn hash: passed-pawn sums and file masks depend on the pawns alone.
#[derive(Clone, Copy)]
struct PawnEnt {
    wp: u64,
    bp: u64,
    mg: i32,
    eg: i32,
    files: u8,
    passers: u64,
}

const PAWN_HASH_BITS: u32 = 14;

thread_local! {
    static PAWN_HASH: std::cell::RefCell<Vec<PawnEnt>> = std::cell::RefCell::new(
        vec![PawnEnt { wp: u64::MAX, bp: u64::MAX, mg: 0, eg: 0, files: 0, passers: 0 }; 1 << PAWN_HASH_BITS]
    );
}

// (passed-pawn mg, passed-pawn eg, file mask of all pawns) for the two pawn sets
fn pawn_terms(wp: u64, bp: u64) -> (i32, i32, u8, u64) {
    let mut passers = 0u64;
    let mut max_b = [-1i32; 8]; // highest rank of a black pawn on each file
    let mut min_w = [8i32; 8]; // lowest rank of a white pawn on each file
    let mut files = 0u8;
    let mut w = wp;
    while w != 0 {
        let s = w.trailing_zeros() as usize;
        w &= w - 1;
        let f = s % 8;
        min_w[f] = min_w[f].min((s / 8) as i32);
        files |= 1 << f;
    }
    let mut b = bp;
    while b != 0 {
        let s = b.trailing_zeros() as usize;
        b &= b - 1;
        let f = s % 8;
        max_b[f] = max_b[f].max((s / 8) as i32);
        files |= 1 << f;
    }
    let mut pst_mg = 0;
    let mut pst_eg = 0;
    for white in [true, false] {
        let sg: i32 = if white { 1 } else { -1 };
        let mut pb = if white { wp } else { bp };
        while pb != 0 {
            let s = pb.trailing_zeros() as usize;
            pb &= pb - 1;
            let (r, f) = (s / 8, s % 8);
            let ri = r as i32;
            let lo = (f as i32 - 1).max(0) as usize;
            let hi = (f + 1).min(7);
            let passed = if white {
                (lo..=hi).all(|ff| max_b[ff] <= ri)
            } else {
                (lo..=hi).all(|ff| min_w[ff] >= ri)
            };
            if !passed {
                // backward pawn: no friendly pawn on an adjacent file at or behind it, and its stop square is attacked by an enemy pawn
                let mut support = false;
                let mut att = false;
                for ff in [f as i32 - 1, f as i32 + 1] {
                    if !(0..=7).contains(&ff) {
                        continue;
                    }
                    let ff = ff as usize;
                    if white {
                        support |= min_w[ff] <= ri;
                        att |= ri + 2 <= 7 && (bp >> (((ri + 2) * 8) as u32 + ff as u32)) & 1 == 1;
                    } else {
                        support |= max_b[ff] >= ri;
                        att |= ri - 2 >= 0 && (wp >> (((ri - 2) * 8) as u32 + ff as u32)) & 1 == 1;
                    }
                }
                if !support && att {
                    pst_mg -= sg * 8;
                    pst_eg -= sg * 6;
                }
            }
            if passed {
                let steps = if white { ri - 1 } else { 6 - ri }.clamp(0, 6) as usize;
                let bon = [0, 5, 10, 20, 35, 60, 100][steps];
                pst_mg += sg * bon;
                pst_eg += sg * (bon * 3 / 2);
                passers |= 1u64 << s;
            }
        }
    }
    (pst_mg, pst_eg, files, passers)
}

// Road N: when true, the search evaluates with the NNUE net (src/nnue_w.bin) instead of the hand eval.
// Non-incremental for now (refresh per call): this is the knowledge test (fixed-node farm), not speed.
const USE_NNUE: bool = true;

fn nnue_net() -> &'static nnue::Net {
    static NET: std::sync::OnceLock<nnue::Net> = std::sync::OnceLock::new();
    NET.get_or_init(|| nnue::from_bytes(include_bytes!("nnue_w.bin")))
}

// NNUE_RESID: the net corrects the hand eval (target = search score - hand eval; train_nnue.py with HANDF).
const NNUE_RESID: bool = true;

const ATT_W: bool = true;

/// Linear attack terms (fit on the residual of the champion eval, s308): stm-relative ours minus theirs.
fn att_term(p: &Pos) -> i32 {
    let f = bb::attack_feats(&p.bits);
    let (o, t) = if p.white { ([f[0], f[2], f[4], f[6]], [f[1], f[3], f[5], f[7]]) } else { ([f[1], f[3], f[5], f[7]], [f[0], f[2], f[4], f[6]]) };
    let d = |k: usize| (o[k] - t[k]) as i32;
    3 * d(0) - 4 * d(1) - 21 * d(2) + 21 * d(3)
}

// K road (s345): pawn shield = own pawns on the 3 files around the king, ranks 2-3 ahead of it (stm-relative).
// SHIELD_W = 0 until fitted on the job-31 residual; the term is then exactly zero (node-identical).
const SHIELD_W: i32 = 0;

fn shield_term(p: &Pos) -> i32 {
    if SHIELD_W == 0 {
        return 0;
    }
    let side = |pawns: u64, king: u64, white: bool| -> i32 {
        if king == 0 {
            return 0;
        }
        let s = king.trailing_zeros() as i32;
        let (kr, kf) = (s / 8, s % 8);
        let mut n = 0;
        for df in -1..=1 {
            let f = kf + df;
            if !(0..=7).contains(&f) {
                continue;
            }
            for dr in 1..=2 {
                let r = if white { kr + dr } else { kr - dr };
                if !(0..=7).contains(&r) {
                    continue;
                }
                n += ((pawns >> (r * 8 + f)) & 1) as i32;
            }
        }
        n
    };
    let w = side(p.bits.white[1], p.bits.white[6], true);
    let b = side(p.bits.black[1], p.bits.black[6], false);
    let d = w - b;
    SHIELD_W * if p.white { d } else { -d }
}

fn eval(p: &Pos) -> i32 {
    let a = (if ATT_W { att_term(p) } else { 0 }) + shield_term(p);
    if USE_NNUE {
        let n = nnue::output(nnue_net(), &p.acc, p.white);
        return (if NNUE_RESID { eval_hand(p) + n } else { n }) + a;
    }
    eval_hand(p) + a
}

fn eval_hand(p: &Pos) -> i32 {
    // Static terms come from p.st (kept by put()); the pawn terms come from the pawn hash;
    // rooks on files without own pawns and the bishop pair are read directly.
    // All sums are integers, so the visiting order does not change the result.
    let bt = &p.bits;
    let (wp, bp) = (bt.white[1], bt.black[1]);
    let hi = ((wp.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ bp.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)) >> (64 - PAWN_HASH_BITS)) as usize;
    let (pm, pe, files, passers) = PAWN_HASH.with(|t| {
        let mut t = t.borrow_mut();
        let e = t[hi];
        if e.wp == wp && e.bp == bp {
            (e.mg, e.eg, e.files, e.passers)
        } else {
            let (mg, eg, files, passers) = pawn_terms(wp, bp);
            t[hi] = PawnEnt { wp, bp, mg, eg, files, passers };
            (mg, eg, files, passers)
        }
    });
    let mut mat = p.st[0];
    let mut pst_mg = p.st[1] + pm;
    let mut pst_eg = p.st[2] + pe;
    let phase = p.st[3];
    for white in [true, false] {
        let sg: i32 = if white { 1 } else { -1 };
        let mut rb = if white { bt.white[4] } else { bt.black[4] };
        while rb != 0 {
            let s = rb.trailing_zeros() as usize;
            rb &= rb - 1;
            if files & (1 << (s % 8)) == 0 {
                mat += sg * 12;
            }
            // rook on the seventh rank (second rank for black)
            if (s / 8 == 6 && white) || (s / 8 == 1 && !white) {
                mat += sg * 15;
            }
        }
    }
    // passed pawns (endgame): own king's distance to the pawn against the enemy king's distance to the promotion square
    {
        let (wk, bk) = (bt.white[6].trailing_zeros() as usize, bt.black[6].trailing_zeros() as usize);
        let cheb = |a: usize, c: usize| {
            let dr = (a / 8) as i32 - (c / 8) as i32;
            let df = (a % 8) as i32 - (c % 8) as i32;
            dr.abs().max(df.abs())
        };
        let mut pp = passers;
        while pp != 0 {
            let s = pp.trailing_zeros() as usize;
            pp &= pp - 1;
            let (r, f) = ((s / 8) as i32, s % 8);
            if (bt.white[1] >> s) & 1 == 1 {
                let steps = (r - 1).clamp(0, 6);
                pst_eg += (cheb(bk, 56 + f) - cheb(wk, s)).clamp(-3, 3) * steps;
            } else {
                let steps = (6 - r).clamp(0, 6);
                pst_eg -= (cheb(wk, f) - cheb(bk, s)).clamp(-3, 3) * steps;
            }
        }
    }
    // bishop pair bonus
    if bt.white[3].count_ones() >= 2 {
        pst_mg += 30;
        pst_eg += 40;
    }
    if bt.black[3].count_ones() >= 2 {
        pst_mg -= 30;
        pst_eg -= 40;
    }
    mat += threat_term(bt);
    mat += lonely_term(bt);
    let ph = phase.min(24);
    mat += (pst_mg * ph + pst_eg * (24 - ph)) / 24;
    if p.white { mat } else { -mat }
}

// lone king (no pieces or pawns besides the king) against a side with material: the lone king is pushed
// to the edge and the winning king comes close (white-positive; half weight when the winner has only pawns)
fn lonely_term(bt: &bb::Bits) -> i32 {
    let wn: u32 = (1..6).map(|k| bt.white[k].count_ones()).sum();
    let bn: u32 = (1..6).map(|k| bt.black[k].count_ones()).sum();
    let (lone, win, sign) = if bn == 0 && wn > 0 {
        (bt.black[6], bt.white[6], 1)
    } else if wn == 0 && bn > 0 {
        (bt.white[6], bt.black[6], -1)
    } else {
        return 0;
    };
    let ls = lone.trailing_zeros() as i32;
    let ws = win.trailing_zeros() as i32;
    let (lr, lf, wr, wf) = (ls / 8, ls % 8, ws / 8, ws % 8);
    let edge = lr.min(7 - lr).min(lf).min(7 - lf);
    let kd = (lr - wr).abs().max((lf - wf).abs());
    let mut b = 10 * (3 - edge) + 4 * (7 - kd);
    let winner_pieces = if sign > 0 { bt.white[2] | bt.white[3] | bt.white[4] | bt.white[5] } else { bt.black[2] | bt.black[3] | bt.black[4] | bt.black[5] };
    if winner_pieces == 0 {
        b /= 2;
    }
    sign * b
}

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = 0x8080_8080_8080_8080;

// Penalty for pieces attacked by a pawn or knight of the other side and worth more than the attacker
// (white-positive). Pawn: minor 30, rook 50, queen 80. Knight: rook 30, queen 50.
fn threat_term(bt: &bb::Bits) -> i32 {
    let t = bb::tables();
    let mut score = 0i32;
    for side in [true, false] {
        let sg: i32 = if side { 1 } else { -1 };
        let (own, opp) = if side { (&bt.white, &bt.black) } else { (&bt.black, &bt.white) };
        let pa = if side {
            ((opp[1] & !FILE_A) >> 9) | ((opp[1] & !FILE_H) >> 7)
        } else {
            ((opp[1] & !FILE_H) << 9) | ((opp[1] & !FILE_A) << 7)
        };
        let mut na = 0u64;
        let mut k = opp[2];
        while k != 0 {
            let s = k.trailing_zeros() as usize;
            k &= k - 1;
            na |= t.knight[s];
        }
        let pen = ((own[2] | own[3]) & pa).count_ones() as i32 * 30
            + (own[4] & pa).count_ones() as i32 * 50
            + (own[5] & pa).count_ones() as i32 * 80
            + (own[4] & na).count_ones() as i32 * 30
            + (own[5] & na).count_ones() as i32 * 50;
        score -= sg * pen;
    }
    score
}

#[cfg(test)]
fn eval_ref(p: &Pos) -> i32 {
    // pass 1: pawn files, and per file the most advanced black pawn and the least advanced white pawn
    // (for the rook open-file bonus and the passed-pawn test)
    let mut pawn_file = [false; 8];
    let mut max_b = [-1i32; 8]; // highest rank of a black pawn on each file
    let mut min_w = [8i32; 8]; // lowest rank of a white pawn on each file
    let mut wk = 0usize; // king squares, for the king-distance part of the passed-pawn bonus
    let mut bk = 0usize;
    for (s, &k) in p.b.iter().enumerate() {
        if k == 6 {
            wk = s;
        } else if k == -6 {
            bk = s;
        }
        if k == 1 {
            let f = s % 8;
            pawn_file[f] = true;
            min_w[f] = min_w[f].min((s / 8) as i32);
        } else if k == -1 {
            let f = s % 8;
            pawn_file[f] = true;
            max_b[f] = max_b[f].max((s / 8) as i32);
        }
    }
    // pass 2: material, piece-square tables, small bonuses and passed pawns
    let mut mat = 0;
    let mut pst_mg = 0;
    let mut pst_eg = 0;
    let mut phase = 0;
    let mut bish = [0i32; 2]; // bishops per side (white, black)
    for (s, &k) in p.b.iter().enumerate() {
        if k == 0 {
            continue;
        }
        let kind = k.abs() as usize;
        let (r, f) = (s / 8, s % 8);
        let idx = if k > 0 { (7 - r) * 8 + f } else { r * 8 + f };
        let sg = if k > 0 { 1 } else { -1 };
        pst_mg += sg * PST_MG[kind - 1][idx];
        pst_eg += sg * if kind == 6 { KING_EG[idx] } else { PST_MG[kind - 1][idx] };
        phase += PHASE_W[kind];
        if kind == 3 {
            bish[if k > 0 { 0 } else { 1 }] += 1;
        }
        let mut v = value(k.abs());
        // bonus for rooks on open files
        if kind == 4 && !pawn_file[f] {
            v += 12;
        }
        // rook on the seventh rank (second rank for black)
        if kind == 4 && (r == 6 && k > 0 || r == 1 && k < 0) {
            v += 15;
        }
        // small centre bonus for knights and bishops
        if (kind == 2 || kind == 3) && matches!(s, 27 | 28 | 35 | 36) {
            v += 10;
        }
        // small bonus for knights on classical development squares (c3,f3,c6,f6)
        if kind == 2 && matches!(s, 18 | 21 | 42 | 45) {
            v += 6;
        }
        if kind == 1 {
            // small bonus for pawns advanced toward promotion
            if k == 1 {
                v += 2 * (r as i32 - 1);
            } else {
                v += 2 * (6 - r as i32);
            }
            // passed pawns: no enemy pawn on the same or adjacent files ahead of it
            let (ri, fi) = (r as i32, f as i32);
            let lo = (fi - 1).max(0) as usize;
            let hi = (fi + 1).min(7) as usize;
            let passed = if k > 0 {
                (lo..=hi).all(|ff| max_b[ff] <= ri)
            } else {
                (lo..=hi).all(|ff| min_w[ff] >= ri)
            };
            if !passed {
                // backward pawns: no friendly pawn on an adjacent file level or behind, and the stop square
                // is attacked by an enemy pawn
                let (ri, fi) = (r as i32, f as i32);
                let lo = (fi - 1).max(0);
                let hi = (fi + 1).min(7);
                let mut adj = [-1i32; 2];
                let mut na = 0;
                for ff in lo..=hi {
                    if ff != fi {
                        adj[na] = ff;
                        na += 1;
                    }
                }
                if k > 0 {
                    let support = (0..na).any(|i| min_w[adj[i] as usize] <= ri);
                    if !support && ri + 2 <= 7 {
                        let att = (0..na).any(|i| p.b[((ri + 2) * 8 + adj[i]) as usize] == -1);
                        if att {
                            pst_mg -= 8;
                            pst_eg -= 6;
                        }
                    }
                } else {
                    let support = (0..na).any(|i| max_b[adj[i] as usize] >= ri);
                    if !support && ri - 2 >= 0 {
                        let att = (0..na).any(|i| p.b[((ri - 2) * 8 + adj[i]) as usize] == 1);
                        if att {
                            pst_mg += 8;
                            pst_eg += 6;
                        }
                    }
                }
            }
            if passed {
                let steps = if k > 0 { ri - 1 } else { 6 - ri }.clamp(0, 6) as usize;
                let b = [0, 5, 10, 20, 35, 60, 100][steps];
                // endgame: the enemy king's distance to the promotion square minus the own king's
                // distance to the pawn; a far enemy king makes the pawn stronger
                let (ko, ke, prom) = if k > 0 { (wk, bk, 7 * 8 + f) } else { (bk, wk, f) };
                let cheb = |a: usize, c: usize| {
                    let dr = (a / 8) as i32 - (c / 8) as i32;
                    let df = (a % 8) as i32 - (c % 8) as i32;
                    dr.abs().max(df.abs())
                };
                let kd = (cheb(ke, prom) - cheb(ko, s)).clamp(-3, 3) * steps as i32;
                pst_mg += if k > 0 { b } else { -b };
                pst_eg += if k > 0 { b * 3 / 2 + kd } else { -b * 3 / 2 - kd };
            }
        }
        mat += if k > 0 { v } else { -v };
    }
    // bishop pair bonus
    if bish[0] >= 2 {
        pst_mg += 30;
        pst_eg += 40;
    }
    if bish[1] >= 2 {
        pst_mg -= 30;
        pst_eg -= 40;
    }
    mat += threat_ref(p);
    mat += lonely_term(&p.bits);
    let ph = phase.min(24);
    mat += (pst_mg * ph + pst_eg * (24 - ph)) / 24;
    if p.white { mat } else { -mat }
}

// square-by-square reference of threat_term (white-positive)
#[cfg(test)]
fn threat_ref(p: &Pos) -> i32 {
    // att[colour][kind]: squares attacked by pawns (kind 0) or knights (kind 1) of colour 0 = white, 1 = black
    let mut att = [[[false; 64]; 2]; 2];
    for (s, &k) in p.b.iter().enumerate() {
        let (r, f) = ((s / 8) as i32, (s % 8) as i32);
        let c = if k > 0 { 0 } else { 1 };
        if k == 1 || k == -1 {
            let dr = if c == 0 { 1 } else { -1 };
            for df in [-1, 1] {
                let (nr, nf) = (r + dr, f + df);
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    att[c][0][(nr * 8 + nf) as usize] = true;
                }
            }
        }
        if k == 2 || k == -2 {
            for (dr, df) in [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)] {
                let (nr, nf) = (r + dr, f + df);
                if (0..8).contains(&nr) && (0..8).contains(&nf) {
                    att[c][1][(nr * 8 + nf) as usize] = true;
                }
            }
        }
    }
    let mut score = 0;
    for (s, &k) in p.b.iter().enumerate() {
        if k == 0 {
            continue;
        }
        let kind = k.abs();
        let me = if k > 0 { 0 } else { 1 };
        let enemy = 1 - me;
        let pa = att[enemy][0][s];
        let na = att[enemy][1][s];
        let mut pen = 0;
        if pa {
            pen += match kind {
                2 | 3 => 30,
                4 => 50,
                5 => 80,
                _ => 0,
            };
        }
        if na {
            pen += match kind {
                4 => 30,
                5 => 50,
                _ => 0,
            };
        }
        score -= if k > 0 { pen } else { -pen };
    }
    score
}

struct Ctx {
    start: Instant,
    // scratch for move ordering (taken and returned within one node, so no recursion uses it meanwhile)
    sbuf: Vec<i64>,
    tbuf: Vec<Mv>,
    limit: Option<Duration>,
    nodes: u64,
    aborted: bool,
    tt: Vec<TTE>,
    // history [side][from*64+to] (bounded gravity update) and killers per remaining depth
    hist: Vec<i32>,
    killers: Vec<[Mv; 2]>,
    // hashes of the game so far (up to the root) and of the search path
    path: Vec<u64>,
    // first path index that can repeat the current position (after the last pawn move or capture)
    lo: usize,
    // number of game hashes before the search: ply = path length minus this
    base: usize,
    // move excluded at the next node only (singular extension search)
    excl: Option<Mv>,
    // reusable move lists (no allocation per node)
    pool: Vec<Vec<Mv>>,
    kpool: Vec<Vec<i64>>,
}

const MATE: i32 = 100_000;
const MATE_BOUND: i32 = 90_000;

fn ply_of(ctx: &Ctx) -> i32 {
    ctx.path.len().saturating_sub(ctx.base) as i32
}

// mate scores are stored relative to the node, so a TT hit from another ply keeps the mate distance
fn score_to_tt(s: i32, ply: i32) -> i32 {
    if s >= MATE_BOUND {
        s + ply
    } else if s <= -MATE_BOUND {
        s - ply
    } else {
        s
    }
}

fn score_from_tt(s: i32, ply: i32) -> i32 {
    if s >= MATE_BOUND {
        s - ply
    } else if s <= -MATE_BOUND {
        s + ply
    } else {
        s
    }
}

// Transposition table: one entry per slot, always replaced by the newest search.
const TT_BITS: u32 = 22;
const EXACT: u8 = 1;
const LOWER: u8 = 2;
const UPPER: u8 = 3;

#[derive(Clone, Copy, Default)]
struct TTE {
    key: u64,
    score: i32,
    depth: i16,
    flag: u8,
    mv: Mv,
}

impl Default for Mv {
    fn default() -> Self {
        Mv { from: 0, to: 0, promo: 0 }
    }
}

fn zkeys() -> &'static [[u64; 64]; 13] {
    &ZK
}

static ZK: [[u64; 64]; 13] = build_zk();
const fn build_zk() -> [[u64; 64]; 13] {
    let mut s: u64 = 0x1234_5678_9abc_def0;
    let mut t = [[0u64; 64]; 13];
    let mut r = 0;
    while r < 13 {
        let mut c = 0;
        while c < 64 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            t[r][c] = z ^ (z >> 31);
            c += 1;
        }
        r += 1;
    }
    t
}

fn hash(p: &Pos) -> u64 {
    let mut h: u64 = p.zp;
    if !p.white {
        h ^= 0x5851_F42D_4C95_7F2D;
    }
    h ^= (p.castle as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= ((p.ep + 1) as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h
}

// Capture ordering: MVV-LVA, promotions first.
fn order_score(p: &Pos, m: Mv) -> i32 {
    let mut s = 0;
    if m.promo != 0 {
        s += 8_000 + value(m.promo as i8);
    }
    let victim = p.b[m.to as usize].abs();
    let attacker = p.b[m.from as usize].abs();
    if victim != 0 {
        let a = if attacker == 6 { 600 } else { value(attacker) };
        s += 10_000 + value(victim) * 10 - a;
    }
    s
}

// Static exchange evaluation of a capture (or en passant): the material swing for the side to move when both
// sides keep recapturing on the target square with their least valuable attacker, each side stopping when a
// recapture loses. Non-capture moves give 0. The king counts as 10000 (it never wins a recapture sequence).
fn see(p: &Pos, m: Mv) -> i32 {
    let to = m.to as usize;
    let from = m.from as usize;
    let ep = p.b[to] == 0;
    let mut pv = [0i32; 32]; // pv[j]: value of the piece captured at stage j
    pv[0] = if ep { 100 } else { value(p.b[to].abs()) };
    let mut occ = p.bits.occ() ^ (1u64 << from);
    if ep {
        let cap = if p.white { to - 8 } else { to + 8 };
        occ &= !(1u64 << cap);
    }
    let kv = |k: i8| if k == 6 { 10_000 } else { value(k) };
    let mut ap = kv(p.b[from].abs()); // value of the piece now standing on the target square
    let mut cnt = 1usize;
    let mut white = !p.white;
    loop {
        if cnt >= 31 {
            break;
        }
        let att = bb::all_attackers(&p.bits, occ, to) & occ;
        let own = if white { &p.bits.white } else { &p.bits.black };
        let mut found = None;
        for k in 1..7 {
            let s = att & own[k];
            if s != 0 {
                found = Some((s & s.wrapping_neg(), k as i8));
                break;
            }
        }
        let Some((bit, k)) = found else { break };
        pv[cnt] = ap;
        cnt += 1;
        ap = kv(k);
        occ ^= bit;
        white = !white;
    }
    let mut net = 0; // net gain of the side making capture j, for j = cnt down to 1
    for j in (1..cnt).rev() {
        net = (pv[j] - net).max(0);
    }
    pv[0] - net
}

// Quiescence at the leaves: captures and promotions only (MVV-LVA), stand-pat when not in check;
// when in check all legal evasions are searched. The capture depth is capped at QMAX plies.
const QMAX: u32 = 6;

fn qsearch(p: &Pos, alpha: i32, beta: i32, qd: u32, ctx: &mut Ctx) -> i32 {
    let mut v = ctx.pool.pop().unwrap_or_else(|| Vec::with_capacity(64));
    let r = qsearch_in(p, alpha, beta, qd, ctx, &mut v);
    v.clear();
    ctx.pool.push(v);
    r
}

fn qsearch_in(p: &Pos, mut alpha: i32, beta: i32, qd: u32, ctx: &mut Ctx, v: &mut Vec<Mv>) -> i32 {
    ctx.nodes += 1;
    if ctx.nodes & 1023 == 0 {
        if let Some(l) = ctx.limit {
            if ctx.start.elapsed() >= l {
                ctx.aborted = true;
            }
        }
    }
    if ctx.aborted {
        return 0;
    }
    let ks = king_of(p, p.white);
    if ks.map_or(false, |k| p.bits.attacked(k, !p.white)) {
        if qd >= QMAX {
            return eval(p);
        }
        // evasions: made and unmade in place on one copy of p; no legal move means mate
        let mut moves: Vec<Mv> = Vec::with_capacity(48);
        gen_moves(p, &mut moves, false);
        moves.sort_by_key(|m| std::cmp::Reverse(order_score(p, *m)));
        let mut w = *p;
        let mut any = false;
        let mut best = -1_000_000;
        for &m in moves.iter() {
            let u = make_mut(&mut w, m);
            if !legal_fast(&w, m, ks, p.white) {
                unmake_mv(&mut w, &u);
                continue;
            }
            any = true;
            let s = -qsearch(&w, -beta, -alpha, qd + 1, ctx);
            unmake_mv(&mut w, &u);
            if ctx.aborted {
                return 0;
            }
            if s > best {
                best = s;
            }
            if best > alpha {
                alpha = best;
            }
            if alpha >= beta {
                break;
            }
        }
        if !any {
            return -(MATE - ply_of(ctx));
        }
        return best;
    }
    let stand = eval(p);
    if stand >= beta || qd >= QMAX {
        return stand;
    }
    if stand > alpha {
        alpha = stand;
    }
    v.clear();
    gen_moves(p, v, true);
    v.retain(|m| {
        let ep_cap = p.b[m.from as usize].abs() == 1 && m.from % 8 != m.to % 8 && p.b[m.to as usize] == 0;
        m.promo != 0 || p.b[m.to as usize] != 0 || ep_cap
    });
    v.retain(|m| m.promo != 0 || see(p, *m) >= 0);
    v.sort_by_key(|m| std::cmp::Reverse(order_score(p, *m)));
    let mut best = stand;
    // captures are made and unmade in place on one copy of p (no Pos copy per capture)
    let mut w = *p;
    for &m in v.iter() {
        // delta pruning: a capture that cannot reach alpha even with a 200 cp margin is skipped (not promotions)
        if m.promo == 0 {
            let gain = value(p.b[m.to as usize].abs().max(1));
            if stand + gain + 200 <= alpha {
                continue;
            }
        }
        let u = make_mut(&mut w, m);
        if !legal_fast(&w, m, ks, p.white) {
            unmake_mv(&mut w, &u);
            continue;
        }
        let s = -qsearch(&w, -beta, -alpha, qd + 1, ctx);
        unmake_mv(&mut w, &u);
        if ctx.aborted {
            return 0;
        }
        if s > best {
            best = s;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

// Negamax from the side to move in p; returns score for side to move.
// A position already on the game or search path is a draw (2-fold repetition).
fn search(p: &Pos, depth: u32, alpha: i32, beta: i32, ctx: &mut Ctx) -> i32 {
    ctx.nodes += 1;
    if ctx.nodes & 1023 == 0 {
        if let Some(l) = ctx.limit {
            if ctx.start.elapsed() >= l {
                ctx.aborted = true;
            }
        }
    }
    if ctx.aborted {
        return 0;
    }
    // fifty-move rule (not at the root): 100 plies without a pawn move or capture is a draw
    if ctx.path.len() > ctx.base && p.hm >= 100 {
        return 0;
    }
    let key = hash(p);
    if ctx.path[ctx.lo..].contains(&key) {
        return 0;
    }
    ctx.path.push(key);
    let r = search_node(p, key, depth, alpha, beta, ctx);
    ctx.path.pop();
    r
}

fn search_node(p: &Pos, key: u64, depth: u32, alpha: i32, beta: i32, ctx: &mut Ctx) -> i32 {
    let mut mv = ctx.pool.pop().unwrap_or_else(|| Vec::with_capacity(64));
    let mut kb = ctx.kpool.pop().unwrap_or_else(|| Vec::with_capacity(64));
    let r = search_node_in(p, key, depth, alpha, beta, ctx, &mut mv, &mut kb);
    mv.clear();
    ctx.pool.push(mv);
    kb.clear();
    ctx.kpool.push(kb);
    r
}

// Move at sorted position i: position 0 is the largest key (a scan); the rest is sorted once, on the first request past 0.
fn nth_move(sb: &mut [i64], moves: &[Mv], i: usize, sorted: &mut bool) -> Mv {
    if i == 0 {
        let mut j = 0;
        for k in 1..sb.len() {
            if sb[k] > sb[j] {
                j = k;
            }
        }
        sb.swap(0, j);
    } else if !*sorted {
        sb[1..].sort_unstable_by(|a, b| b.cmp(a));
        *sorted = true;
    }
    moves[(255 - (sb[i] & 255)) as usize]
}

fn search_node_in(p: &Pos, key: u64, depth: u32, mut alpha: i32, beta: i32, ctx: &mut Ctx, moves: &mut Vec<Mv>, sb: &mut Vec<i64>) -> i32 {
    let excl = ctx.excl.take();
    ctx.nodes += 1;
    if ctx.nodes & 1023 == 0 {
        if let Some(l) = ctx.limit {
            if ctx.start.elapsed() >= l {
                ctx.aborted = true;
            }
        }
    }
    if ctx.aborted {
        return 0;
    }
    if depth == 0 {
        return qsearch(p, alpha, beta, 0, ctx);
    }
    let base = (key as usize) & ((1 << TT_BITS) - 1) & !1;
    let mut tt_mv: Option<Mv> = None;
    let e = if ctx.tt[base].flag != 0 && ctx.tt[base].key == key {
        ctx.tt[base]
    } else if ctx.tt[base + 1].flag != 0 && ctx.tt[base + 1].key == key {
        ctx.tt[base + 1]
    } else {
        ctx.tt[base]
    };
    let ply = ply_of(ctx);
    if e.flag != 0 && e.key == key {
        if e.mv.from != e.mv.to {
            tt_mv = Some(e.mv);
        }
        let tsc = score_from_tt(e.score, ply);
        if e.depth as u32 >= depth && excl.is_none() {
            match e.flag {
                EXACT => return tsc,
                LOWER if tsc >= beta => return tsc,
                UPPER if tsc <= alpha => return tsc,
                _ => {}
            }
        }
    }
    let ks_own = king_of(p, p.white);
    let ek = king_of(p, !p.white);
    let in_chk = ks_own.map_or(false, |k| p.bits.attacked(k, !p.white));
    // internal iterative reduction: a node without a TT move is searched one ply shallower
    let depth = if tt_mv.is_none() && depth >= 4 && !in_chk && excl.is_none() { depth - 1 } else { depth };
    // pseudo-legal moves: legality is tested (and the child made) only when the loop reaches a move
    moves.clear();
    gen_moves(p, moves, false);
    let side_off = if p.white { 0 } else { 4096 };
    let kd = (depth as usize).min(63);
    let kl = ctx.killers[kd];
    // keys are computed once per move; a stable sort of indices keeps the same order
    sb.clear();
    for (i, m) in moves.iter().enumerate() {
        let key = {
            let bonus = if Some(*m) == tt_mv { 1_000_000 } else { 0 };
            let quiet = p.b[m.to as usize] == 0 && m.promo == 0;
            let qs = if !quiet {
                0
            } else if *m == kl[0] || *m == kl[1] {
                8_500
            } else {
                ctx.hist[side_off + m.from as usize * 64 + m.to as usize]
            };
            // captures that lose material in exchange order go after the quiet moves
            let bad = if !quiet && m.promo == 0 && see(p, *m) < 0 { -40_000 } else { 0 };
            order_score(p, *m) + bonus + qs + bad
        };
        sb.push(((key as i64) << 8) | (255 - i as i64));
    }
    // the move order is picked lazily by nth_move (keys are unique, so the order equals a full descending sort)
    let mut sorted = false;
    // no legal move: mate or stalemate. The first legal child is kept and reused by the loop below.
    // (w stays made after the first legal move; the loop below unmakes it after the child search)
    let mut w = *p;
    let mut first: Option<(usize, Undo)> = None;
    for i in 0..moves.len() {
        let m = nth_move(sb, moves, i, &mut sorted);
        let u = make_mut(&mut w, m);
        if legal_fast(&w, m, ks_own, p.white) {
            first = Some((i, u));
            break;
        }
        unmake_mv(&mut w, &u);
    }
    let (fi, fu) = match first {
        Some(x) => x,
        None => return if in_chk { -(MATE - ply) } else { 0 },
    };
    // singular extension: if the TT move is much better than every other move (a reduced search
    // without it fails low under a margin), it is searched one ply deeper
    let mut ext = 0;
    if depth >= 7 && excl.is_none() {
        if let Some(tm) = tt_mv {
            if e.flag != 0 && e.key == key && e.flag != UPPER && e.depth as u32 + 3 >= depth {
                let tsc = score_from_tt(e.score, ply);
                if tsc.abs() < MATE_BOUND {
                    let sbeta = tsc - 2 * depth as i32;
                    ctx.excl = Some(tm);
                    let s = search_node(p, key, (depth - 1) / 2, sbeta - 1, sbeta, ctx);
                    if ctx.aborted {
                        return 0;
                    }
                    if s < sbeta {
                        ext = 1;
                    }
                }
            }
        }
    }
    // reverse futility pruning: at shallow depth a static eval well above beta is returned without search
    let se = if depth <= 3 && !in_chk && beta.abs() < MATE_BOUND { Some(eval(p)) } else { None };
    if let Some(v) = se {
        if v - 100 * depth as i32 >= beta && excl.is_none() {
            return v;
        }
    }
    // null-move pruning: if the side to move still fails high after passing (reduction 2),
    // the node is cut; skipped in check and without non-pawn pieces (zugzwang risk)
    if depth >= 3 && beta < 500_000 && !in_chk && excl.is_none() {
        let bt = if p.white { &p.bits.white } else { &p.bits.black };
        if bt[2] | bt[3] | bt[4] | bt[5] != 0 {
            let mut np = *p;
            np.white = !p.white;
            np.ep = -1;
            let nr = if depth >= 6 { 4 } else { 3 };
            let s = -search(&np, depth - nr, -beta, -beta + 1, ctx);
            if ctx.aborted {
                return 0;
            }
            if s >= beta {
                return s;
            }
        }
    }
    let orig_alpha = alpha;
    let mut best = -1_000_000;
    let mut best_mv = Mv::default();
    let lmr_ok = depth >= 3 && !in_chk;
    // futility pruning: a quiet non-checking move at shallow depth cannot raise alpha when the
    // static eval plus a depth margin stays below it (skipped once a move has been searched)
    let fut_eval = match se { Some(v) if alpha.abs() < MATE_BOUND => v, _ => 0 };
    let mut tried: [(u8, u8); 64] = [(0, 0); 64];
    let mut ntried = 0usize;
    let mut li = 0usize;
    for mi in 0..moves.len() {
        let mv = nth_move(sb, moves, mi, &mut sorted);
        let m = &mv;
        if mi < fi {
            continue; // illegal (checked in the first-legal search)
        }
        let u = if mi == fi { fu } else { make_mut(&mut w, mv) };
        if mi != fi && !legal_fast(&w, mv, ks_own, p.white) {
            unmake_mv(&mut w, &u);
            continue;
        }
        let q = &w;
        let i = li;
        li += 1;
        if Some(*m) == excl {
            unmake_mv(&mut w, &u);
            continue;
        }
        // check extension: a move that leaves the opponent in check is searched one ply deeper
        let chk = match ek {
            Some(k) if m.to as usize != k => q.bits.attacked(k, p.white),
            _ => in_check_after(q, q.white),
        };
        let d1 = if (ext == 1 && Some(*m) == tt_mv) || chk { depth } else { depth - 1 };
        // late move reduction: quiet moves after the first three are searched one ply shallower
        // on a null window, and again at full depth only if they beat alpha
        let quiet = p.b[m.to as usize] == 0 && m.promo == 0;
        if quiet && !chk && i > 0 && depth <= 3 && best > -MATE_BOUND && fut_eval + 120 * depth as i32 <= alpha {
            unmake_mv(&mut w, &u);
            continue;
        }
        // quiet moves that hang a piece (static exchange loses >= 200) are skipped at shallow depth
        if quiet && !chk && i > 0 && depth <= 3 && best > -MATE_BOUND && !in_chk && see(p, *m) <= -200 {
            unmake_mv(&mut w, &u);
            continue;
        }
        let s = if i >= 3 && lmr_ok && quiet && !chk {
            // logarithmic reduction: grows with depth and move number, at least one ply
            let red = ((depth as f64).ln() * ((i + 1) as f64).ln() / 2.0) as u32;
            let red = red.max(1).min(depth - 2);
            let r = -search(q, depth - 1 - red, -alpha - 1, -alpha, ctx);
            if r > alpha && !ctx.aborted {
                -search(q, d1, -beta, -alpha, ctx)
            } else {
                r
            }
        } else {
            -search(q, d1, -beta, -alpha, ctx)
        };
        if ctx.aborted {
            return 0;
        }
        if s > best {
            best = s;
            best_mv = *m;
        }
        if best > alpha {
            alpha = best;
        }
        if alpha >= beta {
            unmake_mv(&mut w, &u);
            if quiet {
                // reward the cutting quiet move, penalise the quiet moves tried before it
                let b = (depth * depth) as i32;
                let hi = side_off + m.from as usize * 64 + m.to as usize;
                ctx.hist[hi] += b - ctx.hist[hi] * b / 4096;
                for &(f, t) in &tried[..ntried] {
                    let hj = side_off + f as usize * 64 + t as usize;
                    ctx.hist[hj] += -b - ctx.hist[hj] * b / 4096;
                }
                if ctx.killers[kd][0] != *m {
                    ctx.killers[kd][1] = ctx.killers[kd][0];
                    ctx.killers[kd][0] = *m;
                }
            }
            break;
        }
        if quiet && ntried < 64 {
            tried[ntried] = (m.from, m.to);
            ntried += 1;
        }
        unmake_mv(&mut w, &u);
    }
    let flag = if best <= orig_alpha {
        UPPER
    } else if best >= beta {
        LOWER
    } else {
        EXACT
    };
    if excl.is_none() {
        let base = (key as usize) & ((1 << TT_BITS) - 1) & !1;
        let idx = if ctx.tt[base].flag != 0 && ctx.tt[base].key == key {
            base
        } else if ctx.tt[base + 1].flag != 0 && ctx.tt[base + 1].key == key {
            base + 1
        } else if ctx.tt[base].flag == 0 {
            base
        } else if ctx.tt[base + 1].flag == 0 {
            base + 1
        } else if ctx.tt[base].depth <= ctx.tt[base + 1].depth {
            base
        } else {
            base + 1
        };
        ctx.tt[idx] = TTE { key, score: score_to_tt(best, ply), depth: depth as i16, flag, mv: best_mv };
    }
    best
}

// Returns (time limit, maximum depth) from a go command.
fn parse_go(toks: &[&str], white: bool) -> (Option<Duration>, u32) {
    let get = |name: &str| {
        toks.iter()
            .position(|&t| t == name)
            .and_then(|i| toks.get(i + 1))
            .and_then(|v| v.parse::<u64>().ok())
    };
    let depth_cmd = get("depth").map(|d| d as u32);
    if let Some(mt) = get("movetime") {
        return (Some(Duration::from_millis(mt * 4 / 5)), depth_cmd.unwrap_or(MAXD));
    }
    let (my, inc) = if white {
        (get("wtime"), get("winc"))
    } else {
        (get("btime"), get("binc"))
    };
    if let Some(t) = my {
        let ms = (t / 20 + inc.unwrap_or(0) * 3 / 4).min(t / 4).max(1);
        return (Some(Duration::from_millis(ms)), depth_cmd.unwrap_or(MAXD));
    }
    (None, depth_cmd.unwrap_or(4))
}

// Hidden "features <fen>" command (eval tuning): white-relative eval and linear terms of eval().
// eval_white = sum_i W0[i] * f[i] (up to integer rounding), W0 = the weights in the code (see FEAT_W0).
const NFE: usize = 25;
const FEAT_W0: [f64; NFE] = [100.0, 320.0, 330.0, 500.0, 900.0, 10.0, 10.0, 6.0, 2.0, 12.0, 15.0, 30.0, 40.0, 30.0, 50.0, 80.0, 30.0, 50.0, 1.0, 1.0, 1.0, 1.0, 1.0, -8.0, -6.0];

fn feat_vec(p: &Pos) -> [f64; NFE] {
    let mut f = [0f64; NFE];
    let mut ph = 0i32;
    let mut has_pawn_file = [false; 8];
    let mut max_b = [-1i32; 8];
    let mut min_w = [8i32; 8];
    let (mut wk, mut bk) = (0usize, 0usize);
    for s in 0..64 {
        let k = p.b[s];
        ph += PHASE_W[k.unsigned_abs() as usize];
        if k == 1 {
            has_pawn_file[s % 8] = true;
            min_w[s % 8] = min_w[s % 8].min((s / 8) as i32);
        } else if k == -1 {
            has_pawn_file[s % 8] = true;
            max_b[s % 8] = max_b[s % 8].max((s / 8) as i32);
        } else if k == 6 {
            wk = s;
        } else if k == -6 {
            bk = s;
        }
    }
    let ph = ph.min(24) as f64;
    let wmg = ph / 24.0;
    let weg = (24.0 - ph) / 24.0;
    let cheb = |a: usize, c: usize| {
        let dr = (a / 8) as i32 - (c / 8) as i32;
        let df = (a % 8) as i32 - (c % 8) as i32;
        dr.abs().max(df.abs())
    };
    let mut passers: Vec<usize> = Vec::new();
    for s in 0..64 {
        let k = p.b[s];
        if k == 0 {
            continue;
        }
        let kind = k.unsigned_abs() as usize;
        let white = k > 0;
        let sg: f64 = if white { 1.0 } else { -1.0 };
        let (r, fi) = (s / 8, s % 8);
        let idx = if white { (7 - r) * 8 + fi } else { r * 8 + fi };
        if kind <= 5 {
            f[kind - 1] += sg;
        }
        f[18] += sg * PST_MG[kind - 1][idx] as f64 * wmg;
        let eg = if kind == 6 { KING_EG[idx] } else { PST_MG[kind - 1][idx] };
        f[19] += sg * eg as f64 * weg;
        if (kind == 2 || kind == 3) && matches!(s, 27 | 28 | 35 | 36) {
            if kind == 3 { f[5] += sg } else { f[6] += sg }
        }
        if kind == 2 && matches!(s, 18 | 21 | 42 | 45) {
            f[7] += sg;
        }
        if kind == 1 {
            let ri = r as i32;
            let steps = if white { ri - 1 } else { 6 - ri };
            f[8] += sg * steps as f64;
            let lo = (fi as i32 - 1).max(0) as usize;
            let hi = (fi + 1).min(7);
            let passed = if white {
                (lo..=hi).all(|ff| max_b[ff] <= ri)
            } else {
                (lo..=hi).all(|ff| min_w[ff] >= ri)
            };
            if passed {
                let st = steps.clamp(0, 6) as usize;
                let bon = [0, 5, 10, 20, 35, 60, 100][st] as f64;
                f[20] += sg * bon * wmg;
                f[21] += sg * bon * 1.5 * weg;
                passers.push(s);
            } else {
                let mut support = false;
                let mut att = false;
                for ff in [fi as i32 - 1, fi as i32 + 1] {
                    if !(0..=7).contains(&ff) {
                        continue;
                    }
                    let ff = ff as usize;
                    if white {
                        support |= min_w[ff] <= ri;
                        att |= ri + 2 <= 7 && p.b[((ri + 2) * 8) as usize + ff] == -1;
                    } else {
                        support |= max_b[ff] >= ri;
                        att |= ri - 2 >= 0 && p.b[((ri - 2) * 8) as usize + ff] == 1;
                    }
                }
                if !support && att {
                    f[23] += sg * wmg;
                    f[24] += sg * weg;
                }
            }
        }
        if kind == 4 && !has_pawn_file[fi] {
            f[9] += sg;
        }
        if kind == 4 && ((r == 6 && white) || (r == 1 && !white)) {
            f[10] += sg;
        }
    }
    for &s in &passers {
        let (r, fi) = (s / 8, s % 8);
        if p.b[s] > 0 {
            let steps = (r as i32 - 1).clamp(0, 6);
            f[22] += (cheb(bk, 56 + fi) - cheb(wk, s)).clamp(-3, 3) as f64 * steps as f64 * weg;
        } else {
            let steps = (6 - r as i32).clamp(0, 6);
            f[22] -= (cheb(wk, fi) - cheb(bk, s)).clamp(-3, 3) as f64 * steps as f64 * weg;
        }
    }
    let bt = &p.bits;
    if bt.white[3].count_ones() >= 2 {
        f[11] += wmg;
        f[12] += weg;
    }
    if bt.black[3].count_ones() >= 2 {
        f[11] -= wmg;
        f[12] -= weg;
    }
    let t = bb::tables();
    for side in [true, false] {
        let sg: f64 = if side { 1.0 } else { -1.0 };
        let (own, opp) = if side { (&bt.white, &bt.black) } else { (&bt.black, &bt.white) };
        let pa = if side {
            ((opp[1] & !FILE_A) >> 9) | ((opp[1] & !FILE_H) >> 7)
        } else {
            ((opp[1] & !FILE_H) << 9) | ((opp[1] & !FILE_A) << 7)
        };
        let mut na = 0u64;
        let mut k = opp[2];
        while k != 0 {
            let s = k.trailing_zeros() as usize;
            k &= k - 1;
            na |= t.knight[s];
        }
        f[13] -= sg * ((own[2] | own[3]) & pa).count_ones() as f64;
        f[14] -= sg * (own[4] & pa).count_ones() as f64;
        f[15] -= sg * (own[5] & pa).count_ones() as f64;
        f[16] -= sg * (own[4] & na).count_ones() as f64;
        f[17] -= sg * (own[5] & na).count_ones() as f64;
    }
    f
}

fn main() {
    let mut pos = parse_fen(START_FEN).unwrap();
    let mut game_keys: Vec<u64> = vec![hash(&pos)];
    let mut game_lo = 0usize;
    // one table for the whole run, reused across moves (no per-move allocation or clearing; entries are keyed by full hash)
    let mut tt_cache: Vec<TTE> = vec![TTE::default(); 1 << TT_BITS];
    let mut rng = Rng(0x9E3779B97F4A7C15);
    let stdout = io::stdout();
    let mut out = stdout.lock();
    for line in io::stdin().lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let toks: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = toks.first() else { continue };
        match cmd {
            "uci" => {
                writeln!(out, "id name genome").ok();
                writeln!(out, "id author darwin").ok();
                writeln!(out, "uciok").ok();
            }
            "isready" => {
                writeln!(out, "readyok").ok();
            }
            "ucinewgame" => {
                pos = parse_fen(START_FEN).unwrap();
            }
            "position" => {
                let mut idx = 1;
                let mut p = if toks.get(1) == Some(&"startpos") {
                    idx = 2;
                    parse_fen(START_FEN).unwrap()
                } else if toks.get(1) == Some(&"fen") {
                    let end = toks.iter().position(|&t| t == "moves").unwrap_or(toks.len());
                    idx = end;
                    match parse_fen(&toks[2..end].join(" ")) {
                        Some(p) => p,
                        None => continue,
                    }
                } else {
                    continue;
                };
                let mut keys = vec![hash(&p)];
                let mut lo = 0usize;
                if toks.get(idx) == Some(&"moves") {
                    for ms in &toks[idx + 1..] {
                        if let Some(m) = parse_move(&p, ms) {
                            // pawn moves and captures are irreversible: earlier positions cannot repeat
                            let irr = p.b[m.to as usize] != 0 || p.b[m.from as usize].abs() == 1;
                            p = make(&p, m);
                            keys.push(hash(&p));
                            if irr {
                                lo = keys.len() - 1;
                            }
                        }
                    }
                }
                pos = p;
                game_keys = keys;
                game_lo = lo;
            }
            "attfeat" => {
                let fen = toks[1..].join(" ");
                if let Some(p) = parse_fen(&fen) {
                    let f = bb::attack_feats(&p.bits);
                    let v: Vec<String> = f.iter().map(|x| format!("{}", x)).collect();
                    writeln!(out, "{}", v.join(" ")).ok();
                }
            }
            "features" => {
                let fen = toks[1..].join(" ");
                if let Some(p) = parse_fen(&fen) {
                    let f = feat_vec(&p);
                    let e = if p.white { eval(&p) } else { -eval(&p) };
                    write!(out, "{}", e).ok();
                    for x in f.iter() {
                        write!(out, " {}", x).ok();
                    }
                    writeln!(out).ok();
                }
            }
            "perft" => {
                let depth: u32 = toks.get(1).and_then(|d| d.parse().ok()).unwrap_or(1);
                let mut total = 0u64;
                for (m, q) in legal_moves(&pos) {
                    let n = if depth <= 1 { 1 } else { perft(&q, depth - 1) };
                    writeln!(out, "{}: {}", mv_str(m), n).ok();
                    total += n;
                }
                writeln!(out, "total: {}", total).ok();
            }
            "go" => {
                let (limit, maxd) = parse_go(&toks, pos.white);
                let mut ctx = Ctx { start: Instant::now(), sbuf: Vec::with_capacity(256), tbuf: Vec::with_capacity(256), limit: None, nodes: 0, aborted: false, tt: std::mem::take(&mut tt_cache), hist: vec![0; 8192], killers: vec![[Mv::default(); 2]; 64], path: game_keys.clone(), lo: game_lo, base: game_keys.len(), excl: None, pool: Vec::new(), kpool: Vec::new() };
                let mut order = legal_moves(&pos);
                order.sort_by_key(|(m, _)| std::cmp::Reverse(order_score(&pos, *m)));
                let mut best_mv: Option<Mv> = order.first().map(|(m, _)| *m);
                // dynamic clock: a changed best move (depth 4+) raises the limit to 1.5x; a move stable for 4 iterations stops early (after half the base time)
                let base_limit = limit;
                let mut cur_limit = limit;
                let mut stable = 0u32;
                let mut prev_mv: Option<Mv> = None;
                // iterative deepening: root move i searched with noise 0..4 as before
                for depth in 1..=maxd {
                    // depths 1-3 always complete (fixed depth-3 behaviour); the clock applies from depth 4
                    ctx.limit = if depth <= 3 { None } else { cur_limit };
                    if let Some(l) = ctx.limit {
                        if ctx.start.elapsed() >= l {
                            break;
                        }
                    }
                    if let Some(pm) = best_mv {
                        if let Some(i) = order.iter().position(|(m, _)| *m == pm) {
                            order[..=i].rotate_right(1);
                        }
                    }
                    let mut iter_best: Option<(i32, Mv)> = None;
                    let mut alpha_n = -1_000_000;
                    for (m, q) in &order {
                        let noise = (rng.next() % 5) as i32;
                        // a move whose raw score is <= alpha_n - 4 cannot beat the best noisy score
                        let raw_alpha = if iter_best.is_some() { alpha_n - 4 } else { -1_000_000 };
                        let r = -search(q, depth - 1, -1_000_000, -raw_alpha, &mut ctx);
                        if ctx.aborted {
                            break;
                        }
                        let score = if r.abs() >= MATE_BOUND { r } else { r + noise };
                        if iter_best.map_or(true, |(bs, _)| score > bs) {
                            iter_best = Some((score, *m));
                            alpha_n = score;
                        }
                    }
                    if ctx.aborted {
                        break;
                    }
                    if let Some((_, m)) = iter_best {
                        if depth >= 4 {
                            if prev_mv == Some(m) {
                                stable += 1;
                            } else {
                                stable = 0;
                                if prev_mv.is_some() {
                                    if let Some(b) = base_limit {
                                        cur_limit = Some(b * 3 / 2);
                                    }
                                }
                            }
                        }
                        prev_mv = Some(m);
                        best_mv = Some(m);
                        if depth >= 6 && stable >= 4 {
                            if let Some(b) = base_limit {
                                if ctx.start.elapsed() >= b / 2 {
                                    break;
                                }
                            }
                        }
                    }
                }
                tt_cache = std::mem::take(&mut ctx.tt);
                match best_mv {
                    Some(m) => writeln!(out, "bestmove {}", mv_str(m)).ok(),
                    None => writeln!(out, "bestmove 0000").ok(),
                };
            }
            "quit" => break,
            _ => {}
        }
        out.flush().ok();
    }
}

#[cfg(test)]
mod see_tests {
    use super::*;
    fn s(fen: &str, mv: &str) -> i32 {
        let p = parse_fen(fen).unwrap();
        let m = parse_move(&p, mv).unwrap();
        see(&p, m)
    }
    #[test]
    fn see_basics() {
        // rook takes a pawn defended by a pawn: 100 - 500
        assert_eq!(s("4k3/1p6/2p5/8/8/8/8/2R1K3 w - - 0 1", "c1c6"), -400);
        // rook takes an undefended pawn: 100
        assert_eq!(s("4k3/8/8/2p5/8/8/8/2R1K3 w - - 0 1", "c1c5"), 100);
        // pawn takes queen: 900
        assert_eq!(s("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 900);
        // queen takes pawn defended by a rook behind a queen battery: 100 - 900 + 500 = -300 (rook recaptures after queen x-ray)
        assert_eq!(s("3r2k1/8/8/3p4/8/8/3Q4/3R2K1 w - - 0 1", "d2d5"), 100 - 900 + 500);
    }
}
