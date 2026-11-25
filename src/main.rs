use std::io::{self, BufRead, Write};

const PAWN: u8 = 1;
const KNIGHT: u8 = 2;
const BISHOP: u8 = 3;
const ROOK: u8 = 4;
const QUEEN: u8 = 5;
const KING: u8 = 6;
const NO_EP: u8 = 255;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Mv {
    from: u8,
    to: u8,
    promo: u8,
}

#[derive(Clone, Copy)]
struct Pos {
    // 0 empty; low 3 bits piece type, bit 3 set for black
    b: [u8; 64],
    side: u8, // 0 white, 1 black
    castle: u8, // 1 WK, 2 WQ, 4 BK, 8 BQ
    ep: u8,
    half: u32,
    full: u32,
}

fn sq_name(s: u8) -> String {
    let f = (b'a' + s % 8) as char;
    let r = (b'1' + s / 8) as char;
    format!("{}{}", f, r)
}

fn mv_str(m: Mv) -> String {
    let mut s = format!("{}{}", sq_name(m.from), sq_name(m.to));
    match m.promo {
        QUEEN => s.push('q'),
        ROOK => s.push('r'),
        BISHOP => s.push('b'),
        KNIGHT => s.push('n'),
        _ => {}
    }
    s
}

fn piece_of(c: char) -> Option<u8> {
    let t = match c.to_ascii_lowercase() {
        'p' => PAWN,
        'n' => KNIGHT,
        'b' => BISHOP,
        'r' => ROOK,
        'q' => QUEEN,
        'k' => KING,
        _ => return None,
    };
    Some(if c.is_ascii_uppercase() { t } else { t | 8 })
}

fn castle_mask(sq: u8) -> u8 {
    match sq {
        0 => 2,
        7 => 1,
        56 => 8,
        63 => 4,
        4 => 3,
        60 => 12,
        _ => 0,
    }
}

impl Pos {
    fn startpos() -> Pos {
        Pos::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap()
    }

    fn from_fen(fen: &str) -> Option<Pos> {
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return None;
        }
        let mut b = [0u8; 64];
        let rows: Vec<&str> = parts[0].split('/').collect();
        if rows.len() != 8 {
            return None;
        }
        for (i, row) in rows.iter().enumerate() {
            let r = 7 - i;
            let mut f = 0usize;
            for c in row.chars() {
                if let Some(d) = c.to_digit(10) {
                    f += d as usize;
                } else {
                    let p = piece_of(c)?;
                    if f >= 8 {
                        return None;
                    }
                    b[r * 8 + f] = p;
                    f += 1;
                }
            }
        }
        let side = if parts[1] == "b" { 1 } else { 0 };
        let mut castle = 0u8;
        for c in parts[2].chars() {
            castle |= match c {
                'K' => 1,
                'Q' => 2,
                'k' => 4,
                'q' => 8,
                _ => 0,
            };
        }
        let ep = if parts[3] == "-" {
            NO_EP
        } else {
            let bs = parts[3].as_bytes();
            (bs[1] - b'1') * 8 + (bs[0] - b'a')
        };
        let half = parts.get(4).and_then(|x| x.parse().ok()).unwrap_or(0);
        let full = parts.get(5).and_then(|x| x.parse().ok()).unwrap_or(1);
        Some(Pos { b, side, castle, ep, half, full })
    }

    fn attacked(&self, sq: u8, by: u8) -> bool {
        let r = (sq / 8) as i32;
        let f = (sq % 8) as i32;
        let inb = |r: i32, f: i32| (0..8).contains(&r) && (0..8).contains(&f);
        let at = |r: i32, f: i32| self.b[(r * 8 + f) as usize];
        let enemy = |t: u8| t | (by << 3);
        // pawns
        let pr = if by == 0 { r - 1 } else { r + 1 };
        for df in [-1, 1] {
            if inb(pr, f + df) && at(pr, f + df) == enemy(PAWN) {
                return true;
            }
        }
        for (dr, df) in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)] {
            if inb(r + dr, f + df) && at(r + dr, f + df) == enemy(KNIGHT) {
                return true;
            }
        }
        for dr in -1..=1 {
            for df in -1..=1 {
                if (dr != 0 || df != 0) && inb(r + dr, f + df) && at(r + dr, f + df) == enemy(KING) {
                    return true;
                }
            }
        }
        for (dr, df) in [(1, 1), (1, -1), (-1, 1), (-1, -1)] {
            let (mut cr, mut cf) = (r + dr, f + df);
            while inb(cr, cf) {
                let p = at(cr, cf);
                if p != 0 {
                    if p == enemy(BISHOP) || p == enemy(QUEEN) {
                        return true;
                    }
                    break;
                }
                cr += dr;
                cf += df;
            }
        }
        for (dr, df) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let (mut cr, mut cf) = (r + dr, f + df);
            while inb(cr, cf) {
                let p = at(cr, cf);
                if p != 0 {
                    if p == enemy(ROOK) || p == enemy(QUEEN) {
                        return true;
                    }
                    break;
                }
                cr += dr;
                cf += df;
            }
        }
        false
    }

    fn in_check(&self, side: u8) -> bool {
        let k = KING | (side << 3);
        match (0..64).find(|&i| self.b[i] == k) {
            Some(ks) => self.attacked(ks as u8, 1 - side),
            None => false,
        }
    }

    fn pseudo(&self, out: &mut Vec<Mv>) {
        let s = self.side;
        let own = |p: u8| p != 0 && ((p >> 3) & 1) == s;
        let enemy_piece = |p: u8| p != 0 && ((p >> 3) & 1) != s;
        for from in 0..64u8 {
            let pc = self.b[from as usize];
            if pc == 0 || !own(pc) {
                continue;
            }
            let t = pc & 7;
            let r = (from / 8) as i32;
            let f = (from % 8) as i32;
            let inb = |r: i32, f: i32| (0..8).contains(&r) && (0..8).contains(&f);
            let sqi = |r: i32, f: i32| (r * 8 + f) as u8;
            match t {
                PAWN => {
                    let dr: i32 = if s == 0 { 1 } else { -1 };
                    let start = if s == 0 { 1 } else { 6 };
                    let promo_r = if s == 0 { 7 } else { 0 };
                    let nr = r + dr;
                    if inb(nr, f) && self.b[sqi(nr, f) as usize] == 0 {
                        let to = sqi(nr, f);
                        add(out, from, to, nr == promo_r);
                        if r == start && self.b[sqi(r + 2 * dr, f) as usize] == 0 {
                            out.push(Mv { from, to: sqi(r + 2 * dr, f), promo: 0 });
                        }
                    }
                    for df in [-1, 1] {
                        let nf = f + df;
                        if !inb(nr, nf) {
                            continue;
                        }
                        let to = sqi(nr, nf);
                        let p = self.b[to as usize];
                        if enemy_piece(p) || (to == self.ep && p == 0) {
                            add(out, from, to, nr == promo_r);
                        }
                    }
                }
                KNIGHT | KING => {
                    let offs: &[(i32, i32)] = if t == KNIGHT {
                        &[(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
                    } else {
                        &[(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
                    };
                    for &(dr, df) in offs {
                        if inb(r + dr, f + df) {
                            let to = sqi(r + dr, f + df);
                            let p = self.b[to as usize];
                            if p == 0 || enemy_piece(p) {
                                out.push(Mv { from, to, promo: 0 });
                            }
                        }
                    }
                    if t == KING {
                        self.castles(out, s);
                    }
                }
                _ => {
                    let mut dirs: Vec<(i32, i32)> = Vec::new();
                    if t == BISHOP || t == QUEEN {
                        dirs.extend_from_slice(&[(1, 1), (1, -1), (-1, 1), (-1, -1)]);
                    }
                    if t == ROOK || t == QUEEN {
                        dirs.extend_from_slice(&[(1, 0), (-1, 0), (0, 1), (0, -1)]);
                    }
                    for (dr, df) in dirs {
                        let (mut cr, mut cf) = (r + dr, f + df);
                        while inb(cr, cf) {
                            let to = sqi(cr, cf);
                            let p = self.b[to as usize];
                            if p == 0 {
                                out.push(Mv { from, to, promo: 0 });
                            } else {
                                if enemy_piece(p) {
                                    out.push(Mv { from, to, promo: 0 });
                                }
                                break;
                            }
                            cr += dr;
                            cf += df;
                        }
                    }
                }
            }
        }
    }

    fn castles(&self, out: &mut Vec<Mv>, s: u8) {
        let e = 1 - s;
        let b = &self.b;
        if s == 0 {
            if self.castle & 1 != 0 && b[4] == KING && b[5] == 0 && b[6] == 0 && b[7] == ROOK
                && !self.attacked(4, e) && !self.attacked(5, e) && !self.attacked(6, e)
            {
                out.push(Mv { from: 4, to: 6, promo: 0 });
            }
            if self.castle & 2 != 0 && b[4] == KING && b[3] == 0 && b[2] == 0 && b[1] == 0 && b[0] == ROOK
                && !self.attacked(4, e) && !self.attacked(3, e) && !self.attacked(2, e)
            {
                out.push(Mv { from: 4, to: 2, promo: 0 });
            }
        } else {
            let k = KING | 8;
            let rk = ROOK | 8;
            if self.castle & 4 != 0 && b[60] == k && b[61] == 0 && b[62] == 0 && b[63] == rk
                && !self.attacked(60, e) && !self.attacked(61, e) && !self.attacked(62, e)
            {
                out.push(Mv { from: 60, to: 62, promo: 0 });
            }
            if self.castle & 8 != 0 && b[60] == k && b[59] == 0 && b[58] == 0 && b[57] == 0 && b[56] == rk
                && !self.attacked(60, e) && !self.attacked(59, e) && !self.attacked(58, e)
            {
                out.push(Mv { from: 60, to: 58, promo: 0 });
            }
        }
    }

    fn make(&self, m: Mv) -> Pos {
        let mut q = *self;
        let s = self.side;
        let pc = q.b[m.from as usize];
        let t = pc & 7;
        let cap = q.b[m.to as usize];
        q.b[m.from as usize] = 0;
        q.b[m.to as usize] = if m.promo != 0 { m.promo | (s << 3) } else { pc };
        if t == PAWN && m.to == self.ep && cap == 0 && m.from % 8 != m.to % 8 {
            let cs = if s == 0 { m.to - 8 } else { m.to + 8 };
            q.b[cs as usize] = 0;
        }
        if t == KING && (m.to as i32 - m.from as i32).abs() == 2 {
            let (rf, rt) = match m.to {
                6 => (7, 5),
                2 => (0, 3),
                62 => (63, 61),
                _ => (56, 59),
            };
            q.b[rt as usize] = q.b[rf as usize];
            q.b[rf as usize] = 0;
        }
        if t == KING {
            q.castle &= if s == 0 { !3 } else { !12 };
        }
        q.castle &= !castle_mask(m.from);
        q.castle &= !castle_mask(m.to);
        q.ep = if t == PAWN && (m.to as i32 - m.from as i32).abs() == 16 {
            (m.from + m.to) / 2
        } else {
            NO_EP
        };
        q.half = if t == PAWN || cap != 0 { 0 } else { self.half + 1 };
        if s == 1 {
            q.full = self.full + 1;
        }
        q.side = 1 - s;
        q
    }

    fn legal(&self) -> Vec<Mv> {
        let mut ps = Vec::with_capacity(64);
        self.pseudo(&mut ps);
        ps.retain(|&m| !self.make(m).in_check(self.side));
        ps
    }

    fn material(&self) -> i32 {
        let mut v = 0;
        for &p in self.b.iter() {
            if p == 0 {
                continue;
            }
            let val = match p & 7 {
                PAWN => 100,
                KNIGHT => 320,
                BISHOP => 330,
                ROOK => 500,
                QUEEN => 900,
                _ => 0,
            };
            if (p >> 3) & 1 == 0 {
                v += val;
            } else {
                v -= val;
            }
        }
        if self.side == 0 { v } else { -v }
    }
}

fn add(out: &mut Vec<Mv>, from: u8, to: u8, promo_rank: bool) {
    if promo_rank {
        for p in [QUEEN, ROOK, BISHOP, KNIGHT] {
            out.push(Mv { from, to, promo: p });
        }
    } else {
        out.push(Mv { from, to, promo: 0 });
    }
}

fn perft(p: &Pos, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = p.legal();
    if depth == 1 {
        return moves.len() as u64;
    }
    moves.iter().map(|&m| perft(&p.make(m), depth - 1)).sum()
}

fn negamax(p: &Pos, depth: u32, mut alpha: i32, beta: i32) -> i32 {
    let mut moves = p.legal();
    if moves.is_empty() {
        return if p.in_check(p.side) { -30000 } else { 0 };
    }
    if depth == 0 {
        return p.material();
    }
    moves.sort_by_key(|m| -victim(p, m));
    let mut best = -31000;
    for m in moves {
        let score = -negamax(&p.make(m), depth - 1, -beta, -alpha);
        if score > best {
            best = score;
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

fn victim(p: &Pos, m: &Mv) -> i32 {
    match p.b[m.to as usize] & 7 {
        PAWN => 1,
        KNIGHT | BISHOP => 3,
        ROOK => 5,
        QUEEN => 9,
        _ => 0,
    }
}

fn choose_move(p: &Pos) -> Option<Mv> {
    let mut moves = p.legal();
    if moves.is_empty() {
        return None;
    }
    moves.sort_by_key(|m| -victim(p, m));
    let mut best = moves[0];
    let mut best_score = -32000;
    for m in moves {
        let score = -negamax(&p.make(m), 2, -32000, 32000);
        if score > best_score {
            best_score = score;
            best = m;
        }
    }
    Some(best)
}

fn parse_move(p: &Pos, s: &str) -> Option<Mv> {
    p.legal().into_iter().find(|&m| mv_str(m) == s)
}

fn main() {
    let stdin = io::stdin();
    let mut out = io::stdout();
    let mut pos = Pos::startpos();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.is_empty() {
            continue;
        }
        match toks[0] {
            "uci" => {
                writeln!(out, "id name genome\nid author darwin\nuciok").ok();
            }
            "isready" => {
                writeln!(out, "readyok").ok();
            }
            "ucinewgame" => {
                pos = Pos::startpos();
            }
            "position" => {
                let mut i = 1;
                let mut p = if toks.get(1) == Some(&"fen") {
                    i = 2;
                    let mut fen = Vec::new();
                    while i < toks.len() && toks[i] != "moves" {
                        fen.push(toks[i]);
                        i += 1;
                    }
                    Pos::from_fen(&fen.join(" ")).unwrap_or_else(Pos::startpos)
                } else {
                    if toks.get(1) == Some(&"startpos") {
                        i = 2;
                    }
                    Pos::startpos()
                };
                if i < toks.len() && toks[i] == "moves" {
                    for ms in &toks[i + 1..] {
                        if let Some(m) = parse_move(&p, ms) {
                            p = p.make(m);
                        }
                    }
                }
                pos = p;
            }
            "go" => {
                let mv = choose_move(&pos);
                match mv {
                    Some(m) => writeln!(out, "bestmove {}", mv_str(m)).ok(),
                    None => writeln!(out, "bestmove 0000").ok(),
                };
            }
            "perft" => {
                let depth: u32 = toks.get(1).and_then(|x| x.parse().ok()).unwrap_or(1);
                let mut total = 0u64;
                for m in pos.legal() {
                    let n = perft(&pos.make(m), depth.saturating_sub(1));
                    total += n;
                    writeln!(out, "{}: {}", mv_str(m), n).ok();
                }
                writeln!(out, "total: {}", total).ok();
            }
            "quit" => break,
            _ => {}
        }
        out.flush().ok();
    }
}
