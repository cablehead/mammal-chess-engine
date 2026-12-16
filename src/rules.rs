//! The game's rules, as engine.py's state() answers them with python-chess:
//! the same fields, keys in the same order, and the same results.

use serde_json::{json, Map, Value};
use shakmaty::{
    fen::Fen, uci::UciMove, Bitboard, Board, Chess, Color, EnPassantMode, Move, Position, Role,
    Square,
};

/// A game replayed from its moves: every position from the start, and
/// the moves between them.
pub struct Game {
    pub positions: Vec<Chess>,
    pub moves: Vec<Move>,
}

impl Game {
    /// The game after `moves` (uci, from the start), or python-chess's
    /// error for the first move it would refuse.
    pub fn replay(moves: &[String]) -> Result<Game, String> {
        let mut pos = Chess::default();
        let mut g = Game {
            positions: vec![pos.clone()],
            moves: vec![],
        };
        for m in moves {
            let n = m.chars().count();
            if !(4..=5).contains(&n) {
                return Err(format!(
                    "expected uci string to be of length 4 or 5: {}",
                    py_str(m)
                ));
            }
            let uci = UciMove::from_ascii(m.as_bytes())
                .map_err(|_| format!("invalid uci: {}", py_str(m)))?;
            if let UciMove::Normal { from, to, .. } = uci {
                if from == to {
                    return Err(format!(
                        "invalid uci (use 0000 for null moves): {}",
                        py_str(m)
                    ));
                }
            }
            let mv = uci.to_move(&pos).map_err(|_| {
                format!(
                    "illegal uci: {} in {}",
                    py_str(m),
                    Fen::from_position(pos.clone(), EnPassantMode::Legal)
                )
            })?;
            pos.play_unchecked(&mv);
            g.moves.push(mv);
            g.positions.push(pos.clone());
        }
        Ok(g)
    }

    pub fn now(&self) -> &Chess {
        self.positions.last().unwrap()
    }
}

/// A string as Python's repr writes it, for the error texts.
fn py_str(s: &str) -> String {
    if s.contains('\'') && !s.contains('"') {
        format!("\"{s}\"")
    } else {
        format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'"))
    }
}

/// A move's from and to squares as uci names them (castling as the king's
/// two squares, e1g1), and its promotion.
pub fn squares(m: &Move) -> (Square, Square, Option<Role>) {
    match UciMove::from_standard(m) {
        UciMove::Normal {
            from,
            to,
            promotion,
        } => (from, to, promotion),
        _ => unreachable!("a played move is a normal uci move"),
    }
}

/// The legal moves in the order python-chess generates them: out of check,
/// pieces by square from h8 down (each to its targets from h8 down), then
/// castling king's side first, pawn captures, pawn steps, double steps,
/// and en passant last; in check, the king's moves come first.
pub fn legal_moves(pos: &Chess) -> Vec<Move> {
    let check = pos.is_check();
    let promo = |r: Option<Role>| match r {
        Some(Role::Queen) => 0,
        Some(Role::Rook) => 1,
        Some(Role::Bishop) => 2,
        Some(_) => 3,
        None => 0,
    };
    let key = |m: &Move| -> (u8, i32, i32, u8) {
        let (from, to, p) = squares(m);
        let (f, t) = (-(u32::from(from) as i32), -(u32::from(to) as i32));
        match m {
            Move::Castle { rook, .. } => (2, -(u32::from(*rook) as i32), 0, 0),
            Move::EnPassant { .. } => (6, f, 0, 0),
            _ if m.role() == Role::King && check => (0, t, 0, 0),
            _ if m.role() != Role::Pawn => (1, f, t, 0),
            _ if m.is_capture() => (3, f, t, promo(p)),
            _ if (f - t).abs() == 16 => (5, t, 0, 0),
            _ => (4, t, 0, promo(p)),
        }
    };
    let mut moves: Vec<Move> = pos.legal_moves().into_iter().collect();
    moves.sort_by_key(key);
    moves
}

/// What python-chess compares to find a repeated position.
#[derive(PartialEq)]
struct Key {
    board: Board,
    turn: Color,
    castling: Bitboard,
    ep: Option<Square>,
}

fn key(p: &Chess) -> Key {
    Key {
        board: p.board().clone(),
        turn: p.turn(),
        castling: p.castles().castling_rights(),
        ep: p.ep_square(EnPassantMode::Legal),
    }
}

/// The positions since the last move that can't be undone, the current
/// one included: those a repetition can be counted among.
fn since_irreversible(g: &Game) -> Vec<Key> {
    let mut keys = vec![key(g.now())];
    for i in (0..g.moves.len()).rev() {
        let (before, after) = (&g.positions[i], &g.positions[i + 1]);
        let m = &g.moves[i];
        let irreversible = m.is_zeroing()
            || before.castles().castling_rights() != after.castles().castling_rights()
            || before.ep_square(EnPassantMode::Legal).is_some();
        if irreversible {
            break;
        }
        keys.push(key(before));
    }
    keys
}

fn has_moves(p: &Chess) -> bool {
    !p.legal_moves().is_empty()
}

pub enum End {
    Mate(Color),
    Draw(&'static str),
}

const FIFTY: &str = "Fifty moves with no capture or pawn move. A draw.";
const THREE: &str = "The same position three times. A draw.";

/// python-chess's outcome(claim_draw=True), in its order.
pub fn outcome(g: &Game) -> Option<End> {
    let pos = g.now();
    let moves = pos.legal_moves();
    if pos.is_check() && moves.is_empty() {
        return Some(End::Mate(!pos.turn()));
    }
    if pos.is_insufficient_material() {
        return Some(End::Draw("Neither side can mate. A draw."));
    }
    if moves.is_empty() {
        return Some(End::Draw("Stalemate. A draw."));
    }
    if pos.halfmoves() >= 150 {
        return Some(End::Draw(FIFTY));
    }
    let keys = since_irreversible(g);
    let now = key(pos);
    let seen = |k: &Key| keys.iter().filter(|x| *x == k).count();
    if seen(&now) >= 5 {
        return Some(End::Draw(THREE));
    }
    // Claimable: fifty moves, now or after any move that isn't a capture
    // or pawn move; three times, now or after any move.
    if pos.halfmoves() >= 100 {
        return Some(End::Draw(FIFTY));
    }
    if pos.halfmoves() >= 99 {
        for m in &moves {
            if !m.is_zeroing() {
                let mut next = pos.clone();
                next.play_unchecked(m);
                if next.halfmoves() >= 100 && has_moves(&next) {
                    return Some(End::Draw(FIFTY));
                }
            }
        }
    }
    if seen(&now) >= 3 {
        return Some(End::Draw(THREE));
    }
    for m in &moves {
        let mut next = pos.clone();
        next.play_unchecked(m);
        if seen(&key(&next)) >= 2 {
            return Some(End::Draw(THREE));
        }
    }
    None
}

fn worth(r: Role) -> i64 {
    match r {
        Role::Pawn => 1,
        Role::Knight | Role::Bishop => 3,
        Role::Rook => 5,
        Role::Queen => 9,
        Role::King => 0,
    }
}

fn side(c: Color) -> &'static str {
    if c == Color::White {
        "w"
    } else {
        "b"
    }
}

/// POST /state: the position after the moves.
pub fn state(moves: &[String]) -> Result<Value, String> {
    let g = Game::replay(moves)?;
    let pos = g.now();
    let mut took = vec![];
    let (mut white, mut black) = (vec![], vec![]);
    for (i, m) in g.moves.iter().enumerate() {
        took.push(m.is_capture());
        if let Some(r) = m.capture() {
            let by = if g.positions[i].turn() == Color::White {
                &mut white
            } else {
                &mut black
            };
            by.push(r.char().to_string());
        }
    }
    let board = pos.board();
    let mut pieces = Map::new();
    let mut lead = 0;
    for i in (0..64).rev() {
        let sq = Square::new(i);
        if let Some(p) = board.piece_at(sq) {
            pieces.insert(sq.to_string(), json!(p.char().to_string()));
            lead += worth(p.role) * if p.color == Color::White { 1 } else { -1 };
        }
    }
    let end = outcome(&g);
    let mut legal = Map::new();
    let mut promote = vec![];
    for m in legal_moves(pos) {
        let (f, t, p) = squares(&m);
        let targets = legal
            .entry(f.to_string())
            .or_insert_with(|| json!([]))
            .as_array_mut()
            .unwrap();
        if !targets.contains(&json!(t.to_string())) {
            targets.push(json!(t.to_string()));
        }
        if p.is_some() && !promote.contains(&format!("{f}{t}")) {
            promote.push(format!("{f}{t}"));
        }
    }
    promote.sort();
    let check = if pos.is_check() {
        board.king_of(pos.turn()).map(|s| s.to_string())
    } else {
        None
    };
    let last = g.moves.last().map(|m| {
        let (f, t, _) = squares(m);
        json!([f.to_string(), t.to_string()])
    });
    Ok(json!({
        "pieces": pieces,
        "turn": side(pos.turn()),
        "check": check,
        "took": took,
        "taken": {"w": white, "b": black},
        "lead": lead,
        "last": last,
        "legal": if end.is_none() { Value::Object(legal) } else { json!({}) },
        "promote": promote,
        "mate": match end { Some(End::Mate(c)) => json!(side(c)), _ => Value::Null },
        "draw": match end { Some(End::Draw(d)) => json!(d), _ => Value::Null },
    }))
}
