//! The rules and the mammals' moves for the web app, as one program: a
//! small HTTP service on 127.0.0.1 that serve.nu asks, answering as
//! the app's engine.py does. usage: mammal-chess-engine [PORT]   (3181)
//!
//! POST /state {"moves": [uci, ...]}  the position after those moves.
//! POST /reply {"moves": [...], "mammal": "hedgehog", "think": 75}  the
//!     mammal's next move, and how long it thinks before it plays it, in ms.
//!
//! It reads mammals.csv from the folder it is started in, as engine.py reads
//! the one beside it. Set ENGINE_SEED to a number to make its picks and
//! think times repeat, for tests.

mod maia;
mod rules;

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::{json, Value};
use shakmaty::Position;

// THINK: how long a person thinks at a position, fitted on Lichess rapid
// games between players rated 700 to 1400 (engine.py has the fit):
//   log(seconds + 1) = A + B * entropy + C * (the first 8 moves each)
// varied by N(0, SPREAD) for a mammal, then times its pace.
const THINK_A: f64 = 1.41;
const THINK_B: f64 = 0.432;
const THINK_C: f64 = -0.391;
const SPREAD: f64 = 0.5;
const THINK_ELO: i64 = 1150;
const FORCED_S: f64 = 2.0; // one legal move: a glance, then play it
const FLOOR_S: f64 = 2.5; // the quickest any mammal plays, at 100%
const CAP_S: f64 = 40.0; // the longest any mammal thinks, at 100%

struct Mammal {
    setting: i64,
    temperature: f64,
    pace: f64,
}

/// mammals.csv's rows by animal: its setting, temperature and pace.
fn mammals(text: &str) -> HashMap<String, Mammal> {
    let mut lines = text.lines();
    let head: Vec<&str> = lines
        .next()
        .expect("mammals.csv is empty")
        .split(',')
        .collect();
    let col = |name: &str| {
        head.iter()
            .position(|h| *h == name)
            .unwrap_or_else(|| panic!("mammals.csv lacks {name}"))
    };
    let (animal, setting, temperature, pace) = (
        col("animal"),
        col("setting"),
        col("temperature"),
        col("pace"),
    );
    lines
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            assert!(
                !l.contains('"'),
                "mammals.csv has a quoted field, which this reader doesn't take: {l}"
            );
            let f: Vec<&str> = l.split(',').collect();
            let num = |i: usize| {
                f[i].trim()
                    .parse::<f64>()
                    .unwrap_or_else(|_| panic!("mammals.csv: {l}"))
            };
            (
                f[animal].to_string(),
                Mammal {
                    setting: num(setting) as i64,
                    temperature: num(temperature),
                    pace: num(pace),
                },
            )
        })
        .collect()
}

/// xoshiro256++, seeded through splitmix64.
struct Rng([u64; 4]);

impl Rng {
    fn new(seed: u64) -> Rng {
        let mut z = seed;
        let mut next = || {
            z = z.wrapping_add(0x9e3779b97f4a7c15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
            x ^ (x >> 31)
        };
        Rng([next(), next(), next(), next()])
    }
    fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let out = (s[0].wrapping_add(s[3])).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }
    /// Uniform in [0, 1).
    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// N(mu, sigma), by Box and Muller.
    fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let (u, v) = (1.0 - self.uniform(), self.uniform());
        mu + sigma * (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

struct Engine {
    maia: maia::Maia,
    mammals: HashMap<String, Mammal>,
    rng: Rng,
}

impl Engine {
    /// Maia-3's move for the mammal, how spread the odds are for a
    /// THINK_ELO player (entropy, in nats), and how many moves are legal.
    fn look(&mut self, g: &rules::Game, m: &Mammal) -> Result<(String, f64, usize), String> {
        let pos = g.now();
        let mut legal: Vec<(usize, shakmaty::Move)> = pos
            .legal_moves()
            .into_iter()
            .map(|mv| (maia::index(pos, &mv), mv))
            .collect();
        if legal.is_empty() {
            return Err("no legal moves: the game is over".into());
        }
        legal.sort_by_key(|(i, _)| *i);
        let tokens = maia::tokens(&g.positions);
        let pick = self.maia.logits(&tokens, m.setting);
        let think = self.maia.logits(&tokens, THINK_ELO);
        let at = |l: &[f32]| -> Vec<f64> { legal.iter().map(|(i, _)| l[*i] as f64).collect() };
        let (pick, think) = (at(&pick), at(&think));
        let i = if m.temperature <= 0.0 {
            // argmax, the first of any tie, as torch.argmax takes it
            (0..pick.len()).fold(0, |b, i| if pick[i] > pick[b] { i } else { b })
        } else {
            let p = softmax(&pick.iter().map(|l| l / m.temperature).collect::<Vec<_>>());
            let mut u = self.rng.uniform();
            let mut i = 0;
            while i + 1 < p.len() && u >= p[i] {
                u -= p[i];
                i += 1;
            }
            i
        };
        let p = softmax(&think);
        let entropy = -p
            .iter()
            .filter(|&&x| x > 0.0)
            .map(|x| x * x.ln())
            .sum::<f64>();
        let (f, t, promo) = rules::squares(&legal[i].1);
        let uci = format!(
            "{f}{t}{}",
            promo.map(|r| r.char().to_string()).unwrap_or_default()
        );
        Ok((uci, entropy, legal.len()))
    }

    /// Seconds the mammal thinks at 100%, before the cap.
    fn think_s(&mut self, entropy: f64, legal: usize, ply: usize, pace: f64) -> f64 {
        if legal <= 1 {
            return FORCED_S * pace * self.rng.gauss(0.0, 0.3).exp();
        }
        let mu = THINK_A + THINK_B * entropy + if ply < 16 { THINK_C } else { 0.0 };
        ((mu + self.rng.gauss(0.0, SPREAD)).exp() - 1.0).max(0.0) * pace
    }

    /// POST /reply: the mammal's move, and how long it waits to play it.
    fn reply(&mut self, body: &Value) -> Result<Value, String> {
        let t0 = Instant::now();
        let moves = moves_of(body)?;
        let animal = body
            .get("mammal")
            .ok_or("'mammal'")?
            .as_str()
            .ok_or("mammal is not a string")?;
        let think = match body.get("think") {
            None => 75.0,
            Some(Value::String(s)) => s
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("could not convert string to float: '{s}'"))?,
            Some(v) => v.as_f64().ok_or("think is not a number")?,
        };
        let m = self.mammals.get(animal).ok_or(format!("'{animal}'"))?;
        let m = Mammal {
            setting: m.setting,
            temperature: m.temperature,
            pace: m.pace,
        };
        let g = rules::Game::replay(&moves)?;
        let (mv, entropy, legal) = self.look(&g, &m)?;
        let seconds = self
            .think_s(entropy, legal, moves.len(), m.pace)
            .clamp(FLOOR_S, CAP_S);
        let wait_ms = (seconds * 1000.0 * think.clamp(0.0, 100.0) / 100.0).round_ties_even() as i64;
        let entropy: f64 = format!("{entropy:.3}").parse().unwrap();
        Ok(
            json!({"move": mv, "wait_ms": wait_ms, "entropy": entropy, "legal": legal,
                  "ms": (t0.elapsed().as_secs_f64() * 1000.0).round_ties_even() as i64}),
        )
    }
}

fn softmax(x: &[f64]) -> Vec<f64> {
    let max = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|v| v / sum).collect()
}

fn moves_of(body: &Value) -> Result<Vec<String>, String> {
    match body.get("moves") {
        None => Ok(vec![]),
        Some(Value::Array(a)) => a
            .iter()
            .map(|m| {
                m.as_str()
                    .map(String::from)
                    .ok_or_else(|| "moves must be strings".to_string())
            })
            .collect(),
        Some(_) => Err("moves must be a list".into()),
    }
}

/// JSON as Python's json.dumps writes it: ", " between items, ": " after keys.
struct PyFormat;

impl serde_json::ser::Formatter for PyFormat {
    fn begin_array_value<W: ?Sized + Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_key<W: ?Sized + Write>(
        &mut self,
        w: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first {
            Ok(())
        } else {
            w.write_all(b", ")
        }
    }
    fn begin_object_value<W: ?Sized + Write>(&mut self, w: &mut W) -> std::io::Result<()> {
        w.write_all(b": ")
    }
}

fn dumps(v: &Value) -> Vec<u8> {
    let mut out = vec![];
    v.serialize(&mut serde_json::Serializer::with_formatter(
        &mut out, PyFormat,
    ))
    .unwrap();
    out
}

fn respond(s: &mut TcpStream, code: u16, kind: &str, body: &[u8]) {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Not Implemented",
    };
    let head = format!("HTTP/1.0 {code} {reason}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n", body.len());
    let _ = s.write_all(head.as_bytes()).and_then(|_| s.write_all(body));
}

/// One request on one connection, as Python's HTTPServer takes them.
fn serve(engine: &mut Engine, mut s: TcpStream) -> std::io::Result<()> {
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    let mut r = BufReader::new(s.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    let mut len = 0;
    let mut expect = false;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim().is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            match k.trim().to_ascii_lowercase().as_str() {
                "content-length" => len = v.trim().parse().unwrap_or(0),
                "expect" => expect = v.trim().eq_ignore_ascii_case("100-continue"),
                _ => {}
            }
        }
    }
    if method != "POST" {
        respond(
            &mut s,
            501,
            "text/plain",
            format!("Unsupported method ('{method}')").as_bytes(),
        );
        return Ok(());
    }
    if expect {
        s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }
    let mut raw = vec![0; len];
    r.read_exact(&mut raw)?;
    let body: Value = if raw.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                respond(&mut s, 400, "text/plain", e.to_string().as_bytes());
                return Ok(());
            }
        }
    };
    let out = match path {
        "/state" => moves_of(&body).and_then(|m| rules::state(&m)),
        "/reply" => engine.reply(&body),
        _ => {
            respond(&mut s, 404, "text/plain", b"Not Found");
            return Ok(());
        }
    };
    match out {
        Ok(v) => respond(&mut s, 200, "application/json", &dumps(&v)),
        Err(e) => respond(&mut s, 400, "text/plain", e.as_bytes()),
    }
    Ok(())
}

/// mammal-chess-engine --probs positions.json: the probability Maia-3 gives each legal
/// move, at each of the mammals' settings and THINK_ELO, for each position
/// (a list of move lists), as reference.py writes torch's, to compare.
fn probs(path: &str) {
    let elos: Vec<i64> = vec![0, 100, 200, 280, 370, 455, 540, 645, 800, 1150];
    let maia = maia::Maia::load();
    let all: Vec<Vec<String>> =
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut out = vec![];
    for moves in all {
        let g = rules::Game::replay(&moves).unwrap();
        let pos = g.now();
        let tokens = maia::tokens(&g.positions);
        let rows: Vec<Vec<f64>> = elos
            .iter()
            .map(|&e| {
                let l = maia.logits(&tokens, e);
                softmax(
                    &pos.legal_moves()
                        .iter()
                        .map(|m| l[maia::index(pos, m)] as f64)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        let mut legal = serde_json::Map::new();
        for (k, m) in pos.legal_moves().iter().enumerate() {
            let (f, t, p) = rules::squares(m);
            let uci = format!(
                "{f}{t}{}",
                p.map(|r| r.char().to_string()).unwrap_or_default()
            );
            legal.insert(uci, json!(rows.iter().map(|r| r[k]).collect::<Vec<_>>()));
        }
        out.push(json!({"moves": moves, "elos": elos, "legal": legal}));
    }
    println!("{}", Value::Array(out));
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--probs") {
        return probs(
            &std::env::args()
                .nth(2)
                .expect("mammal-chess-engine --probs positions.json"),
        );
    }
    let port: u16 = std::env::args()
        .nth(1)
        .map(|p| p.parse().expect("the port is a number"))
        .unwrap_or(3181);
    let seed = std::env::var("ENGINE_SEED")
        .ok()
        .map(|s| s.parse().expect("ENGINE_SEED is a number"))
        .unwrap_or_else(|| {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap();
            t.as_nanos() as u64 ^ ((std::process::id() as u64) << 32)
        });
    let csv =
        std::fs::read_to_string("mammals.csv").expect("mammals.csv in the folder mammal-chess-engine starts in");
    let mut engine = Engine {
        maia: maia::Maia::load(),
        mammals: mammals(&csv),
        rng: Rng::new(seed),
    };
    let listener =
        TcpListener::bind(("127.0.0.1", port)).unwrap_or_else(|e| panic!("127.0.0.1:{port}: {e}"));
    eprintln!("mammal-chess-engine on 127.0.0.1:{port}");
    for s in listener.incoming().flatten() {
        let _ = serve(&mut engine, s);
    }
}
