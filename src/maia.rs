//! Maia-3 5M, the model the mammals play by, as a forward pass over its
//! weights: the same layers as maia3/models.py (MAIA3Model with GAB
//! attention bias, RMS norm, GELU, no qkv biases), in float32 on one core.
//! Only the move head is computed; the value and think heads are unused.

use std::collections::HashMap;

use shakmaty::{uci::UciMove, Board, Chess, Color, Move, Position, Role, Square};

const DIM: usize = 256; // dim_vit
const EMB: usize = 128; // dim_emb
const HEADS: usize = 8;
const HEAD_DIM: usize = DIM / HEADS;
const GEN: usize = 64; // gab_gen_size
const GAB_HID: usize = 64; // gab_intermediate_dim
const FF: usize = 512; // dim_vit * mlp_ratio
const HISTORY: usize = 8;
const BLOCKS: usize = 8;
const IN: usize = 12 * HISTORY + 2 * EMB; // token_projection's input
/// Every move the model scores: 64 * 64 from-to pairs, then 8 * 8 * 4
/// promotions from the seventh rank to the eighth, from the mover's side.
pub const MOVES: usize = 64 * 64 + 8 * 8 * 4;

/// The weights export.py writes, embedded in the binary.
static WEIGHTS: &[u8] = include_bytes!("../maia3-5m.safetensors");

struct Block {
    in_proj: Vec<f32>,
    out_proj: Vec<f32>,
    sm2_w: Vec<f32>,
    sm2_b: Vec<f32>,
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    sm3_w: Vec<f32>,
    sm3_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    linear1_w: Vec<f32>,
    linear1_b: Vec<f32>,
    linear2_w: Vec<f32>,
    linear2_b: Vec<f32>,
    norm1: Vec<f32>,
    norm2: Vec<f32>,
}

pub struct Maia {
    gab: Vec<f32>,
    elo_low: Vec<f32>,
    elo_high: Vec<f32>,
    proj_w: Vec<f32>,
    proj_b: Vec<f32>,
    blocks: Vec<Block>,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    sq_from: Vec<f32>,
    sq_to: Vec<f32>,
    promo: Vec<f32>,
}

/// Reads the safetensors file: an 8-byte header length, a JSON header
/// naming each tensor's shape and byte range, then little-endian floats.
fn tensors(bytes: &[u8]) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).expect("weights header");
    let data = &bytes[8 + n..];
    let mut out = HashMap::new();
    for (name, t) in head.as_object().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        assert_eq!(t["dtype"], "F32", "{name} is not float32");
        let shape: Vec<usize> = t["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_u64().unwrap() as usize)
            .collect();
        let at = &t["data_offsets"];
        let (a, b) = (
            at[0].as_u64().unwrap() as usize,
            at[1].as_u64().unwrap() as usize,
        );
        let v: Vec<f32> = data[a..b]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}'s size");
        out.insert(name.clone(), (shape, v));
    }
    out
}

impl Maia {
    pub fn load() -> Maia {
        let mut t = tensors(WEIGHTS);
        let mut take = |name: &str, shape: &[usize]| -> Vec<f32> {
            let (s, v) = t
                .remove(name)
                .unwrap_or_else(|| panic!("weights lack {name}"));
            assert_eq!(s, shape, "{name}'s shape");
            v
        };
        let blocks = (0..BLOCKS)
            .map(|i| {
                let p = format!("transformer.layers.{i}.");
                let mut w = |n: &str, s: &[usize]| take(&format!("{p}{n}"), s);
                Block {
                    in_proj: w("self_attn.mha.in_proj_weight", &[3 * DIM, DIM]),
                    out_proj: w("self_attn.mha.out_proj.weight", &[DIM, DIM]),
                    sm2_w: w("self_attn.sm2.weight", &[GAB_HID, DIM]),
                    sm2_b: w("self_attn.sm2.bias", &[GAB_HID]),
                    ln1_w: w("self_attn.ln1.weight", &[GAB_HID]),
                    ln1_b: w("self_attn.ln1.bias", &[GAB_HID]),
                    sm3_w: w("self_attn.sm3.weight", &[HEADS * GEN, GAB_HID]),
                    sm3_b: w("self_attn.sm3.bias", &[HEADS * GEN]),
                    ln2_w: w("self_attn.ln2.weight", &[HEADS * GEN]),
                    ln2_b: w("self_attn.ln2.bias", &[HEADS * GEN]),
                    linear1_w: w("linear1.weight", &[FF, DIM]),
                    linear1_b: w("linear1.bias", &[FF]),
                    linear2_w: w("linear2.weight", &[DIM, FF]),
                    linear2_b: w("linear2.bias", &[DIM]),
                    norm1: w("norm1.weight", &[DIM]),
                    norm2: w("norm2.weight", &[DIM]),
                }
            })
            .collect();
        Maia {
            gab: take("gab_shared_weight", &[64 * 64, GEN]),
            elo_low: take("elo_embedding_low.weight", &[1, EMB]),
            elo_high: take("elo_embedding_high.weight", &[1, EMB]),
            proj_w: take("token_projection.weight", &[DIM, IN]),
            proj_b: take("token_projection.bias", &[DIM]),
            blocks,
            norm_w: take("transformer.norm.weight", &[DIM]),
            norm_b: take("transformer.norm.bias", &[DIM]),
            sq_from: take("proj_sq_from.weight", &[DIM, DIM]),
            sq_to: take("proj_sq_to.weight", &[DIM, DIM]),
            promo: take("promo_bias_proj.weight", &[4, DIM]),
        }
    }

    /// The move logits, MOVES of them, for a player rated `elo` against
    /// one rated the same, from the history's tokens (64 x 96).
    pub fn logits(&self, tokens: &[f32], elo: i64) -> Vec<f32> {
        assert_eq!(tokens.len(), 64 * 12 * HISTORY);
        // interpolate_elo: a mix of the low and high embeddings.
        let low = (elo.clamp(0, 5000) as f32) / 5000.0;
        let high = 1.0 - low;
        let emb: Vec<f32> = (0..EMB)
            .map(|i| low * self.elo_low[i] + high * self.elo_high[i])
            .collect();
        let mut input = vec![0f32; 64 * IN];
        for sq in 0..64 {
            let row = &mut input[sq * IN..(sq + 1) * IN];
            row[..12 * HISTORY]
                .copy_from_slice(&tokens[sq * 12 * HISTORY..(sq + 1) * 12 * HISTORY]);
            row[12 * HISTORY..12 * HISTORY + EMB].copy_from_slice(&emb);
            row[12 * HISTORY + EMB..].copy_from_slice(&emb);
        }
        let mut x = linear(&input, 64, IN, &self.proj_w, DIM, Some(&self.proj_b));
        for b in &self.blocks {
            x = self.block(b, &x);
        }
        layer_norm(&mut x, DIM, &self.norm_w, &self.norm_b, 1e-5);

        let from = linear(&x, 64, DIM, &self.sq_from, DIM, None);
        let to = linear(&x, 64, DIM, &self.sq_to, DIM, None);
        let scale = (DIM as f32).sqrt();
        let mut out = vec![0f32; MOVES];
        // scores[i][j] = from[i] . to[j] / sqrt(DIM)
        gemm(
            64,
            DIM,
            64,
            1.0 / scale,
            &from,
            DIM,
            1,
            &to,
            1,
            DIM,
            0.0,
            &mut out[..64 * 64],
            64,
        );
        let mut bias = [[0f32; 4]; 8];
        for (tf, row) in bias.iter_mut().enumerate() {
            let t = &to[(56 + tf) * DIM..(57 + tf) * DIM];
            for (p, b) in row.iter_mut().enumerate() {
                *b = dot(t, &self.promo[p * DIM..(p + 1) * DIM]) * scale;
            }
        }
        for ff in 0..8 {
            for tf in 0..8 {
                let base = out[(48 + ff) * 64 + 56 + tf];
                for p in 0..4 {
                    out[64 * 64 + ff * 32 + tf * 4 + p] = base + bias[tf][p];
                }
            }
        }
        out
    }

    fn block(&self, b: &Block, x: &[f32]) -> Vec<f32> {
        // GAB: a bias for each head's 64 x 64 attention, from the mean square.
        let mut mean = vec![0f32; DIM];
        for sq in 0..64 {
            for (m, v) in mean.iter_mut().zip(&x[sq * DIM..(sq + 1) * DIM]) {
                *m += v;
            }
        }
        mean.iter_mut().for_each(|m| *m /= 64.0);
        let mut y = linear(&mean, 1, DIM, &b.sm2_w, GAB_HID, Some(&b.sm2_b));
        gelu(&mut y);
        layer_norm(&mut y, GAB_HID, &b.ln1_w, &b.ln1_b, 1e-5);
        let mut y = linear(&y, 1, GAB_HID, &b.sm3_w, HEADS * GEN, Some(&b.sm3_b));
        gelu(&mut y);
        layer_norm(&mut y, HEADS * GEN, &b.ln2_w, &b.ln2_b, 1e-5);
        let mut bias = vec![0f32; HEADS * 64 * 64];
        gemm(
            HEADS,
            GEN,
            64 * 64,
            1.0,
            &y,
            GEN,
            1,
            &self.gab,
            1,
            GEN,
            0.0,
            &mut bias,
            64 * 64,
        );

        // Attention, each head over the 64 squares, with the bias added.
        let qkv = linear(x, 64, DIM, &b.in_proj, 3 * DIM, None);
        let mut heads = vec![0f32; 64 * DIM];
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        for h in 0..HEADS {
            let mut s = bias[h * 64 * 64..(h + 1) * 64 * 64].to_vec();
            gemm(
                64,
                HEAD_DIM,
                64,
                scale,
                &qkv[h * HEAD_DIM..],
                3 * DIM,
                1,
                &qkv[DIM + h * HEAD_DIM..],
                1,
                3 * DIM,
                1.0,
                &mut s,
                64,
            );
            for row in s.chunks_exact_mut(64) {
                softmax(row);
            }
            gemm(
                64,
                64,
                HEAD_DIM,
                1.0,
                &s,
                64,
                1,
                &qkv[2 * DIM + h * HEAD_DIM..],
                3 * DIM,
                1,
                0.0,
                &mut heads[h * HEAD_DIM..],
                DIM,
            );
        }
        let sa = linear(&heads, 64, DIM, &b.out_proj, DIM, None);
        let mut x: Vec<f32> = x.iter().zip(&sa).map(|(a, b)| a + b).collect();
        rms_norm(&mut x, DIM, &b.norm1);

        let mut f = linear(&x, 64, DIM, &b.linear1_w, FF, Some(&b.linear1_b));
        gelu(&mut f);
        let f = linear(&f, 64, FF, &b.linear2_w, DIM, Some(&b.linear2_b));
        x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        rms_norm(&mut x, DIM, &b.norm2);
        x
    }
}

/// c (m x n, row stride rsc) = alpha * a (m x k) * b (k x n) + beta * c,
/// each matrix read through its own row and column strides.
#[allow(clippy::too_many_arguments)]
fn gemm(
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    a: &[f32],
    rsa: usize,
    csa: usize,
    b: &[f32],
    rsb: usize,
    csb: usize,
    beta: f32,
    c: &mut [f32],
    rsc: usize,
) {
    // The slices only bound where each matrix starts; check they hold it.
    assert!(a.len() > (m - 1) * rsa + (k - 1) * csa);
    assert!(b.len() > (k - 1) * rsb + (n - 1) * csb);
    assert!(c.len() > (m - 1) * rsc + (n - 1));
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            rsa as isize,
            csa as isize,
            b.as_ptr(),
            rsb as isize,
            csb as isize,
            beta,
            c.as_mut_ptr(),
            rsc as isize,
            1,
        );
    }
}

/// torch's nn.Linear: y = x w^T + b, with w as (out, in).
fn linear(
    x: &[f32],
    rows: usize,
    inp: usize,
    w: &[f32],
    out: usize,
    b: Option<&[f32]>,
) -> Vec<f32> {
    let mut y = vec![0f32; rows * out];
    if let Some(b) = b {
        y.chunks_exact_mut(out).for_each(|r| r.copy_from_slice(b));
    }
    gemm(
        rows,
        inp,
        out,
        1.0,
        x,
        inp,
        1,
        w,
        1,
        inp,
        if b.is_some() { 1.0 } else { 0.0 },
        &mut y,
        out,
    );
    y
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn gelu(x: &mut [f32]) {
    for v in x {
        let f = *v as f64;
        *v = (0.5 * f * (1.0 + libm::erf(f / std::f64::consts::SQRT_2))) as f32;
    }
}

fn layer_norm(x: &mut [f32], dim: usize, w: &[f32], b: &[f32], eps: f64) {
    for row in x.chunks_exact_mut(dim) {
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for ((v, w), b) in row.iter_mut().zip(w).zip(b) {
            *v = ((*v as f64 - mean) * inv) as f32 * w + b;
        }
    }
}

/// torch's RMSNorm with eps unset: float32's machine epsilon.
fn rms_norm(x: &mut [f32], dim: usize, w: &[f32]) {
    for row in x.chunks_exact_mut(dim) {
        let ms = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (ms + f32::EPSILON as f64).sqrt();
        for (v, w) in row.iter_mut().zip(w) {
            *v = (*v as f64 * inv) as f32 * w;
        }
    }
}

fn softmax(row: &mut [f32]) {
    let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0f64;
    for v in row.iter_mut() {
        *v = (*v - max).exp();
        sum += *v as f64;
    }
    row.iter_mut().for_each(|v| *v = (*v as f64 / sum) as f32);
}

/// A board as the model sees it (dataset.py's tokenize_board): 64 squares
/// by 12 piece kinds, turned round to the mover's side when Black is to move.
fn tokenize(board: &Board, turn: Color, out: &mut [f32], slot: usize) {
    for (sq, piece) in board.iter() {
        let (sq, color) = if turn == Color::Black {
            (sq.flip_vertical(), !piece.color)
        } else {
            (sq, piece.color)
        };
        let kind = piece.role as usize - 1 + if color == Color::Black { 6 } else { 0 };
        out[usize::from(sq) * 12 * HISTORY + slot * 12 + kind] = 1.0;
    }
}

/// The model's input for the game so far (uci.py with --use-uci-history):
/// the last 8 positions, oldest first, each from its own mover's side, the
/// first repeated in front while the game has fewer than 8.
pub fn tokens(positions: &[Chess]) -> Vec<f32> {
    let recent = &positions[positions.len().saturating_sub(HISTORY)..];
    let pad = HISTORY - recent.len();
    let mut out = vec![0f32; 64 * 12 * HISTORY];
    for slot in 0..HISTORY {
        let p = &recent[slot.saturating_sub(pad)];
        tokenize(p.board(), p.turn(), &mut out, slot);
    }
    out
}

/// Where a legal move sits among the model's MOVES, from the mover's side.
pub fn index(pos: &Chess, m: &Move) -> usize {
    let (from, to, promotion) = match UciMove::from_standard(m) {
        UciMove::Normal {
            from,
            to,
            promotion,
        } => (from, to, promotion),
        _ => unreachable!("a legal move is a normal uci move"),
    };
    let side = |sq: Square| {
        if pos.turn() == Color::Black {
            sq.flip_vertical()
        } else {
            sq
        }
    };
    let (from, to) = (side(from), side(to));
    match promotion {
        None => usize::from(from) * 64 + usize::from(to),
        Some(role) => {
            let piece = match role {
                Role::Queen => 0,
                Role::Rook => 1,
                Role::Bishop => 2,
                _ => 3,
            };
            64 * 64 + usize::from(from.file()) * 32 + usize::from(to.file()) * 4 + piece
        }
    }
}
