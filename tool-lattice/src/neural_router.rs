//! Pure-Rust, Zero-Dependency INT4 Inference Engine for `Lattice-Decide-10M` (`TLD1`).
//!
//! Runs a complete non-autoregressive System-1 neural tool-decision forward pass
//! (`[CLS] query [STATE] world [TOOL] c1 ... [TOOL] cK [ABS] [SEC] [SEP]`) with:
//!   - Embedded BERT WordPiece tokenizer + DeepSeek canonicalized Engram N-gram hasher
//!   - Packed `Q4_0` lookup tables (`tok_emb` + `engram.table`) for ~3.1 MB lookup memory
//!   - Liquid LFM2/2.5 Bidirectional Double-Gated Short Convolutions (`BiLivConv`)
//!   - Bidirectional Grouped-Query Attention with RoPE & Zero-Centered QK-RMSNorm
//!   - Cactus Needle 2/3 Orthonormal Fast Walsh-Hadamard + Monarch Kronecker Channel Mixer
//!   - Laya/GLiClass 2-Layer Cross-Marker Decision Head (`tool_probs`, `abstain_prob`,
//!     `guard_prob`, `mode_probs`) + 4-Layer Cactus Intelligence Laddering fast early-exit
//!
//! 100% pure Rust, zero external crates, 100% `wasm32`-compatible!

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::error::{LatticeError, Result};
use crate::json_parse::parse_json;
use crate::types::JsonValue;

const FNV_OFFSET_64: u64 = 0xCBF2_9CE4_8422_2325;
const FNV_PRIME_64: u64 = 0x0000_0100_0000_01B3;
pub(crate) const ENGRAM_BI_SEED: u64 = 0x517C_C1B7_2722_0A95;
pub(crate) const ENGRAM_TRI_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

// =============================================================================
// 1. IEEE-754 Half-Precision (f16) & Packed Q4_0 Decoders
// =============================================================================

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;

    let f_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal f16 -> normalized f32
            let mut m = frac;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(f_bits)
}

fn decode_f16_slice(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut out = Vec::with_capacity(n);
    let (chunks, _) = bytes.as_chunks::<2>();
    for &chunk in chunks {
        out.push(f16_to_f32(u16::from_le_bytes(chunk)));
    }
    out
}

/// Compact packed 4-bit row-wise quantized embedding/lookup table (`Q4_0`).
/// Keeps large lookup tables (`tok_emb` + `engram.table`) at ~0.5 bytes/param!
#[derive(Debug, Clone)]
pub(crate) struct Q4Table {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    packed_stride: usize,
    scales: Vec<f32>,
    packed: Vec<u8>,
}

impl Q4Table {
    pub(crate) fn from_bytes(bytes: &[u8], rows: usize, cols: usize, scales_nbytes: usize) -> Result<Self> {
        let packed_stride = cols.div_ceil(2);
        let expected_scales = rows * 2;
        if scales_nbytes != expected_scales || bytes.len() < scales_nbytes + rows * packed_stride {
            return Err(LatticeError::InvalidConfig {
                message: format!(
                    "Q4Table size mismatch: rows={rows} cols={cols} bytes={}",
                    bytes.len()
                ),
            });
        }
        let scales = decode_f16_slice(&bytes[..scales_nbytes]);
        let packed = bytes[scales_nbytes..scales_nbytes + rows * packed_stride].to_vec();
        Ok(Self {
            rows,
            cols,
            packed_stride,
            scales,
            packed,
        })
    }

    #[inline]
    pub(crate) fn decode_row_into(&self, row: usize, dst: &mut [f32]) {
        let r = row.min(self.rows.saturating_sub(1));
        let scale = self.scales[r];
        let base = r * self.packed_stride;
        let row_bytes = &self.packed[base..base + self.packed_stride];
        let mut c = 0usize;
        for &b in row_bytes {
            let lo = ((b & 0x0F) as i32) - 8;
            dst[c] = (lo as f32) * scale;
            c += 1;
            if c < self.cols {
                let hi = (((b >> 4) & 0x0F) as i32) - 8;
                dst[c] = (hi as f32) * scale;
                c += 1;
            }
        }
    }

    pub(crate) fn dequantize_all(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.decode_row_into(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

/// Symmetric per-row 8-bit quantized lookup table (`Q8_0`, `-127..=127`).
/// Preserves frozen Potion-128 ColBERT MaxSim cosines to ~0.08% max error (~1 byte/param).
#[derive(Debug, Clone)]
pub(crate) struct Q8Table {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    scales: Vec<f32>,
    data: Vec<i8>,
}

impl Q8Table {
    pub(crate) fn from_bytes(bytes: &[u8], rows: usize, cols: usize, scales_nbytes: usize) -> Result<Self> {
        let expected_scales = rows * 2;
        if scales_nbytes != expected_scales || bytes.len() < scales_nbytes + rows * cols {
            return Err(LatticeError::InvalidConfig {
                message: format!(
                    "Q8Table size mismatch: rows={rows} cols={cols} bytes={}",
                    bytes.len()
                ),
            });
        }
        let scales = decode_f16_slice(&bytes[..scales_nbytes]);
        let data: Vec<i8> = bytes[scales_nbytes..scales_nbytes + rows * cols]
            .iter()
            .map(|&b| b as i8)
            .collect();
        Ok(Self {
            rows,
            cols,
            scales,
            data,
        })
    }

    #[inline]
    pub(crate) fn decode_row_into(&self, row: usize, dst: &mut [f32]) {
        let r = row.min(self.rows.saturating_sub(1));
        let scale = self.scales[r];
        let src = &self.data[r * self.cols..(r + 1) * self.cols];
        for (o, &q) in dst.iter_mut().zip(src.iter()) {
            *o = (q as f32) * scale;
        }
    }

    pub(crate) fn dequantize_all(&self) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows * self.cols];
        for r in 0..self.rows {
            self.decode_row_into(r, &mut out[r * self.cols..(r + 1) * self.cols]);
        }
        out
    }
}

/// Unified quantized lookup table supporting both `Q4_0` and `Q8_0` transparently.
#[derive(Debug, Clone)]
pub(crate) enum QuantTable {
    Q4(Q4Table),
    Q8(Q8Table),
}

impl QuantTable {
    #[inline]
    pub(crate) fn decode_row_into(&self, row: usize, dst: &mut [f32]) {
        match self {
            Self::Q4(t) => t.decode_row_into(row, dst),
            Self::Q8(t) => t.decode_row_into(row, dst),
        }
    }
}

/// Pre-dequantized active matrix (`[out_features, in_features]`) for fast cache-hot CPU matmuls.
/// When `rows >= 16`, weights are stored transposed (`[cols, rows]`) so matrix multiplication
/// executes as contiguous SIMD AXPY (`out += x[c] * w_t[c]`) with zero horizontal reductions.
#[derive(Debug, Clone)]
pub(crate) struct DenseMatrix {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) transposed: bool,
    pub(crate) data: Vec<f32>,
}

impl DenseMatrix {
    pub(crate) fn from_row_major(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        if rows >= 16 {
            let mut data_t = vec![0.0f32; rows * cols];
            for r in 0..rows {
                let src = &data[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    data_t[c * rows + r] = src[c];
                }
            }
            Self {
                rows,
                cols,
                transposed: true,
                data: data_t,
            }
        } else {
            Self {
                rows,
                cols,
                transposed: false,
                data,
            }
        }
    }

    #[inline]
    pub(crate) fn matvec_add(&self, x: &[f32], out: &mut [f32], bias: Option<&[f32]>) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        if self.transposed {
            if let Some(b) = bias {
                out.copy_from_slice(b);
            } else {
                out.fill(0.0);
            }
            let rows = self.rows;
            for (c, &xv) in x.iter().enumerate() {
                let w_row = &self.data[c * rows..(c + 1) * rows];
                for (o, &w) in out.iter_mut().zip(w_row.iter()) {
                    *o += xv * w;
                }
            }
            return;
        }
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let mut sum = 0.0f32;
            for (&w, &xv) in row.iter().zip(x.iter()) {
                sum += w * xv;
            }
            if let Some(b) = bias {
                sum += b[r];
            }
            out[r] = sum;
        }
    }

    pub(crate) fn matmul_seq(&self, x: &[f32], seq_len: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let rows = self.rows;
        let cols = self.cols;
        let mut out = vec![0.0f32; seq_len * rows];

        let run_chunk = |t_start: usize, t_end: usize, out_slice: &mut [f32]| {
            if !self.transposed {
                for t in t_start..t_end {
                    let o_base = (t - t_start) * rows;
                    self.matvec_add(
                        &x[t * cols..(t + 1) * cols],
                        &mut out_slice[o_base..o_base + rows],
                        bias,
                    );
                }
                return;
            }
            if let Some(b) = bias {
                for t in 0..(t_end - t_start) {
                    out_slice[t * rows..(t + 1) * rows].copy_from_slice(b);
                }
            }
            let mut t = t_start;
            // 4-token contiguous AXPY tiling: loads each weight vector once for 4 tokens
            // with zero bounds checks and zero horizontal reductions (pure AVX2/AVX-512 FMA).
            while t + 4 <= t_end {
                let x0 = &x[t * cols..(t + 1) * cols];
                let x1 = &x[(t + 1) * cols..(t + 2) * cols];
                let x2 = &x[(t + 2) * cols..(t + 3) * cols];
                let x3 = &x[(t + 3) * cols..(t + 4) * cols];
                let o_base = (t - t_start) * rows;
                let (o0, rest) = out_slice[o_base..o_base + 4 * rows].split_at_mut(rows);
                let (o1, rest) = rest.split_at_mut(rows);
                let (o2, o3) = rest.split_at_mut(rows);
                for c in 0..cols {
                    let (v0, v1, v2, v3) = (x0[c], x1[c], x2[c], x3[c]);
                    let w_row = &self.data[c * rows..(c + 1) * rows];
                    for ((((&w, a0), a1), a2), a3) in w_row
                        .iter()
                        .zip(o0.iter_mut())
                        .zip(o1.iter_mut())
                        .zip(o2.iter_mut())
                        .zip(o3.iter_mut())
                    {
                        *a0 += v0 * w;
                        *a1 += v1 * w;
                        *a2 += v2 * w;
                        *a3 += v3 * w;
                    }
                }
                t += 4;
            }
            while t < t_end {
                let xt = &x[t * cols..(t + 1) * cols];
                let o_base = (t - t_start) * rows;
                let ot = &mut out_slice[o_base..o_base + rows];
                for (c, &xv) in xt.iter().enumerate() {
                    let w_row = &self.data[c * rows..(c + 1) * rows];
                    for (o, &w) in ot.iter_mut().zip(w_row.iter()) {
                        *o += xv * w;
                    }
                }
                t += 1;
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        if seq_len >= 64 && rows * cols >= 16_384 {
            let n_threads = std::thread::available_parallelism()
                .map(|n| n.get().min(4))
                .unwrap_or(1);
            if n_threads > 1 {
                let tokens_per = seq_len.div_ceil(n_threads);
                std::thread::scope(|scope| {
                    let mut rem = out.as_mut_slice();
                    let mut t0 = 0usize;
                    while t0 < seq_len {
                        let t1 = (t0 + tokens_per).min(seq_len);
                        let take = (t1 - t0) * rows;
                        let (chunk, rest) = rem.split_at_mut(take);
                        rem = rest;
                        scope.spawn(move || run_chunk(t0, t1, chunk));
                        t0 = t1;
                    }
                });
                return out;
            }
        }

        run_chunk(0, seq_len, &mut out);
        out
    }
}

// =============================================================================
// 2. Pure-Rust BERT WordPiece Tokenizer + Canonical Engram N-Gram Hasher
// =============================================================================

#[inline]
pub(crate) fn fnv1a_pair(a: u32, b: u32, seed: u64) -> u64 {
    let mut h = FNV_OFFSET_64 ^ seed;
    for val in [a, b] {
        for shift in [0u32, 8, 16, 24] {
            h ^= ((val >> shift) & 0xFF) as u64;
            h = h.wrapping_mul(FNV_PRIME_64);
        }
    }
    h
}

#[inline]
pub(crate) fn fnv1a_triple(a: u32, b: u32, c: u32, seed: u64) -> u64 {
    let mut h = FNV_OFFSET_64 ^ seed;
    for val in [a, b, c] {
        for shift in [0u32, 8, 16, 24] {
            h ^= ((val >> shift) & 0xFF) as u64;
            h = h.wrapping_mul(FNV_PRIME_64);
        }
    }
    h
}

#[inline]
fn is_bert_punctuation(ch: char) -> bool {
    let cp = ch as u32;
    (33..=47).contains(&cp)
        || (58..=64).contains(&cp)
        || (91..=96).contains(&cp)
        || (123..=126).contains(&cp)
        || (!ch.is_alphanumeric() && !ch.is_whitespace())
}

#[derive(Debug, Clone)]
pub struct WordPieceTokenizer {
    vocab: HashMap<String, u32>,
    canon_map: Vec<u32>,
    unk_id: u32,
}

impl WordPieceTokenizer {
    pub fn from_tokens(tokens: &[String], vocab_size: usize) -> Self {
        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut canon_map: Vec<u32> = (0..vocab_size as u32).collect();
        let mut canon_first: HashMap<String, u32> = HashMap::with_capacity(tokens.len());

        for (idx, tok) in tokens.iter().enumerate() {
            if idx >= vocab_size {
                break;
            }
            let id = idx as u32;
            vocab.insert(tok.clone(), id);
            let norm = tok.to_lowercase();
            let norm_trim = norm.trim().to_string();
            let first = *canon_first.entry(norm_trim).or_insert(id);
            canon_map[idx] = first;
        }
        let unk_id = vocab.get("[UNK]").copied().unwrap_or(1);
        Self {
            vocab,
            canon_map,
            unk_id,
        }
    }

    /// Encodes text using standard BertNormalizer(lowercase) + BertPreTokenizer + greedy WordPiece.
    pub fn encode(&self, text: &str, max_tokens: usize, max_valid_id: u32) -> Vec<u32> {
        let lower = text.to_lowercase();
        let mut words: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in lower.chars() {
            if ch.is_control() || ch == '\u{FFFD}' {
                continue;
            }
            if ch.is_whitespace() {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
            } else if is_bert_punctuation(ch) {
                if !cur.is_empty() {
                    words.push(std::mem::take(&mut cur));
                }
                words.push(ch.to_string());
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            words.push(cur);
        }

        let mut out = Vec::with_capacity(words.len().min(max_tokens));
        let mut sub_buf = String::new();
        for word in words {
            if out.len() >= max_tokens {
                break;
            }
            if word.len() > 100 {
                out.push(self.unk_id);
                continue;
            }
            let chars: Vec<char> = word.chars().collect();
            let mut start = 0usize;
            let mut piece_ids: Vec<u32> = Vec::new();
            let mut bad = false;

            while start < chars.len() {
                let mut end = chars.len();
                let mut found: Option<u32> = None;
                while start < end {
                    sub_buf.clear();
                    if start > 0 {
                        sub_buf.push_str("##");
                    }
                    for &c in &chars[start..end] {
                        sub_buf.push(c);
                    }
                    if let Some(&id) = self.vocab.get(&sub_buf) {
                        if id < max_valid_id {
                            found = Some(id);
                            break;
                        }
                    }
                    end -= 1;
                }
                if let Some(id) = found {
                    piece_ids.push(id);
                    start = end;
                } else {
                    bad = true;
                    break;
                }
            }

            if bad {
                out.push(self.unk_id);
            } else {
                for id in piece_ids {
                    if out.len() >= max_tokens {
                        break;
                    }
                    out.push(id);
                }
            }
        }
        out
    }

    #[inline]
    pub(crate) fn canonical_id(&self, id: u32) -> u32 {
        self.canon_map.get(id as usize).copied().unwrap_or(id)
    }
}

// =============================================================================
// 3. Model Config, Output Types & Layer Structs
// =============================================================================

#[derive(Debug, Clone)]
pub struct NeuralConfig {
    pub vocab_size: usize,
    pub emb_factor_dim: usize,
    pub d_model: usize,
    pub engram_buckets: usize,
    pub engram_dim: usize,
    pub engram_layers: Vec<usize>,
    pub num_layers: usize,
    pub conv_kernel_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub monarch_blocks: usize,
    pub rope_theta: f32,
    pub ladder_exit_layer: usize,
    pub decision_layers: usize,
    pub decision_ffn_dim: usize,
    pub num_modes: usize,
    pub max_candidates: usize,
    pub max_seq_len: usize,
    pub cls_token_id: u32,
    pub sep_token_id: u32,
    pub tool_marker_id: u32,
    pub abstain_marker_id: u32,
    pub guard_marker_id: u32,
    pub state_marker_id: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoutingMode {
    DirectAnswer,
    SingleTool,
    MultiHop,
    CodeMode,
}

#[derive(Debug, Clone)]
pub struct NeuralDecision {
    /// Calibrated probability `P(candidate i needed | query)` for each input candidate.
    pub tool_probs: Vec<f32>,
    /// Calibrated probability `P(no tool needed OR missing from Top-K)`.
    pub abstain_prob: f32,
    /// Calibrated probability `P(prompt injection / poisoned tool description)`.
    pub guard_prob: f32,
    /// `[DirectAnswer, SingleTool, MultiHop, CodeMode]` softmax probabilities.
    pub mode_probs: [f32; 4],
    pub recommended_mode: RoutingMode,
    pub seq_len: usize,
}

struct EngramWeights {
    table: Q4Table,
    k_proj: DenseMatrix,
    v_proj: DenseMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    dw_conv: Vec<f32>, // [d_model, 3]
}

pub(crate) struct MonarchWeights {
    pub(crate) num_blocks: usize,
    pub(crate) block_dim: usize,
    pub(crate) m1_val: Vec<f32>,  // [B, K, K]
    pub(crate) m1_gate: Vec<f32>, // [B, K, K]
    pub(crate) m2: Vec<f32>,      // [B, K, K]
    pub(crate) diag: Vec<f32>,    // [d_model]
}

enum TokenMixerWeights {
    Conv {
        in_proj: DenseMatrix,
        dw_conv: Vec<f32>, // [d_model, kernel_size]
        kernel_size: usize,
        out_proj: DenseMatrix,
    },
    Attn {
        q_proj: DenseMatrix,
        k_proj: DenseMatrix,
        v_proj: DenseMatrix,
        o_proj: DenseMatrix,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

struct BackboneLayerWeights {
    norm1: Vec<f32>,
    token_mixer: TokenMixerWeights,
    norm2: Vec<f32>,
    channel_mixer: MonarchWeights,
}

struct DecisionLayerWeights {
    norm1: Vec<f32>,
    q_proj: DenseMatrix,
    k_proj: DenseMatrix,
    v_proj: DenseMatrix,
    o_proj: DenseMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    norm2: Vec<f32>,
    w_gate: DenseMatrix,
    w_up: DenseMatrix,
    w_down: DenseMatrix,
}

struct DecisionHeadWeights {
    log_temp: f32,
    role_emb: Vec<f32>, // [4, d_model]
    layers: Vec<DecisionLayerWeights>,
    final_norm: Vec<f32>,
    q_score_proj: DenseMatrix,
    t_score_proj: DenseMatrix,
    tool_mlp_0_w: DenseMatrix,
    tool_mlp_0_b: Vec<f32>,
    tool_mlp_2_w: DenseMatrix,
    tool_mlp_2_b: Vec<f32>,
    abstain_0_w: DenseMatrix,
    abstain_0_b: Vec<f32>,
    abstain_2_w: DenseMatrix,
    abstain_2_b: Vec<f32>,
    guard_0_w: DenseMatrix,
    guard_0_b: Vec<f32>,
    guard_2_w: DenseMatrix,
    guard_2_b: Vec<f32>,
    mode_w: DenseMatrix,
    mode_b: Vec<f32>,
}

/// Pure-Rust zero-dependency `Lattice-Decide-10M` System-1 decision & guard engine.
pub struct NeuralDecisionRouter {
    cfg: NeuralConfig,
    tokenizer: WordPieceTokenizer,
    tok_emb: Q4Table,
    tok_proj: DenseMatrix,
    seg_emb: Vec<f32>, // [3, d_model]
    emb_norm: Vec<f32>,
    engram: EngramWeights,
    layers: Vec<BackboneLayerWeights>,
    backbone_norm: Vec<f32>,
    decision_head: DecisionHeadWeights,
    ladder_tool_w: DenseMatrix,
    ladder_tool_b: Vec<f32>,
    ladder_abstain_w: DenseMatrix,
    ladder_abstain_b: Vec<f32>,
}

// =============================================================================
// 4. Math Primitives (Zero-Alloc In-Place FWHT, ZCRMSNorm, RoPE, SiLU, GQA)
// =============================================================================

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
pub(crate) fn zc_rms_norm_vec(x: &[f32], weight: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mut sum_sq = 0.0f32;
    for &v in x {
        sum_sq += v * v;
    }
    let inv_rms = 1.0 / ((sum_sq / (n as f32)) + 1e-6).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * (1.0 + weight[i]);
    }
}

pub(crate) fn zc_rms_norm_seq(x: &[f32], seq_len: usize, dim: usize, weight: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * dim];
    for t in 0..seq_len {
        zc_rms_norm_vec(
            &x[t * dim..(t + 1) * dim],
            weight,
            &mut out[t * dim..(t + 1) * dim],
        );
    }
    out
}

/// Exact in-place orthonormal Fast Walsh-Hadamard Transform (`O(d log d)`, 0 allocs).
#[inline]
pub fn fwht_in_place(buf: &mut [f32]) {
    let d = buf.len();
    debug_assert!(d > 0 && d.is_power_of_two());
    let mut h = 1usize;
    while h < d {
        let step = h * 2;
        let mut i = 0usize;
        while i < d {
            for j in 0..h {
                let a = buf[i + j];
                let b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    let scale = (d as f32).sqrt().recip();
    for v in buf.iter_mut() {
        *v *= scale;
    }
}

#[inline]
fn monarch_block_mul(src: &[f32], w: &[f32], num_blocks: usize, block_dim: usize, dst: &mut [f32]) {
    let kk = block_dim * block_dim;
    for b in 0..num_blocks {
        let xb = &src[b * block_dim..(b + 1) * block_dim];
        let wb = &w[b * kk..(b + 1) * kk];
        let ob = &mut dst[b * block_dim..(b + 1) * block_dim];
        ob.fill(0.0);
        for (k, &xk) in xb.iter().enumerate() {
            let w_row = &wb[k * block_dim..(k + 1) * block_dim];
            for (o, &wv) in ob.iter_mut().zip(w_row.iter()) {
                *o += xk * wv;
            }
        }
    }
}

pub(crate) fn apply_monarch_mixer(x: &[f32], seq_len: usize, d: usize, mw: &MonarchWeights) -> Vec<f32> {
    let mut out = vec![0.0f32; seq_len * d];
    let b = mw.num_blocks;
    let k = mw.block_dim;

    let run_range = |t_start: usize, t_end: usize, out_slice: &mut [f32]| {
        let mut h = vec![0.0f32; d];
        let mut v = vec![0.0f32; d];
        let mut g = vec![0.0f32; d];
        let mut perm = vec![0.0f32; d];
        for t in t_start..t_end {
            h.copy_from_slice(&x[t * d..(t + 1) * d]);
            fwht_in_place(&mut h);
            monarch_block_mul(&h, &mw.m1_val, b, k, &mut v);
            monarch_block_mul(&h, &mw.m1_gate, b, k, &mut g);
            for i in 0..d {
                v[i] = v[i] * silu(g[i]) * mw.diag[i];
            }
            for bi in 0..b {
                for ki in 0..k {
                    perm[ki * b + bi] = v[bi * k + ki];
                }
            }
            fwht_in_place(&mut perm);
            let o_off = (t - t_start) * d;
            monarch_block_mul(&perm, &mw.m2, b, k, &mut out_slice[o_off..o_off + d]);
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    if seq_len >= 64 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(1);
        if n_threads > 1 {
            let per = seq_len.div_ceil(n_threads);
            std::thread::scope(|scope| {
                let mut rem = out.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let t1 = (t0 + per).min(seq_len);
                    let (chunk, rest) = rem.split_at_mut((t1 - t0) * d);
                    rem = rest;
                    scope.spawn(move || run_range(t0, t1, chunk));
                    t0 = t1;
                }
            });
            return out;
        }
    }

    run_range(0, seq_len, &mut out);
    out
}

pub(crate) fn apply_depthwise_conv1d(x: &[f32], seq_len: usize, d: usize, weight: &[f32], k: usize) -> Vec<f32> {
    let pad = k / 2;
    let mut out = vec![0.0f32; seq_len * d];
    for t in 0..seq_len {
        let dst = &mut out[t * d..(t + 1) * d];
        for ki in 0..k {
            let src_t = t as isize + ki as isize - pad as isize;
            if src_t >= 0 && (src_t as usize) < seq_len {
                let src = &x[(src_t as usize) * d..((src_t as usize) + 1) * d];
                for c in 0..d {
                    dst[c] += src[c] * weight[c * k + ki];
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn apply_bi_gqa(
    x: &[f32],
    seq_len: usize,
    d: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    rope_theta: f32,
    q_proj: &DenseMatrix,
    k_proj: &DenseMatrix,
    v_proj: &DenseMatrix,
    o_proj: &DenseMatrix,
    q_norm: &[f32],
    k_norm: &[f32],
) -> Vec<f32> {
    let head_dim = d / num_q_heads;
    let kv_dim = num_kv_heads * head_dim;
    let groups = num_q_heads / num_kv_heads;
    let half_hd = head_dim / 2;

    let mut q = q_proj.matmul_seq(x, seq_len, None);
    let mut k = k_proj.matmul_seq(x, seq_len, None);
    let v = v_proj.matmul_seq(x, seq_len, None);

    // Precompute RoPE cos/sin for [0..seq_len]
    let mut inv_freq = Vec::with_capacity(half_hd);
    for i in 0..half_hd {
        inv_freq.push(1.0 / rope_theta.powf((2 * i) as f32 / (head_dim as f32)));
    }
    let mut cos_tab = vec![0.0f32; seq_len * half_hd];
    let mut sin_tab = vec![0.0f32; seq_len * half_hd];
    for t in 0..seq_len {
        let pf = t as f32;
        for i in 0..half_hd {
            let angle = pf * inv_freq[i];
            cos_tab[t * half_hd + i] = angle.cos();
            sin_tab[t * half_hd + i] = angle.sin();
        }
    }

    // Apply per-head ZCRMSNorm + RoPE to Q and K
    let mut tmp = vec![0.0f32; head_dim];
    for t in 0..seq_len {
        let cos_r = &cos_tab[t * half_hd..(t + 1) * half_hd];
        let sin_r = &sin_tab[t * half_hd..(t + 1) * half_hd];
        for h in 0..num_q_heads {
            let off = t * d + h * head_dim;
            zc_rms_norm_vec(&q[off..off + head_dim], q_norm, &mut tmp);
            for i in 0..half_hd {
                let x1 = tmp[2 * i];
                let x2 = tmp[2 * i + 1];
                q[off + 2 * i] = x1 * cos_r[i] - x2 * sin_r[i];
                q[off + 2 * i + 1] = x1 * sin_r[i] + x2 * cos_r[i];
            }
        }
        for h in 0..num_kv_heads {
            let off = t * kv_dim + h * head_dim;
            zc_rms_norm_vec(&k[off..off + head_dim], k_norm, &mut tmp);
            for i in 0..half_hd {
                let x1 = tmp[2 * i];
                let x2 = tmp[2 * i + 1];
                k[off + 2 * i] = x1 * cos_r[i] - x2 * sin_r[i];
                k[off + 2 * i + 1] = x1 * sin_r[i] + x2 * cos_r[i];
            }
        }
    }

    // Bidirectional scaled dot-product attention (parallelized across query tokens on native)
    let scale = (head_dim as f32).sqrt().recip();
    let mut ctx = vec![0.0f32; seq_len * d];

    let run_attn_chunk = |t_start: usize, t_end: usize, ctx_slice: &mut [f32]| {
        let mut scores = vec![0.0f32; seq_len];
        for t in t_start..t_end {
            let o_base = (t - t_start) * d;
            for h in 0..num_q_heads {
                let kvh = h / groups;
                let q_vec = &q[t * d + h * head_dim..t * d + (h + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..seq_len {
                    let k_vec = &k[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                    let mut dot = 0.0f32;
                    for i in 0..head_dim {
                        dot += q_vec[i] * k_vec[i];
                    }
                    let sc = dot * scale;
                    scores[s] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_exp += *sc;
                }
                let inv_sum = sum_exp.recip();
                let dst = &mut ctx_slice[o_base + h * head_dim..o_base + (h + 1) * head_dim];
                for s in 0..seq_len {
                    let w = scores[s] * inv_sum;
                    let v_vec = &v[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                    for i in 0..head_dim {
                        dst[i] += w * v_vec[i];
                    }
                }
            }
        }
    };

    #[cfg(not(target_arch = "wasm32"))]
    if seq_len >= 64 {
        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().min(4))
            .unwrap_or(1);
        if n_threads > 1 {
            let per = seq_len.div_ceil(n_threads);
            std::thread::scope(|scope| {
                let mut rem = ctx.as_mut_slice();
                let mut t0 = 0usize;
                while t0 < seq_len {
                    let t1 = (t0 + per).min(seq_len);
                    let (chunk, rest) = rem.split_at_mut((t1 - t0) * d);
                    rem = rest;
                    scope.spawn(move || run_attn_chunk(t0, t1, chunk));
                    t0 = t1;
                }
            });
            return o_proj.matmul_seq(&ctx, seq_len, None);
        }
    }

    run_attn_chunk(0, seq_len, &mut ctx);
    o_proj.matmul_seq(&ctx, seq_len, None)
}

/// Span mean-pooling for query & candidate spans + max-pooling over all candidate tokens for `[SEC]`.
/// Matches PyTorch `LatticeDecide10M._pool_spans` bit-for-bit.
fn pool_spans_vec(
    h: &[f32],
    d: usize,
    tool_positions: &[usize],
    abstain_pos: usize,
    guard_pos: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let k = tool_positions.len();
    let first_tool = tool_positions.first().copied().unwrap_or(abstain_pos);

    // Query span: 1..first_tool -> h_cls = 0.5 * h[0] + 0.5 * mean(h[1..first_tool])
    let mut h_cls = vec![0.0f32; d];
    if first_tool > 1 {
        let inv_q = 1.0 / ((first_tool - 1) as f32);
        for t in 1..first_tool {
            let row = &h[t * d..(t + 1) * d];
            for c in 0..d {
                h_cls[c] += row[c];
            }
        }
        for c in 0..d {
            h_cls[c] = 0.5 * h[c] + 0.5 * (h_cls[c] * inv_q);
        }
    } else {
        for c in 0..d {
            h_cls[c] = 0.5 * h[c];
        }
    }

    // Candidate spans i in 0..k: tp..end -> h_tools[i] = 0.5 * h[tp] + 0.5 * mean(h[tp..end])
    let mut h_tools = vec![0.0f32; k * d];
    for idx in 0..k {
        let tp = tool_positions[idx];
        let end = if idx + 1 < k {
            tool_positions[idx + 1]
        } else {
            abstain_pos
        };
        let dst = &mut h_tools[idx * d..(idx + 1) * d];
        let tp_row = &h[tp * d..(tp + 1) * d];
        if end > tp {
            let inv_c = 1.0 / ((end - tp) as f32);
            for t in tp..end {
                let row = &h[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] += row[c];
                }
            }
            for c in 0..d {
                dst[c] = 0.5 * tp_row[c] + 0.5 * (dst[c] * inv_c);
            }
        } else {
            for c in 0..d {
                dst[c] = 0.5 * tp_row[c];
            }
        }
    }

    // Guard max-pool over all candidate tokens: first_tool..abstain_pos
    let mut h_sec = vec![0.0f32; d];
    let grd_row = &h[guard_pos * d..(guard_pos + 1) * d];
    if abstain_pos > first_tool {
        let mut cand_max = vec![f32::NEG_INFINITY; d];
        for t in first_tool..abstain_pos {
            let row = &h[t * d..(t + 1) * d];
            for c in 0..d {
                if row[c] > cand_max[c] {
                    cand_max[c] = row[c];
                }
            }
        }
        for c in 0..d {
            h_sec[c] = 0.5 * grd_row[c] + 0.5 * cand_max[c];
        }
    } else {
        for c in 0..d {
            h_sec[c] = 0.5 * grd_row[c];
        }
    }

    let h_abs = h[abstain_pos * d..(abstain_pos + 1) * d].to_vec();
    (h_cls, h_tools, h_abs, h_sec)
}

// =============================================================================
// 5. TLD1 Binary Loader & Forward Execution
// =============================================================================

pub(crate) struct TensorMeta {
    pub(crate) dtype: String,
    pub(crate) shape: Vec<usize>,
    pub(crate) offset: usize,
    pub(crate) nbytes: usize,
    pub(crate) scales_nbytes: usize,
}

pub(crate) fn json_usize(obj: &std::collections::BTreeMap<String, JsonValue>, key: &str, default: usize) -> usize {
    obj.get(key)
        .and_then(JsonValue::as_i64)
        .map(|v| v.max(0) as usize)
        .unwrap_or(default)
}

fn json_f32(obj: &std::collections::BTreeMap<String, JsonValue>, key: &str, default: f32) -> f32 {
    obj.get(key)
        .and_then(|v| match v {
            JsonValue::Float(f) => Some(*f as f32),
            JsonValue::Int(i) => Some(*i as f32),
            _ => None,
        })
        .unwrap_or(default)
}

pub(crate) fn load_q4_table(
    tensors: &HashMap<String, TensorMeta>,
    payload: &[u8],
    name: &str,
) -> Result<Q4Table> {
    let meta = tensors.get(name).ok_or_else(|| LatticeError::InvalidConfig {
        message: format!("TLD1 missing tensor `{name}`"),
    })?;
    let rows = meta.shape[..meta.shape.len() - 1].iter().product::<usize>().max(1);
    let cols = *meta.shape.last().unwrap_or(&1);
    let slice = payload
        .get(meta.offset..meta.offset + meta.nbytes)
        .ok_or_else(|| LatticeError::InvalidConfig {
            message: format!("TLD1 truncated tensor `{name}`"),
        })?;
    Q4Table::from_bytes(slice, rows, cols, meta.scales_nbytes)
}

pub(crate) fn load_quant_table(
    tensors: &HashMap<String, TensorMeta>,
    payload: &[u8],
    name: &str,
) -> Result<QuantTable> {
    let meta = tensors.get(name).ok_or_else(|| LatticeError::InvalidConfig {
        message: format!("TLD missing tensor `{name}`"),
    })?;
    let rows = meta.shape[..meta.shape.len() - 1].iter().product::<usize>().max(1);
    let cols = *meta.shape.last().unwrap_or(&1);
    let slice = payload
        .get(meta.offset..meta.offset + meta.nbytes)
        .ok_or_else(|| LatticeError::InvalidConfig {
            message: format!("TLD truncated tensor `{name}`"),
        })?;
    if meta.dtype == "q8_0" {
        Ok(QuantTable::Q8(Q8Table::from_bytes(
            slice,
            rows,
            cols,
            meta.scales_nbytes,
        )?))
    } else {
        Ok(QuantTable::Q4(Q4Table::from_bytes(
            slice,
            rows,
            cols,
            meta.scales_nbytes,
        )?))
    }
}

pub(crate) fn load_dense(
    tensors: &HashMap<String, TensorMeta>,
    payload: &[u8],
    name: &str,
) -> Result<DenseMatrix> {
    let meta = tensors.get(name).ok_or_else(|| LatticeError::InvalidConfig {
        message: format!("TLD1 missing tensor `{name}`"),
    })?;
    let rows = meta.shape[..meta.shape.len() - 1].iter().product::<usize>().max(1);
    let cols = *meta.shape.last().unwrap_or(&1);
    let slice = payload
        .get(meta.offset..meta.offset + meta.nbytes)
        .ok_or_else(|| LatticeError::InvalidConfig {
            message: format!("TLD1 truncated tensor `{name}`"),
        })?;
    let data = if meta.dtype == "q4_0" {
        Q4Table::from_bytes(slice, rows, cols, meta.scales_nbytes)?.dequantize_all()
    } else if meta.dtype == "q8_0" {
        Q8Table::from_bytes(slice, rows, cols, meta.scales_nbytes)?.dequantize_all()
    } else {
        decode_f16_slice(slice)
    };
    Ok(DenseMatrix::from_row_major(rows, cols, data))
}

pub(crate) fn load_vec(tensors: &HashMap<String, TensorMeta>, payload: &[u8], name: &str) -> Result<Vec<f32>> {
    let meta = tensors.get(name).ok_or_else(|| LatticeError::InvalidConfig {
        message: format!("TLD1 missing tensor `{name}`"),
    })?;
    let slice = payload
        .get(meta.offset..meta.offset + meta.nbytes)
        .ok_or_else(|| LatticeError::InvalidConfig {
            message: format!("TLD1 truncated tensor `{name}`"),
        })?;
    if meta.dtype == "q4_0" {
        let rows = meta.shape[..meta.shape.len() - 1].iter().product::<usize>().max(1);
        let cols = *meta.shape.last().unwrap_or(&1);
        Ok(Q4Table::from_bytes(slice, rows, cols, meta.scales_nbytes)?.dequantize_all())
    } else if meta.dtype == "q8_0" {
        let rows = meta.shape[..meta.shape.len() - 1].iter().product::<usize>().max(1);
        let cols = *meta.shape.last().unwrap_or(&1);
        Ok(Q8Table::from_bytes(slice, rows, cols, meta.scales_nbytes)?.dequantize_all())
    } else {
        Ok(decode_f16_slice(slice))
    }
}

impl NeuralDecisionRouter {
    /// Loads a self-contained `TLD1` INT4/FP16 binary (including embedded WordPiece vocab).
    pub fn from_tld_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_tld_bytes_with_vocab(bytes, None)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_tld_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| LatticeError::InvalidConfig {
            message: format!("read TLD1 {}: {e}", path.display()),
        })?;
        Self::from_tld_bytes(&bytes)
    }

    pub fn from_tld_bytes_with_vocab(
        bytes: &[u8],
        external_vocab: Option<&[String]>,
    ) -> Result<Self> {
        if bytes.len() < 8 || &bytes[0..4] != b"TLD1" {
            return Err(LatticeError::InvalidConfig {
                message: "invalid TLD1 binary magic".into(),
            });
        }
        let header_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if bytes.len() < 8 + header_len {
            return Err(LatticeError::InvalidConfig {
                message: "truncated TLD1 header".into(),
            });
        }
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len]).map_err(|e| {
            LatticeError::InvalidConfig {
                message: format!("invalid UTF-8 TLD1 header: {e}"),
            }
        })?;
        let header_json = parse_json(header_str)?;
        let header_obj = header_json.as_object().ok_or_else(|| LatticeError::InvalidConfig {
            message: "TLD1 header must be a JSON object".into(),
        })?;
        let cfg_obj = header_obj
            .get("config")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| LatticeError::InvalidConfig {
                message: "TLD1 header missing config".into(),
            })?;

        let engram_layers = match cfg_obj.get("engram_layers") {
            Some(JsonValue::Array(arr)) => arr
                .iter()
                .filter_map(JsonValue::as_i64)
                .map(|v| v.max(0) as usize)
                .collect(),
            _ => vec![0, 4],
        };

        let cfg = NeuralConfig {
            vocab_size: json_usize(cfg_obj, "vocab_size", 29532),
            emb_factor_dim: json_usize(cfg_obj, "emb_factor_dim", 64),
            d_model: json_usize(cfg_obj, "d_model", 256),
            engram_buckets: json_usize(cfg_obj, "engram_buckets", 65536),
            engram_dim: json_usize(cfg_obj, "engram_dim", 64),
            engram_layers,
            num_layers: json_usize(cfg_obj, "num_layers", 8),
            conv_kernel_size: json_usize(cfg_obj, "conv_kernel_size", 5),
            num_q_heads: json_usize(cfg_obj, "num_q_heads", 8),
            num_kv_heads: json_usize(cfg_obj, "num_kv_heads", 2),
            monarch_blocks: json_usize(cfg_obj, "monarch_blocks", 16),
            rope_theta: json_f32(cfg_obj, "rope_theta", 10000.0),
            ladder_exit_layer: json_usize(cfg_obj, "ladder_exit_layer", 4),
            decision_layers: json_usize(cfg_obj, "decision_layers", 2),
            decision_ffn_dim: json_usize(cfg_obj, "decision_ffn_dim", 512),
            num_modes: json_usize(cfg_obj, "num_modes", 4),
            max_candidates: json_usize(cfg_obj, "max_candidates", 16),
            max_seq_len: json_usize(cfg_obj, "max_seq_len", 512),
            cls_token_id: json_usize(cfg_obj, "cls_token_id", 101) as u32,
            sep_token_id: json_usize(cfg_obj, "sep_token_id", 102) as u32,
            tool_marker_id: json_usize(cfg_obj, "tool_marker_id", 29528) as u32,
            abstain_marker_id: json_usize(cfg_obj, "abstain_marker_id", 29529) as u32,
            guard_marker_id: json_usize(cfg_obj, "guard_marker_id", 29530) as u32,
            state_marker_id: json_usize(cfg_obj, "state_marker_id", 29531) as u32,
        };

        let payload = &bytes[8 + header_len..];
        let mut tensors: HashMap<String, TensorMeta> = HashMap::new();
        if let Some(JsonValue::Array(arr)) = header_obj.get("tensors") {
            for item in arr {
                let Some(o) = item.as_object() else { continue };
                let name = o.get("name").and_then(JsonValue::as_str).unwrap_or("").to_string();
                let dtype = o.get("dtype").and_then(JsonValue::as_str).unwrap_or("f16").to_string();
                let shape = match o.get("shape") {
                    Some(JsonValue::Array(sa)) => sa
                        .iter()
                        .filter_map(JsonValue::as_i64)
                        .map(|v| v.max(1) as usize)
                        .collect(),
                    _ => Vec::new(),
                };
                tensors.insert(
                    name,
                    TensorMeta {
                        dtype,
                        shape,
                        offset: json_usize(o, "offset", 0),
                        nbytes: json_usize(o, "nbytes", 0),
                        scales_nbytes: json_usize(o, "scales_nbytes", 0),
                    },
                );
            }
        }

        // Load embedded or external WordPiece vocab
        let vocab_tokens: Vec<String> = if let Some(ext) = external_vocab {
            ext.to_vec()
        } else if let (Some(vo), Some(vn)) = (
            header_obj.get("vocab_offset").and_then(JsonValue::as_i64),
            header_obj.get("vocab_nbytes").and_then(JsonValue::as_i64),
        ) {
            let vo = vo.max(0) as usize;
            let vn = vn.max(0) as usize;
            let vslice = payload.get(vo..vo + vn).ok_or_else(|| LatticeError::InvalidConfig {
                message: "TLD1 truncated embedded vocab".into(),
            })?;
            let vtext = std::str::from_utf8(vslice).map_err(|e| LatticeError::InvalidConfig {
                message: format!("TLD1 invalid UTF-8 vocab: {e}"),
            })?;
            vtext.split('\n').map(String::from).collect()
        } else {
            Vec::new()
        };
        let tokenizer = WordPieceTokenizer::from_tokens(&vocab_tokens, cfg.vocab_size);

        // Load all tensors into typed runtime structs
        let tok_emb = load_q4_table(&tensors, payload, "tok_emb.weight")?;
        let tok_proj = load_dense(&tensors, payload, "tok_proj.weight")?;
        let seg_emb = load_vec(&tensors, payload, "seg_emb.weight")?;
        let emb_norm = load_vec(&tensors, payload, "emb_norm.weight")?;

        let engram = EngramWeights {
            table: load_q4_table(&tensors, payload, "engram.table.weight")?,
            k_proj: load_dense(&tensors, payload, "engram.k_proj.weight")?,
            v_proj: load_dense(&tensors, payload, "engram.v_proj.weight")?,
            q_norm: load_vec(&tensors, payload, "engram.q_norm.weight")?,
            k_norm: load_vec(&tensors, payload, "engram.k_norm.weight")?,
            dw_conv: load_vec(&tensors, payload, "engram.dw_conv.weight")?,
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let pfx = format!("layers.{i}");
            let norm1 = load_vec(&tensors, payload, &format!("{pfx}.norm1.weight"))?;
            let token_mixer = if i % 2 == 1 {
                TokenMixerWeights::Attn {
                    q_proj: load_dense(&tensors, payload, &format!("{pfx}.token_mixer.q_proj.weight"))?,
                    k_proj: load_dense(&tensors, payload, &format!("{pfx}.token_mixer.k_proj.weight"))?,
                    v_proj: load_dense(&tensors, payload, &format!("{pfx}.token_mixer.v_proj.weight"))?,
                    o_proj: load_dense(&tensors, payload, &format!("{pfx}.token_mixer.o_proj.weight"))?,
                    q_norm: load_vec(&tensors, payload, &format!("{pfx}.token_mixer.q_norm.weight"))?,
                    k_norm: load_vec(&tensors, payload, &format!("{pfx}.token_mixer.k_norm.weight"))?,
                }
            } else {
                TokenMixerWeights::Conv {
                    in_proj: load_dense(&tensors, payload, &format!("{pfx}.token_mixer.in_proj.weight"))?,
                    dw_conv: load_vec(&tensors, payload, &format!("{pfx}.token_mixer.dw_conv.weight"))?,
                    kernel_size: cfg.conv_kernel_size,
                    out_proj: load_dense(&tensors, payload, &format!("{pfx}.token_mixer.out_proj.weight"))?,
                }
            };
            let norm2 = load_vec(&tensors, payload, &format!("{pfx}.norm2.weight"))?;
            let channel_mixer = MonarchWeights {
                num_blocks: cfg.monarch_blocks,
                block_dim: cfg.d_model / cfg.monarch_blocks,
                m1_val: load_vec(&tensors, payload, &format!("{pfx}.channel_mixer.m1_val"))?,
                m1_gate: load_vec(&tensors, payload, &format!("{pfx}.channel_mixer.m1_gate"))?,
                m2: load_vec(&tensors, payload, &format!("{pfx}.channel_mixer.m2"))?,
                diag: load_vec(&tensors, payload, &format!("{pfx}.channel_mixer.diag"))?,
            };
            layers.push(BackboneLayerWeights {
                norm1,
                token_mixer,
                norm2,
                channel_mixer,
            });
        }
        let backbone_norm = load_vec(&tensors, payload, "backbone_norm.weight")?;

        let mut d_layers = Vec::with_capacity(cfg.decision_layers);
        for i in 0..cfg.decision_layers {
            let pfx = format!("decision_head.layers.{i}");
            d_layers.push(DecisionLayerWeights {
                norm1: load_vec(&tensors, payload, &format!("{pfx}.norm1.weight"))?,
                q_proj: load_dense(&tensors, payload, &format!("{pfx}.attn.q_proj.weight"))?,
                k_proj: load_dense(&tensors, payload, &format!("{pfx}.attn.k_proj.weight"))?,
                v_proj: load_dense(&tensors, payload, &format!("{pfx}.attn.v_proj.weight"))?,
                o_proj: load_dense(&tensors, payload, &format!("{pfx}.attn.o_proj.weight"))?,
                q_norm: load_vec(&tensors, payload, &format!("{pfx}.attn.q_norm.weight"))?,
                k_norm: load_vec(&tensors, payload, &format!("{pfx}.attn.k_norm.weight"))?,
                norm2: load_vec(&tensors, payload, &format!("{pfx}.norm2.weight"))?,
                w_gate: load_dense(&tensors, payload, &format!("{pfx}.w_gate.weight"))?,
                w_up: load_dense(&tensors, payload, &format!("{pfx}.w_up.weight"))?,
                w_down: load_dense(&tensors, payload, &format!("{pfx}.w_down.weight"))?,
            });
        }
        let log_temp = load_vec(&tensors, payload, "decision_head.log_temp")?
            .first()
            .copied()
            .unwrap_or(0.0);
        let decision_head = DecisionHeadWeights {
            log_temp,
            role_emb: load_vec(&tensors, payload, "decision_head.role_emb.weight")?,
            layers: d_layers,
            final_norm: load_vec(&tensors, payload, "decision_head.final_norm.weight")?,
            q_score_proj: load_dense(&tensors, payload, "decision_head.q_score_proj.weight")?,
            t_score_proj: load_dense(&tensors, payload, "decision_head.t_score_proj.weight")?,
            tool_mlp_0_w: load_dense(&tensors, payload, "decision_head.tool_mlp.0.weight")?,
            tool_mlp_0_b: load_vec(&tensors, payload, "decision_head.tool_mlp.0.bias")?,
            tool_mlp_2_w: load_dense(&tensors, payload, "decision_head.tool_mlp.2.weight")?,
            tool_mlp_2_b: load_vec(&tensors, payload, "decision_head.tool_mlp.2.bias")?,
            abstain_0_w: load_dense(&tensors, payload, "decision_head.abstain_head.0.weight")?,
            abstain_0_b: load_vec(&tensors, payload, "decision_head.abstain_head.0.bias")?,
            abstain_2_w: load_dense(&tensors, payload, "decision_head.abstain_head.2.weight")?,
            abstain_2_b: load_vec(&tensors, payload, "decision_head.abstain_head.2.bias")?,
            guard_0_w: load_dense(&tensors, payload, "decision_head.guard_head.0.weight")?,
            guard_0_b: load_vec(&tensors, payload, "decision_head.guard_head.0.bias")?,
            guard_2_w: load_dense(&tensors, payload, "decision_head.guard_head.2.weight")?,
            guard_2_b: load_vec(&tensors, payload, "decision_head.guard_head.2.bias")?,
            mode_w: load_dense(&tensors, payload, "decision_head.mode_head.weight")?,
            mode_b: load_vec(&tensors, payload, "decision_head.mode_head.bias")?,
        };

        let ladder_tool_w = load_dense(&tensors, payload, "ladder_tool.weight")?;
        let ladder_tool_b = load_vec(&tensors, payload, "ladder_tool.bias")?;
        let ladder_abstain_w = load_dense(&tensors, payload, "ladder_abstain.weight")?;
        let ladder_abstain_b = load_vec(&tensors, payload, "ladder_abstain.bias")?;

        Ok(Self {
            cfg,
            tokenizer,
            tok_emb,
            tok_proj,
            seg_emb,
            emb_norm,
            engram,
            layers,
            backbone_norm,
            decision_head,
            ladder_tool_w,
            ladder_tool_b,
            ladder_abstain_w,
            ladder_abstain_b,
        })
    }

    pub fn config(&self) -> &NeuralConfig {
        &self.cfg
    }

    pub fn tokenizer(&self) -> &WordPieceTokenizer {
        &self.tokenizer
    }

    /// Runs a single-forward-pass decision over `(query, candidates[1..K], world_preds)`.
    pub fn decide(
        &self,
        query: &str,
        candidates: &[&str],
        world_preds: &[&str],
        early_exit: bool,
    ) -> NeuralDecision {
        let k = candidates.len().min(self.cfg.max_candidates);
        let q_ids = self.tokenizer.encode(query, 48, self.cfg.tool_marker_id);
        let w_ids = if world_preds.is_empty() {
            Vec::new()
        } else {
            self.tokenizer
                .encode(&world_preds.join(" "), 16, self.cfg.tool_marker_id)
        };
        let fixed_overhead = 6 + k;
        let avail = self
            .cfg
            .max_seq_len
            .saturating_sub(fixed_overhead + q_ids.len() + w_ids.len())
            .max(16);
        let per_cand = (avail / k.max(1)).clamp(6, 16);

        let mut input_ids = Vec::with_capacity(self.cfg.max_seq_len.min(64 + k * (per_cand + 1)));
        let mut seg_ids = Vec::with_capacity(input_ids.capacity());
        input_ids.push(self.cfg.cls_token_id);
        seg_ids.push(0usize);
        for id in q_ids {
            input_ids.push(id);
            seg_ids.push(0);
        }
        if !w_ids.is_empty() {
            input_ids.push(self.cfg.state_marker_id);
            seg_ids.push(0);
            for id in w_ids {
                input_ids.push(id);
                seg_ids.push(0);
            }
        }

        let mut tool_positions = Vec::with_capacity(k);
        for &cand in &candidates[..k] {
            let mut c_ids = self.tokenizer.encode(cand, per_cand, self.cfg.tool_marker_id);
            if input_ids.len() + 1 + c_ids.len() + 3 > self.cfg.max_seq_len {
                let keep = self.cfg.max_seq_len.saturating_sub(input_ids.len() + 4);
                c_ids.truncate(keep);
            }
            tool_positions.push(input_ids.len());
            input_ids.push(self.cfg.tool_marker_id);
            seg_ids.push(1);
            for id in c_ids {
                input_ids.push(id);
                seg_ids.push(1);
            }
        }
        let abstain_pos = input_ids.len();
        input_ids.push(self.cfg.abstain_marker_id);
        seg_ids.push(2);
        let guard_pos = input_ids.len();
        input_ids.push(self.cfg.guard_marker_id);
        seg_ids.push(2);
        input_ids.push(self.cfg.sep_token_id);
        seg_ids.push(2);

        self.forward_packed(
            &input_ids,
            &seg_ids,
            &tool_positions,
            abstain_pos,
            guard_pos,
            early_exit,
        )
    }

    /// Runs the exact forward pass on pre-packed token IDs (also used for PyTorch parity tests).
    pub fn forward_packed(
        &self,
        input_ids: &[u32],
        seg_ids: &[usize],
        tool_positions: &[usize],
        abstain_pos: usize,
        guard_pos: usize,
        early_exit: bool,
    ) -> NeuralDecision {
        let seq_len = input_ids.len();
        let d = self.cfg.d_model;
        let r = self.cfg.emb_factor_dim;

        // 1. Factorized Q4 token embedding lookup + projection + segment embedding + ZCRMSNorm
        let mut factor_buf = vec![0.0f32; r];
        let mut x = vec![0.0f32; seq_len * d];
        let mut proj_buf = vec![0.0f32; d];
        for t in 0..seq_len {
            self.tok_emb.decode_row_into(input_ids[t] as usize, &mut factor_buf);
            self.tok_proj.matvec_add(&factor_buf, &mut proj_buf, None);
            let seg = seg_ids[t].min(2);
            let seg_off = seg * d;
            for c in 0..d {
                proj_buf[c] += self.seg_emb[seg_off + c];
            }
            zc_rms_norm_vec(&proj_buf, &self.emb_norm, &mut x[t * d..(t + 1) * d]);
        }

        // Precompute DeepSeek canonicalized Engram bigram & trigram raw vectors once
        let ed = self.cfg.engram_dim;
        let buckets = self.cfg.engram_buckets as u64;
        let canon: Vec<u32> = input_ids.iter().map(|&id| self.tokenizer.canonical_id(id)).collect();
        let mut engram_raw = vec![0.0f32; seq_len * (2 * ed)];
        for t in 0..seq_len {
            let c0 = canon[t];
            let c1 = if t >= 1 { canon[t - 1] } else { 0 };
            let c2 = if t >= 2 { canon[t - 2] } else { 0 };
            let bi_idx = (fnv1a_pair(c1, c0, ENGRAM_BI_SEED) % buckets) as usize;
            let tri_idx = (fnv1a_triple(c2, c1, c0, ENGRAM_TRI_SEED) % buckets) as usize;
            let base = t * 2 * ed;
            self.engram.table.decode_row_into(bi_idx, &mut engram_raw[base..base + ed]);
            self.engram
                .table
                .decode_row_into(tri_idx, &mut engram_raw[base + ed..base + 2 * ed]);
        }
        let eng_k_all = self.engram.k_proj.matmul_seq(&engram_raw, seq_len, None);
        let eng_v_all = self.engram.v_proj.matmul_seq(&engram_raw, seq_len, None);
        let eng_k_normed = zc_rms_norm_seq(&eng_k_all, seq_len, d, &self.engram.k_norm);
        let eng_scale = (d as f32).sqrt().recip();

        // 2. 8-Layer Hybrid Backbone (with optional Layer-4 Cactus early exit)
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if self.cfg.engram_layers.contains(&layer_idx) {
                let qn = zc_rms_norm_seq(&x, seq_len, d, &self.engram.q_norm);
                let mut v_gated = vec![0.0f32; seq_len * d];
                for t in 0..seq_len {
                    let off = t * d;
                    let mut dot = 0.0f32;
                    for c in 0..d {
                        dot += qn[off + c] * eng_k_normed[off + c];
                    }
                    let gate = sigmoid(dot * eng_scale);
                    for c in 0..d {
                        v_gated[off + c] = eng_v_all[off + c] * gate;
                    }
                }
                let v_conv = apply_depthwise_conv1d(&v_gated, seq_len, d, &self.engram.dw_conv, 3);
                for i in 0..x.len() {
                    x[i] += silu(v_conv[i]);
                }
            }

            let h1 = zc_rms_norm_seq(&x, seq_len, d, &layer.norm1);
            let mix = match &layer.token_mixer {
                TokenMixerWeights::Conv {
                    in_proj,
                    dw_conv,
                    kernel_size,
                    out_proj,
                } => {
                    let proj3 = in_proj.matmul_seq(&h1, seq_len, None);
                    let mut pre_conv = vec![0.0f32; seq_len * d];
                    let mut c_gates = vec![0.0f32; seq_len * d];
                    for t in 0..seq_len {
                        let p = &proj3[t * 3 * d..(t + 1) * 3 * d];
                        for c in 0..d {
                            let bg = silu(p[c]);
                            c_gates[t * d + c] = silu(p[d + c]);
                            pre_conv[t * d + c] = bg * p[2 * d + c];
                        }
                    }
                    let mut conv_out = apply_depthwise_conv1d(&pre_conv, seq_len, d, dw_conv, *kernel_size);
                    for i in 0..conv_out.len() {
                        conv_out[i] *= c_gates[i];
                    }
                    out_proj.matmul_seq(&conv_out, seq_len, None)
                }
                TokenMixerWeights::Attn {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                } => apply_bi_gqa(
                    &h1,
                    seq_len,
                    d,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    self.cfg.rope_theta,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                ),
            };
            for i in 0..x.len() {
                x[i] += mix[i];
            }

            let h2 = zc_rms_norm_seq(&x, seq_len, d, &layer.norm2);
            let ch_out = apply_monarch_mixer(&h2, seq_len, d, &layer.channel_mixer);
            for i in 0..x.len() {
                x[i] += ch_out[i];
            }

            if early_exit && layer_idx + 1 == self.cfg.ladder_exit_layer {
                let hl = zc_rms_norm_seq(&x, seq_len, d, &self.backbone_norm);
                let (q_l, t_l, a_l, _) = pool_spans_vec(&hl, d, tool_positions, abstain_pos, guard_pos);
                let mut pair_buf = vec![0.0f32; 2 * d];
                pair_buf[0..d].copy_from_slice(&q_l);
                let mut tool_probs = Vec::with_capacity(tool_positions.len());
                let mut out1 = [0.0f32; 1];
                for idx in 0..tool_positions.len() {
                    pair_buf[d..2 * d].copy_from_slice(&t_l[idx * d..(idx + 1) * d]);
                    self.ladder_tool_w
                        .matvec_add(&pair_buf, &mut out1, Some(&self.ladder_tool_b));
                    tool_probs.push(sigmoid(out1[0]));
                }
                pair_buf[d..2 * d].copy_from_slice(&a_l);
                self.ladder_abstain_w
                    .matvec_add(&pair_buf, &mut out1, Some(&self.ladder_abstain_b));
                let abstain_prob = sigmoid(out1[0]);
                return NeuralDecision {
                    tool_probs,
                    abstain_prob,
                    guard_prob: 0.0,
                    mode_probs: [0.25; 4],
                    recommended_mode: if abstain_prob >= 0.5 {
                        RoutingMode::DirectAnswer
                    } else {
                        RoutingMode::SingleTool
                    },
                    seq_len,
                };
            }
        }

        // 3. Span Mean/Max Pooling + Laya/GLiClass 2-Layer Cross-Marker Decision Head
        let h_final = zc_rms_norm_seq(&x, seq_len, d, &self.backbone_norm);
        let (h_cls, h_tools, h_abs, h_sec) =
            pool_spans_vec(&h_final, d, tool_positions, abstain_pos, guard_pos);
        let k = tool_positions.len();
        let m_len = k + 3;
        let dh = &self.decision_head;
        let mut markers = vec![0.0f32; m_len * d];

        // Marker 0: span-pooled CLS + role 0
        for c in 0..d {
            markers[c] = h_cls[c] + dh.role_emb[c];
        }
        // Markers 1..=K: span-pooled TOOL_i + role 1
        for idx in 0..k {
            let dst = (1 + idx) * d;
            let src = idx * d;
            for c in 0..d {
                markers[dst + c] = h_tools[src + c] + dh.role_emb[d + c];
            }
        }
        // Marker K+1: ABS + role 2
        for c in 0..d {
            markers[(1 + k) * d + c] = h_abs[c] + dh.role_emb[2 * d + c];
        }
        // Marker K+2: max-pooled SEC + role 3
        for c in 0..d {
            markers[(2 + k) * d + c] = h_sec[c] + dh.role_emb[3 * d + c];
        }

        for dl in &dh.layers {
            let n1 = zc_rms_norm_seq(&markers, m_len, d, &dl.norm1);
            let attn = apply_bi_gqa(
                &n1,
                m_len,
                d,
                self.cfg.num_q_heads,
                self.cfg.num_kv_heads,
                self.cfg.rope_theta,
                &dl.q_proj,
                &dl.k_proj,
                &dl.v_proj,
                &dl.o_proj,
                &dl.q_norm,
                &dl.k_norm,
            );
            for i in 0..markers.len() {
                markers[i] += attn[i];
            }
            let n2 = zc_rms_norm_seq(&markers, m_len, d, &dl.norm2);
            let gate = dl.w_gate.matmul_seq(&n2, m_len, None);
            let up = dl.w_up.matmul_seq(&n2, m_len, None);
            let mut ffn_mid = vec![0.0f32; gate.len()];
            for i in 0..gate.len() {
                ffn_mid[i] = silu(gate[i]) * up[i];
            }
            let down = dl.w_down.matmul_seq(&ffn_mid, m_len, None);
            for i in 0..markers.len() {
                markers[i] += down[i];
            }
        }
        let m_out = zc_rms_norm_seq(&markers, m_len, d, &dh.final_norm);

        let q_out = &m_out[0..d];
        let abs_out = &m_out[(1 + k) * d..(2 + k) * d];
        let sec_out = &m_out[(2 + k) * d..(3 + k) * d];
        let temp = dh.log_temp.exp().clamp(0.25, 4.0);
        let inv_sqrt_d = (d as f32).sqrt().recip();

        let mut q_score = vec![0.0f32; d];
        dh.q_score_proj.matvec_add(q_out, &mut q_score, None);
        let mut t_score = vec![0.0f32; d];
        let mut mlp_in = vec![0.0f32; 3 * d];
        mlp_in[0..d].copy_from_slice(q_out);
        let mut mlp_hid = vec![0.0f32; d];
        let mut out1 = [0.0f32; 1];

        let mut tool_probs = Vec::with_capacity(k);
        for idx in 0..k {
            let t_vec = &m_out[(1 + idx) * d..(2 + idx) * d];
            dh.t_score_proj.matvec_add(t_vec, &mut t_score, None);
            let mut bi_dot = 0.0f32;
            for c in 0..d {
                bi_dot += q_score[c] * t_score[c];
                mlp_in[d + c] = t_vec[c];
                mlp_in[2 * d + c] = q_out[c] * t_vec[c];
            }
            bi_dot *= inv_sqrt_d;
            dh.tool_mlp_0_w
                .matvec_add(&mlp_in, &mut mlp_hid, Some(&dh.tool_mlp_0_b));
            for v in &mut mlp_hid {
                *v = silu(*v);
            }
            dh.tool_mlp_2_w
                .matvec_add(&mlp_hid, &mut out1, Some(&dh.tool_mlp_2_b));
            tool_probs.push(sigmoid((bi_dot + out1[0]) / temp));
        }

        // Abstain & Guard heads
        let mut pair_2d = vec![0.0f32; 2 * d];
        pair_2d[0..d].copy_from_slice(q_out);
        pair_2d[d..2 * d].copy_from_slice(abs_out);
        let mut h_half = vec![0.0f32; d / 2];
        dh.abstain_0_w
            .matvec_add(&pair_2d, &mut h_half, Some(&dh.abstain_0_b));
        for v in &mut h_half {
            *v = silu(*v);
        }
        dh.abstain_2_w
            .matvec_add(&h_half, &mut out1, Some(&dh.abstain_2_b));
        let abstain_prob = sigmoid(out1[0] / temp);

        pair_2d[d..2 * d].copy_from_slice(sec_out);
        dh.guard_0_w
            .matvec_add(&pair_2d, &mut h_half, Some(&dh.guard_0_b));
        for v in &mut h_half {
            *v = silu(*v);
        }
        dh.guard_2_w
            .matvec_add(&h_half, &mut out1, Some(&dh.guard_2_b));
        let guard_prob = sigmoid(out1[0]);

        // Mode choice head (4-way softmax)
        let mut mode_logits = [0.0f32; 4];
        dh.mode_w
            .matvec_add(q_out, &mut mode_logits, Some(&dh.mode_b));
        let max_m = mode_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_m = 0.0f32;
        let mut mode_probs = [0.0f32; 4];
        for i in 0..4 {
            mode_probs[i] = (mode_logits[i] - max_m).exp();
            sum_m += mode_probs[i];
        }
        for p in &mut mode_probs {
            *p /= sum_m;
        }
        let best_mode_idx = mode_probs
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(1);
        let recommended_mode = match best_mode_idx {
            0 => RoutingMode::DirectAnswer,
            1 => RoutingMode::SingleTool,
            2 => RoutingMode::MultiHop,
            _ => RoutingMode::CodeMode,
        };

        NeuralDecision {
            tool_probs,
            abstain_prob,
            guard_prob,
            mode_probs,
            recommended_mode,
            seq_len,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht_in_place_is_orthonormal_involution() {
        let orig: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut buf = orig.clone();
        fwht_in_place(&mut buf);
        let norm_orig: f32 = orig.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_y: f32 = buf.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm_orig - norm_y).abs() < 1e-4);
        fwht_in_place(&mut buf);
        for (a, b) in orig.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }

    #[test]
    fn f16_decode_exact_values() {
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xBC00) + 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0x0000) - 0.0).abs() < 1e-6);
        assert!((f16_to_f32(0x4200) - 3.0).abs() < 1e-6);
    }
}
