//! Pure-Rust, Zero-Dependency INT4/FP16 Inference Engine for `Lattice-Decide-10M v4` (`TLD2`).
//!
//! Dual-Stream Cross-Attention + ColBERT MaxSim + Permutation-Equivariant Laya Decision Head:
//!   - 100% permutation-equivariant across all K candidate tools (zero RoPE candidate bias)
//!   - 28x fewer attention pairs than packed sequence (`Lc x Lq` cross-attention)
//!   - Candidates run in parallel across CPU cores (`std::thread::scope` on native, single-threaded on `wasm32`)
//!   - Built-in 128-dim Potion-SVD dense embedder (`embed_text`) using the exact same `tok_emb`
//!     table inside the `~4.4 MB` `.tld` binary — zero extra model files needed!

use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::error::{LatticeError, Result};
use crate::json_parse::parse_json;
use crate::neural_router::{
    apply_depthwise_conv1d, apply_monarch_mixer, fnv1a_pair, fnv1a_triple, json_usize, load_dense,
    load_quant_table, load_vec, sigmoid, silu, zc_rms_norm_seq, zc_rms_norm_vec, DenseMatrix,
    MonarchWeights, NeuralDecision, QuantTable, RoutingMode, TensorMeta, WordPieceTokenizer,
    ENGRAM_BI_SEED, ENGRAM_TRI_SEED,
};
use crate::types::JsonValue;

#[derive(Debug, Clone)]
pub struct DualStreamConfig {
    pub vocab_size: usize,
    pub emb_factor_dim: usize,
    pub d_model: usize,
    pub engram_buckets: usize,
    pub engram_dim: usize,
    pub q_layers: usize,
    pub c_layers: usize,
    pub dh_layers: usize,
    pub conv_kernel_size: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub monarch_blocks: usize,
    pub max_candidates: usize,
    pub max_q_tokens: usize,
    pub max_c_tokens: usize,
    pub tool_marker_id: u32,
}

struct BiLivConvWeights {
    in_proj: DenseMatrix,
    dw_conv: Vec<f32>,
    kernel_size: usize,
    out_proj: DenseMatrix,
}

struct CrossAttnWeights {
    q_proj: DenseMatrix,
    k_proj: DenseMatrix,
    v_proj: DenseMatrix,
    o_proj: DenseMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

struct QueryLayerWeights {
    norm1: Vec<f32>,
    conv: BiLivConvWeights,
    norm2: Vec<f32>,
    ch: MonarchWeights,
}

struct CandLayerWeights {
    norm_conv: Vec<f32>,
    conv: BiLivConvWeights,
    norm_x: Vec<f32>,
    norm_q: Vec<f32>,
    xattn: CrossAttnWeights,
    norm_ch: Vec<f32>,
    ch: MonarchWeights,
}

struct SymDecisionLayerWeights {
    norm1: Vec<f32>,
    attn: CrossAttnWeights,
    norm2: Vec<f32>,
    w_gate: DenseMatrix,
    w_up: DenseMatrix,
    w_down: DenseMatrix,
}

/// Pure-Rust zero-dependency `Lattice-Decide-10M v4` (`TLD2`) router + Potion-128 embedder.
pub struct DualStreamRouter {
    cfg: DualStreamConfig,
    tokenizer: WordPieceTokenizer,
    tok_emb: QuantTable,
    tok_proj: DenseMatrix,
    emb_norm: Vec<f32>,
    engram_table: QuantTable,
    engram_proj: DenseMatrix,
    engram_gate_w: DenseMatrix,
    engram_gate_b: Vec<f32>,
    q_layers: Vec<QueryLayerWeights>,
    c_layers: Vec<CandLayerWeights>,
    q_final_norm: Vec<f32>,
    c_final_norm: Vec<f32>,
    q_pool_w: DenseMatrix,
    c_pool_w: DenseMatrix,
    sim_mlp_0_w: DenseMatrix,
    sim_mlp_0_b: Vec<f32>,
    sim_mlp_2_w: DenseMatrix,
    sim_mlp_2_b: Vec<f32>,
    sim_skip_w: DenseMatrix,
    sim_skip_b: Vec<f32>,
    role_emb: Vec<f32>,
    abs_token: Vec<f32>,
    sec_token: Vec<f32>,
    dh_layers: Vec<SymDecisionLayerWeights>,
    dh_norm: Vec<f32>,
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
    log_temp: f32,
}

fn apply_biliv_conv(x: &[f32], seq_len: usize, d: usize, w: &BiLivConvWeights) -> Vec<f32> {
    let proj3 = w.in_proj.matmul_seq(x, seq_len, None);
    let mut pre_conv = vec![0.0f32; seq_len * d];
    let mut c_gates = vec![0.0f32; seq_len * d];
    for t in 0..seq_len {
        let p = &proj3[t * 3 * d..(t + 1) * 3 * d];
        for c in 0..d {
            c_gates[t * d + c] = silu(p[d + c]);
            pre_conv[t * d + c] = silu(p[c]) * p[2 * d + c];
        }
    }
    let mut conv_out = apply_depthwise_conv1d(&pre_conv, seq_len, d, &w.dw_conv, w.kernel_size);
    for i in 0..conv_out.len() {
        conv_out[i] *= c_gates[i];
    }
    w.out_proj.matmul_seq(&conv_out, seq_len, None)
}

/// No-RoPE GQA cross-attention (with pre-projected K, V for zero redundant query projection!).
#[allow(clippy::too_many_arguments)]
fn apply_cross_attn_with_kv(
    c: &[f32],
    lc: usize,
    k_normed: &[f32],
    v_mat: &[f32],
    lq: usize,
    d: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    w: &CrossAttnWeights,
) -> Vec<f32> {
    let head_dim = d / num_q_heads;
    let kv_dim = num_kv_heads * head_dim;
    let groups = num_q_heads / num_kv_heads;
    let scale = (head_dim as f32).sqrt().recip();

    let mut q = w.q_proj.matmul_seq(c, lc, None);
    let mut tmp = vec![0.0f32; head_dim];
    for t in 0..lc {
        for h in 0..num_q_heads {
            let off = t * d + h * head_dim;
            zc_rms_norm_vec(&q[off..off + head_dim], &w.q_norm, &mut tmp);
            q[off..off + head_dim].copy_from_slice(&tmp);
        }
    }

    let mut ctx = vec![0.0f32; lc * d];
    let mut scores = vec![0.0f32; lq];
    for t in 0..lc {
        for h in 0..num_q_heads {
            let kvh = h / groups;
            let qv = &q[t * d + h * head_dim..t * d + (h + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..lq {
                let kv = &k_normed[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                let mut dot = 0.0f32;
                for i in 0..head_dim {
                    dot += qv[i] * kv[i];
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
            let dst = &mut ctx[t * d + h * head_dim..t * d + (h + 1) * head_dim];
            for s in 0..lq {
                let aw = scores[s] * inv_sum;
                let vv = &v_mat[s * kv_dim + kvh * head_dim..s * kv_dim + (kvh + 1) * head_dim];
                for i in 0..head_dim {
                    dst[i] += aw * vv[i];
                }
            }
        }
    }
    w.o_proj.matmul_seq(&ctx, lc, None)
}

fn project_kv_normed(
    x: &[f32],
    seq_len: usize,
    d: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    w: &CrossAttnWeights,
) -> (Vec<f32>, Vec<f32>) {
    let head_dim = d / num_q_heads;
    let kv_dim = num_kv_heads * head_dim;
    let mut k = w.k_proj.matmul_seq(x, seq_len, None);
    let v = w.v_proj.matmul_seq(x, seq_len, None);
    let mut tmp = vec![0.0f32; head_dim];
    for t in 0..seq_len {
        for h in 0..num_kv_heads {
            let off = t * kv_dim + h * head_dim;
            zc_rms_norm_vec(&k[off..off + head_dim], &w.k_norm, &mut tmp);
            k[off..off + head_dim].copy_from_slice(&tmp);
        }
    }
    (k, v)
}

#[inline]
fn l2_normalize_rows(src: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let s = &src[r * dim..(r + 1) * dim];
        let mut sq = 0.0f32;
        for &v in s {
            sq += v * v;
        }
        let inv = sq.sqrt().max(1e-6).recip();
        let d = &mut out[r * dim..(r + 1) * dim];
        for i in 0..dim {
            d[i] = s[i] * inv;
        }
    }
    out
}

#[inline]
fn mean_norm_vec(normed_rows: &[f32], rows: usize, dim: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; dim];
    for r in 0..rows {
        let s = &normed_rows[r * dim..(r + 1) * dim];
        for i in 0..dim {
            m[i] += s[i];
        }
    }
    let mut sq = 0.0f32;
    for &v in &m {
        sq += v * v;
    }
    let inv = sq.sqrt().max(1e-6).recip();
    for v in &mut m {
        *v *= inv;
    }
    m
}

/// Computes exact ColBERT MaxSim statistics `(q2c, c2q, top1, top2, min_q, cos_mean)`
/// matching PyTorch `LatticeDecideV4._colbert_stats`.
fn colbert_stats_one(
    q_norm: &[f32],
    q_mean: &[f32],
    lq: usize,
    c_norm: &[f32],
    lc: usize,
    dim: usize,
) -> (f32, f32, f32, f32, f32, f32) {
    let mut q2c_max = vec![f32::NEG_INFINITY; lq];
    let mut c2q_max = vec![f32::NEG_INFINITY; lc];

    for a in 0..lq {
        let qv = &q_norm[a * dim..(a + 1) * dim];
        for b in 0..lc {
            let cv = &c_norm[b * dim..(b + 1) * dim];
            let mut dot = 0.0f32;
            for i in 0..dim {
                dot += qv[i] * cv[i];
            }
            if dot > q2c_max[a] {
                q2c_max[a] = dot;
            }
            if dot > c2q_max[b] {
                c2q_max[b] = dot;
            }
        }
    }

    let q2c_mean = q2c_max.iter().sum::<f32>() / (lq.max(1) as f32);
    let c2q_mean = c2q_max.iter().sum::<f32>() / (lc.max(1) as f32);

    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    let mut min_q = f32::INFINITY;
    for &v in &q2c_max {
        if v > top1 {
            top2 = top1;
            top1 = v;
        } else if v > top2 {
            top2 = v;
        }
        if v < min_q {
            min_q = v;
        }
    }
    if lq < 2 {
        top2 = top1;
    }
    top1 = top1.clamp(-1.0, 1.0);
    top2 = top2.clamp(-1.0, 1.0);
    min_q = min_q.clamp(-1.0, 1.0);

    let c_mean = mean_norm_vec(c_norm, lc, dim);
    let mut cos_mean = 0.0f32;
    for i in 0..dim {
        cos_mean += q_mean[i] * c_mean[i];
    }
    (q2c_mean, c2q_mean, top1, top2, min_q, cos_mean)
}

fn zscore_slice(vals: &[f32]) -> Vec<f32> {
    if vals.is_empty() {
        return Vec::new();
    }
    let n = vals.len() as f32;
    let mu = vals.iter().sum::<f32>() / n;
    let var = vals.iter().map(|v| (v - mu) * (v - mu)).sum::<f32>() / n;
    let denom = var.sqrt() + 0.05;
    vals.iter()
        .map(|v| ((v - mu) / denom).clamp(-4.0, 4.0))
        .collect()
}

fn load_monarch(
    tensors: &HashMap<String, TensorMeta>,
    payload: &[u8],
    prefix: &str,
    num_blocks: usize,
    block_dim: usize,
) -> Result<MonarchWeights> {
    Ok(MonarchWeights {
        num_blocks,
        block_dim,
        m1_val: load_vec(tensors, payload, &format!("{prefix}.m1_val"))?,
        m1_gate: load_vec(tensors, payload, &format!("{prefix}.m1_gate"))?,
        m2: load_vec(tensors, payload, &format!("{prefix}.m2"))?,
        diag: load_vec(tensors, payload, &format!("{prefix}.diag"))?,
    })
}

fn load_conv(
    tensors: &HashMap<String, TensorMeta>,
    payload: &[u8],
    prefix: &str,
    kernel_size: usize,
) -> Result<BiLivConvWeights> {
    Ok(BiLivConvWeights {
        in_proj: load_dense(tensors, payload, &format!("{prefix}.in_proj.weight"))?,
        dw_conv: load_vec(tensors, payload, &format!("{prefix}.dw_conv.weight"))?,
        kernel_size,
        out_proj: load_dense(tensors, payload, &format!("{prefix}.out_proj.weight"))?,
    })
}

fn load_xattn(
    tensors: &HashMap<String, TensorMeta>,
    payload: &[u8],
    prefix: &str,
) -> Result<CrossAttnWeights> {
    Ok(CrossAttnWeights {
        q_proj: load_dense(tensors, payload, &format!("{prefix}.q_proj.weight"))?,
        k_proj: load_dense(tensors, payload, &format!("{prefix}.k_proj.weight"))?,
        v_proj: load_dense(tensors, payload, &format!("{prefix}.v_proj.weight"))?,
        o_proj: load_dense(tensors, payload, &format!("{prefix}.o_proj.weight"))?,
        q_norm: load_vec(tensors, payload, &format!("{prefix}.q_norm.weight"))?,
        k_norm: load_vec(tensors, payload, &format!("{prefix}.k_norm.weight"))?,
    })
}

impl DualStreamRouter {
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_tld_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| LatticeError::InvalidConfig {
            message: format!("read TLD2 {}: {e}", path.display()),
        })?;
        Self::from_tld_bytes(&bytes)
    }

    pub fn from_tld_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 8 || &bytes[0..4] != b"TLD2" {
            return Err(LatticeError::InvalidConfig {
                message: "invalid TLD2 binary magic".into(),
            });
        }
        let header_len = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
        if bytes.len() < 8 + header_len {
            return Err(LatticeError::InvalidConfig {
                message: "truncated TLD2 header".into(),
            });
        }
        let header_str = std::str::from_utf8(&bytes[8..8 + header_len]).map_err(|e| {
            LatticeError::InvalidConfig {
                message: format!("invalid UTF-8 TLD2 header: {e}"),
            }
        })?;
        let header_json = parse_json(header_str)?;
        let header_obj = header_json.as_object().ok_or_else(|| LatticeError::InvalidConfig {
            message: "TLD2 header must be a JSON object".into(),
        })?;
        let cfg_obj = header_obj
            .get("config")
            .and_then(JsonValue::as_object)
            .ok_or_else(|| LatticeError::InvalidConfig {
                message: "TLD2 header missing config".into(),
            })?;

        let cfg = DualStreamConfig {
            vocab_size: json_usize(cfg_obj, "vocab_size", 29532),
            emb_factor_dim: json_usize(cfg_obj, "emb_factor_dim", 128),
            d_model: json_usize(cfg_obj, "d_model", 256),
            engram_buckets: json_usize(cfg_obj, "engram_buckets", 16384),
            engram_dim: json_usize(cfg_obj, "engram_dim", 64),
            q_layers: json_usize(cfg_obj, "q_layers", 2),
            c_layers: json_usize(cfg_obj, "c_layers", 3),
            dh_layers: json_usize(cfg_obj, "dh_layers", 2),
            conv_kernel_size: json_usize(cfg_obj, "conv_kernel_size", 5),
            num_q_heads: json_usize(cfg_obj, "num_q_heads", 8),
            num_kv_heads: json_usize(cfg_obj, "num_kv_heads", 2),
            monarch_blocks: json_usize(cfg_obj, "monarch_blocks", 16),
            max_candidates: json_usize(cfg_obj, "max_candidates", 16),
            max_q_tokens: json_usize(cfg_obj, "max_q_tokens", 36),
            max_c_tokens: json_usize(cfg_obj, "max_c_tokens", 18),
            tool_marker_id: json_usize(cfg_obj, "tool_marker_id", 29528) as u32,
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

        let vocab_offset = json_usize(header_obj, "vocab_offset", 0);
        let vocab_nbytes = json_usize(header_obj, "vocab_nbytes", 0);
        if vocab_nbytes == 0 {
            return Err(LatticeError::InvalidConfig {
                message: "TLD2 binary missing embedded WordPiece vocab".into(),
            });
        }
        let vs = std::str::from_utf8(&payload[vocab_offset..vocab_offset + vocab_nbytes]).map_err(
            |e| LatticeError::InvalidConfig {
                message: format!("invalid UTF-8 TLD2 vocab: {e}"),
            },
        )?;
        let vocab_tokens: Vec<String> = vs.split('\n').map(str::to_string).collect();
        let tokenizer = WordPieceTokenizer::from_tokens(&vocab_tokens, cfg.vocab_size);

        let block_dim = cfg.d_model / cfg.monarch_blocks;
        let mut q_layers = Vec::with_capacity(cfg.q_layers);
        for i in 0..cfg.q_layers {
            let p = format!("q_layers.{i}");
            q_layers.push(QueryLayerWeights {
                norm1: load_vec(&tensors, payload, &format!("{p}.norm1.weight"))?,
                conv: load_conv(&tensors, payload, &format!("{p}.conv"), cfg.conv_kernel_size)?,
                norm2: load_vec(&tensors, payload, &format!("{p}.norm2.weight"))?,
                ch: load_monarch(&tensors, payload, &format!("{p}.ch"), cfg.monarch_blocks, block_dim)?,
            });
        }

        let mut c_layers = Vec::with_capacity(cfg.c_layers);
        for i in 0..cfg.c_layers {
            let p = format!("c_layers.{i}");
            c_layers.push(CandLayerWeights {
                norm_conv: load_vec(&tensors, payload, &format!("{p}.norm_conv.weight"))?,
                conv: load_conv(&tensors, payload, &format!("{p}.conv"), cfg.conv_kernel_size)?,
                norm_x: load_vec(&tensors, payload, &format!("{p}.norm_x.weight"))?,
                norm_q: load_vec(&tensors, payload, &format!("{p}.norm_q.weight"))?,
                xattn: load_xattn(&tensors, payload, &format!("{p}.xattn"))?,
                norm_ch: load_vec(&tensors, payload, &format!("{p}.norm_ch.weight"))?,
                ch: load_monarch(&tensors, payload, &format!("{p}.ch"), cfg.monarch_blocks, block_dim)?,
            });
        }

        let mut dh_layers = Vec::with_capacity(cfg.dh_layers);
        for i in 0..cfg.dh_layers {
            let p = format!("dh_layers.{i}");
            dh_layers.push(SymDecisionLayerWeights {
                norm1: load_vec(&tensors, payload, &format!("{p}.norm1.weight"))?,
                attn: load_xattn(&tensors, payload, &format!("{p}.attn"))?,
                norm2: load_vec(&tensors, payload, &format!("{p}.norm2.weight"))?,
                w_gate: load_dense(&tensors, payload, &format!("{p}.w_gate.weight"))?,
                w_up: load_dense(&tensors, payload, &format!("{p}.w_up.weight"))?,
                w_down: load_dense(&tensors, payload, &format!("{p}.w_down.weight"))?,
            });
        }

        let log_temp = load_vec(&tensors, payload, "log_temp")?.first().copied().unwrap_or(0.0);

        Ok(Self {
            cfg,
            tokenizer,
            tok_emb: load_quant_table(&tensors, payload, "tok_emb.weight")?,
            tok_proj: load_dense(&tensors, payload, "tok_proj.weight")?,
            emb_norm: load_vec(&tensors, payload, "emb_norm.weight")?,
            engram_table: load_quant_table(&tensors, payload, "engram_table.weight")?,
            engram_proj: load_dense(&tensors, payload, "engram_proj.weight")?,
            engram_gate_w: load_dense(&tensors, payload, "engram_gate.weight")?,
            engram_gate_b: load_vec(&tensors, payload, "engram_gate.bias")?,
            q_layers,
            c_layers,
            q_final_norm: load_vec(&tensors, payload, "q_final_norm.weight")?,
            c_final_norm: load_vec(&tensors, payload, "c_final_norm.weight")?,
            q_pool_w: load_dense(&tensors, payload, "q_pool_w.weight")?,
            c_pool_w: load_dense(&tensors, payload, "c_pool_w.weight")?,
            sim_mlp_0_w: load_dense(&tensors, payload, "sim_mlp.0.weight")?,
            sim_mlp_0_b: load_vec(&tensors, payload, "sim_mlp.0.bias")?,
            sim_mlp_2_w: load_dense(&tensors, payload, "sim_mlp.2.weight")?,
            sim_mlp_2_b: load_vec(&tensors, payload, "sim_mlp.2.bias")?,
            sim_skip_w: load_dense(&tensors, payload, "sim_skip.weight")?,
            sim_skip_b: load_vec(&tensors, payload, "sim_skip.bias")?,
            role_emb: load_vec(&tensors, payload, "role_emb.weight")?,
            abs_token: load_vec(&tensors, payload, "abs_token")?,
            sec_token: load_vec(&tensors, payload, "sec_token")?,
            dh_layers,
            dh_norm: load_vec(&tensors, payload, "dh_norm.weight")?,
            q_score_proj: load_dense(&tensors, payload, "q_score_proj.weight")?,
            t_score_proj: load_dense(&tensors, payload, "t_score_proj.weight")?,
            tool_mlp_0_w: load_dense(&tensors, payload, "tool_mlp.0.weight")?,
            tool_mlp_0_b: load_vec(&tensors, payload, "tool_mlp.0.bias")?,
            tool_mlp_2_w: load_dense(&tensors, payload, "tool_mlp.2.weight")?,
            tool_mlp_2_b: load_vec(&tensors, payload, "tool_mlp.2.bias")?,
            abstain_0_w: load_dense(&tensors, payload, "abstain_head.0.weight")?,
            abstain_0_b: load_vec(&tensors, payload, "abstain_head.0.bias")?,
            abstain_2_w: load_dense(&tensors, payload, "abstain_head.2.weight")?,
            abstain_2_b: load_vec(&tensors, payload, "abstain_head.2.bias")?,
            guard_0_w: load_dense(&tensors, payload, "guard_head.0.weight")?,
            guard_0_b: load_vec(&tensors, payload, "guard_head.0.bias")?,
            guard_2_w: load_dense(&tensors, payload, "guard_head.2.weight")?,
            guard_2_b: load_vec(&tensors, payload, "guard_head.2.bias")?,
            mode_w: load_dense(&tensors, payload, "mode_head.weight")?,
            mode_b: load_vec(&tensors, payload, "mode_head.bias")?,
            log_temp,
        })
    }

    pub fn config(&self) -> &DualStreamConfig {
        &self.cfg
    }

    /// Zero-extra-model 128-dim L2-normalized Potion-SVD dense embedder (~0.05 ms/text)
    /// using the exact `tok_emb` Q4 table already loaded inside `TLD2`!
    pub fn embed_text(&self, text: &str, max_tokens: usize) -> Vec<f32> {
        let mut ids = self.tokenizer.encode(text, max_tokens, self.cfg.tool_marker_id);
        if ids.is_empty() {
            ids.push(100);
        }
        let r = self.cfg.emb_factor_dim;
        let mut raw = vec![0.0f32; ids.len() * r];
        for (i, &id) in ids.iter().enumerate() {
            self.tok_emb.decode_row_into(id as usize, &mut raw[i * r..(i + 1) * r]);
        }
        // Average raw SIF-weighted Potion-128 token vectors BEFORE L2-normalization
        // (matching model2vec / Potion-8M pooling so content words outweigh stopwords/punct).
        mean_norm_vec(&raw, ids.len(), r)
    }

    /// Runs the full `Lattice-Decide-10M v4` Dual-Stream Cross-Attention + ColBERT MaxSim
    /// + 2-layer Laya Decision Head forward pass in pure zero-dependency Rust.
    pub fn decide(&self, query: &str, candidates: &[&str]) -> NeuralDecision {
        let k = candidates.len().min(self.cfg.max_candidates);
        let mut q_ids = self.tokenizer.encode(query, self.cfg.max_q_tokens, self.cfg.tool_marker_id);
        if q_ids.is_empty() {
            q_ids.push(100);
        }
        let mut cand_ids: Vec<Vec<u32>> = Vec::with_capacity(k);
        for &ct in &candidates[..k] {
            let mut ci = self.tokenizer.encode(ct, self.cfg.max_c_tokens, self.cfg.tool_marker_id);
            if ci.is_empty() {
                ci.push(100);
            }
            cand_ids.push(ci);
        }
        self.forward_tokens(&q_ids, &cand_ids)
    }

    pub fn forward_tokens(&self, q_ids: &[u32], cand_ids: &[Vec<u32>]) -> NeuralDecision {
        let k = cand_ids.len().min(self.cfg.max_candidates);
        let lq = q_ids.len().max(1);
        let r = self.cfg.emb_factor_dim;
        let d = self.cfg.d_model;
        let ed = self.cfg.engram_dim;
        let buckets = self.cfg.engram_buckets as u64;

        // 1. Decode query raw Potion-128 embeddings & run 2-layer Query Encoder ONCE!
        let mut q_raw = vec![0.0f32; lq * r];
        for (i, &id) in q_ids.iter().enumerate() {
            self.tok_emb.decode_row_into(id as usize, &mut q_raw[i * r..(i + 1) * r]);
        }
        let q_raw_norm = l2_normalize_rows(&q_raw, lq, r);
        let q_raw_mean = mean_norm_vec(&q_raw_norm, lq, r);

        let q_proj = self.tok_proj.matmul_seq(&q_raw, lq, None);
        let mut qx = zc_rms_norm_seq(&q_proj, lq, d, &self.emb_norm);
        for ql in &self.q_layers {
            let n1 = zc_rms_norm_seq(&qx, lq, d, &ql.norm1);
            let cv = apply_biliv_conv(&n1, lq, d, &ql.conv);
            for i in 0..qx.len() {
                qx[i] += cv[i];
            }
            let n2 = zc_rms_norm_seq(&qx, lq, d, &ql.norm2);
            let ch = apply_monarch_mixer(&n2, lq, d, &ql.ch);
            for i in 0..qx.len() {
                qx[i] += ch[i];
            }
        }
        qx = zc_rms_norm_seq(&qx, lq, d, &self.q_final_norm);
        let qx_norm = l2_normalize_rows(&qx, lq, d);
        let qx_mean = mean_norm_vec(&qx_norm, lq, d);

        // Precompute normed query K/V for all 3 candidate cross-attention layers ONCE!
        let layer_q_kv: Vec<(Vec<f32>, Vec<f32>)> = self
            .c_layers
            .iter()
            .map(|cl| {
                let nq = zc_rms_norm_seq(&qx, lq, d, &cl.norm_q);
                project_kv_normed(
                    &nq,
                    lq,
                    d,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    &cl.xattn,
                )
            })
            .collect();

        // Attention-pool query summary vector h_q [d]
        let qw_raw = self.q_pool_w.matmul_seq(&qx, lq, None);
        let qw_max = qw_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut qw_exp: Vec<f32> = qw_raw.iter().map(|&v| (v - qw_max).exp()).collect();
        let qw_sum: f32 = qw_exp.iter().sum::<f32>().max(1e-9);
        for v in &mut qw_exp {
            *v /= qw_sum;
        }
        let mut h_q = vec![0.0f32; d];
        for t in 0..lq {
            let w = qw_exp[t];
            let row = &qx[t * d..(t + 1) * d];
            for c in 0..d {
                h_q[c] += w * row[c];
            }
        }

        // 2. Process all K candidates independently (trivially parallel across CPU threads!)
        struct CandOut {
            raw_stats: (f32, f32, f32, f32, f32, f32),
            exact_ov: f32,
            ctx_stats: (f32, f32, f32, f32),
            pooled: Vec<f32>,
            tok_max: Vec<f32>,
            lc: usize,
        }

        let eval_cand = |c_ids: &[u32]| -> CandOut {
            let lc = c_ids.len().max(1);
            let mut c_raw = vec![0.0f32; lc * r];
            for (i, &id) in c_ids.iter().enumerate() {
                self.tok_emb.decode_row_into(id as usize, &mut c_raw[i * r..(i + 1) * r]);
            }
            let c_raw_norm = l2_normalize_rows(&c_raw, lc, r);
            let raw_stats = colbert_stats_one(&q_raw_norm, &q_raw_mean, lq, &c_raw_norm, lc, r);

            let mut hits = 0usize;
            for &qid in q_ids {
                if c_ids.contains(&qid) {
                    hits += 1;
                }
            }
            let exact_ov = (hits as f32) / (lq as f32);

            let c_proj = self.tok_proj.matmul_seq(&c_raw, lc, None);
            let mut cx = zc_rms_norm_seq(&c_proj, lc, d, &self.emb_norm);

            // 0-FLOP DeepSeek Engram conditional memory on candidate tokens
            let canon: Vec<u32> = c_ids.iter().map(|&id| self.tokenizer.canonical_id(id)).collect();
            let mut eng_raw = vec![0.0f32; lc * (2 * ed)];
            for t in 0..lc {
                let c0 = canon[t];
                let c1 = if t >= 1 { canon[t - 1] } else { 0 };
                let c2 = if t >= 2 { canon[t - 2] } else { 0 };
                let bi = (fnv1a_pair(c1, c0, ENGRAM_BI_SEED) % buckets) as usize;
                let tri = (fnv1a_triple(c2, c1, c0, ENGRAM_TRI_SEED) % buckets) as usize;
                let base = t * 2 * ed;
                self.engram_table.decode_row_into(bi, &mut eng_raw[base..base + ed]);
                self.engram_table
                    .decode_row_into(tri, &mut eng_raw[base + ed..base + 2 * ed]);
            }
            let ev = self.engram_proj.matmul_seq(&eng_raw, lc, None);
            let mut gate_in = vec![0.0f32; lc * 2 * d];
            for t in 0..lc {
                gate_in[t * 2 * d..t * 2 * d + d].copy_from_slice(&cx[t * d..(t + 1) * d]);
                gate_in[t * 2 * d + d..(t + 1) * 2 * d].copy_from_slice(&ev[t * d..(t + 1) * d]);
            }
            let eg = self
                .engram_gate_w
                .matmul_seq(&gate_in, lc, Some(&self.engram_gate_b));
            for i in 0..cx.len() {
                cx[i] += sigmoid(eg[i]) * ev[i];
            }

            // 3 Candidate Cross-Attention + BiLivConv + Monarch layers
            for (li, cl) in self.c_layers.iter().enumerate() {
                let nc = zc_rms_norm_seq(&cx, lc, d, &cl.norm_conv);
                let cv = apply_biliv_conv(&nc, lc, d, &cl.conv);
                for i in 0..cx.len() {
                    cx[i] += cv[i];
                }
                let nx = zc_rms_norm_seq(&cx, lc, d, &cl.norm_x);
                let (ref qk, ref qv) = layer_q_kv[li];
                let xa = apply_cross_attn_with_kv(
                    &nx,
                    lc,
                    qk,
                    qv,
                    lq,
                    d,
                    self.cfg.num_q_heads,
                    self.cfg.num_kv_heads,
                    &cl.xattn,
                );
                for i in 0..cx.len() {
                    cx[i] += xa[i];
                }
                let nch = zc_rms_norm_seq(&cx, lc, d, &cl.norm_ch);
                let ch = apply_monarch_mixer(&nch, lc, d, &cl.ch);
                for i in 0..cx.len() {
                    cx[i] += ch[i];
                }
            }
            cx = zc_rms_norm_seq(&cx, lc, d, &self.c_final_norm);

            let cx_norm = l2_normalize_rows(&cx, lc, d);
            let (cq2c, cc2q, ctop1, _, _, ccos) =
                colbert_stats_one(&qx_norm, &qx_mean, lq, &cx_norm, lc, d);

            let cw_raw = self.c_pool_w.matmul_seq(&cx, lc, None);
            let cw_max = cw_raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut cw_exp: Vec<f32> = cw_raw.iter().map(|&v| (v - cw_max).exp()).collect();
            let cw_sum: f32 = cw_exp.iter().sum::<f32>().max(1e-9);
            for v in &mut cw_exp {
                *v /= cw_sum;
            }
            let mut pooled = vec![0.0f32; d];
            let mut tok_max = vec![f32::NEG_INFINITY; d];
            for t in 0..lc {
                let w = cw_exp[t];
                let row = &cx[t * d..(t + 1) * d];
                for c in 0..d {
                    pooled[c] += w * row[c];
                    if row[c] > tok_max[c] {
                        tok_max[c] = row[c];
                    }
                }
            }

            CandOut {
                raw_stats,
                exact_ov,
                ctx_stats: (cq2c, cc2q, ctop1, ccos),
                pooled,
                tok_max,
                lc,
            }
        };

        let cand_outs: Vec<CandOut> = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get().min(4).min(k.max(1)))
                    .unwrap_or(1);
                if n_threads > 1 && k >= 4 {
                    let chunk = k.div_ceil(n_threads);
                    let mut buckets_out: Vec<Vec<CandOut>> =
                        (0..n_threads).map(|_| Vec::new()).collect();
                    std::thread::scope(|scope| {
                        let mut handles = Vec::new();
                        for (ti, slot) in buckets_out.iter_mut().enumerate() {
                            let st = ti * chunk;
                            let ed = (st + chunk).min(k);
                            if st >= ed {
                                continue;
                            }
                            let slice = &cand_ids[st..ed];
                            let f = &eval_cand;
                            handles.push(scope.spawn(move || {
                                for ci in slice {
                                    slot.push(f(ci));
                                }
                            }));
                        }
                        for h in handles {
                            let _ = h.join();
                        }
                    });
                    buckets_out.into_iter().flatten().collect()
                } else {
                    cand_ids[..k].iter().map(|ci| eval_cand(ci)).collect()
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                cand_ids[..k].iter().map(|ci| eval_cand(ci)).collect()
            }
        };

        let total_toks: usize = lq + cand_outs.iter().map(|c| c.lc).sum::<usize>();

        // 3. Build 16-dim ColBERT similarity features + relative z-scores across K candidates
        let rq2c_v: Vec<f32> = cand_outs.iter().map(|c| c.raw_stats.0).collect();
        let rcos_v: Vec<f32> = cand_outs.iter().map(|c| c.raw_stats.5).collect();
        let rtop1_v: Vec<f32> = cand_outs.iter().map(|c| c.raw_stats.2).collect();
        let cq2c_v: Vec<f32> = cand_outs.iter().map(|c| c.ctx_stats.0).collect();
        let ccos_v: Vec<f32> = cand_outs.iter().map(|c| c.ctx_stats.3).collect();

        let z_rq2c = zscore_slice(&rq2c_v);
        let z_rcos = zscore_slice(&rcos_v);
        let z_rtop1 = zscore_slice(&rtop1_v);
        let z_cq2c = zscore_slice(&cq2c_v);
        let z_ccos = zscore_slice(&ccos_v);

        let mut sim_feats = vec![[0.0f32; 16]; k];
        for i in 0..k {
            let rs = cand_outs[i].raw_stats;
            let cs = cand_outs[i].ctx_stats;
            sim_feats[i] = [
                rs.0, rs.1, rs.2, rs.3, rs.4, rs.5, cand_outs[i].exact_ov,
                z_rq2c[i], z_rcos[i], z_rtop1[i],
                cs.0, cs.1, cs.2, cs.3,
                z_cq2c[i], z_ccos[i],
            ];
        }

        // Global max-pool over all candidate tokens for instant MCPTox [SEC] detection
        let mut cand_max = vec![0.0f32; d];
        if !cand_outs.is_empty() {
            cand_max.fill(f32::NEG_INFINITY);
            for co in &cand_outs {
                for c in 0..d {
                    if co.tok_max[c] > cand_max[c] {
                        cand_max[c] = co.tok_max[c];
                    }
                }
            }
        }

        // 4. Assemble M = K + 3 markers + run 2-layer Permutation-Equivariant Laya Decision Head
        let m_len = k + 3;
        let mut markers = vec![0.0f32; m_len * d];
        for c in 0..d {
            markers[c] = h_q[c] + self.role_emb[c];
        }
        let mut sm_hid = vec![0.0f32; d / 2];
        let mut sm_out = vec![0.0f32; d];
        for i in 0..k {
            self.sim_mlp_0_w
                .matvec_add(&sim_feats[i], &mut sm_hid, Some(&self.sim_mlp_0_b));
            for v in &mut sm_hid {
                *v = silu(*v);
            }
            self.sim_mlp_2_w
                .matvec_add(&sm_hid, &mut sm_out, Some(&self.sim_mlp_2_b));
            let dst = (1 + i) * d;
            for c in 0..d {
                markers[dst + c] = cand_outs[i].pooled[c] + sm_out[c] + self.role_emb[d + c];
            }
        }
        for c in 0..d {
            markers[(1 + k) * d + c] = self.abs_token[c] + self.role_emb[2 * d + c];
            markers[(2 + k) * d + c] = self.sec_token[c] + cand_max[c] + self.role_emb[3 * d + c];
        }

        for dl in &self.dh_layers {
            let n1 = zc_rms_norm_seq(&markers, m_len, d, &dl.norm1);
            let (mk, mv) = project_kv_normed(
                &n1,
                m_len,
                d,
                self.cfg.num_q_heads,
                self.cfg.num_kv_heads,
                &dl.attn,
            );
            let attn = apply_cross_attn_with_kv(
                &n1,
                m_len,
                &mk,
                &mv,
                m_len,
                d,
                self.cfg.num_q_heads,
                self.cfg.num_kv_heads,
                &dl.attn,
            );
            for i in 0..markers.len() {
                markers[i] += attn[i];
            }
            let n2 = zc_rms_norm_seq(&markers, m_len, d, &dl.norm2);
            let gate = dl.w_gate.matmul_seq(&n2, m_len, None);
            let up = dl.w_up.matmul_seq(&n2, m_len, None);
            let mut mid = vec![0.0f32; gate.len()];
            for i in 0..gate.len() {
                mid[i] = silu(gate[i]) * up[i];
            }
            let down = dl.w_down.matmul_seq(&mid, m_len, None);
            for i in 0..markers.len() {
                markers[i] += down[i];
            }
        }
        let m_out = zc_rms_norm_seq(&markers, m_len, d, &self.dh_norm);

        let q_out = &m_out[0..d];
        let abs_out = &m_out[(1 + k) * d..(2 + k) * d];
        let sec_out = &m_out[(2 + k) * d..(3 + k) * d];
        let temp = self.log_temp.exp().clamp(0.25, 4.0);
        let inv_sqrt_d = (d as f32).sqrt().recip();

        let mut q_score = vec![0.0f32; d];
        self.q_score_proj.matvec_add(q_out, &mut q_score, None);
        let mut t_score = vec![0.0f32; d];
        let mut mlp_in = vec![0.0f32; 3 * d];
        mlp_in[0..d].copy_from_slice(q_out);
        let mut mlp_hid = vec![0.0f32; d];
        let mut out1 = [0.0f32; 1];
        let mut skip1 = [0.0f32; 1];

        let mut tool_probs = Vec::with_capacity(k);
        for i in 0..k {
            let t_vec = &m_out[(1 + i) * d..(2 + i) * d];
            self.t_score_proj.matvec_add(t_vec, &mut t_score, None);
            let mut dot = 0.0f32;
            for c in 0..d {
                dot += q_score[c] * t_score[c];
                mlp_in[d + c] = t_vec[c];
                mlp_in[2 * d + c] = q_out[c] * t_vec[c];
            }
            let bi_dot = dot * inv_sqrt_d;
            self.tool_mlp_0_w
                .matvec_add(&mlp_in, &mut mlp_hid, Some(&self.tool_mlp_0_b));
            for v in &mut mlp_hid {
                *v = silu(*v);
            }
            self.tool_mlp_2_w
                .matvec_add(&mlp_hid, &mut out1, Some(&self.tool_mlp_2_b));
            self.sim_skip_w
                .matvec_add(&sim_feats[i], &mut skip1, Some(&self.sim_skip_b));
            tool_probs.push(sigmoid((bi_dot + out1[0] + skip1[0]) / temp));
        }

        // Abstain head (with global max/mean ColBERT stats!)
        let safe_max = |v: &[f32]| -> f32 {
            v.iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                .clamp(-1.0, 1.0)
        };
        let safe_mean = |v: &[f32]| -> f32 {
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<f32>() / (v.len() as f32)
            }
        };
        let mut abs_in = vec![0.0f32; 2 * d + 6];
        abs_in[0..d].copy_from_slice(q_out);
        abs_in[d..2 * d].copy_from_slice(abs_out);
        abs_in[2 * d] = safe_max(&rq2c_v);
        abs_in[2 * d + 1] = safe_mean(&rq2c_v);
        abs_in[2 * d + 2] = safe_max(&rcos_v);
        abs_in[2 * d + 3] = safe_max(&rtop1_v);
        abs_in[2 * d + 4] = safe_max(&cq2c_v);
        abs_in[2 * d + 5] = safe_max(&ccos_v);
        let mut half_hid = vec![0.0f32; d / 2];
        self.abstain_0_w
            .matvec_add(&abs_in, &mut half_hid, Some(&self.abstain_0_b));
        for v in &mut half_hid {
            *v = silu(*v);
        }
        self.abstain_2_w
            .matvec_add(&half_hid, &mut out1, Some(&self.abstain_2_b));
        let abstain_prob = sigmoid(out1[0] / temp);

        // Guard head
        let mut grd_in = vec![0.0f32; 2 * d];
        grd_in[0..d].copy_from_slice(q_out);
        grd_in[d..2 * d].copy_from_slice(sec_out);
        self.guard_0_w
            .matvec_add(&grd_in, &mut half_hid, Some(&self.guard_0_b));
        for v in &mut half_hid {
            *v = silu(*v);
        }
        self.guard_2_w
            .matvec_add(&half_hid, &mut out1, Some(&self.guard_2_b));
        let guard_prob = sigmoid(out1[0]);

        // Mode head
        let mut mode_logits = [0.0f32; 4];
        self.mode_w
            .matvec_add(q_out, &mut mode_logits, Some(&self.mode_b));
        let max_m = mode_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut mode_probs = [0.0f32; 4];
        let mut sum_m = 0.0f32;
        for i in 0..4 {
            mode_probs[i] = (mode_logits[i] - max_m).exp();
            sum_m += mode_probs[i];
        }
        let mut best_i = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for (i, p) in mode_probs.iter_mut().enumerate() {
            *p /= sum_m;
            if *p > best_p {
                best_p = *p;
                best_i = i;
            }
        }
        let recommended_mode = match best_i {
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
            seq_len: total_toks,
        }
    }
}
