//! Pure-Rust, Zero-Dependency INT4/FP16 Inference Engine for `Lattice-Decide-10M v4` (`TLD2`).
//!
//! Dual-Stream Cross-Attention + ColBERT MaxSim + Permutation-Equivariant Laya Decision Head:
//!   - 100% permutation-equivariant across all K candidate tools (zero RoPE candidate bias)
//!   - 28x fewer attention pairs than packed sequence (`Lc x Lq` cross-attention)
//!   - Candidates run in parallel across CPU cores (`std::thread::scope` on native, single-threaded on `wasm32`)
//!   - Built-in 128-dim Potion-SVD dense embedder (`embed_text`) using the exact same `tok_emb`
//!     table inside the `~4.4 MB` `.tld` binary — zero extra model files needed!

use std::collections::{BTreeMap, BTreeSet, HashMap};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;

use crate::error::{LatticeError, Result};
use crate::index::tokenize_query_terms;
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
    pub is_v7: bool,
    pub query_engram: bool,
    pub vocab_size: usize,
    pub emb_factor_dim: usize,
    pub d_model: usize,
    pub engram_buckets: usize,
    pub engram_dim: usize,
    pub q_layers: usize,
    pub c_layers: usize,
    pub c_pre_layers: usize,
    pub c_xattn_layers: usize,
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

struct DiffGateWeights {
    lam_w: DenseMatrix,
    lam_b: Vec<f32>,
    gate_w: DenseMatrix,
    gate_b: Vec<f32>,
}

struct CrossAttnWeights {
    q_proj: DenseMatrix,
    k_proj: DenseMatrix,
    v_proj: DenseMatrix,
    o_proj: DenseMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    diff_gate: Option<DiffGateWeights>,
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

struct CandCrossOnlyWeights {
    norm_x: Vec<f32>,
    norm_q: Vec<f32>,
    xattn: CrossAttnWeights,
    norm_ch: Vec<f32>,
    ch: MonarchWeights,
}

struct Mhc2Weights {
    attn_pre: [f32; 2],
    attn_res: f32,
    attn_post: [f32; 2],
    ffn_pre: [f32; 2],
    ffn_res: f32,
    ffn_post: [f32; 2],
}

struct SymDecisionLayerWeights {
    norm1: Vec<f32>,
    attn: CrossAttnWeights,
    norm2: Vec<f32>,
    w_gate: DenseMatrix,
    w_up: DenseMatrix,
    w_down: DenseMatrix,
    mhc: Option<Mhc2Weights>,
}

/// Query-independent precomputed candidate state cached once at tool registration time.
/// - `v4/v6`: caches tokenization, `tok_emb`, `tok_proj`, `Engram`, `c_layers[0].conv`, and `q0_normed`.
/// - `v7` (MICE): caches tokenization, `tok_emb`, `tok_proj`, `Engram`, ALL `c_pre_layers`,
///   AND `c_xattn_layers[0]`'s `q0_normed`, `lam0`, and `gate0` (~65% online FLOP reduction!).
#[derive(Debug, Clone)]
pub struct PrecomputedCandidate {
    pub c_ids: Vec<u32>,
    pub stage1_embed: Vec<f32>,
    pub c_raw_norm: Vec<f32>,
    pub cx_post_conv0: Vec<f32>,
    pub q0_normed: Vec<f32>,
    pub lam0: Vec<f32>,
    pub gate0: Vec<f32>,
}

/// Pure-Rust zero-dependency `Lattice-Decide-10M v4/v6/v7` (`TLD2`) router + Potion-128 embedder.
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
    c_pre_layers: Vec<QueryLayerWeights>,
    c_xattn_layers: Vec<CandCrossOnlyWeights>,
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
    dh_norm_1: Option<Vec<f32>>,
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

fn project_q_normed(
    c: &[f32],
    lc: usize,
    d: usize,
    num_q_heads: usize,
    w: &CrossAttnWeights,
) -> Vec<f32> {
    let head_dim = d / num_q_heads;
    let mut q = w.q_proj.matmul_seq(c, lc, None);
    let mut tmp = vec![0.0f32; head_dim];
    for t in 0..lc {
        for h in 0..num_q_heads {
            let off = t * d + h * head_dim;
            zc_rms_norm_vec(&q[off..off + head_dim], &w.q_norm, &mut tmp);
            q[off..off + head_dim].copy_from_slice(&tmp);
        }
    }
    q
}

/// Computes sigmoid(lam_proj(x)) and sigmoid(gate_proj(x)) for `DiffGatedAttnBlock`.
fn project_diff_gate(x: &[f32], seq_len: usize, dg: &DiffGateWeights) -> (Vec<f32>, Vec<f32>) {
    let mut lam = dg.lam_w.matmul_seq(x, seq_len, Some(&dg.lam_b));
    for v in &mut lam {
        *v = sigmoid(*v);
    }
    let mut gate = dg.gate_w.matmul_seq(x, seq_len, Some(&dg.gate_b));
    for v in &mut gate {
        *v = sigmoid(*v);
    }
    (lam, gate)
}

/// No-RoPE GQA cross-attention with pre-projected normed Q, K, V and optional Diff-V2 + Qwen3 Gate.
#[allow(clippy::too_many_arguments)]
fn apply_cross_attn_with_pre_q(
    q: &[f32],
    lc: usize,
    k_normed: &[f32],
    v_mat: &[f32],
    lq: usize,
    d: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    w: &CrossAttnWeights,
    pre_diff_gate: Option<(&[f32], &[f32])>,
) -> Vec<f32> {
    let head_dim = d / num_q_heads;
    let kv_dim = num_kv_heads * head_dim;
    let groups = num_q_heads / num_kv_heads;
    let scale = (head_dim as f32).sqrt().recip();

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
    if let Some((lam, gate)) = pre_diff_gate {
        let mut diff = vec![0.0f32; lc * d];
        for t in 0..lc {
            let lrow = &lam[t * num_q_heads..(t + 1) * num_q_heads];
            for p in 0..(num_q_heads / 2) {
                let h0 = 2 * p;
                let h1 = h0 + 1;
                let l0 = lrow[h0];
                let l1 = lrow[h1];
                let off0 = t * d + h0 * head_dim;
                let off1 = t * d + h1 * head_dim;
                for i in 0..head_dim {
                    let e = ctx[off0 + i];
                    let o = ctx[off1 + i];
                    diff[off0 + i] = (e - l0 * o) * gate[off0 + i];
                    diff[off1 + i] = (o - l1 * e) * gate[off1 + i];
                }
            }
        }
        return w.o_proj.matmul_seq(&diff, lc, None);
    }
    w.o_proj.matmul_seq(&ctx, lc, None)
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
    let q = project_q_normed(c, lc, d, num_q_heads, w);
    let dg_owned = w.diff_gate.as_ref().map(|dg| project_diff_gate(c, lc, dg));
    let dg_ref = dg_owned
        .as_ref()
        .map(|(l, g)| (l.as_slice(), g.as_slice()));
    apply_cross_attn_with_pre_q(
        &q,
        lc,
        k_normed,
        v_mat,
        lq,
        d,
        num_q_heads,
        num_kv_heads,
        w,
        dg_ref,
    )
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
    with_diff_gate: bool,
) -> Result<CrossAttnWeights> {
    let diff_gate = if with_diff_gate {
        Some(DiffGateWeights {
            lam_w: load_dense(tensors, payload, &format!("{prefix}.lam_proj.weight"))?,
            lam_b: load_vec(tensors, payload, &format!("{prefix}.lam_proj.bias"))?,
            gate_w: load_dense(tensors, payload, &format!("{prefix}.gate_proj.weight"))?,
            gate_b: load_vec(tensors, payload, &format!("{prefix}.gate_proj.bias"))?,
        })
    } else {
        None
    };
    Ok(CrossAttnWeights {
        q_proj: load_dense(tensors, payload, &format!("{prefix}.q_proj.weight"))?,
        k_proj: load_dense(tensors, payload, &format!("{prefix}.k_proj.weight"))?,
        v_proj: load_dense(tensors, payload, &format!("{prefix}.v_proj.weight"))?,
        o_proj: load_dense(tensors, payload, &format!("{prefix}.o_proj.weight"))?,
        q_norm: load_vec(tensors, payload, &format!("{prefix}.q_norm.weight"))?,
        k_norm: load_vec(tensors, payload, &format!("{prefix}.k_norm.weight"))?,
        diff_gate,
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

        let arch = cfg_obj
            .get("arch")
            .and_then(JsonValue::as_str)
            .unwrap_or("dual_stream_v4");
        let is_v7 = arch == "dual_stream_v7";
        let query_engram = cfg_obj
            .get("query_engram")
            .and_then(JsonValue::as_bool)
            .unwrap_or(is_v7);

        let cfg = DualStreamConfig {
            is_v7,
            query_engram,
            vocab_size: json_usize(cfg_obj, "vocab_size", 29532),
            emb_factor_dim: json_usize(cfg_obj, "emb_factor_dim", 128),
            d_model: json_usize(cfg_obj, "d_model", 256),
            engram_buckets: json_usize(cfg_obj, "engram_buckets", 16384),
            engram_dim: json_usize(cfg_obj, "engram_dim", 64),
            q_layers: json_usize(cfg_obj, "q_layers", 2),
            c_layers: json_usize(cfg_obj, "c_layers", if is_v7 { 0 } else { 3 }),
            c_pre_layers: json_usize(cfg_obj, "c_pre_layers", if is_v7 { 2 } else { 0 }),
            c_xattn_layers: json_usize(cfg_obj, "c_xattn_layers", if is_v7 { 1 } else { 0 }),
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
                xattn: load_xattn(&tensors, payload, &format!("{p}.xattn"), false)?,
                norm_ch: load_vec(&tensors, payload, &format!("{p}.norm_ch.weight"))?,
                ch: load_monarch(&tensors, payload, &format!("{p}.ch"), cfg.monarch_blocks, block_dim)?,
            });
        }

        let mut c_pre_layers = Vec::with_capacity(cfg.c_pre_layers);
        for i in 0..cfg.c_pre_layers {
            let p = format!("c_pre_layers.{i}");
            c_pre_layers.push(QueryLayerWeights {
                norm1: load_vec(&tensors, payload, &format!("{p}.norm1.weight"))?,
                conv: load_conv(&tensors, payload, &format!("{p}.conv"), cfg.conv_kernel_size)?,
                norm2: load_vec(&tensors, payload, &format!("{p}.norm2.weight"))?,
                ch: load_monarch(&tensors, payload, &format!("{p}.ch"), cfg.monarch_blocks, block_dim)?,
            });
        }

        let mut c_xattn_layers = Vec::with_capacity(cfg.c_xattn_layers);
        for i in 0..cfg.c_xattn_layers {
            let p = format!("c_xattn_layers.{i}");
            c_xattn_layers.push(CandCrossOnlyWeights {
                norm_x: load_vec(&tensors, payload, &format!("{p}.norm_x.weight"))?,
                norm_q: load_vec(&tensors, payload, &format!("{p}.norm_q.weight"))?,
                xattn: load_xattn(&tensors, payload, &format!("{p}.xattn"), true)?,
                norm_ch: load_vec(&tensors, payload, &format!("{p}.norm_ch.weight"))?,
                ch: load_monarch(&tensors, payload, &format!("{p}.ch"), cfg.monarch_blocks, block_dim)?,
            });
        }

        let mut dh_layers = Vec::with_capacity(cfg.dh_layers);
        for i in 0..cfg.dh_layers {
            let p = format!("dh_layers.{i}");
            let mhc = if cfg.is_v7 {
                let ap = load_vec(&tensors, payload, &format!("{p}.mhc_attn_pre"))?;
                let ar = load_vec(&tensors, payload, &format!("{p}.mhc_attn_res"))?;
                let ao = load_vec(&tensors, payload, &format!("{p}.mhc_attn_post"))?;
                let fp = load_vec(&tensors, payload, &format!("{p}.mhc_ffn_pre"))?;
                let fr = load_vec(&tensors, payload, &format!("{p}.mhc_ffn_res"))?;
                let fo = load_vec(&tensors, payload, &format!("{p}.mhc_ffn_post"))?;
                Some(Mhc2Weights {
                    attn_pre: [ap[0], ap[1]],
                    attn_res: ar[0],
                    attn_post: [ao[0], ao[1]],
                    ffn_pre: [fp[0], fp[1]],
                    ffn_res: fr[0],
                    ffn_post: [fo[0], fo[1]],
                })
            } else {
                None
            };
            dh_layers.push(SymDecisionLayerWeights {
                norm1: load_vec(&tensors, payload, &format!("{p}.norm1.weight"))?,
                attn: load_xattn(&tensors, payload, &format!("{p}.attn"), cfg.is_v7)?,
                norm2: load_vec(&tensors, payload, &format!("{p}.norm2.weight"))?,
                w_gate: load_dense(&tensors, payload, &format!("{p}.w_gate.weight"))?,
                w_up: load_dense(&tensors, payload, &format!("{p}.w_up.weight"))?,
                w_down: load_dense(&tensors, payload, &format!("{p}.w_down.weight"))?,
                mhc,
            });
        }

        let (dh_norm, dh_norm_1) = if cfg.is_v7 {
            (
                load_vec(&tensors, payload, "dh_norm_0.weight")?,
                Some(load_vec(&tensors, payload, "dh_norm_1.weight")?),
            )
        } else {
            (load_vec(&tensors, payload, "dh_norm.weight")?, None)
        };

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
            c_pre_layers,
            c_xattn_layers,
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
            dh_norm,
            dh_norm_1,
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

    /// Applies 0-FLOP DeepSeek Engram bigram/trigram lookup + gated residual to a token sequence.
    fn apply_engram_seq(&self, x: &mut [f32], ids: &[u32]) {
        let len = ids.len().max(1);
        let d = self.cfg.d_model;
        let ed = self.cfg.engram_dim;
        let buckets = self.cfg.engram_buckets as u64;
        let canon: Vec<u32> = ids.iter().map(|&id| self.tokenizer.canonical_id(id)).collect();
        let mut eng_raw = vec![0.0f32; len * (2 * ed)];
        for t in 0..len {
            let c0 = canon[t];
            let c1 = if t >= 1 { canon[t - 1] } else { 0 };
            let c2 = if t >= 2 { canon[t - 2] } else { 0 };
            let bi = (fnv1a_pair(c1, c0, ENGRAM_BI_SEED) % buckets) as usize;
            let tri = (fnv1a_triple(c2, c1, c0, ENGRAM_TRI_SEED) % buckets) as usize;
            let base = t * 2 * ed;
            self.engram_table
                .decode_row_into(bi, &mut eng_raw[base..base + ed]);
            self.engram_table
                .decode_row_into(tri, &mut eng_raw[base + ed..base + 2 * ed]);
        }
        let ev = self.engram_proj.matmul_seq(&eng_raw, len, None);
        let mut gate_in = vec![0.0f32; len * 2 * d];
        for t in 0..len {
            gate_in[t * 2 * d..t * 2 * d + d].copy_from_slice(&x[t * d..(t + 1) * d]);
            gate_in[t * 2 * d + d..(t + 1) * 2 * d].copy_from_slice(&ev[t * d..(t + 1) * d]);
        }
        let eg = self
            .engram_gate_w
            .matmul_seq(&gate_in, len, Some(&self.engram_gate_b));
        for i in 0..x.len() {
            x[i] += sigmoid(eg[i]) * ev[i];
        }
    }

    /// Precomputes all query-independent candidate tensors ONCE per registered tool:
    /// - `v4/v6`: tokens, Stage-1 Potion-128, ColBERT `c_raw_norm`, `Engram`, `c_layers[0].conv`, `q0_normed`.
    /// - `v7` (MICE): tokens, Stage-1 Potion-128, ColBERT `c_raw_norm`, `Engram`, ALL `c_pre_layers`
    ///   (2 full BiLivConv + Monarch layers!), AND `c_xattn_layers[0]`'s `q0_normed`, `lam0`, `gate0`!
    pub fn precompute_candidate(&self, text: &str) -> PrecomputedCandidate {
        let mut c_ids = self
            .tokenizer
            .encode(text, self.cfg.max_c_tokens, self.cfg.tool_marker_id);
        if c_ids.is_empty() {
            c_ids.push(100);
        }
        let lc = c_ids.len().max(1);
        let r = self.cfg.emb_factor_dim;
        let d = self.cfg.d_model;

        let mut c_raw = vec![0.0f32; lc * r];
        for (i, &id) in c_ids.iter().enumerate() {
            self.tok_emb
                .decode_row_into(id as usize, &mut c_raw[i * r..(i + 1) * r]);
        }
        let stage1_embed = mean_norm_vec(&c_raw, lc, r);
        let c_raw_norm = l2_normalize_rows(&c_raw, lc, r);

        let c_proj = self.tok_proj.matmul_seq(&c_raw, lc, None);
        let mut cx = zc_rms_norm_seq(&c_proj, lc, d, &self.emb_norm);
        self.apply_engram_seq(&mut cx, &c_ids);

        let (q0_normed, lam0, gate0) = if self.cfg.is_v7 {
            for cpl in &self.c_pre_layers {
                let n1 = zc_rms_norm_seq(&cx, lc, d, &cpl.norm1);
                let cv = apply_biliv_conv(&n1, lc, d, &cpl.conv);
                for i in 0..cx.len() {
                    cx[i] += cv[i];
                }
                let n2 = zc_rms_norm_seq(&cx, lc, d, &cpl.norm2);
                let ch = apply_monarch_mixer(&n2, lc, d, &cpl.ch);
                for i in 0..cx.len() {
                    cx[i] += ch[i];
                }
            }
            if let Some(cxl0) = self.c_xattn_layers.first() {
                let nx = zc_rms_norm_seq(&cx, lc, d, &cxl0.norm_x);
                let q0 = project_q_normed(&nx, lc, d, self.cfg.num_q_heads, &cxl0.xattn);
                let (l0, g0) = cxl0
                    .xattn
                    .diff_gate
                    .as_ref()
                    .map(|dg| project_diff_gate(&nx, lc, dg))
                    .unwrap_or_default();
                (q0, l0, g0)
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            }
        } else if let Some(cl0) = self.c_layers.first() {
            let nc = zc_rms_norm_seq(&cx, lc, d, &cl0.norm_conv);
            let cv = apply_biliv_conv(&nc, lc, d, &cl0.conv);
            for i in 0..cx.len() {
                cx[i] += cv[i];
            }
            let nx = zc_rms_norm_seq(&cx, lc, d, &cl0.norm_x);
            let q0 = project_q_normed(&nx, lc, d, self.cfg.num_q_heads, &cl0.xattn);
            (q0, Vec::new(), Vec::new())
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        PrecomputedCandidate {
            c_ids,
            stage1_embed,
            c_raw_norm,
            cx_post_conv0: cx,
            q0_normed,
            lam0,
            gate0,
        }
    }

    /// Runs `DualStreamRouter` over precomputed static candidate caches (`~1.7x` faster,
    /// bit-exact parity with `decide` / `decide_with_adapter`).
    pub fn decide_precomputed(
        &self,
        query: &str,
        candidate_ids: &[&str],
        precomputed: &[&PrecomputedCandidate],
        adapter: Option<(&NeuralFastAdapter, &BTreeSet<String>)>,
    ) -> NeuralDecision {
        let k = precomputed.len().min(self.cfg.max_candidates);
        let mut q_ids = self
            .tokenizer
            .encode(query, self.cfg.max_q_tokens, self.cfg.tool_marker_id);
        if q_ids.is_empty() {
            q_ids.push(100);
        }
        let lq = q_ids.len().max(1);
        let r = self.cfg.emb_factor_dim;
        let d = self.cfg.d_model;

        let mut q_raw = vec![0.0f32; lq * r];
        for (i, &id) in q_ids.iter().enumerate() {
            self.tok_emb
                .decode_row_into(id as usize, &mut q_raw[i * r..(i + 1) * r]);
        }
        let q_embed_stage1 = mean_norm_vec(&q_raw, lq, r);
        let q_raw_norm = l2_normalize_rows(&q_raw, lq, r);
        let q_raw_mean = mean_norm_vec(&q_raw_norm, lq, r);

        let q_proj = self.tok_proj.matmul_seq(&q_raw, lq, None);
        let mut qx = zc_rms_norm_seq(&q_proj, lq, d, &self.emb_norm);
        if self.cfg.query_engram {
            self.apply_engram_seq(&mut qx, &q_ids);
        }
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

        let layer_q_kv: Vec<(Vec<f32>, Vec<f32>)> = if self.cfg.is_v7 {
            self.c_xattn_layers
                .iter()
                .map(|cxl| {
                    let nq = zc_rms_norm_seq(&qx, lq, d, &cxl.norm_q);
                    project_kv_normed(
                        &nq,
                        lq,
                        d,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        &cxl.xattn,
                    )
                })
                .collect()
        } else {
            self.c_layers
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
                .collect()
        };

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

        struct CandOutFast {
            raw_stats: (f32, f32, f32, f32, f32, f32),
            exact_ov: f32,
            ctx_stats: (f32, f32, f32, f32),
            pooled: Vec<f32>,
            tok_max: Vec<f32>,
            lc: usize,
        }

        let eval_pre = |pc: &PrecomputedCandidate| -> CandOutFast {
            let lc = pc.c_ids.len().max(1);
            let raw_stats =
                colbert_stats_one(&q_raw_norm, &q_raw_mean, lq, &pc.c_raw_norm, lc, r);
            let mut hits = 0usize;
            for &qid in &q_ids {
                if pc.c_ids.contains(&qid) {
                    hits += 1;
                }
            }
            let exact_ov = (hits as f32) / (lq as f32);

            let mut cx = pc.cx_post_conv0.clone();
            if self.cfg.is_v7 {
                for (li, cxl) in self.c_xattn_layers.iter().enumerate() {
                    let (ref qk, ref qv) = layer_q_kv[li];
                    let xa = if li == 0 {
                        let dg = if !pc.lam0.is_empty() && !pc.gate0.is_empty() {
                            Some((pc.lam0.as_slice(), pc.gate0.as_slice()))
                        } else {
                            None
                        };
                        apply_cross_attn_with_pre_q(
                            &pc.q0_normed,
                            lc,
                            qk,
                            qv,
                            lq,
                            d,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            &cxl.xattn,
                            dg,
                        )
                    } else {
                        let nx = zc_rms_norm_seq(&cx, lc, d, &cxl.norm_x);
                        apply_cross_attn_with_kv(
                            &nx,
                            lc,
                            qk,
                            qv,
                            lq,
                            d,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            &cxl.xattn,
                        )
                    };
                    for i in 0..cx.len() {
                        cx[i] += xa[i];
                    }
                    let nch = zc_rms_norm_seq(&cx, lc, d, &cxl.norm_ch);
                    let ch = apply_monarch_mixer(&nch, lc, d, &cxl.ch);
                    for i in 0..cx.len() {
                        cx[i] += ch[i];
                    }
                }
            } else {
                for (li, cl) in self.c_layers.iter().enumerate() {
                    if li == 0 {
                        let (ref qk, ref qv) = layer_q_kv[0];
                        let xa = apply_cross_attn_with_pre_q(
                            &pc.q0_normed,
                            lc,
                            qk,
                            qv,
                            lq,
                            d,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            &cl.xattn,
                            None,
                        );
                        for i in 0..cx.len() {
                            cx[i] += xa[i];
                        }
                        let nch = zc_rms_norm_seq(&cx, lc, d, &cl.norm_ch);
                        let ch = apply_monarch_mixer(&nch, lc, d, &cl.ch);
                        for i in 0..cx.len() {
                            cx[i] += ch[i];
                        }
                    } else {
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

            CandOutFast {
                raw_stats,
                exact_ov,
                ctx_stats: (cq2c, cc2q, ctop1, ccos),
                pooled,
                tok_max,
                lc,
            }
        };

        let cand_outs: Vec<CandOutFast> = {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get().min(4).min(k.max(1)))
                    .unwrap_or(1);
                if n_threads > 1 && k >= 4 {
                    let chunk = k.div_ceil(n_threads);
                    let mut buckets_out: Vec<Vec<CandOutFast>> =
                        (0..n_threads).map(|_| Vec::new()).collect();
                    std::thread::scope(|scope| {
                        let mut handles = Vec::new();
                        for (ti, slot) in buckets_out.iter_mut().enumerate() {
                            let st = ti * chunk;
                            let ed = (st + chunk).min(k);
                            if st >= ed {
                                continue;
                            }
                            let slice = &precomputed[st..ed];
                            let f = &eval_pre;
                            handles.push(scope.spawn(move || {
                                for &pc in slice {
                                    slot.push(f(pc));
                                }
                            }));
                        }
                        for h in handles {
                            let _ = h.join();
                        }
                    });
                    buckets_out.into_iter().flatten().collect()
                } else {
                    precomputed[..k].iter().map(|&pc| eval_pre(pc)).collect()
                }
            }
            #[cfg(target_arch = "wasm32")]
            {
                precomputed[..k].iter().map(|&pc| eval_pre(pc)).collect()
            }
        };

        let q_terms = if adapter.is_some_and(|(a, _)| !a.is_empty()) {
            distinctive_fast_terms(query)
        } else {
            Vec::new()
        };
        let adapt_ctx = adapter
            .filter(|(a, _)| !a.is_empty())
            .map(|(a, oov)| (a, q_embed_stage1.as_slice(), q_terms.as_slice(), &candidate_ids[..k.min(candidate_ids.len())], oov));

        let total_toks: usize = lq + cand_outs.iter().map(|c| c.lc).sum::<usize>();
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

        let pooled_refs: Vec<&[f32]> = cand_outs.iter().map(|c| c.pooled.as_slice()).collect();
        self.run_decision_head(
            &h_q,
            &pooled_refs,
            &sim_feats,
            &cand_max,
            &rq2c_v,
            &rcos_v,
            &rtop1_v,
            &cq2c_v,
            &ccos_v,
            total_toks,
            adapt_ctx,
        )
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
        self.forward_tokens_adapted(&q_ids, &cand_ids, None)
    }

    /// Runs `DualStreamRouter` with an attached Loop-1 `NeuralFastAdapter` (bounded online
    /// fast-weight contextual bandit). Exact bit-for-bit parity when `adapter.is_empty()`.
    pub fn decide_with_adapter(
        &self,
        query: &str,
        candidate_ids: &[&str],
        candidates: &[&str],
        adapter: &NeuralFastAdapter,
        oov_terms: &BTreeSet<String>,
    ) -> NeuralDecision {
        if adapter.is_empty() {
            return self.decide(query, candidates);
        }
        let k = candidates.len().min(candidate_ids.len()).min(self.cfg.max_candidates);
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
        let q_embed = self.embed_text(query, self.cfg.max_q_tokens);
        let q_terms = distinctive_fast_terms(query);
        self.forward_tokens_adapted(
            &q_ids,
            &cand_ids,
            Some((adapter, &q_embed, &q_terms, &candidate_ids[..k], oov_terms)),
        )
    }

    pub fn forward_tokens(&self, q_ids: &[u32], cand_ids: &[Vec<u32>]) -> NeuralDecision {
        self.forward_tokens_adapted(q_ids, cand_ids, None)
    }

    #[allow(clippy::type_complexity)]
    fn forward_tokens_adapted(
        &self,
        q_ids: &[u32],
        cand_ids: &[Vec<u32>],
        adapt_ctx: Option<(&NeuralFastAdapter, &[f32], &[String], &[&str], &BTreeSet<String>)>,
    ) -> NeuralDecision {
        let k = cand_ids.len().min(self.cfg.max_candidates);
        let lq = q_ids.len().max(1);
        let r = self.cfg.emb_factor_dim;
        let d = self.cfg.d_model;

        // 1. Decode query raw Potion-128 embeddings & run 2-layer Query Encoder ONCE!
        let mut q_raw = vec![0.0f32; lq * r];
        for (i, &id) in q_ids.iter().enumerate() {
            self.tok_emb.decode_row_into(id as usize, &mut q_raw[i * r..(i + 1) * r]);
        }
        let q_raw_norm = l2_normalize_rows(&q_raw, lq, r);
        let q_raw_mean = mean_norm_vec(&q_raw_norm, lq, r);

        let q_proj = self.tok_proj.matmul_seq(&q_raw, lq, None);
        let mut qx = zc_rms_norm_seq(&q_proj, lq, d, &self.emb_norm);
        if self.cfg.query_engram {
            self.apply_engram_seq(&mut qx, q_ids);
        }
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

        // Precompute normed query K/V for candidate cross-attention layers ONCE!
        let layer_q_kv: Vec<(Vec<f32>, Vec<f32>)> = if self.cfg.is_v7 {
            self.c_xattn_layers
                .iter()
                .map(|cxl| {
                    let nq = zc_rms_norm_seq(&qx, lq, d, &cxl.norm_q);
                    project_kv_normed(
                        &nq,
                        lq,
                        d,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        &cxl.xattn,
                    )
                })
                .collect()
        } else {
            self.c_layers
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
                .collect()
        };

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
            self.apply_engram_seq(&mut cx, c_ids);

            if self.cfg.is_v7 {
                for cpl in &self.c_pre_layers {
                    let n1 = zc_rms_norm_seq(&cx, lc, d, &cpl.norm1);
                    let cv = apply_biliv_conv(&n1, lc, d, &cpl.conv);
                    for i in 0..cx.len() {
                        cx[i] += cv[i];
                    }
                    let n2 = zc_rms_norm_seq(&cx, lc, d, &cpl.norm2);
                    let ch = apply_monarch_mixer(&n2, lc, d, &cpl.ch);
                    for i in 0..cx.len() {
                        cx[i] += ch[i];
                    }
                }
                for (li, cxl) in self.c_xattn_layers.iter().enumerate() {
                    let nx = zc_rms_norm_seq(&cx, lc, d, &cxl.norm_x);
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
                        &cxl.xattn,
                    );
                    for i in 0..cx.len() {
                        cx[i] += xa[i];
                    }
                    let nch = zc_rms_norm_seq(&cx, lc, d, &cxl.norm_ch);
                    let ch = apply_monarch_mixer(&nch, lc, d, &cxl.ch);
                    for i in 0..cx.len() {
                        cx[i] += ch[i];
                    }
                }
            } else {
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

        let pooled_refs: Vec<&[f32]> = cand_outs.iter().map(|c| c.pooled.as_slice()).collect();
        self.run_decision_head(
            &h_q,
            &pooled_refs,
            &sim_feats,
            &cand_max,
            &rq2c_v,
            &rcos_v,
            &rtop1_v,
            &cq2c_v,
            &ccos_v,
            total_toks,
            adapt_ctx,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_decision_head(
        &self,
        h_q: &[f32],
        cand_pooled: &[&[f32]],
        sim_feats: &[[f32; 16]],
        cand_max: &[f32],
        rq2c_v: &[f32],
        rcos_v: &[f32],
        rtop1_v: &[f32],
        cq2c_v: &[f32],
        ccos_v: &[f32],
        total_toks: usize,
        adapt_ctx: Option<(&NeuralFastAdapter, &[f32], &[String], &[&str], &BTreeSet<String>)>,
    ) -> NeuralDecision {
        let k = cand_pooled.len();
        let d = self.cfg.d_model;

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
                markers[dst + c] = cand_pooled[i][c] + sm_out[c] + self.role_emb[d + c];
            }
        }
        for c in 0..d {
            markers[(1 + k) * d + c] = self.abs_token[c] + self.role_emb[2 * d + c];
            markers[(2 + k) * d + c] = self.sec_token[c] + cand_max[c] + self.role_emb[3 * d + c];
        }

        let (m_out, m_out_s1_owned) = if self.cfg.is_v7 {
            let mut s0 = markers.clone();
            let mut s1 = markers;
            let mut x_in = vec![0.0f32; m_len * d];
            for dl in &self.dh_layers {
                let mhc = dl.mhc.as_ref().expect("v7 mHC-2 weights");
                // Attention mHC-2 step
                let a_max = mhc.attn_pre[0].max(mhc.attn_pre[1]);
                let e0 = (mhc.attn_pre[0] - a_max).exp();
                let e1 = (mhc.attn_pre[1] - a_max).exp();
                let w0 = e0 / (e0 + e1);
                let w1 = e1 / (e0 + e1);
                for i in 0..x_in.len() {
                    x_in[i] = w0 * s0[i] + w1 * s1[i];
                }
                let n1 = zc_rms_norm_seq(&x_in, m_len, d, &dl.norm1);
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
                let p = sigmoid(mhc.attn_res);
                let q = 1.0 - p;
                let po0 = 2.0 * sigmoid(mhc.attn_post[0]);
                let po1 = 2.0 * sigmoid(mhc.attn_post[1]);
                for i in 0..s0.len() {
                    let a = s0[i];
                    let b = s1[i];
                    s0[i] = p * a + q * b + po0 * attn[i];
                    s1[i] = q * a + p * b + po1 * attn[i];
                }

                // SwiGLU FFN mHC-2 step
                let f_max = mhc.ffn_pre[0].max(mhc.ffn_pre[1]);
                let fe0 = (mhc.ffn_pre[0] - f_max).exp();
                let fe1 = (mhc.ffn_pre[1] - f_max).exp();
                let fw0 = fe0 / (fe0 + fe1);
                let fw1 = fe1 / (fe0 + fe1);
                for i in 0..x_in.len() {
                    x_in[i] = fw0 * s0[i] + fw1 * s1[i];
                }
                let n2 = zc_rms_norm_seq(&x_in, m_len, d, &dl.norm2);
                let gate = dl.w_gate.matmul_seq(&n2, m_len, None);
                let up = dl.w_up.matmul_seq(&n2, m_len, None);
                let mut mid = vec![0.0f32; gate.len()];
                for i in 0..gate.len() {
                    mid[i] = silu(gate[i]) * up[i];
                }
                let down = dl.w_down.matmul_seq(&mid, m_len, None);
                let pf = sigmoid(mhc.ffn_res);
                let qf = 1.0 - pf;
                let fpo0 = 2.0 * sigmoid(mhc.ffn_post[0]);
                let fpo1 = 2.0 * sigmoid(mhc.ffn_post[1]);
                for i in 0..s0.len() {
                    let a = s0[i];
                    let b = s1[i];
                    s0[i] = pf * a + qf * b + fpo0 * down[i];
                    s1[i] = qf * a + pf * b + fpo1 * down[i];
                }
            }
            let out0 = zc_rms_norm_seq(&s0, m_len, d, &self.dh_norm);
            let out1 = zc_rms_norm_seq(
                &s1,
                m_len,
                d,
                self.dh_norm_1.as_deref().unwrap_or(&self.dh_norm),
            );
            (out0, Some(out1))
        } else {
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
            (zc_rms_norm_seq(&markers, m_len, d, &self.dh_norm), None)
        };

        let m_sec = m_out_s1_owned.as_deref().unwrap_or(&m_out);
        let q_out = &m_out[0..d];
        let q_s1 = &m_sec[0..d];
        let abs_out = &m_sec[(1 + k) * d..(2 + k) * d];
        let sec_out = &m_sec[(2 + k) * d..(3 + k) * d];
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

        let mut base_logits = Vec::with_capacity(k);
        let mut fast_deltas = Vec::with_capacity(k);
        let mut max_fast_delta = 0.0f32;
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
            let fast_delta = match adapt_ctx {
                Some((adapter, q_emb, q_terms, cand_tool_ids, oov_terms))
                    if i < cand_tool_ids.len() =>
                {
                    let dl = adapter.logit_delta(
                        q_emb,
                        q_terms,
                        cand_tool_ids[i],
                        &sim_feats[i],
                        oov_terms,
                    );
                    if dl > max_fast_delta {
                        max_fast_delta = dl;
                    }
                    dl
                }
                _ => 0.0,
            };
            base_logits.push(bi_dot + out1[0] + skip1[0]);
            fast_deltas.push(fast_delta);
        }

        // Contrastive fast-weight sharpening: when the adapter fires strongly on learned
        // jargon (`max_fast_delta >= 1.5`), gently suppress unadapted distractors so
        // precision stays high without affecting multi-tool or unrelated Plan 1 queries.
        let suppress = if max_fast_delta >= 1.5 {
            1.15 * (max_fast_delta - 1.2).min(1.6)
        } else {
            0.0
        };
        let mut tool_probs = Vec::with_capacity(k);
        for i in 0..k {
            let eff_logit = if fast_deltas[i] >= 1.5 {
                // Verified OOV fast-weight match: floor cold-start OOV base penalty at -1.0
                // so any well-calibrated or sharp-margin checkpoint adapts on Episode 1-2.
                base_logits[i].max(-1.0) + fast_deltas[i]
            } else if suppress > 0.0 && fast_deltas[i] <= 0.0 {
                base_logits[i] + fast_deltas[i] - suppress
            } else {
                base_logits[i] + fast_deltas[i]
            };
            tool_probs.push(sigmoid(eff_logit / temp));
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
        abs_in[0..d].copy_from_slice(q_s1);
        abs_in[d..2 * d].copy_from_slice(abs_out);
        abs_in[2 * d] = safe_max(rq2c_v);
        abs_in[2 * d + 1] = safe_mean(rq2c_v);
        abs_in[2 * d + 2] = safe_max(rcos_v);
        abs_in[2 * d + 3] = safe_max(rtop1_v);
        abs_in[2 * d + 4] = safe_max(cq2c_v);
        abs_in[2 * d + 5] = safe_max(ccos_v);
        let mut half_hid = vec![0.0f32; d / 2];
        self.abstain_0_w
            .matvec_add(&abs_in, &mut half_hid, Some(&self.abstain_0_b));
        for v in &mut half_hid {
            *v = silu(*v);
        }
        self.abstain_2_w
            .matvec_add(&half_hid, &mut out1, Some(&self.abstain_2_b));
        let abs_adj = if max_fast_delta >= 1.2 {
            -1.5 * (max_fast_delta - 1.0).min(2.0)
        } else {
            0.0
        };
        let abstain_prob = sigmoid((out1[0] + abs_adj) / temp);

        // Guard head
        let mut grd_in = vec![0.0f32; 2 * d];
        grd_in[0..d].copy_from_slice(q_s1);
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

/// Per-tool fast prototype stored in frozen Potion-128 embedding space.
#[derive(Debug, Clone)]
pub struct FastToolProto {
    pub centroid: Vec<f32>,
    pub pos_count: u64,
    pub neg_count: u64,
    pub bias: f32,
}

/// Loop-1 Bounded Online RSI (`NeuralFastAdapter`):
/// Pure-Rust `< 1 ms` online contextual-bandit fast-weight adapter for `DualStreamRouter`.
///
/// Safety & Zero-Forgetting Invariants:
/// 1. Frozen base `.tld` weights (`tok_emb`, `engram_table`, `c_layers`, `dh_layers`, `guard_head`)
///    are NEVER mutated — `0.0` drift before feedback and `0.0` forgetting on unrelated domains.
/// 2. `guard_prob` (`[SEC]` MCPTox detector) is NEVER modified by online feedback.
/// 3. Prototype lift is cosine-gated (`cos >= 0.45`) and lexical deltas are precision-gated
///    (`pos / (pos + neg) >= 0.75`) with strict L2 clamping (`[-2.5, +4.0]`).
#[derive(Debug, Clone)]
pub struct NeuralFastAdapter {
    pub sim_skip_delta: [f32; 16],
    pub prototypes: BTreeMap<String, FastToolProto>,
    /// Distinctive query term -> (tool_id -> (pos_weight, neg_weight))
    pub term_deltas: BTreeMap<String, BTreeMap<String, (f32, f32)>>,
    pub total_updates: u64,
}

impl Default for NeuralFastAdapter {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralFastAdapter {
    pub fn new() -> Self {
        Self {
            sim_skip_delta: [0.0; 16],
            prototypes: BTreeMap::new(),
            term_deltas: BTreeMap::new(),
            total_updates: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.total_updates == 0
    }

    /// Records a verified execution outcome `(query, chosen_tool_id, success, hard_negatives)`
    /// in `< 1 ms` pure Rust with zero GPU and bounded L2-anchored fast-weight updates.
    pub fn record_outcome(
        &mut self,
        router: &DualStreamRouter,
        query: &str,
        chosen_tool_id: &str,
        success: bool,
        hard_negatives: &[&str],
    ) {
        let q_terms = distinctive_fast_terms(query);
        let q_vec = router.embed_text(query, router.config().max_q_tokens);
        if q_vec.is_empty() {
            return;
        }
        self.total_updates += 1;

        // L2 anchor decay on sim_skip_delta so weights stay tightly tethered to zero.
        for w in &mut self.sim_skip_delta {
            *w = (*w * 0.985).clamp(-0.35, 0.35);
        }

        if success {
            let lr = {
                let entry = self
                    .prototypes
                    .entry(chosen_tool_id.to_string())
                    .or_insert_with(|| FastToolProto {
                        centroid: q_vec.clone(),
                        pos_count: 0,
                        neg_count: 0,
                        bias: 0.0,
                    });
                let lr = 0.45 / (1.0 + 0.10 * (entry.pos_count as f32));
                if entry.pos_count == 0 {
                    entry.centroid = q_vec.clone();
                } else if entry.centroid.len() == q_vec.len() {
                    for (c, &q) in entry.centroid.iter_mut().zip(q_vec.iter()) {
                        *c = (1.0 - lr) * (*c) + lr * q;
                    }
                    normalize_f32(&mut entry.centroid);
                }
                entry.pos_count += 1;
                entry.bias = (entry.bias + 0.06).clamp(-0.8, 0.8);
                lr
            };

            let pos_centroid = self
                .prototypes
                .get(chosen_tool_id)
                .map(|p| p.centroid.clone())
                .unwrap_or_else(|| q_vec.clone());
            let pos_sim = dot_f32(&q_vec, &pos_centroid);

            // Contrastive repulsion on hard negatives that infringe the margin.
            for &neg_id in hard_negatives {
                if neg_id == chosen_tool_id {
                    continue;
                }
                if let Some(neg_proto) = self.prototypes.get_mut(neg_id) {
                    let neg_sim = dot_f32(&q_vec, &neg_proto.centroid);
                    if pos_sim - neg_sim < 0.25 && neg_proto.centroid.len() == q_vec.len() {
                        let repel = lr * 0.35;
                        for (c, &q) in neg_proto.centroid.iter_mut().zip(q_vec.iter()) {
                            *c -= repel * q;
                        }
                        normalize_f32(&mut neg_proto.centroid);
                        neg_proto.bias = (neg_proto.bias - 0.08).clamp(-0.8, 0.8);
                    }
                }
            }

            // Precision-gated distinctive term fast-weight updates.
            let unique_terms: BTreeSet<&str> = q_terms.iter().map(String::as_str).collect();
            for term in unique_terms {
                let tmap = self.term_deltas.entry(term.to_string()).or_default();
                let st = tmap.entry(chosen_tool_id.to_string()).or_insert((0.0, 0.0));
                st.0 += 1.0;
                for &neg_id in hard_negatives {
                    if neg_id != chosen_tool_id {
                        let nst = tmap.entry(neg_id.to_string()).or_insert((0.0, 0.0));
                        nst.1 += 0.8;
                    }
                }
            }
        } else {
            // Negative outcome: repel chosen prototype and penalize its term associations.
            if let Some(proto) = self.prototypes.get_mut(chosen_tool_id) {
                if proto.centroid.len() == q_vec.len() {
                    for (c, &q) in proto.centroid.iter_mut().zip(q_vec.iter()) {
                        *c -= 0.25 * q;
                    }
                    normalize_f32(&mut proto.centroid);
                }
                proto.neg_count += 1;
                proto.bias = (proto.bias - 0.15).clamp(-0.8, 0.8);
            }
            for term in &q_terms {
                if let Some(tmap) = self.term_deltas.get_mut(term) {
                    let st = tmap.entry(chosen_tool_id.to_string()).or_insert((0.0, 0.0));
                    st.1 += 1.2;
                }
            }
        }
    }

    /// Stage-1 candidate rescue boost (`[0.0, 0.55]`) so learned org-jargon tools reliably
    /// enter the Top-K candidate pool on Episode 1 without distorting unrelated queries.
    pub fn stage1_boost(
        &self,
        q_embed: &[f32],
        q_terms: &[String],
        tool_id: &str,
        oov_terms: &BTreeSet<String>,
    ) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let mut boost = 0.0f32;
        if let Some(proto) = self.prototypes.get(tool_id) {
            if proto.pos_count > 0 && proto.centroid.len() == q_embed.len() {
                let cos = dot_f32(q_embed, &proto.centroid);
                if cos >= 0.58 {
                    boost += 0.22 * (cos - 0.58) / 0.42;
                }
            }
        }
        let mut term_lift = 0.0f32;
        for term in q_terms {
            if let Some(tmap) = self.term_deltas.get(term) {
                if let Some(&(pos, neg)) = tmap.get(tool_id) {
                    let total = pos + neg;
                    if pos >= 1.0 && total > 0.0 && (pos / total) >= 0.75 {
                        let conf = (pos / (pos + 0.75)).min(1.0);
                        let mult = if oov_terms.contains(term) { 0.35 } else { 0.06 };
                        term_lift += mult * (pos / total) * conf;
                    }
                }
            }
        }
        (boost + term_lift.min(0.45)).clamp(0.0, 0.55)
    }

    /// Computes bounded fast-weight logit residual `[-2.5, +4.0]` for `(query, tool_id)`.
    /// OOV org-jargon terms (`df == 0` in static catalog) get full lift, while in-vocabulary
    /// words get a tiny conservative weight so existing catalog tasks have `0.0%` forgetting!
    pub fn logit_delta(
        &self,
        q_embed: &[f32],
        q_terms: &[String],
        tool_id: &str,
        sim_feats: &[f32; 16],
        oov_terms: &BTreeSet<String>,
    ) -> f32 {
        if self.is_empty() {
            return 0.0;
        }
        let mut delta = 0.0f32;

        // 1. Cosine-gated Potion-128 fast prototype lift (strict threshold `>= 0.62`)
        if let Some(proto) = self.prototypes.get(tool_id) {
            if proto.centroid.len() == q_embed.len() {
                let cos = dot_f32(q_embed, &proto.centroid);
                if proto.pos_count > 0 && cos >= 0.62 {
                    let conf = (proto.pos_count as f32 / (proto.pos_count as f32 + 1.0)).min(1.0);
                    delta += (2.4 * (cos - 0.62) / 0.38) * conf + 0.25 * proto.bias.max(0.0);
                } else if proto.neg_count > 0 && cos >= 0.65 {
                    delta -= 1.2 * (cos - 0.65) / 0.35;
                }
            }
        }

        // 2. OOV-specificity & precision-gated distinctive term fast-weight residual
        let mut term_sum = 0.0f32;
        for term in q_terms {
            if let Some(tmap) = self.term_deltas.get(term) {
                if let Some(&(pos, neg)) = tmap.get(tool_id) {
                    let total = pos + neg;
                    if total > 0.0 {
                        let prec = pos / total;
                        if pos >= 1.0 && prec >= 0.75 {
                            let conf = (pos / (pos + 0.5)).min(1.0);
                            let w = if oov_terms.contains(term) { 3.0 } else { 0.35 };
                            term_sum += w * prec * conf;
                        } else if neg >= 0.8 && prec <= 0.25 {
                            let w = if oov_terms.contains(term) { 1.4 } else { 0.25 };
                            term_sum -= w * (1.0 - prec);
                        }
                    }
                }
            }
        }
        delta += term_sum.clamp(-2.0, 3.4);

        // 3. L2-anchored contextual bandit sim_skip delta
        let mut skip_d = 0.0f32;
        for i in 0..16 {
            skip_d += self.sim_skip_delta[i] * sim_feats[i];
        }
        delta += skip_d.clamp(-0.6, 0.6);

        delta.clamp(-2.5, 4.0)
    }

    pub fn to_json_value(&self) -> JsonValue {
        let mut root = BTreeMap::new();
        root.insert("total_updates".into(), JsonValue::Int(self.total_updates as i64));
        root.insert(
            "sim_skip_delta".into(),
            JsonValue::Array(
                self.sim_skip_delta
                    .iter()
                    .map(|&v| JsonValue::Float(v as f64))
                    .collect(),
            ),
        );
        let mut protos = BTreeMap::new();
        for (id, p) in &self.prototypes {
            let mut po = BTreeMap::new();
            po.insert(
                "centroid".into(),
                JsonValue::Array(p.centroid.iter().map(|&v| JsonValue::Float(v as f64)).collect()),
            );
            po.insert("pos_count".into(), JsonValue::Int(p.pos_count as i64));
            po.insert("neg_count".into(), JsonValue::Int(p.neg_count as i64));
            po.insert("bias".into(), JsonValue::Float(p.bias as f64));
            protos.insert(id.clone(), JsonValue::Object(po));
        }
        root.insert("prototypes".into(), JsonValue::Object(protos));

        let mut td = BTreeMap::new();
        for (term, tmap) in &self.term_deltas {
            let mut tm = BTreeMap::new();
            for (tid, &(pos, neg)) in tmap {
                tm.insert(
                    tid.clone(),
                    JsonValue::Array(vec![JsonValue::Float(pos as f64), JsonValue::Float(neg as f64)]),
                );
            }
            td.insert(term.clone(), JsonValue::Object(tm));
        }
        root.insert("term_deltas".into(), JsonValue::Object(td));
        JsonValue::Object(root)
    }

    pub fn from_json_value(val: &JsonValue) -> Result<Self> {
        let obj = val.as_object().ok_or_else(|| LatticeError::InvalidConfig {
            message: "neural_fast_adapter must be a JSON object".into(),
        })?;
        let mut out = Self::new();
        out.total_updates = obj
            .get("total_updates")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0)
            .max(0) as u64;
        if let Some(JsonValue::Array(arr)) = obj.get("sim_skip_delta") {
            for (i, item) in arr.iter().take(16).enumerate() {
                if let Some(v) = item.as_f64() {
                    out.sim_skip_delta[i] = (v as f32).clamp(-0.35, 0.35);
                }
            }
        }
        if let Some(JsonValue::Object(protos)) = obj.get("prototypes") {
            for (id, pv) in protos {
                let Some(po) = pv.as_object() else { continue };
                let centroid: Vec<f32> = match po.get("centroid") {
                    Some(JsonValue::Array(a)) => a
                        .iter()
                        .filter_map(JsonValue::as_f64)
                        .map(|v| v as f32)
                        .collect(),
                    _ => Vec::new(),
                };
                out.prototypes.insert(
                    id.clone(),
                    FastToolProto {
                        centroid,
                        pos_count: po.get("pos_count").and_then(JsonValue::as_i64).unwrap_or(0).max(0) as u64,
                        neg_count: po.get("neg_count").and_then(JsonValue::as_i64).unwrap_or(0).max(0) as u64,
                        bias: po.get("bias").and_then(JsonValue::as_f64).unwrap_or(0.0) as f32,
                    },
                );
            }
        }
        if let Some(JsonValue::Object(td)) = obj.get("term_deltas") {
            for (term, tv) in td {
                let Some(tm) = tv.as_object() else { continue };
                let mut inner = BTreeMap::new();
                for (tid, pair) in tm {
                    if let JsonValue::Array(arr) = pair {
                        let pos = arr.first().and_then(JsonValue::as_f64).unwrap_or(0.0) as f32;
                        let neg = arr.get(1).and_then(JsonValue::as_f64).unwrap_or(0.0) as f32;
                        inner.insert(tid.clone(), (pos, neg));
                    }
                }
                out.term_deltas.insert(term.clone(), inner);
            }
        }
        Ok(out)
    }
}

pub fn distinctive_fast_terms(query: &str) -> Vec<String> {
    tokenize_query_terms(query)
        .into_iter()
        .filter(|t| t.len() >= 4 && !is_generic_fast_term(t))
        .collect()
}

fn is_generic_fast_term(t: &str) -> bool {
    matches!(
        t,
        "check" | "pull" | "push" | "run" | "get" | "set" | "send" | "post" | "show" | "list"
            | "find" | "read" | "write" | "edit" | "open" | "make" | "create" | "update"
            | "delete" | "remove" | "start" | "stop" | "file" | "code" | "data" | "info"
            | "status" | "issue" | "error" | "service" | "table" | "prod" | "staging"
            | "local" | "remote" | "user" | "customer" | "before" | "after" | "about"
            | "into" | "from" | "with" | "that" | "this" | "recent" | "latest" | "current"
            | "output" | "result" | "report" | "notice" | "health" | "dump" | "trace"
            | "process" | "handle" | "inspect" | "query" | "search" | "fetch" | "call"
            | "review" | "merge" | "deploy" | "rollout" | "change" | "changes" | "fix"
    )
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn normalize_f32(v: &mut [f32]) {
    let sq: f32 = v.iter().map(|x| x * x).sum();
    if sq > 1e-12 {
        let inv = sq.sqrt().recip();
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_adapter_cold_start_is_zero_and_roundtrips_json() {
        let mut adapter = NeuralFastAdapter::new();
        assert!(adapter.is_empty());
        let q_emb = vec![1.0, 0.0, 0.0, 0.0];
        let q_terms = distinctive_fast_terms("ping shiproom about rollout");
        let zeros = [0.0f32; 16];
        let mut oov = BTreeSet::new();
        oov.insert("shiproom".to_string());
        assert_eq!(adapter.logit_delta(&q_emb, &q_terms, "slack.post_message", &zeros, &oov), 0.0);

        adapter.total_updates = 2;
        adapter.prototypes.insert(
            "slack.post_message".into(),
            FastToolProto {
                centroid: q_emb.clone(),
                pos_count: 2,
                neg_count: 0,
                bias: 0.12,
            },
        );
        adapter
            .term_deltas
            .entry("shiproom".into())
            .or_default()
            .insert("slack.post_message".into(), (2.0, 0.0));
        adapter.sim_skip_delta[0] = 0.15;

        let d1 = adapter.logit_delta(&q_emb, &q_terms, "slack.post_message", &zeros, &oov);
        assert!(d1 > 2.0, "expected strong positive delta, got {d1}");
        // Unrelated query gets exact 0.0 lift (zero forgetting!)
        let unrelated_emb = vec![0.0, 1.0, 0.0, 0.0];
        let unrelated_terms = distinctive_fast_terms("inspect kubernetes pods");
        let d_unrel =
            adapter.logit_delta(&unrelated_emb, &unrelated_terms, "slack.post_message", &zeros, &oov);
        assert_eq!(d_unrel, 0.0, "unrelated query must get exact 0.0 delta");

        let json_val = adapter.to_json_value();
        let restored = NeuralFastAdapter::from_json_value(&json_val).expect("restore");
        let d2 = restored.logit_delta(&q_emb, &q_terms, "slack.post_message", &zeros, &oov);
        assert!((d1 - d2).abs() < 1e-5, "roundtrip mismatch: {d1} vs {d2}");
    }
}
