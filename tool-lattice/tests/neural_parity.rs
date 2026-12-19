use std::fs;
use std::path::Path;

use tool_lattice::json_parse::parse_json;
use tool_lattice::neural_router::NeuralDecisionRouter;
use tool_lattice::types::JsonValue;

#[test]
fn rust_matches_pytorch_tld1_quantized_outputs() {
    let tld_path = Path::new("/tmp/tld_parity/model_q4.tld");
    let ref_path = Path::new("/tmp/tld_parity/ref.json");
    if !tld_path.exists() || !ref_path.exists() {
        return;
    }

    let router = NeuralDecisionRouter::from_tld_file(tld_path).expect("load TLD1");
    let raw = fs::read_to_string(ref_path).expect("read ref.json");
    let v = parse_json(&raw).expect("parse ref.json");
    let obj = v.as_object().expect("object");

    let query = obj.get("query").and_then(JsonValue::as_str).unwrap();
    let cands: Vec<&str> = match obj.get("cands") {
        Some(JsonValue::Array(a)) => a.iter().filter_map(JsonValue::as_str).collect(),
        _ => Vec::new(),
    };
    let world: Vec<&str> = match obj.get("world") {
        Some(JsonValue::Array(a)) => a.iter().filter_map(JsonValue::as_str).collect(),
        _ => Vec::new(),
    };
    let get_f32s = |k: &str| -> Vec<f32> {
        match obj.get(k) {
            Some(JsonValue::Array(a)) => a
                .iter()
                .filter_map(|x| match x {
                    JsonValue::Float(f) => Some(*f as f32),
                    JsonValue::Int(i) => Some(*i as f32),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let get_f32 = |k: &str| -> f32 {
        match obj.get(k) {
            Some(JsonValue::Float(f)) => *f as f32,
            Some(JsonValue::Int(i)) => *i as f32,
            _ => 0.0,
        }
    };

    let full = router.decide(query, &cands, &world, false);
    let fast = router.decide(query, &cands, &world, true);

    let ref_full_t = get_f32s("full_tool_probs");
    let ref_full_m = get_f32s("full_mode_probs");
    let ref_fast_t = get_f32s("fast_tool_probs");

    let mut max_diff = 0.0f32;
    for (a, b) in full.tool_probs.iter().zip(ref_full_t.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    max_diff = max_diff.max((full.abstain_prob - get_f32("full_abstain_prob")).abs());
    max_diff = max_diff.max((full.guard_prob - get_f32("full_guard_prob")).abs());
    for (a, b) in full.mode_probs.iter().zip(ref_full_m.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    for (a, b) in fast.tool_probs.iter().zip(ref_fast_t.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    max_diff = max_diff.max((fast.abstain_prob - get_f32("fast_abstain_prob")).abs());

    eprintln!(
        "PyTorch <-> Pure-Rust INT4 parity max_abs_diff = {:.6}\n  Rust full_tool={:?} vs PyTorch={:?}\n  Rust full_abs={:.6} guard={:.6} fast_tool={:?}",
        max_diff, full.tool_probs, ref_full_t, full.abstain_prob, full.guard_prob, fast.tool_probs
    );
    assert!(
        max_diff < 5e-3,
        "PyTorch vs Pure-Rust parity drift too large: {max_diff}"
    );
}

#[test]
fn rust_matches_pytorch_tld2_dual_stream_outputs() {
    let tld_path = Path::new("/tmp/tld2_parity/model_v4_q4.tld");
    let ref_path = Path::new("/tmp/tld2_parity/ref.json");
    if !tld_path.exists() || !ref_path.exists() {
        return;
    }

    let router = tool_lattice::dual_stream_router::DualStreamRouter::from_tld_file(tld_path)
        .expect("load TLD2");
    let raw = fs::read_to_string(ref_path).expect("read ref.json");
    let v = parse_json(&raw).expect("parse ref.json");
    let obj = v.as_object().expect("object");

    let query = obj.get("query").and_then(JsonValue::as_str).unwrap();
    let cands: Vec<&str> = match obj.get("cands") {
        Some(JsonValue::Array(a)) => a.iter().filter_map(JsonValue::as_str).collect(),
        _ => Vec::new(),
    };
    let get_f32s = |k: &str| -> Vec<f32> {
        match obj.get(k) {
            Some(JsonValue::Array(a)) => a
                .iter()
                .filter_map(|x| match x {
                    JsonValue::Float(f) => Some(*f as f32),
                    JsonValue::Int(i) => Some(*i as f32),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        }
    };
    let get_f32 = |k: &str| -> f32 {
        match obj.get(k) {
            Some(JsonValue::Float(f)) => *f as f32,
            Some(JsonValue::Int(i)) => *i as f32,
            _ => 0.0,
        }
    };

    let dec = router.decide(query, &cands);
    let ref_t = get_f32s("tool_probs");
    let ref_m = get_f32s("mode_probs");

    let mut max_diff = 0.0f32;
    for (a, b) in dec.tool_probs.iter().zip(ref_t.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }
    max_diff = max_diff.max((dec.abstain_prob - get_f32("abstain_prob")).abs());
    max_diff = max_diff.max((dec.guard_prob - get_f32("guard_prob")).abs());
    for (a, b) in dec.mode_probs.iter().zip(ref_m.iter()) {
        max_diff = max_diff.max((a - b).abs());
    }

    eprintln!(
        "PyTorch <-> Pure-Rust TLD2 v4 parity max_abs_diff = {:.6}\n  Rust tool={:?} vs PyTorch={:?}\n  Rust abs={:.6} guard={:.6}",
        max_diff, dec.tool_probs, ref_t, dec.abstain_prob, dec.guard_prob
    );
    assert!(
        max_diff < 5e-3,
        "PyTorch vs Pure-Rust TLD2 parity drift too large: {max_diff}"
    );
}
