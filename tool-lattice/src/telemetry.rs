//! Zero-Dependency OpenTelemetry OTLP/HTTP JSON Trace Exporter (`v0.0.8`).
//!
//! Produces standards-compliant OTLP/JSON (`POST /v1/traces` — `resourceSpans[].scopeSpans[].spans[]`)
//! matching the OpenTelemetry proto3-JSON specification with ZERO external crates:
//! - Deterministic 128-bit `traceId` (32 hex chars) & 64-bit `spanId` (16 hex chars)
//! - Exact proto3-JSON `AnyValue` attribute encoding (`stringValue`, `intValue`, `boolValue`, `doubleValue`)
//! - 100% WASM-native serializer + native `flush_http` exporter over `src/http_client.rs`.

use std::collections::BTreeMap;

use crate::crypto::sha256_hex;
use crate::types::JsonValue;

pub const TELEMETRY_VERSION: &str = "0.0.8";

#[derive(Debug, Clone)]
pub enum OtelAttrValue {
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
}

impl OtelAttrValue {
    fn to_otlp_any_value(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        match self {
            Self::Str(s) => {
                m.insert("stringValue".into(), JsonValue::Str(s.clone()));
            }
            Self::Int(n) => {
                // OTLP proto3-JSON encodes int64 as decimal string.
                m.insert("intValue".into(), JsonValue::Str(n.to_string()));
            }
            Self::Float(x) => {
                m.insert("doubleValue".into(), JsonValue::Float(*x));
            }
            Self::Bool(b) => {
                m.insert("boolValue".into(), JsonValue::Bool(*b));
            }
        }
        JsonValue::Object(m)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtelStatusCode {
    Unset = 0,
    Ok = 1,
    Error = 2,
}

#[derive(Debug, Clone)]
pub struct OtelSpan {
    pub trace_id: String,
    pub span_id: String,
    pub parent_span_id: Option<String>,
    pub name: String,
    pub start_time_unix_nano: u128,
    pub end_time_unix_nano: u128,
    pub status: OtelStatusCode,
    pub status_message: Option<String>,
    pub attributes: BTreeMap<String, OtelAttrValue>,
}

impl OtelSpan {
    pub fn to_otlp_json(&self) -> JsonValue {
        let mut m = BTreeMap::new();
        m.insert("traceId".into(), JsonValue::Str(self.trace_id.clone()));
        m.insert("spanId".into(), JsonValue::Str(self.span_id.clone()));
        if let Some(parent) = &self.parent_span_id {
            m.insert("parentSpanId".into(), JsonValue::Str(parent.clone()));
        }
        m.insert("name".into(), JsonValue::Str(self.name.clone()));
        // SPAN_KIND_INTERNAL = 1
        m.insert("kind".into(), JsonValue::Int(1));
        m.insert(
            "startTimeUnixNano".into(),
            JsonValue::Str(self.start_time_unix_nano.to_string()),
        );
        m.insert(
            "endTimeUnixNano".into(),
            JsonValue::Str(self.end_time_unix_nano.to_string()),
        );

        let attrs: Vec<JsonValue> = self
            .attributes
            .iter()
            .map(|(k, v)| {
                let mut kv = BTreeMap::new();
                kv.insert("key".into(), JsonValue::Str(k.clone()));
                kv.insert("value".into(), v.to_otlp_any_value());
                JsonValue::Object(kv)
            })
            .collect();
        m.insert("attributes".into(), JsonValue::Array(attrs));

        let mut st = BTreeMap::new();
        st.insert("code".into(), JsonValue::Int(self.status as i64));
        if let Some(msg) = &self.status_message {
            st.insert("message".into(), JsonValue::Str(msg.clone()));
        }
        m.insert("status".into(), JsonValue::Object(st));
        JsonValue::Object(m)
    }
}

/// Pure-Rust OTLP/JSON span collector & optional HTTP exporter.
#[derive(Debug, Clone)]
pub struct OtlpTraceCollector {
    service_name: String,
    session_trace_id: String,
    span_seq: u64,
    spans: Vec<OtelSpan>,
    exported_count: u64,
    #[cfg(not(target_arch = "wasm32"))]
    endpoint_url: Option<String>,
}

impl Default for OtlpTraceCollector {
    fn default() -> Self {
        Self::new("tool-lattice")
    }
}

impl OtlpTraceCollector {
    pub fn new(service_name: &str) -> Self {
        let trace_seed = format!("tl-trace|{service_name}|{}", current_unix_nanos(0));
        let trace_id = sha256_hex(&trace_seed)[..32].to_string();
        Self {
            service_name: service_name.to_string(),
            session_trace_id: trace_id,
            span_seq: 0,
            spans: Vec::new(),
            exported_count: 0,
            #[cfg(not(target_arch = "wasm32"))]
            endpoint_url: None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint_url = Some(url.into());
        self
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn endpoint_url(&self) -> Option<&str> {
        self.endpoint_url.as_deref()
    }

    /// Records a completed OpenTelemetry span with typed semantic attributes.
    pub fn record_span(
        &mut self,
        name: &str,
        duration_ns: u128,
        status: OtelStatusCode,
        status_message: Option<String>,
        attributes: Vec<(&str, OtelAttrValue)>,
    ) -> &OtelSpan {
        self.span_seq += 1;
        let end_ns = current_unix_nanos(self.span_seq);
        let start_ns = end_ns.saturating_sub(duration_ns);
        let span_seed = format!("{}|{}|{}", self.session_trace_id, self.span_seq, name);
        let span_id = sha256_hex(&span_seed)[..16].to_string();

        let mut attr_map = BTreeMap::new();
        for (k, v) in attributes {
            attr_map.insert(k.to_string(), v);
        }

        self.spans.push(OtelSpan {
            trace_id: self.session_trace_id.clone(),
            span_id,
            parent_span_id: None,
            name: name.to_string(),
            start_time_unix_nano: start_ns,
            end_time_unix_nano: end_ns,
            status,
            status_message,
            attributes: attr_map,
        });
        &self.spans[self.spans.len() - 1]
    }

    pub fn buffered_len(&self) -> usize {
        self.spans.len()
    }

    pub fn exported_count(&self) -> u64 {
        self.exported_count
    }

    /// Serializes all buffered spans into standard OTLP/JSON (`resourceSpans[]`).
    pub fn to_otlp_json(&self) -> JsonValue {
        let mut res_attrs = Vec::new();
        for (k, v) in [
            ("service.name", self.service_name.as_str()),
            ("service.version", TELEMETRY_VERSION),
        ] {
            let mut kv = BTreeMap::new();
            kv.insert("key".into(), JsonValue::Str(k.to_string()));
            kv.insert(
                "value".into(),
                OtelAttrValue::Str(v.to_string()).to_otlp_any_value(),
            );
            res_attrs.push(JsonValue::Object(kv));
        }
        let mut resource = BTreeMap::new();
        resource.insert("attributes".into(), JsonValue::Array(res_attrs));

        let mut scope = BTreeMap::new();
        scope.insert("name".into(), JsonValue::Str("tool-lattice.telemetry".into()));
        scope.insert("version".into(), JsonValue::Str(TELEMETRY_VERSION.into()));

        let spans_arr: Vec<JsonValue> = self.spans.iter().map(OtelSpan::to_otlp_json).collect();

        let mut scope_span = BTreeMap::new();
        scope_span.insert("scope".into(), JsonValue::Object(scope));
        scope_span.insert("spans".into(), JsonValue::Array(spans_arr));

        let mut resource_span = BTreeMap::new();
        resource_span.insert("resource".into(), JsonValue::Object(resource));
        resource_span.insert(
            "scopeSpans".into(),
            JsonValue::Array(vec![JsonValue::Object(scope_span)]),
        );

        let mut root = BTreeMap::new();
        root.insert(
            "resourceSpans".into(),
            JsonValue::Array(vec![JsonValue::Object(resource_span)]),
        );
        JsonValue::Object(root)
    }

    /// Flushes all buffered spans to an OTLP/HTTP JSON endpoint (`POST /v1/traces`)
    /// using our zero-dependency HTTP/1.1 client.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn flush_http(&mut self, override_url: Option<&str>) -> crate::error::Result<usize> {
        let target = override_url
            .or(self.endpoint_url.as_deref())
            .ok_or_else(|| crate::error::LatticeError::InvalidConfig {
                message: "no OTLP endpoint configured".into(),
            })?;
        let count = self.spans.len();
        if count == 0 {
            return Ok(0);
        }
        let payload = self.to_otlp_json().to_canonical_json();
        let resp = crate::http_client::http_request(
            "POST",
            target,
            &[("Content-Type", "application/json")],
            Some(&payload),
            10,
        )?;
        if resp.status_code >= 400 {
            return Err(crate::error::LatticeError::ExecutionFailed {
                tool_id: "otlp".into(),
                message: format!("OTLP collector returned HTTP {}: {}", resp.status_code, resp.body),
            });
        }
        self.exported_count += count as u64;
        self.spans.clear();
        Ok(count)
    }
}

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn current_unix_nanos(_seq: u64) -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn current_unix_nanos(seq: u64) -> u128 {
    1_766_000_000_000_000_000u128 + (seq as u128) * 1_000_000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otlp_json_matches_opentelemetry_v1_traces_schema() {
        let mut collector = OtlpTraceCollector::new("tool-lattice-test");
        collector.record_span(
            "tool_lattice.plan_turn",
            450_000,
            OtelStatusCode::Ok,
            None,
            vec![
                ("tool_lattice.compact_tokens", OtelAttrValue::Int(158)),
                ("tool_lattice.kv_cache_hit", OtelAttrValue::Bool(true)),
            ],
        );

        let otlp = collector.to_otlp_json().to_canonical_json();
        assert!(otlp.contains("\"resourceSpans\""));
        assert!(otlp.contains("\"scopeSpans\""));
        assert!(otlp.contains("\"tool_lattice.plan_turn\""));
        assert!(otlp.contains("\"intValue\":\"158\""));
        assert!(otlp.contains("\"boolValue\":true"));
        assert_eq!(collector.spans[0].trace_id.len(), 32);
        assert_eq!(collector.spans[0].span_id.len(), 16);
    }
}
