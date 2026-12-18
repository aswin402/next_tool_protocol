//! Zero-dependency pure-Rust HTTP/1.1 client built directly on `std::net::TcpStream`.
//!
//! Shared across:
//! - Live Ollama / OpenAI-compatible SLM/LLM evaluation (`src/live_eval.rs`)
//! - Live MCP Streamable HTTP 2025-03-26 transport (`src/mcp.rs`, JSON + SSE frames)
//! - Proxy-free UTCP direct HTTP tool execution (`src/utcp.rs`)

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use crate::error::{LatticeError, Result};

/// Parsed `http://host:port/path?query` endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttpUrl {
    pub host_port: String,
    pub host_header: String,
    pub path_and_query: String,
}

/// Parses an HTTP URL (`http://127.0.0.1:8080/mcp` or `127.0.0.1:11434/api/chat`).
pub fn parse_http_url(raw: &str) -> Result<ParsedHttpUrl> {
    let trimmed = raw.trim();
    if trimmed.starts_with("https://") {
        return Err(LatticeError::InvalidConfig {
            message: format!(
                "zero-dependency core HTTP client supports plain http:// (use a local TLS proxy for https://): {trimmed}"
            ),
        });
    }
    let without_scheme = trimmed.strip_prefix("http://").unwrap_or(trimmed);
    let (authority, path_and_query) = match without_scheme.find('/') {
        Some(idx) => (&without_scheme[..idx], &without_scheme[idx..]),
        None => (without_scheme, "/"),
    };
    if authority.is_empty() {
        return Err(LatticeError::InvalidConfig {
            message: format!("empty HTTP host in URL '{raw}'"),
        });
    }
    let host_port = if authority.contains(':') {
        authority.to_string()
    } else {
        format!("{authority}:80")
    };
    Ok(ParsedHttpUrl {
        host_port,
        host_header: authority.to_string(),
        path_and_query: path_and_query.to_string(),
    })
}

/// Raw HTTP/1.1 response with normalized lowercase header keys and wall latency.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status_code: u16,
    pub headers: BTreeMap<String, String>,
    pub body: String,
    pub wall_ms: f64,
}

impl HttpResponse {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .get(&name.to_ascii_lowercase())
            .map(String::as_str)
    }

    pub fn is_sse(&self) -> bool {
        self.header("content-type")
            .map(|ct| ct.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false)
    }
}

/// Executes a synchronous HTTP/1.1 request (`GET`, `POST`, `PUT`, `DELETE`).
pub fn http_request(
    method: &str,
    url: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
    read_timeout_secs: u64,
) -> Result<HttpResponse> {
    let parsed = parse_http_url(url)?;
    let t0 = Instant::now();

    let mut stream =
        TcpStream::connect(&parsed.host_port).map_err(|e| LatticeError::ExecutionFailed {
            tool_id: "http".into(),
            message: format!("failed to connect to {}: {e}", parsed.host_port),
        })?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(read_timeout_secs)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let body_bytes = body.unwrap_or("").as_bytes();
    let mut req = format!(
        "{method} {} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
        parsed.path_and_query, parsed.host_header
    );
    let mut has_content_type = false;
    for (k, v) in extra_headers {
        if k.eq_ignore_ascii_case("content-type") {
            has_content_type = true;
        }
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if body.is_some() {
        if !has_content_type {
            req.push_str("Content-Type: application/json\r\n");
        }
        req.push_str(&format!("Content-Length: {}\r\n", body_bytes.len()));
    }
    req.push_str("\r\n");

    let mut wire = req.into_bytes();
    if !body_bytes.is_empty() {
        wire.extend_from_slice(body_bytes);
    }

    stream
        .write_all(&wire)
        .map_err(|e| LatticeError::ExecutionFailed {
            tool_id: "http".into(),
            message: format!("HTTP write failed: {e}"),
        })?;

    let mut raw = Vec::new();
    stream
        .read_to_end(&mut raw)
        .map_err(|e| LatticeError::ExecutionFailed {
            tool_id: "http".into(),
            message: format!("HTTP read failed: {e}"),
        })?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1_000.0;

    let raw_str = String::from_utf8_lossy(&raw);
    let Some((head, body_part)) = raw_str.split_once("\r\n\r\n") else {
        return Err(LatticeError::ExecutionFailed {
            tool_id: "http".into(),
            message: "malformed HTTP response (missing header separator)".into(),
        });
    };

    let mut lines = head.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);

    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let decoded_body = if headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false)
    {
        decode_chunked(body_part)
    } else {
        body_part.to_string()
    };

    Ok(HttpResponse {
        status_code,
        headers,
        body: decoded_body,
        wall_ms,
    })
}

/// Convenience JSON `POST` helper (`http://{host}{path}`).
pub fn http_post_json(host: &str, path: &str, body: &str) -> Result<String> {
    let clean_host = host
        .trim_start_matches("http://")
        .trim_end_matches('/');
    let url = format!("http://{clean_host}{path}");
    let resp = http_request(
        "POST",
        &url,
        &[("Content-Type", "application/json")],
        Some(body),
        120,
    )?;
    Ok(resp.body)
}

/// Extracts all `data:` payload lines from a `text/event-stream` (SSE) response body
/// (used by MCP Streamable HTTP 2025-03-26 servers returning SSE-wrapped JSON-RPC).
pub fn extract_sse_data_events(sse_body: &str) -> Vec<String> {
    let mut events = Vec::new();
    let mut current = Vec::new();

    for raw_line in sse_body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if !current.is_empty() {
                events.push(current.join("\n"));
                current.clear();
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            current.push(rest.trim_start().to_string());
        }
    }
    if !current.is_empty() {
        events.push(current.join("\n"));
    }
    events
}

/// RFC 3986 percent-encoding for URL path segments and query values.
pub fn url_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for &b in input.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn decode_chunked(input: &str) -> String {
    let mut out = String::new();
    let mut rest = input;
    while let Some((size_line, after_size)) = rest.split_once("\r\n") {
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16).unwrap_or(0);
        if size == 0 {
            break;
        }
        if after_size.len() < size {
            out.push_str(after_size);
            break;
        }
        out.push_str(&after_size[..size]);
        rest = after_size[size..].trim_start_matches("\r\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_http_url_and_encodes_query_values() {
        let u = parse_http_url("http://127.0.0.1:8080/api/v1/weather?city=Tokyo");
        assert!(u.is_ok());
        if let Ok(parsed) = u {
            assert_eq!(parsed.host_port, "127.0.0.1:8080");
            assert_eq!(parsed.path_and_query, "/api/v1/weather?city=Tokyo");
        }
        assert_eq!(url_encode("New York/East"), "New%20York%2FEast");
    }

    #[test]
    fn extracts_sse_json_rpc_data_frames() {
        let sse = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"ok\":true}}\n\n";
        let frames = extract_sse_data_events(sse);
        assert_eq!(frames.len(), 1);
        assert!(frames[0].contains("\"jsonrpc\":\"2.0\""));
    }
}
