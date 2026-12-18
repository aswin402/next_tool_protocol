//! Pure-Rust, zero-dependency RFC 8259 JSON parser into `crate::types::JsonValue`.
//!
//! Enables live HTTP/JSON communication with Ollama, vLLM, and OpenAI-compatible
//! model endpoints without pulling in external crate dependencies.

use std::collections::BTreeMap;

use crate::error::{LatticeError, Result};
use crate::types::JsonValue;

/// Parses a complete UTF-8 JSON document strictly according to RFC 8259.
pub fn parse_json(input: &str) -> Result<JsonValue> {
    let mut parser = JsonParser::new(input, false);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(LatticeError::InvalidConfig {
            message: format!("trailing characters after JSON at byte {}", parser.pos),
        });
    }
    Ok(val)
}

/// Parses a JSON value leniently (tolerates SLM regex escapes like `\s`/`\.`,
/// single-quoted strings, and trailing commas before `}` or `]`).
pub fn parse_json_lenient(input: &str) -> Result<JsonValue> {
    let mut parser = JsonParser::new(input, true);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(LatticeError::InvalidConfig {
            message: format!("trailing characters after JSON at byte {}", parser.pos),
        });
    }
    Ok(val)
}

/// Parses a single lenient JSON value prefix from `input`, returning `(value, bytes_consumed)`.
pub fn parse_json_prefix_lenient(input: &str) -> Result<(JsonValue, usize)> {
    let mut parser = JsonParser::new(input, true);
    let val = parser.parse_value()?;
    Ok((val, parser.pos))
}

/// Extracts and parses the first balanced JSON object `{ ... }` embedded in prose
/// or markdown code fences (tries strict RFC 8259 first, then lenient SLM mode).
pub fn extract_first_json_object(text: &str) -> Option<JsonValue> {
    let bytes = text.as_bytes();
    for lenient in [false, true] {
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                let mut parser = JsonParser::new(&text[i..], lenient);
                if let Ok(val @ JsonValue::Object(_)) = parser.parse_value() {
                    return Some(val);
                }
            }
            i += 1;
        }
    }
    None
}

struct JsonParser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    lenient: bool,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a str, lenient: bool) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            lenient,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn err(&self, msg: &str) -> LatticeError {
        LatticeError::InvalidConfig {
            message: format!("JSON parse error at byte {}: {msg}", self.pos),
        }
    }

    fn parse_value(&mut self) -> Result<JsonValue> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| self.err("unexpected EOF"))?;
        match b {
            b'n' => self.parse_literal("null", JsonValue::Null),
            b'N' if self.lenient => self.parse_literal("None", JsonValue::Null),
            b't' => self.parse_literal("true", JsonValue::Bool(true)),
            b'T' if self.lenient => self.parse_literal("True", JsonValue::Bool(true)),
            b'f' => self.parse_literal("false", JsonValue::Bool(false)),
            b'F' if self.lenient => self.parse_literal("False", JsonValue::Bool(false)),
            b'"' => self.parse_string(b'"').map(JsonValue::Str),
            b'\'' if self.lenient => self.parse_string(b'\'').map(JsonValue::Str),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(self.err(&format!("unexpected byte 0x{other:02x}"))),
        }
    }

    fn parse_literal(&mut self, lit: &str, value: JsonValue) -> Result<JsonValue> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(value)
        } else {
            Err(self.err(&format!("expected '{lit}'")))
        }
    }

    fn parse_string(&mut self, quote: u8) -> Result<String> {
        if self.peek() != Some(quote) {
            return Err(self.err("expected opening quote"));
        }
        self.pos += 1;
        let mut out = String::new();

        while let Some(b) = self.peek() {
            if b == quote {
                self.pos += 1;
                return Ok(out);
            }
            match b {
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| self.err("unterminated escape"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\'' if self.lenient => out.push('\''),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            // Handle UTF-16 surrogate pairs cleanly.
                            if (0xD800..=0xDBFF).contains(&code)
                                && self.src[self.pos..].starts_with("\\u")
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let combined = 0x10000
                                        + (((code as u32 - 0xD800) << 10)
                                            | (low as u32 - 0xDC00));
                                    if let Some(ch) = char::from_u32(combined) {
                                        out.push(ch);
                                        continue;
                                    }
                                }
                            }
                            if let Some(ch) = char::from_u32(code as u32) {
                                out.push(ch);
                            } else {
                                out.push('\u{FFFD}');
                            }
                        }
                        other if self.lenient => {
                            // Preserve regex escapes emitted by SLMs (e.g., `\s`, `\.`, `\w`, `\d`).
                            out.push('\\');
                            out.push(other as char);
                        }
                        _ => return Err(self.err("invalid escape sequence")),
                    }
                }
                _ => {
                    let ch = self.src[self.pos..]
                        .chars()
                        .next()
                        .ok_or_else(|| self.err("invalid UTF-8"))?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(self.err("unterminated string"))
    }

    fn parse_hex4(&mut self) -> Result<u16> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self.err("incomplete \\uXXXX escape"));
        }
        let hex = &self.src[self.pos..self.pos + 4];
        let val = u16::from_str_radix(hex, 16)
            .map_err(|_| self.err("invalid hex digits in \\uXXXX"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonValue> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        let mut is_float = false;
        while let Some(b) = self.peek() {
            match b {
                b'0'..=b'9' => self.pos += 1,
                b'.' | b'e' | b'E' | b'+' | b'-' => {
                    is_float = true;
                    self.pos += 1;
                }
                _ => break,
            }
        }
        let slice = &self.src[start..self.pos];
        if !is_float {
            if let Ok(n) = slice.parse::<i64>() {
                return Ok(JsonValue::Int(n));
            }
        }
        let f = slice
            .parse::<f64>()
            .map_err(|_| self.err(&format!("invalid number '{slice}'")))?;
        Ok(JsonValue::Float(f))
    }

    fn parse_array(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    if self.lenient {
                        self.skip_ws();
                        if self.peek() == Some(b']') {
                            self.pos += 1;
                            return Ok(JsonValue::Array(items));
                        }
                    }
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.err("expected ',' or ']' in array")),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = match self.peek() {
                Some(b'"') => self.parse_string(b'"')?,
                Some(b'\'') if self.lenient => self.parse_string(b'\'')?,
                _ => return Err(self.err("expected object key string")),
            };
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self.err("expected ':' after object key"));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    if self.lenient {
                        self.skip_ws();
                        if self.peek() == Some(b'}') {
                            self.pos += 1;
                            return Ok(JsonValue::Object(map));
                        }
                    }
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(self.err("expected ',' or '}' in object")),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nested_ollama_tool_call_response() {
        let raw = r#"{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"fs.read_file","arguments":{"path":"/workspace/src/main.rs","limit":100}}}]},"prompt_eval_count":412,"eval_count":28,"total_duration":184000000}"#;
        let parsed = parse_json(raw);
        assert!(parsed.is_ok());
        if let Ok(JsonValue::Object(root)) = parsed {
            assert_eq!(root.get("prompt_eval_count").and_then(JsonValue::as_i64), Some(412));
            assert_eq!(root.get("eval_count").and_then(JsonValue::as_i64), Some(28));
        }
    }

    #[test]
    fn extracts_embedded_json_object_from_markdown_fence() {
        let prose = "Sure! Here is the call:\n```json\n{\"tool\":\"weather.get_forecast\",\"args\":{\"city\":\"Tokyo\"}}\n```";
        let extracted = extract_first_json_object(prose);
        assert!(extracted.is_some());
        if let Some(JsonValue::Object(m)) = extracted {
            assert_eq!(m.get("tool").and_then(JsonValue::as_str), Some("weather.get_forecast"));
        }
    }

    #[test]
    fn lenient_extractor_survives_slm_regex_escapes_and_trailing_commas() {
        let slm_json = r#"```json
{
  "tool": "code.grep_files",
  "args": {
    "pattern": "SELECT\s+.*\.\w+",
    "glob": "*.rs",
  },
}
```"#;
        let extracted = extract_first_json_object(slm_json);
        assert!(extracted.is_some());
        if let Some(JsonValue::Object(m)) = extracted {
            assert_eq!(m.get("tool").and_then(JsonValue::as_str), Some("code.grep_files"));
            let pat = m
                .get("args")
                .and_then(JsonValue::as_object)
                .and_then(|a| a.get("pattern"))
                .and_then(JsonValue::as_str);
            assert_eq!(pat, Some(r"SELECT\s+.*\.\w+"));
        }
    }
}
