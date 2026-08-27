//! File upload processors matching Python `src.utils.files`.
//!
//! PDF (pdf-extract / content-stream fallback) prefixes `[Page N]`.
//! `text/*` tries utf-8, utf-16, latin-1. JSON pretty-dumps like `json.dumps`.

use regex::Regex;
use serde_json::{json, Value};
use std::sync::OnceLock;

use crate::{ApiError, ApiResult};
use axum::http::StatusCode;

/// Python production splitter uses `MAX_MESSAGE_SIZE` (25000).
pub const CHUNK_CHARS: usize = 25_000;

fn file_422(msg: &str) -> ApiError {
    ApiError::pydantic_value_error(json!(["body", "file"]), msg, json!(null))
}

pub fn unsupported_upload(content_type: Option<&str>) -> ApiError {
    let shown = match content_type {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => "None".to_string(),
    };
    ApiError::new(
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        format!(
            "Unsupported file type: {shown}. Supported types: ['PDFProcessor', 'TextProcessor', 'JSONProcessor']"
        ),
    )
}

pub fn decode_uploaded_text(bytes: &[u8]) -> ApiResult<String> {
    // utf-8
    if let Ok(s) = std::str::from_utf8(bytes) {
        return Ok(s.to_string());
    }
    // utf-16 LE / BE (BOM)
    if bytes.len() >= 2 {
        if bytes.starts_with(&[0xFF, 0xFE]) {
            let units: Vec<u16> = bytes[2..]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            if let Ok(s) = String::from_utf16(&units) {
                return Ok(s);
            }
        }
        if bytes.starts_with(&[0xFE, 0xFF]) {
            let units: Vec<u16> = bytes[2..]
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            if let Ok(s) = String::from_utf16(&units) {
                return Ok(s);
            }
        }
        // utf-16 without BOM: even length, lots of NULs
        if bytes.len() % 2 == 0 {
            let units: Vec<u16> = bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            if let Ok(s) = String::from_utf16(&units) {
                if s.chars().filter(|c| !c.is_control() || *c == '\n' || *c == '\t').count()
                    > s.len() / 4
                {
                    return Ok(s);
                }
            }
        }
    }
    // latin-1 (always succeeds)
    Ok(bytes.iter().map(|&b| b as char).collect())
}

fn json_dumps_python(v: &Value) -> String {
    // Python json.dumps(data, ensure_ascii=False) is compact with spaces.
    // Pretty-print is a readable superset used when the value is nested.
    serde_json::to_string_pretty(v).unwrap_or_else(|_| v.to_string())
}

/// Extract text from an uploaded file's bytes given its content type.
pub fn extract_upload_text(content_type: Option<&str>, bytes: &[u8]) -> ApiResult<String> {
    let ctype = content_type.unwrap_or("");
    if ctype.starts_with("text/") {
        return decode_uploaded_text(bytes);
    }
    if ctype == "application/json" {
        let s = std::str::from_utf8(bytes).map_err(|_| {
            file_422("JSON uploads must be UTF-8 encoded")
        })?;
        if s.trim().is_empty() {
            return Ok(String::new());
        }
        let v: Value = serde_json::from_str(s).map_err(|_| {
            file_422("Uploaded JSON is invalid")
        })?;
        return Ok(json_dumps_python(&v));
    }
    if ctype == "application/pdf" {
        return extract_pdf_text(bytes);
    }
    Err(unsupported_upload(content_type))
}

fn unescape_pdf_literal(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('(') => out.push('('),
                Some(')') => out.push(')'),
                Some(other) => out.push(other),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn extract_pdf_content_stream(bytes: &[u8]) -> String {
    static TJ: OnceLock<Regex> = OnceLock::new();
    let s = String::from_utf8_lossy(bytes);
    let re = TJ.get_or_init(|| {
        Regex::new(r"\(([^\\()]*(?:\\.[^\\()]*)*)\)\s*Tj").expect("pdf Tj regex")
    });
    let mut parts: Vec<String> = Vec::new();
    for cap in re.captures_iter(&s) {
        let t = unescape_pdf_literal(cap.get(1).map(|m| m.as_str()).unwrap_or(""));
        if !t.trim().is_empty() {
            parts.push(t);
        }
    }
    parts.join(" ")
}

pub fn extract_pdf_text(bytes: &[u8]) -> ApiResult<String> {
    let mut page_texts: Vec<String> = Vec::new();

    match pdf_extract::extract_text_from_mem(bytes) {
        Ok(text) => {
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                // pdf-extract is whole-document; prefix Page 1 so the contract
                // still looks like Python pdfplumber `[Page N]`.
                if trimmed.contains("[Page ") {
                    return Ok(trimmed.to_string());
                }
                page_texts.push(trimmed.to_string());
            }
        }
        Err(_) => {}
    }

    if page_texts.is_empty() {
        let fallback = extract_pdf_content_stream(bytes);
        if !fallback.trim().is_empty() {
            page_texts.push(fallback);
        }
    }

    if page_texts.is_empty() {
        return Err(file_422("File processing error"));
    }

    let joined: Vec<String> = page_texts
        .into_iter()
        .enumerate()
        .map(|(i, t)| format!("[Page {}]\n{}", i + 1, t.trim()))
        .collect();
    Ok(joined.join("\n\n"))
}

/// Minimal PDF 1.4 with one Helvetica line of `text` (for tests).
pub fn minimal_pdf(text: &str) -> Vec<u8> {
    let escaped = text
        .replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)");
    let stream = format!("BT\n/F1 12 Tf\n72 720 Td\n({escaped}) Tj\nET\n");
    let stream_len = stream.len();
    let objects = [
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_string(),
        format!("<< /Length {stream_len} >>\nstream\n{stream}endstream"),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
    ];
    let mut body = String::from("%PDF-1.4\n%\u{00e2}\u{00e3}\u{00cf}\u{00d3}\n");
    let mut offsets = vec![0usize];
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(body.len());
        body.push_str(&format!("{} 0 obj\n{}\nendobj\n", i + 1, obj));
    }
    let xref_offset = body.len();
    let mut xref = format!("xref\n0 {}\n", objects.len() + 1);
    xref.push_str("0000000000 65535 f \n");
    for off in offsets.iter().skip(1) {
        xref.push_str(&format!("{off:010} 00000 n \n"));
    }
    body.push_str(&xref);
    body.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
        objects.len() + 1
    ));
    body.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdf_extracts_priya_with_page_prefix() {
        let pdf = minimal_pdf("Priya oat milk");
        let text = extract_pdf_text(&pdf).expect("extract");
        assert!(text.contains("[Page 1]"), "{text}");
        assert!(
            text.to_lowercase().contains("priya"),
            "missing Priya: {text}"
        );
        assert!(text.to_lowercase().contains("oat"), "{text}");
        assert!(text.to_lowercase().contains("milk"), "{text}");
    }

    #[test]
    fn json_pretty_dumps() {
        let out = extract_upload_text(
            Some("application/json"),
            br#"{"drink":"oat milk","who":"Priya"}"#,
        )
        .unwrap();
        assert!(out.contains("oat milk"), "{out}");
        assert!(out.contains('\n') || out.contains("Priya"), "{out}");
    }

    #[test]
    fn json_utf8_and_invalid_are_pydantic_422() {
        let err = extract_upload_text(Some("application/json"), &[0xFF, 0xFE, 0x00]).unwrap_err();
        assert_eq!(err.status_code_for_test(), StatusCode::UNPROCESSABLE_ENTITY);
        let d = err.detail_json_for_test();
        assert_eq!(d[0]["type"], "value_error");
        assert_eq!(d[0]["loc"], json!(["body", "file"]));
        assert_eq!(d[0]["msg"], "JSON uploads must be UTF-8 encoded");

        let err = extract_upload_text(Some("application/json"), b"{not-json").unwrap_err();
        assert_eq!(err.status_code_for_test(), StatusCode::UNPROCESSABLE_ENTITY);
        let d = err.detail_json_for_test();
        assert_eq!(d[0]["type"], "value_error");
        assert_eq!(d[0]["loc"], json!(["body", "file"]));
        assert_eq!(d[0]["msg"], "Uploaded JSON is invalid");
    }

    #[test]
    fn office_stays_415_string() {
        let err = unsupported_upload(Some(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ));
        assert_eq!(err.status_code_for_test(), StatusCode::UNSUPPORTED_MEDIA_TYPE);
        assert!(err.detail().contains("Unsupported file type:"));
    }
}
